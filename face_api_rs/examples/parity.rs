//! Runs individual pipeline steps on files written by tools/compare.py, which
//! then compares the results with the Python implementation.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use cmeme_api::cascade::{Cascade, equalize};
use cmeme_api::detection::detect_real;
use cmeme_api::geometry::*;
use cmeme_api::img::Img;
use cmeme_api::processors::{Swapper, paste_face};
use cmeme_api::registry::{Downloads, Registry};
use serde_json::{Value, json};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, models] = args.as_slice() else { return Err(anyhow!("usage: parity <dir> <models>")) };
    let (dir, models) = (Path::new(dir), PathBuf::from(models));
    let case: Value = serde_json::from_slice(&std::fs::read(dir.join("case.json"))?)?;
    let load = |name: &str| -> Result<Img> { Ok(Img::decode(&std::fs::read(dir.join(name))?)?) };
    let save = |name: &str, img: &Img| -> Result<()> { Ok(std::fs::write(dir.join(name), img.encode_png()?)?) };
    let floats = |name: &str, data: &[f32]| -> Result<()> {
        Ok(std::fs::write(dir.join(name), data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?)
    };
    let (kps, bbox): (Points, Rect) =
        (serde_json::from_value(case["kps"].clone())?, serde_json::from_value(case["box"].clone())?);
    let embedding: Vec<f32> = serde_json::from_value(case["embedding"].clone())?;

    let frame = load("frame.png")?;
    save("rs_resize_down.png", &frame.resize(333, 210))?;
    save("rs_resize_up.png", &frame.resize(1000, 777))?;
    save("rs_warp.png", &warp_face(&frame, &kps, &FFHQ_512, 512).0)?;
    floats("rs_box_mask.f32", &box_mask(256).data)?;
    floats("rs_ellipse_mask.f32", &ellipse_mask(512, FFHQ_FACE_RECT).data)?;
    let mut pasted = frame.clone();
    paste_face(&mut pasted, bbox, &frame, &kps);
    save("rs_paste_face.png", &pasted)?;

    let registry = Registry::new(models.clone(), Downloads::Never, 4, "CPUExecutionProvider")?;
    let mut swapped = frame.clone();
    Swapper::new(&registry, "inswapper_128")?.swap(&registry, &mut swapped, &frame, &kps, &embedding, None)?;
    save("rs_swap.png", &swapped)?;

    let cascade = Cascade::load(&models.join("lbpcascade_animeface.xml"))?;
    let mut found = Vec::new();
    for name in case["drawings"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        let img = load(name)?;
        let cartoon: Vec<_> = cascade
            .detect(&equalize(&img.to_gray()), img.w, img.h)
            .iter()
            .map(|f| [f.x, f.y, f.w, f.h])
            .collect();
        let real: Vec<_> = detect_real(&registry, &img)?
            .iter()
            .map(|f| json!({"box": f.bbox, "score": f.score, "embedding": f.embedding()}))
            .collect();
        found.push(json!({"cartoon": cartoon, "real": real}));
    }
    std::fs::write(dir.join("rs_found.json"), serde_json::to_vec(&found)?)?;
    Ok(())
}
