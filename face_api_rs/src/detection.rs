//! Face detection (SCRFD), identity embeddings (ArcFace) and the cartoon fallback.

use crate::cascade::{Cascade, equalize};
use crate::error::{Error, Result};
use crate::geometry::{ARCFACE_112_V2, Points, Rect, warp_face};
use crate::img::Img;
use crate::registry::{Blob, Registry, get_spec};

const DET_SIZE: usize = 640;
const DET_THRESH: f32 = 0.35; // a little under the usual 0.5 to catch stylised meme faces
const NMS_THRESH: f32 = 0.4;
const STRIDES: [usize; 3] = [8, 16, 32];
const ANCHORS_PER_CELL: usize = 2;

#[derive(Clone, Debug)]
pub enum FaceKind {
    /// A photographic face, with landmarks and an identity embedding.
    Real { kps: Points, embedding: Vec<f32> },
    Cartoon,
    /// A box drawn by hand.
    Manual,
}

#[derive(Clone, Debug)]
pub struct Face {
    pub bbox: Rect,
    pub score: f32,
    pub kind: FaceKind,
}

impl Face {
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            FaceKind::Real { .. } => "real",
            FaceKind::Cartoon => "cartoon",
            FaceKind::Manual => "manual",
        }
    }

    pub fn embedding(&self) -> Option<&[f32]> {
        match &self.kind {
            FaceKind::Real { embedding, .. } => Some(embedding),
            _ => None,
        }
    }

    pub fn area(&self) -> f32 {
        area(&self.bbox)
    }
}

fn area(b: &Rect) -> f32 {
    (b[2] - b[0]) * (b[3] - b[1])
}

pub fn normalized(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-8;
    v.iter().map(|x| x / norm).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sort_left_to_right(faces: &mut [Face]) {
    let key = |f: &Face| (f.bbox[0] + f.bbox[2], f.bbox[1]);
    faces.sort_by(|a, b| {
        let (a, b) = (key(a), key(b));
        a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
    });
}

struct Candidate {
    bbox: Rect,
    score: f32,
    kps: Points,
}

/// Non-maximum suppression: keep the best of each group of overlapping boxes.
fn suppress(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Candidate> = Vec::new();
    for c in candidates {
        let overlaps = |k: &Candidate| {
            let w = (k.bbox[2].min(c.bbox[2]) - k.bbox[0].max(c.bbox[0])).max(0.0);
            let h = (k.bbox[3].min(c.bbox[3]) - k.bbox[1].max(c.bbox[1])).max(0.0);
            w * h / (area(&k.bbox) + area(&c.bbox) - w * h + 1e-8) > NMS_THRESH
        };
        if !kept.iter().any(overlaps) {
            kept.push(c);
        }
    }
    kept
}

/// RGB image → 1×3×H×W blob of `(value - 127.5) / divisor`.
fn centred_blob(img: &Img, divisor: f32) -> Blob {
    let data = (0..3)
        .flat_map(|c| img.data.iter().skip(c).step_by(3).map(move |&v| (f32::from(v) - 127.5) / divisor))
        .collect();
    Blob::new([1, 3, img.h as i64, img.w as i64], data)
}

fn scrfd(registry: &Registry, img: &Img) -> Result<Vec<Candidate>> {
    let scale = DET_SIZE as f64 / img.w.max(img.h) as f64;
    let fit = |v: usize| ((v as f64 * scale).round_ties_even() as usize).max(1);
    let small = img.resize(fit(img.w), fit(img.h));
    let mut canvas = Img::filled(DET_SIZE, DET_SIZE, [0; 3]);
    for (row, out) in small.data.chunks_exact(small.w * 3).zip(canvas.data.chunks_exact_mut(DET_SIZE * 3)) {
        out[..row.len()].copy_from_slice(row);
    }
    let outputs = registry.model("scrfd_10g", 0)?.run(vec![centred_blob(&canvas, 128.0)])?;
    let n = STRIDES.len();
    if outputs.len() != 3 * n {
        return Err(Error::Internal(anyhow::anyhow!("face detector returned {} outputs", outputs.len())));
    }

    let mut found = Vec::new();
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let (scores, deltas, points) = (&outputs[i].data, &outputs[i + n].data, &outputs[i + 2 * n].data);
        let cells = DET_SIZE / stride;
        let rows = deltas.chunks_exact(4).zip(points.chunks_exact(10));
        for (a, (&score, (d, k))) in scores.iter().zip(rows).enumerate() {
            if score < DET_THRESH {
                continue;
            }
            let (cell, s) = (a / ANCHORS_PER_CELL, stride as f32);
            let (cx, cy) = ((cell % cells) as f32 * s, (cell / cells) as f32 * s);
            let back = |v: f32| (f64::from(v) / scale) as f32;
            found.push(Candidate {
                bbox: [cx - d[0] * s, cy - d[1] * s, cx + d[2] * s, cy + d[3] * s].map(back),
                score,
                kps: std::array::from_fn(|p| [back(cx + k[2 * p] * s), back(cy + k[2 * p + 1] * s)]),
            });
        }
    }
    Ok(suppress(found))
}

fn embed(registry: &Registry, img: &Img, kps: &Points) -> Result<Vec<f32>> {
    let (crop, _) = warp_face(img, kps, &ARCFACE_112_V2, 112);
    Ok(registry.model("arcface_w600k_r50", 0)?.run_one(centred_blob(&crop, 127.5))?.data)
}

/// Photographic faces, ordered left to right, with embeddings.
pub fn detect_real(registry: &Registry, img: &Img) -> Result<Vec<Face>> {
    let mut faces = Vec::new();
    for Candidate { bbox, score, kps } in scrfd(registry, img)? {
        let embedding = embed(registry, img, &kps)?;
        faces.push(Face { bbox, score, kind: FaceKind::Real { kps, embedding } });
    }
    sort_left_to_right(&mut faces);
    Ok(faces)
}

/// Real faces if there are any, otherwise whatever the cartoon cascade finds.
pub fn detect_meme(registry: &Registry, img: &Img) -> Result<Vec<Face>> {
    let faces = detect_real(registry, img)?;
    let spec = get_spec("animeface_cascade", None)?;
    if !faces.is_empty() || !registry.installed(spec) {
        return Ok(faces);
    }
    let cascade = Cascade::load(&registry.path(spec, 0)?)?;
    let mut faces: Vec<Face> = cascade
        .detect(&equalize(&img.to_gray()), img.w, img.h)
        .into_iter()
        .map(|f| Face {
            bbox: [f.x, f.y, f.x + f.w, f.y + f.h].map(|v| v as f32),
            score: 0.5,
            kind: FaceKind::Cartoon,
        })
        .collect();
    sort_left_to_right(&mut faces);
    Ok(faces)
}
