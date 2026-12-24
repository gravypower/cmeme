//! Model wrappers: face swappers, face restorers, occlusion masks, upscalers.

use anyhow::{Context, anyhow};

use crate::detection::normalized;
use crate::error::{Result, invalid};
use crate::geometry::{
    FFHQ_512, FFHQ_FACE_RECT, Points, Rect, box_mask, ellipse_mask, paste_back, rect_to_rect, warp_face,
};
use crate::img::{Img, Mask, reflect, to_u8};
use crate::registry::{Blob, Kind, ModelSpec, Params, Registry, SwapType, get_spec};

fn to_blob(img: &Img, mean: [f32; 3], std: [f32; 3]) -> Blob {
    let data = (0..3)
        .flat_map(|c| img.data.iter().skip(c).step_by(3).map(move |&v| (f32::from(v) / 255.0 - mean[c]) / std[c]))
        .collect();
    Blob::new([1, 3, img.h as i64, img.w as i64], data)
}

/// 1×3×H×W model output → image.
fn from_blob(blob: &Blob, mean: [f32; 3], std: [f32; 3]) -> Result<Img> {
    let &[1, 3, h, w] = blob.shape.as_slice() else {
        return Err(anyhow!("expected an image from the model, got shape {:?}", blob.shape).into());
    };
    let (w, h) = (w as usize, h as usize);
    let plane = w * h;
    let data = (0..plane * 3)
        .map(|i| {
            let c = i % 3;
            to_u8((blob.data[c * plane + i / 3] * std[c] + mean[c]).clamp(0.0, 1.0) * 255.0)
        })
        .collect();
    Ok(Img { w, h, data })
}

fn wrong_params(spec: &ModelSpec) -> crate::error::Error {
    anyhow!("catalog entry {} has the wrong parameters", spec.id).into()
}

// ── Occlusion mask ──────────────────────────────────────────────────────────

pub struct Occluder {
    spec: &'static ModelSpec,
    size: usize,
}

impl Occluder {
    pub fn new(registry: &Registry, id: &str) -> Result<Self> {
        let spec = get_spec(id, Some(Kind::Occluder))?;
        registry.require(spec)?;
        let Params::Occlude { size } = spec.params else { return Err(wrong_params(spec)) };
        Ok(Self { spec, size })
    }

    /// 1.0 where the face is visible, 0.0 where something covers it.
    fn mask(&self, registry: &Registry, crop: &Img) -> Result<Mask> {
        let size = self.size;
        // This model wants interleaved BGR.
        let data = crop
            .resize(size, size)
            .data
            .chunks_exact(3)
            .flat_map(|p| [p[2], p[1], p[0]])
            .map(|v| f32::from(v) / 255.0)
            .collect();
        let out = registry.model(self.spec.id, 0)?.run_one(Blob::new([1, size as i64, size as i64, 3], data))?;
        if out.data.len() != size * size {
            return Err(anyhow!("occlusion model returned shape {:?}", out.shape).into());
        }
        let visible = Mask { w: size, h: size, data: out.data.iter().map(|v| v.clamp(0.0, 1.0)).collect() };
        let mut mask = visible.resize(crop.w, crop.h).blur(5.0);
        mask.data.iter_mut().for_each(|v| *v = (v.clamp(0.5, 1.0) - 0.5) * 2.0);
        Ok(mask)
    }
}

// ── Face swappers ───────────────────────────────────────────────────────────

pub struct Swapper {
    pub spec: &'static ModelSpec,
}

impl Swapper {
    pub fn new(registry: &Registry, id: &str) -> Result<Self> {
        let spec = get_spec(id, Some(Kind::Swapper))?;
        registry.require(spec)?;
        Ok(Self { spec })
    }

    fn source_embedding(&self, registry: &Registry, kind: SwapType, embedding: &[f32]) -> Result<Vec<f32>> {
        Ok(match kind {
            SwapType::HyperSwap => normalized(embedding),
            SwapType::InSwapper => {
                let emap = registry.emap(self.spec)?;
                let mut latent = vec![0.0; 512];
                for (v, row) in normalized(embedding).iter().zip(emap.chunks_exact(512)) {
                    latent.iter_mut().zip(row).for_each(|(l, r)| *l += v * r);
                }
                normalized(&latent)
            }
            SwapType::SimSwap => {
                let converter = registry.model(self.spec.id, 1)?;
                normalized(&converter.run_one(Blob::new([1, 512], embedding.to_vec()))?.data)
            }
        })
    }

    /// Put the identity in `embedding` onto the face at `kps` in `frame`.
    ///
    /// `original` is the untouched meme, used for the occlusion mask so an
    /// earlier swap of an overlapping face doesn't confuse it.
    pub fn swap(
        &self, registry: &Registry, frame: &mut Img, original: &Img, kps: &Points, embedding: &[f32],
        occluder: Option<&Occluder>,
    ) -> Result<()> {
        let Params::Swap { kind, template, size, mean, std } = self.spec.params else {
            return Err(wrong_params(self.spec));
        };
        let model = registry.model(self.spec.id, 0)?;
        let (crop, m) = warp_face(frame, kps, template, size);
        let mut feeds = Vec::new();
        for (name, _) in &model.inputs {
            feeds.push(if name == "source" {
                Blob::new([1, 512], self.source_embedding(registry, kind, embedding)?)
            } else {
                to_blob(&crop, mean, std)
            });
        }
        let outputs = model.run(feeds)?;
        let out = outputs
            .iter()
            .find(|o| o.shape.len() == 4 && o.shape[1] == 3)
            .context("swap model returned no image")?;
        let swapped = match kind {
            SwapType::HyperSwap => from_blob(out, mean, std)?,
            _ => from_blob(out, [0.0; 3], [1.0; 3])?,
        };

        let mut mask = box_mask(size);
        if let Some(occluder) = occluder {
            let (original_crop, _) = warp_face(original, kps, template, size);
            let visible = occluder.mask(registry, &original_crop)?;
            mask.data.iter_mut().zip(&visible.data).for_each(|(m, v)| *m = m.min(*v));
        }
        paste_back(frame, &swapped, &mask, &m);
        Ok(())
    }
}

// ── Face restorers ──────────────────────────────────────────────────────────

pub struct Enhancer {
    pub spec: &'static ModelSpec,
}

impl Enhancer {
    pub fn new(registry: &Registry, id: &str) -> Result<Self> {
        let spec = get_spec(id, Some(Kind::Enhancer))?;
        registry.require(spec)?;
        Ok(Self { spec })
    }

    pub fn enhance(&self, registry: &Registry, frame: &mut Img, kps: &Points, blend: f32) -> Result<()> {
        let Params::Enhance { template, size } = self.spec.params else { return Err(wrong_params(self.spec)) };
        let model = registry.model(self.spec.id, 0)?;
        let (crop, m) = warp_face(frame, kps, template, size);
        let feeds = model
            .inputs
            .iter()
            .map(|(name, _)| match name.as_str() {
                "weight" => Blob::new([1], vec![1.0]), // CodeFormer fidelity knob
                _ => to_blob(&crop, [0.5; 3], [0.5; 3]),
            })
            .collect();
        let outputs = model.run(feeds)?;
        let restored = from_blob(outputs.first().context("restorer returned nothing")?, [0.5; 3], [0.5; 3])?;
        let mut mask = box_mask(size);
        mask.data.iter_mut().for_each(|v| *v *= blend.clamp(0.0, 1.0));
        paste_back(frame, &restored, &mask, &m);
        Ok(())
    }
}

// ── Whole-image upscaler ────────────────────────────────────────────────────

pub struct Upscaler {
    pub spec: &'static ModelSpec,
    scale: usize,
}

impl Upscaler {
    const MAX_INPUT_PIXELS: usize = 1600 * 1600;
    const TILE: usize = 256;
    const PAD: usize = 16;

    pub fn new(registry: &Registry, id: &str) -> Result<Self> {
        let spec = get_spec(id, Some(Kind::Upscaler))?;
        registry.require(spec)?;
        let Params::Upscale { scale } = spec.params else { return Err(wrong_params(spec)) };
        Ok(Self { spec, scale })
    }

    pub fn check_size(img: &Img) -> Result<()> {
        if img.w * img.h > Self::MAX_INPUT_PIXELS {
            return invalid("This image is already large — upscaling is limited to images under 1600×1600.");
        }
        Ok(())
    }

    /// Upscale in overlapping tiles, keeping only the middle of each.
    pub fn upscale(&self, registry: &Registry, img: &Img) -> Result<Img> {
        Self::check_size(img)?;
        let model = registry.model(self.spec.id, 0)?;
        let (tile, pad, scale) = (Self::TILE, Self::PAD, self.scale);
        let step = tile - 2 * pad;
        let mut out = Img::filled(img.w * scale, img.h * scale, [0; 3]);
        for top in (0..img.h).step_by(step) {
            for left in (0..img.w).step_by(step) {
                let mut patch = Vec::with_capacity(tile * tile * 3);
                for y in 0..tile {
                    let sy = reflect((top + y) as i64 - pad as i64, img.h);
                    for x in 0..tile {
                        patch.extend(img.px(reflect((left + x) as i64 - pad as i64, img.w), sy));
                    }
                }
                let patch = Img { w: tile, h: tile, data: patch };
                let big = from_blob(&model.run_one(to_blob(&patch, [0.0; 3], [1.0; 3]))?, [0.0; 3], [1.0; 3])?;
                if (big.w, big.h) != (tile * scale, tile * scale) {
                    return Err(anyhow!("upscaler returned {}×{}", big.w, big.h).into());
                }
                let width = step.min(img.w - left) * scale * 3;
                for y in 0..step.min(img.h - top) * scale {
                    let from = ((pad * scale + y) * big.w + pad * scale) * 3;
                    let to = ((top * scale + y) * out.w + left * scale) * 3;
                    out.data[to..to + width].copy_from_slice(&big.data[from..from + width]);
                }
            }
        }
        Ok(out)
    }
}

// ── Direct paste for cartoon / hand-drawn boxes ─────────────────────────────

/// Place the real source face inside a box that has no usable landmarks.
///
/// The source is aligned upright first, so the result is level and centred in
/// the box regardless of how the source photo was framed.
pub fn paste_face(frame: &mut Img, target: Rect, photo: &Img, kps: &Points) {
    const SIZE: usize = 512;
    let (aligned, _) = warp_face(photo, kps, &FFHQ_512, SIZE);
    // paste_back expects frame → crop, so build crop → frame and invert it.
    let crop_to_frame = rect_to_rect(FFHQ_FACE_RECT.map(|v| v * SIZE as f32), target);
    paste_back(frame, &aligned, &ellipse_mask(SIZE, FFHQ_FACE_RECT), &crop_to_frame.invert());
}
