//! The swap pipeline: decode → detect → assign → swap → restore → upscale → label → encode.

use std::collections::BTreeMap;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::detection::{Face, FaceKind, detect_meme, detect_real, dot, normalized};
use crate::error::{Error, Result, invalid};
use crate::geometry::Points;
use crate::img::Img;
use crate::label;
use crate::processors::{Enhancer, Occluder, Swapper, Upscaler, paste_face};
use crate::registry::{Kind, Registry, default_id, lock};

const SAME_PERSON_SIMILARITY: f32 = 0.4;
const CACHE_SIZE: usize = 64;
/// How long detected faces are kept without a swap. The terms page tells users
/// "about 5 minutes", so keep the two in step.
pub const CACHE_TTL: Duration = Duration::from_secs(300);

pub struct SwapOptions {
    pub swap_model: String,
    pub enhancer: String,
    pub enhancer_blend: f32,
    pub occlusion: bool,
    pub upscaler: String,
}

impl Default for SwapOptions {
    fn default() -> Self {
        Self {
            swap_model: String::new(),
            enhancer: "none".into(),
            enhancer_blend: 0.8,
            occlusion: false,
            upscaler: "none".into(),
        }
    }
}

/// Faces found in a meme, so swapping it right after detection doesn't repeat
/// the work. Dropped after a successful swap or when `CACHE_TTL` runs out.
#[derive(Default)]
struct DetectionCache {
    hasher: RandomState,
    /// Oldest first.
    entries: Vec<Detected>,
}

struct Detected {
    key: (u64, usize),
    faces: Arc<Vec<Face>>,
    at: Instant,
}

impl DetectionCache {
    fn key(&self, data: &[u8]) -> (u64, usize) {
        (self.hasher.hash_one(data), data.len())
    }

    fn drop_expired(&mut self, now: Instant) {
        self.entries.retain(|e| now.duration_since(e.at) < CACHE_TTL);
    }

    fn get(&mut self, data: &[u8], now: Instant) -> Option<Arc<Vec<Face>>> {
        self.drop_expired(now);
        let key = self.key(data);
        self.entries.iter().find(|e| e.key == key).map(|e| e.faces.clone())
    }

    fn put(&mut self, data: &[u8], faces: Arc<Vec<Face>>, now: Instant) {
        self.forget(data);
        if self.entries.len() >= CACHE_SIZE {
            self.entries.remove(0);
        }
        self.entries.push(Detected { key: self.key(data), faces, at: now });
    }

    fn forget(&mut self, data: &[u8]) {
        let key = self.key(data);
        self.entries.retain(|e| e.key != key);
    }
}

pub struct Pipeline {
    pub registry: Arc<Registry>,
    cache: Mutex<DetectionCache>,
    /// One job at a time keeps memory use predictable.
    busy: Mutex<()>,
}

impl Pipeline {
    pub fn new(registry: Arc<Registry>) -> Self {
        Self { registry, cache: Mutex::default(), busy: Mutex::new(()) }
    }

    /// Call regularly, so faces are forgotten even when no requests arrive.
    pub fn drop_expired(&self) {
        lock(&self.cache).drop_expired(Instant::now());
    }

    fn meme_faces(&self, data: &[u8], img: &Img) -> Result<Arc<Vec<Face>>> {
        if let Some(faces) = lock(&self.cache).get(data, Instant::now()) {
            return Ok(faces);
        }
        let faces = Arc::new(detect_meme(&self.registry, img)?);
        lock(&self.cache).put(data, faces.clone(), Instant::now());
        Ok(faces)
    }

    /// Faces in an image. `source` photos only count real, swappable faces.
    pub fn detect(&self, data: &[u8], source: bool) -> Result<Vec<Value>> {
        let _busy = lock(&self.busy);
        let img = Img::decode(data)?;
        let faces = if source { Arc::new(detect_real(&self.registry, &img)?) } else { self.meme_faces(data, &img)? };
        Ok(faces.iter().map(|f| json!({"box": f.bbox, "score": f.score, "kind": f.kind_name()})).collect())
    }

    /// Run the full pipeline. Returns the PNG and a summary of what was done.
    pub fn swap(
        &self, meme_data: &[u8], source_data: &[impl AsRef<[u8]>], face_map: Option<&Map<String, Value>>,
        manual_faces: &[Value], options: &SwapOptions,
    ) -> Result<(Vec<u8>, Value)> {
        let registry = &*self.registry;
        if source_data.is_empty() {
            return invalid("No source face images provided.");
        }
        // Resolve every model up front so a missing one fails before any work.
        let chosen = |id: &str| !matches!(id, "" | "none");
        let model = if options.swap_model.is_empty() { default_id(Kind::Swapper) } else { &options.swap_model };
        let swapper = Swapper::new(registry, model)?;
        let enhancer = chosen(&options.enhancer).then(|| Enhancer::new(registry, &options.enhancer)).transpose()?;
        let occluder = options.occlusion.then(|| Occluder::new(registry, "xseg_1")).transpose()?;
        let upscaler = chosen(&options.upscaler).then(|| Upscaler::new(registry, &options.upscaler)).transpose()?;

        let _busy = lock(&self.busy);
        let started = Instant::now();
        let meme = Img::decode(meme_data)?;
        if upscaler.is_some() {
            Upscaler::check_size(&meme)?;
        }
        let sources = source_data
            .iter()
            .enumerate()
            .map(|(i, data)| Source::load(registry, data.as_ref(), i + 1))
            .collect::<Result<Vec<_>>>()?;

        let mut faces = self.meme_faces(meme_data, &meme)?.to_vec();
        for shape in manual_faces {
            faces.push(manual_face(shape, meme.w, meme.h)?);
        }
        if faces.is_empty() {
            return invalid("No face found in the meme. Draw a box around the face you want to replace.");
        }
        let mapping = match face_map {
            Some(map) => parse_face_map(map, faces.len(), sources.len())?,
            None => auto_assign(&faces, sources.len()),
        };

        let mut result = meme.clone();
        for (&target, &source) in &mapping {
            let (target, source) = (&faces[target], &sources[source]);
            match &target.kind {
                FaceKind::Real { kps, .. } => {
                    swapper.swap(registry, &mut result, &meme, kps, &source.embedding, occluder.as_ref())?;
                }
                _ => paste_face(&mut result, target.bbox, &source.photo, &source.kps),
            }
        }
        if let Some(enhancer) = &enhancer {
            for &target in mapping.keys() {
                if let FaceKind::Real { kps, .. } = &faces[target].kind {
                    enhancer.enhance(registry, &mut result, kps, options.enhancer_blend)?;
                }
            }
        }
        if let Some(upscaler) = &upscaler {
            result = upscaler.upscale(registry, &result)?;
        }
        lock(&self.cache).forget(meme_data);

        let info = json!({
            "faces_swapped": mapping.len(),
            "swap_model": swapper.spec.id,
            "enhancer": enhancer.map_or("none", |e| e.spec.id),
            "occlusion": occluder.is_some(),
            "upscaler": upscaler.map_or("none", |u| u.spec.id),
            "device": registry.device(),
            "ms": started.elapsed().as_millis() as u64,
        });
        label::add_badge(&mut result)?;
        Ok((label::add_metadata(&result.encode_png()?), info))
    }
}

/// A replacement face: the largest one in an uploaded photo.
struct Source {
    photo: Img,
    kps: Points,
    embedding: Vec<f32>,
}

impl Source {
    fn load(registry: &Registry, data: &[u8], number: usize) -> Result<Self> {
        let photo = Img::decode(data)?;
        let largest = detect_real(registry, &photo)?.into_iter().max_by(|a, b| a.area().total_cmp(&b.area()));
        match largest.map(|f| f.kind) {
            Some(FaceKind::Real { kps, embedding }) => Ok(Self { photo, kps, embedding }),
            _ => invalid(format!("No face detected in source photo #{number}.")),
        }
    }
}

// ── Assignment ──────────────────────────────────────────────────────────────

/// Group faces that look like the same person (e.g. multi-panel memes).
fn cluster_identities(faces: &[Face]) -> Vec<Vec<usize>> {
    let identity: Vec<_> = faces.iter().map(|f| f.embedding().map(normalized)).collect();
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for (i, face) in identity.iter().enumerate() {
        let same = |c: &&mut Vec<usize>| match (face, &identity[c[0]]) {
            (Some(a), Some(b)) => dot(a, b) > SAME_PERSON_SIMILARITY,
            _ => false,
        };
        match clusters.iter_mut().find(same) {
            Some(cluster) => cluster.push(i),
            None => clusters.push(vec![i]),
        }
    }
    clusters
}

/// No explicit mapping: give each distinct person the next source face in turn.
fn auto_assign(faces: &[Face], sources: usize) -> BTreeMap<usize, usize> {
    let clusters = cluster_identities(faces).into_iter().enumerate();
    clusters.flat_map(|(n, cluster)| cluster.into_iter().map(move |i| (i, n % sources))).collect()
}

fn parse_face_map(map: &Map<String, Value>, faces: usize, sources: usize) -> Result<BTreeMap<usize, usize>> {
    let within = |v: i64, len: usize| usize::try_from(v).ok().filter(|&v| v < len);
    map.iter()
        .map(|(key, value)| {
            let Ok(target) = key.trim().parse::<i64>() else {
                return invalid("face_map must map meme face indices to source face indices.");
            };
            let Some(source) = value.as_i64() else {
                return invalid(format!("Source face index for meme face {target} must be an integer."));
            };
            let target = within(target, faces).ok_or_else(|| {
                Error::Invalid(format!("Meme face index {target} is out of range ({faces} faces)."))
            })?;
            let source = within(source, sources).ok_or_else(|| {
                Error::Invalid(format!("Source face index {source} is out of range ({sources} sources)."))
            })?;
            Ok((target, source))
        })
        .collect()
}

fn manual_face(shape: &Value, width: usize, height: usize) -> Result<Face> {
    let numbers: Option<Vec<f64>> = shape.as_array().and_then(|a| a.iter().map(Value::as_f64).collect());
    let Some(Ok([x1, y1, x2, y2])) = numbers.map(<[f64; 4]>::try_from) else {
        return invalid("manual_faces must be a list of [x1, y1, x2, y2] boxes.");
    };
    let span = |a: f64, b: f64, max: usize| {
        let (a, b) = (a.clamp(0.0, max as f64), b.clamp(0.0, max as f64));
        (a.min(b) as f32, a.max(b) as f32)
    };
    let ((x1, x2), (y1, y2)) = (span(x1, x2, width), span(y1, y2, height));
    if x2 - x1 < 4.0 || y2 - y1 < 4.0 {
        return invalid("A manually drawn face box is too small.");
    }
    Ok(Face { bbox: [x1, y1, x2, y2], score: 1.0, kind: FaceKind::Manual })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(hot: Option<(usize, f32)>) -> Face {
        let kind = match hot {
            Some((i, v)) => {
                let mut embedding = vec![0.0; 512];
                embedding[i] = v;
                FaceKind::Real { kps: Points::default(), embedding }
            }
            None => FaceKind::Cartoon,
        };
        Face { bbox: [0.0, 0.0, 10.0, 10.0], score: 1.0, kind }
    }

    #[test]
    fn same_person_gets_same_source() {
        let faces = [face(Some((0, 1.0))), face(Some((1, 1.0))), face(Some((0, 3.0))), face(None)];
        assert_eq!(cluster_identities(&faces), [vec![0, 2], vec![1], vec![3]]);
        assert_eq!(auto_assign(&faces, 2), BTreeMap::from([(0, 0), (1, 1), (2, 0), (3, 0)]));
    }

    #[test]
    fn face_map_validation() {
        let parse = |v: Value| parse_face_map(v.as_object().unwrap(), 2, 1);
        assert_eq!(parse(json!({"1": 0})).unwrap(), BTreeMap::from([(1, 0)]));
        assert!(parse(json!({})).unwrap().is_empty());
        for bad in [json!({"2": 0}), json!({"-1": 0}), json!({"0": 1}), json!({"x": 0}), json!({"0": "0"}),
                    json!({"0": 0.5}), json!({"0": true}), json!({"0": null})] {
            assert!(parse(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn manual_boxes_are_clamped_and_validated() {
        let face = manual_face(&json!([-20, 500, 80, 10]), 100, 100).unwrap();
        assert_eq!(face.bbox, [0.0, 10.0, 80.0, 100.0]);
        for bad in [json!([5, 5, 6, 6]), json!([1, 2, 3]), json!("box"), json!([0, 0, "a", 9])] {
            assert!(manual_face(&bad, 100, 100).is_err(), "{bad}");
        }
    }

    #[test]
    fn detections_expire_and_are_forgotten() {
        let mut cache = DetectionCache::default();
        let start = Instant::now();
        cache.put(b"a", Arc::default(), start);
        assert!(cache.get(b"a", start + CACHE_TTL / 2).is_some());
        assert!(cache.get(b"b", start).is_none());
        cache.drop_expired(start + CACHE_TTL);
        assert!(cache.entries.is_empty());
        cache.put(b"a", Arc::default(), start);
        cache.forget(b"a");
        assert!(cache.entries.is_empty());
        (0..100u8).for_each(|i| cache.put(&[i], Arc::default(), start));
        assert_eq!(cache.entries.len(), CACHE_SIZE);
    }
}
