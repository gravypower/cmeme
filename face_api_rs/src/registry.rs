//! Model catalog, on-demand downloads and the ONNX session cache.
//!
//! Core models (detectors, recogniser, default swapper) are fetched at startup
//! when missing; optional ones only when someone asks for them.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::{Context, anyhow, bail, ensure};
use half::f16;
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorElementType};
use serde_json::{Value, json};
use tracing::{error, info};

use crate::error::{Error, Result, invalid};
use crate::geometry::{ARCFACE_112_V1, ARCFACE_128, FFHQ_512, Points};

/// Lock, ignoring poisoning: a panicked request must not take the server down.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// ── Catalog ─────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Detector,
    Recognizer,
    Cascade,
    Swapper,
    Enhancer,
    Occluder,
    Upscaler,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Detector => "detector",
            Kind::Recognizer => "recognizer",
            Kind::Cascade => "cascade",
            Kind::Swapper => "swapper",
            Kind::Enhancer => "enhancer",
            Kind::Occluder => "occluder",
            Kind::Upscaler => "upscaler",
        }
    }

    /// Kinds that people choose between, as opposed to internal ones.
    pub fn selectable(self) -> bool {
        matches!(self, Kind::Swapper | Kind::Enhancer | Kind::Occluder | Kind::Upscaler)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapType {
    InSwapper,
    HyperSwap,
    SimSwap,
}

#[derive(Clone, Copy)]
pub enum Params {
    None,
    Swap { kind: SwapType, template: &'static Points, size: usize, mean: [f32; 3], std: [f32; 3] },
    Enhance { template: &'static Points, size: usize },
    Occlude { size: usize },
    Upscale { scale: usize },
}

pub struct ModelFile {
    pub filename: &'static str,
    source: Source,
    size_mb: u64,
    /// Other places (relative to the models folder) the file may already live.
    legacy: &'static [&'static str],
}

enum Source {
    FaceFusion(&'static str),
    InsightFace,
    Url(&'static str),
}

impl ModelFile {
    fn url(&self) -> String {
        let file = self.filename;
        match self.source {
            Source::FaceFusion(repo) => format!("https://huggingface.co/facefusion/{repo}/resolve/main/{file}"),
            Source::InsightFace => {
                format!("https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/{file}")
            }
            Source::Url(url) => url.into(),
        }
    }
}

pub struct ModelSpec {
    pub id: &'static str,
    pub kind: Kind,
    pub name: &'static str,
    pub description: &'static str,
    pub files: &'static [ModelFile],
    pub params: Params,
    pub core: bool,
    pub default: bool,
    pub license: &'static str,
}

impl ModelSpec {
    pub fn size_mb(&self) -> u64 {
        self.files.iter().map(|f| f.size_mb).sum()
    }
}

const fn ff(repo: &'static str, filename: &'static str, size_mb: u64) -> ModelFile {
    ModelFile { filename, source: Source::FaceFusion(repo), size_mb, legacy: &[] }
}

const NON_COMMERCIAL: &str = "Non-commercial research use only";
const RAIL: &str = "ResearchRAIL-MS";
const INSWAPPER: Params = Params::Swap {
    kind: SwapType::InSwapper, template: &ARCFACE_128, size: 128, mean: [0.0; 3], std: [1.0; 3],
};
const HYPERSWAP: Params = Params::Swap {
    kind: SwapType::HyperSwap, template: &ARCFACE_128, size: 256, mean: [0.5; 3], std: [0.5; 3],
};
const RESTORE: Params = Params::Enhance { template: &FFHQ_512, size: 512 };

/// An optional model; core entries override the last fields.
const fn model(
    id: &'static str, kind: Kind, name: &'static str, description: &'static str,
    files: &'static [ModelFile], params: Params, license: &'static str,
) -> ModelSpec {
    ModelSpec { id, kind, name, description, files, params, core: false, default: false, license }
}

pub static CATALOG: &[ModelSpec] = &[
    // ── Core ────────────────────────────────────────────────────────────────
    ModelSpec {
        core: true,
        ..model("scrfd_10g", Kind::Detector, "SCRFD 10G", "Face detector with 5-point landmarks.",
            &[ModelFile { filename: "det_10g.onnx", source: Source::InsightFace, size_mb: 16,
                          legacy: &["models/buffalo_l/det_10g.onnx"] }],
            Params::None, NON_COMMERCIAL)
    },
    ModelSpec {
        core: true,
        ..model("arcface_w600k_r50", Kind::Recognizer, "ArcFace R50", "Identity embedding used by every swap model.",
            &[ModelFile { filename: "w600k_r50.onnx", source: Source::InsightFace, size_mb: 166,
                          legacy: &["models/buffalo_l/w600k_r50.onnx", "arcface_w600k_r50.onnx"] }],
            Params::None, NON_COMMERCIAL)
    },
    ModelSpec {
        core: true,
        ..model("animeface_cascade", Kind::Cascade, "Anime face cascade", "Fallback detector for cartoon faces.",
            &[ModelFile { filename: "lbpcascade_animeface.xml", size_mb: 1, legacy: &[],
                          source: Source::Url("https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml") }],
            Params::None, "MIT")
    },
    // ── Face swappers ───────────────────────────────────────────────────────
    ModelSpec {
        core: true,
        default: true,
        ..model("inswapper_128", Kind::Swapper, "InSwapper 128",
            "The classic. Strong likeness, but only 128px — pair it with a face restorer.",
            &[ff("models-3.0.0", "inswapper_128.onnx", 530)], INSWAPPER, NON_COMMERCIAL)
    },
    model("inswapper_128_fp16", Kind::Swapper, "InSwapper 128 (half precision)",
        "Same output as InSwapper 128 at half the size and memory.",
        &[ff("models-3.0.0", "inswapper_128_fp16.onnx", 265)], INSWAPPER, NON_COMMERCIAL),
    model("hyperswap_1a_256", Kind::Swapper, "HyperSwap 1A 256",
        "Newer 256px model. Sharper than InSwapper without a restorer.",
        &[ff("models-3.3.0", "hyperswap_1a_256.onnx", 384)], HYPERSWAP, RAIL),
    model("hyperswap_1b_256", Kind::Swapper, "HyperSwap 1B 256",
        "HyperSwap variant — a slightly different look, try it if 1A misses.",
        &[ff("models-3.3.0", "hyperswap_1b_256.onnx", 384)], HYPERSWAP, RAIL),
    model("hyperswap_1c_256", Kind::Swapper, "HyperSwap 1C 256",
        "HyperSwap variant — a slightly different look, try it if 1A misses.",
        &[ff("models-3.3.0", "hyperswap_1c_256.onnx", 384)], HYPERSWAP, RAIL),
    model("simswap_256", Kind::Swapper, "SimSwap 256",
        "Keeps more of the original expression and lighting; weaker likeness.",
        &[ff("models-3.0.0", "simswap_256.onnx", 210), ff("models-3.0.0", "arcface_converter_simswap.onnx", 20)],
        Params::Swap { kind: SwapType::SimSwap, template: &ARCFACE_112_V1, size: 256,
                       mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] },
        NON_COMMERCIAL),
    // ── Face restorers ──────────────────────────────────────────────────────
    model("gfpgan_1.4", Kind::Enhancer, "GFPGAN 1.4", "Sharpens and cleans up swapped faces. Good all-rounder.",
        &[ff("models-3.0.0", "gfpgan_1.4.onnx", 325)], RESTORE, "Apache-2.0 (bundled components non-commercial)"),
    model("codeformer", Kind::Enhancer, "CodeFormer",
        "Strongest restoration; can drift from the likeness on small faces.",
        &[ff("models-3.0.0", "codeformer.onnx", 359)], RESTORE, "S-Lab 1.0 (non-commercial)"),
    model("gpen_bfr_512", Kind::Enhancer, "GPEN-BFR 512",
        "Crisp skin detail with a slightly more 'photographic' look.",
        &[ff("models-3.0.0", "gpen_bfr_512.onnx", 271)], RESTORE, NON_COMMERCIAL),
    model("restoreformer_plus_plus", Kind::Enhancer, "RestoreFormer++",
        "Gentle restoration that stays close to the swapped face.",
        &[ff("models-3.0.0", "restoreformer_plus_plus.onnx", 281)], RESTORE, "Apache-2.0"),
    // ── Occlusion masking ───────────────────────────────────────────────────
    model("xseg_1", Kind::Occluder, "XSeg occlusion mask",
        "Keeps hands, glasses, hair and text that cover the face on top of the swap.",
        &[ff("models-3.1.0", "xseg_1.onnx", 67)], Params::Occlude { size: 256 }, ""),
    // ── Whole-image upscalers ───────────────────────────────────────────────
    model("real_esrgan_x2", Kind::Upscaler, "Real-ESRGAN ×2", "Doubles the resolution of the finished meme.",
        &[ff("models-3.0.0", "real_esrgan_x2_fp16.onnx", 34)], Params::Upscale { scale: 2 }, "BSD-3-Clause"),
    model("real_esrgan_x4", Kind::Upscaler, "Real-ESRGAN ×4",
        "Quadruples the resolution. Slow on CPU for large memes.",
        &[ff("models-3.0.0", "real_esrgan_x4_fp16.onnx", 34)], Params::Upscale { scale: 4 }, "BSD-3-Clause"),
];

pub fn get_spec(id: &str, kind: Option<Kind>) -> Result<&'static ModelSpec> {
    let wanted = |s: &&ModelSpec| kind.is_none_or(|k| s.kind == k);
    if let Some(spec) = CATALOG.iter().filter(wanted).find(|s| s.id == id) {
        return Ok(spec);
    }
    let valid: Vec<_> = CATALOG.iter().filter(wanted).map(|s| s.id).collect();
    invalid(format!("Unknown {} '{id}'. Valid options: {}", kind.map_or("model", Kind::name), valid.join(", ")))
}

pub fn default_id(kind: Kind) -> &'static str {
    CATALOG.iter().find(|s| s.kind == kind && s.default).map_or("", |s| s.id)
}

// ── Sessions ────────────────────────────────────────────────────────────────

/// A float tensor travelling into or out of a model.
pub struct Blob {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

impl Blob {
    pub fn new(shape: impl Into<Vec<i64>>, data: Vec<f32>) -> Self {
        Self { shape: shape.into(), data }
    }
}

pub struct Model {
    session: Mutex<Session>,
    pub inputs: Vec<(String, TensorElementType)>,
}

impl Model {
    /// Run with one blob per input, in the model's input order. Values are
    /// converted to the precision each input expects, and back to f32.
    pub fn run(&self, blobs: Vec<Blob>) -> Result<Vec<Blob>> {
        let mut feeds: Vec<(&str, SessionInputValue)> = Vec::new();
        for ((name, ty), Blob { shape, data }) in self.inputs.iter().zip(blobs) {
            let value = match ty {
                TensorElementType::Float16 => {
                    let half: Vec<f16> = data.into_iter().map(f16::from_f32).collect();
                    Tensor::from_array((shape, half))?.into_dyn()
                }
                TensorElementType::Float64 => {
                    let double: Vec<f64> = data.into_iter().map(f64::from).collect();
                    Tensor::from_array((shape, double))?.into_dyn()
                }
                _ => Tensor::from_array((shape, data))?.into_dyn(),
            };
            feeds.push((name, value.into()));
        }
        let mut session = lock(&self.session);
        let outputs = session.run(feeds)?;
        outputs
            .values()
            .map(|value| {
                if let Ok((shape, data)) = value.try_extract_tensor::<f16>() {
                    return Ok(Blob::new(shape.to_vec(), data.iter().map(|v| v.to_f32()).collect()));
                }
                let (shape, data) = value.try_extract_tensor::<f32>()?;
                Ok(Blob::new(shape.to_vec(), data.to_vec()))
            })
            .collect()
    }

    pub fn run_one(&self, blob: Blob) -> Result<Blob> {
        self.run(vec![blob])?.into_iter().next().context("model returned nothing").map_err(Error::from)
    }
}

#[derive(Default)]
struct Loaded {
    /// Least recently used first.
    sessions: Vec<((&'static str, usize), Arc<Model>)>,
    emaps: HashMap<&'static str, Arc<Vec<f32>>>,
}

// ── Registry ────────────────────────────────────────────────────────────────

/// Who may trigger model downloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Downloads {
    /// Anyone using the app can fetch optional models.
    All,
    /// Only the core models, at startup.
    Core,
    Never,
}

impl Downloads {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_lowercase().as_str() {
            "0" | "false" | "no" => Self::Never,
            "core" => Self::Core,
            _ => Self::All,
        }
    }
}

#[derive(Clone)]
enum Progress {
    Downloading { done: u64, total: u64 },
    Failed(String),
}

/// ONNX Runtime allows only one environment per process.
static ENVIRONMENT: LazyLock<ort::Result<Environment>> = LazyLock::new(|| {
    let env = ort::init().with_name("cmeme").with_telemetry(false).build()?;
    env.set_log_level(ort::logging::LogLevel::Error); // hide per-model graph warnings
    Ok(env)
});

pub struct Registry {
    dir: PathBuf,
    pub downloads: Downloads,
    max_loaded: usize,
    gpu: bool,
    env: Environment,
    progress: Mutex<HashMap<&'static str, Progress>>,
    loaded: Mutex<Loaded>,
}

impl Registry {
    pub fn new(dir: PathBuf, downloads: Downloads, max_loaded: usize, providers: &str) -> anyhow::Result<Self> {
        let env = ENVIRONMENT.as_ref().map_err(|e| anyhow!("starting ONNX Runtime: {e}"))?.clone();
        let gpu = gpu_available() && (providers == "auto" || providers.contains("CUDA"));
        Ok(Self {
            dir, downloads, max_loaded, gpu, env,
            progress: Mutex::default(),
            loaded: Mutex::default(),
        })
    }

    pub fn device(&self) -> &'static str {
        if self.gpu { "gpu" } else { "cpu" }
    }

    fn find(&self, file: &ModelFile) -> Option<PathBuf> {
        std::iter::once(&file.filename).chain(file.legacy).map(|p| self.dir.join(p)).find(|p| p.is_file())
    }

    pub fn installed(&self, spec: &ModelSpec) -> bool {
        spec.files.iter().all(|f| self.find(f).is_some())
    }

    /// Fail early, with a message for the user, when a model is missing.
    pub fn require(&self, spec: &ModelSpec) -> Result<()> {
        if self.installed(spec) {
            return Ok(());
        }
        Err(Error::NotInstalled(format!(
            "Model '{}' is not installed yet (~{} MB). Download it first.", spec.name, spec.size_mb()
        )))
    }

    pub fn path(&self, spec: &ModelSpec, file: usize) -> Result<PathBuf> {
        self.require(spec)?;
        Ok(self.find(&spec.files[file]).context("model file disappeared")?)
    }

    pub fn model(&self, id: &str, file: usize) -> Result<Arc<Model>> {
        let spec = get_spec(id, None)?;
        let key = (spec.id, file);
        let mut loaded = lock(&self.loaded);
        if let Some(i) = loaded.sessions.iter().position(|(k, _)| *k == key) {
            let entry = loaded.sessions.remove(i);
            let model = entry.1.clone();
            loaded.sessions.push(entry);
            return Ok(model);
        }
        let path = self.path(spec, file)?;
        info!("Loading {} on {}", path.display(), self.device());
        let session = self.open(&path)?;
        let inputs = session
            .inputs()
            .iter()
            .map(|i| (i.name().to_owned(), i.dtype().tensor_type().unwrap_or(TensorElementType::Float32)))
            .collect();
        let model = Arc::new(Model { session: Mutex::new(session), inputs });
        loaded.sessions.push((key, model.clone()));

        let optional = |k: &(&str, usize)| CATALOG.iter().any(|s| s.id == k.0 && !s.core);
        while loaded.sessions.iter().filter(|(k, _)| optional(k)).count() > self.max_loaded.max(1) {
            if let Some(i) = loaded.sessions.iter().position(|(k, _)| optional(k)) {
                let (key, _) = loaded.sessions.remove(i);
                info!("Unloading {}", key.0);
            }
        }
        Ok(model)
    }

    fn open(&self, path: &Path) -> Result<Session> {
        #[cfg(feature = "cuda")]
        if self.gpu {
            let session = Session::builder(&self.env)?
                .with_execution_providers([ort::ep::CUDA::default().build().error_on_failure()])
                .map_err(ort::Error::from)
                .and_then(|mut b| b.commit_from_file(path));
            match session {
                Ok(session) => return Ok(session),
                Err(e) => error!("Could not load {} on GPU, falling back to CPU: {e}", path.display()),
            }
        }
        Ok(Session::builder(&self.env)?.commit_from_file(path)?)
    }

    /// InSwapper's 512×512 embedding projection, stored inside the model file.
    pub fn emap(&self, spec: &'static ModelSpec) -> Result<Arc<Vec<f32>>> {
        if let Some(emap) = lock(&self.loaded).emaps.get(spec.id) {
            return Ok(emap.clone());
        }
        let path = self.path(spec, 0)?;
        let emap = Arc::new(last_initializer(&path)?);
        if emap.len() != 512 * 512 {
            return Err(anyhow!("{}: unexpected projection size {}", path.display(), emap.len()).into());
        }
        lock(&self.loaded).emaps.insert(spec.id, emap.clone());
        Ok(emap)
    }

    // ── Downloads ───────────────────────────────────────────────────────────

    /// Begin downloading a model in the background. Returns false if not allowed.
    pub fn start_download(self: &Arc<Self>, spec: &'static ModelSpec) -> bool {
        if self.installed(spec) {
            return true;
        }
        if self.downloads != Downloads::All {
            return false;
        }
        if self.claim(spec) {
            let registry = self.clone();
            std::thread::spawn(move || registry.download(spec));
        }
        true
    }

    /// Fetch any missing core model. Returns the ids that are still missing.
    pub fn ensure_core_models(&self) -> Vec<&'static str> {
        for spec in CATALOG.iter().filter(|s| s.core) {
            if self.downloads != Downloads::Never && !self.installed(spec) && self.claim(spec) {
                self.download(spec);
            }
        }
        CATALOG.iter().filter(|s| s.core && !self.installed(s)).map(|s| s.id).collect()
    }

    /// Mark a download as started; false when one is already running.
    fn claim(&self, spec: &'static ModelSpec) -> bool {
        let mut progress = lock(&self.progress);
        if matches!(progress.get(spec.id), Some(Progress::Downloading { .. })) {
            return false;
        }
        let missing = spec.files.iter().filter(|f| self.find(f).is_none());
        let total = missing.map(|f| f.size_mb).sum::<u64>() << 20;
        progress.insert(spec.id, Progress::Downloading { done: 0, total });
        true
    }

    fn download(&self, spec: &'static ModelSpec) {
        let missing = spec.files.iter().filter(|f| self.find(f).is_none());
        let outcome = missing.into_iter().try_for_each(|file| {
            info!("Downloading {} (~{} MB)", file.filename, file.size_mb);
            self.download_file(spec.id, file)
        });
        let mut progress = lock(&self.progress);
        match outcome {
            Ok(()) => {
                info!("Model {} installed", spec.id);
                progress.remove(spec.id);
            }
            Err(e) => {
                error!("Download of {} failed: {e:#}", spec.id);
                progress.insert(spec.id, Progress::Failed(format!("{e:#}")));
            }
        }
    }

    fn download_file(&self, id: &'static str, file: &ModelFile) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let dest = self.dir.join(file.filename);
        let part = self.dir.join(format!("{}.part", file.filename));
        let result = self.fetch(id, &file.url(), &part).and_then(|()| Ok(std::fs::rename(&part, &dest)?));
        if result.is_err() {
            let _ = std::fs::remove_file(&part);
        }
        result
    }

    fn fetch(&self, id: &'static str, url: &str, part: &Path) -> anyhow::Result<()> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .user_agent("cmeme-model-fetch")
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .build()
            .into();
        let mut response = agent.get(url).call()?;
        let expected = response.body().content_length();
        let mut body = response.body_mut().as_reader();
        let mut out = File::create(part)?;
        let mut buffer = vec![0; 1 << 20];
        let mut written = 0u64;
        loop {
            let n = body.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            out.write_all(&buffer[..n])?;
            written += n as u64;
            if let Some(Progress::Downloading { done, .. }) = lock(&self.progress).get_mut(id) {
                *done += n as u64;
            }
        }
        out.sync_all()?;
        if written == 0 || expected.is_some_and(|e| e != written) {
            bail!("Incomplete download ({written} of {} bytes)", expected.unwrap_or(0));
        }
        Ok(())
    }

    pub fn describe(&self, spec: &ModelSpec) -> Value {
        let mut info = json!({
            "id": spec.id, "kind": spec.kind.name(), "name": spec.name,
            "description": spec.description, "size_mb": spec.size_mb(),
            "license": spec.license, "default": spec.default,
            "status": if self.installed(spec) { "installed" } else { "missing" },
        });
        if info["status"] == "missing" {
            match lock(&self.progress).get(spec.id) {
                Some(Progress::Downloading { done, total }) => {
                    info["status"] = "downloading".into();
                    info["error"] = Value::Null;
                    info["progress"] = (*done as f64 / (*total).max(1) as f64).min(0.99).into();
                }
                Some(Progress::Failed(message)) => {
                    info["status"] = "error".into();
                    info["error"] = message.as_str().into();
                    info["progress"] = 0.into();
                }
                None => {}
            }
        }
        info
    }

    pub fn list(&self) -> Vec<Value> {
        CATALOG.iter().filter(|s| s.kind.selectable()).map(|s| self.describe(s)).collect()
    }
}

#[cfg(feature = "cuda")]
fn gpu_available() -> bool {
    use ort::ep::ExecutionProvider;
    ort::ep::CUDA::default().is_available().unwrap_or(false)
}

#[cfg(not(feature = "cuda"))]
fn gpu_available() -> bool {
    false
}

// ── Reading a weight straight out of an ONNX file ───────────────────────────

/// Minimal protobuf walker, so a 500 MB model isn't parsed for one matrix.
struct Proto<R> {
    reader: R,
    pos: u64,
}

enum Field {
    Varint(u64),
    /// Length-delimited; the reader is positioned at its first byte.
    Bytes(u64),
}

impl<R: Read + Seek> Proto<R> {
    fn varint(&mut self) -> anyhow::Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let mut byte = [0];
            self.reader.read_exact(&mut byte)?;
            self.pos += 1;
            value |= u64::from(byte[0] & 0x7f) << shift;
            if byte[0] & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("malformed ONNX file")
    }

    fn seek(&mut self, pos: u64) -> anyhow::Result<()> {
        self.reader.seek(SeekFrom::Start(pos))?;
        self.pos = pos;
        Ok(())
    }

    /// Visit each field of the message ending at `end`.
    fn fields(&mut self, end: u64, mut visit: impl FnMut(&mut Self, u64, Field) -> anyhow::Result<()>) -> anyhow::Result<()> {
        while self.pos < end {
            let tag = self.varint()?;
            let next = match tag & 7 {
                0 => {
                    let value = self.varint()?;
                    let next = self.pos;
                    visit(self, tag >> 3, Field::Varint(value))?;
                    next
                }
                1 => self.pos + 8,
                2 => {
                    let len = self.varint()?;
                    let next = self.pos.checked_add(len).filter(|&n| n <= end).context("malformed ONNX file")?;
                    visit(self, tag >> 3, Field::Bytes(len))?;
                    next
                }
                5 => self.pos + 4,
                _ => bail!("malformed ONNX file"),
            };
            self.seek(next)?;
        }
        Ok(())
    }
}

/// The last initializer of an ONNX graph, as f32.
fn last_initializer(path: &Path) -> anyhow::Result<Vec<f32>> {
    const GRAPH: u64 = 7; // ModelProto.graph
    const INITIALIZER: u64 = 5; // GraphProto.initializer
    // TensorProto fields, then its data types.
    const DATA_TYPE: u64 = 2;
    const FLOAT_DATA: u64 = 4;
    const RAW_DATA: u64 = 9;
    const FLOAT: u64 = 1;
    const FLOAT16: u64 = 10;

    let file = File::open(path)?;
    let end = file.metadata()?.len();
    let mut proto = Proto { reader: BufReader::new(file), pos: 0 };
    let mut tensor = None;
    proto.fields(end, |p, field, value| {
        let (GRAPH, Field::Bytes(len)) = (field, value) else { return Ok(()) };
        p.fields(p.pos + len, |p, field, value| {
            if let (INITIALIZER, Field::Bytes(len)) = (field, value) {
                tensor = Some((p.pos, len));
            }
            Ok(())
        })
    })?;

    let (start, len) = tensor.context("model has no initializers")?;
    proto.seek(start)?;
    let (mut data_type, mut raw) = (0, Vec::new());
    proto.fields(start + len, |p, field, value| {
        match (field, value) {
            (DATA_TYPE, Field::Varint(v)) => data_type = v,
            (RAW_DATA | FLOAT_DATA, Field::Bytes(len)) => {
                raw = vec![0; usize::try_from(len)?];
                p.reader.read_exact(&mut raw)?;
            }
            _ => {}
        }
        Ok(())
    })?;
    ensure!(!raw.is_empty(), "projection matrix has no inline data");
    Ok(match data_type {
        FLOAT => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        FLOAT16 => raw.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        other => bail!("unsupported projection data type {other}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_consistent() {
        assert_eq!(default_id(Kind::Swapper), "inswapper_128");
        assert!(CATALOG.iter().flat_map(|s| s.files).all(|f| f.url().starts_with("https://")));
        assert!(get_spec("gfpgan_1.4", Some(Kind::Swapper)).is_err());
        assert!(get_spec("gfpgan_1.4", Some(Kind::Enhancer)).is_ok());
        for spec in CATALOG {
            let fits = match spec.kind {
                Kind::Swapper => matches!(spec.params, Params::Swap { .. }),
                Kind::Enhancer => matches!(spec.params, Params::Enhance { .. }),
                Kind::Occluder => matches!(spec.params, Params::Occlude { .. }),
                Kind::Upscaler => matches!(spec.params, Params::Upscale { .. }),
                _ => matches!(spec.params, Params::None),
            };
            assert!(fits, "{}", spec.id);
        }
    }

    #[test]
    fn download_modes() {
        assert_eq!(Downloads::parse("1"), Downloads::All);
        assert_eq!(Downloads::parse("core"), Downloads::Core);
        assert_eq!(Downloads::parse(" No "), Downloads::Never);
    }

    #[test]
    fn reads_the_last_initializer() {
        fn field(number: u8, body: &[u8]) -> Vec<u8> {
            [&[number << 3 | 2, body.len() as u8], body].concat()
        }
        let tensor = |v: f32| [&[2 << 3, 1][..], &field(9, &v.to_le_bytes())].concat();
        let graph = [field(5, &tensor(1.0)), field(5, &tensor(2.5)), field(2, b"name")].concat();
        let path = std::env::temp_dir().join(format!("cmeme-proto-{}.onnx", std::process::id()));
        std::fs::write(&path, [vec![1 << 3, 8], field(7, &graph)].concat()).unwrap();
        let got = last_initializer(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(got.unwrap(), [2.5]);
    }
}
