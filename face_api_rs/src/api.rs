//! HTTP endpoints, compatible with the original FastAPI service.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::multipart::{Field, MultipartError};
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path, Request, State};
use axum::http::{HeaderName, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use axum::{Json, Router};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;
use tracing::error;

use crate::error::Error;
use crate::pipeline::{Pipeline, SwapOptions};
use crate::registry::{Downloads, get_spec};

const MB: usize = 1024 * 1024;
pub const MAX_UPLOAD: usize = 20 * MB;
pub const MAX_SOURCE_FACES: usize = 8;

pub struct ApiError(pub StatusCode, pub String);
type ApiResult<T> = Result<T, ApiError>;

fn fail<T>(status: StatusCode, message: impl Into<String>) -> ApiResult<T> {
    Err(ApiError(status, message.into()))
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"detail": self.1}))).into_response()
    }
}

impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        match e {
            Error::Invalid(m) => Self(StatusCode::UNPROCESSABLE_ENTITY, m),
            Error::NotInstalled(m) => Self(StatusCode::CONFLICT, m),
            Error::Internal(e) => {
                error!("Unexpected error: {e:?}");
                Self(StatusCode::INTERNAL_SERVER_ERROR, "Something went wrong while processing the image.".into())
            }
        }
    }
}

impl From<MultipartError> for ApiError {
    fn from(e: MultipartError) -> Self {
        match e.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Self(e.status(), "Upload is too large.".into()),
            status => Self(status, e.body_text()),
        }
    }
}

pub fn router(pipeline: Arc<Pipeline>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/models", get(models))
        .route("/models/{id}/download", post(download))
        // The file itself plus some room for the form around it.
        .route("/detect_faces", upload(post(detect_faces), MAX_UPLOAD + MB, 24))
        .route("/swap", upload(post(swap), (MAX_SOURCE_FACES + 1) * MAX_UPLOAD + MB, 4))
        .with_state(pipeline)
}

/// Uploads are held in memory, never written to disk, so bound both the size
/// of a request and how many are handled at once.
fn upload(route: MethodRouter<Arc<Pipeline>>, max_bytes: usize, max_active: usize) -> MethodRouter<Arc<Pipeline>> {
    let slots = Arc::new(Semaphore::new(max_active));
    route
        .layer::<_, std::convert::Infallible>(middleware::from_fn(move |request: Request, next: Next| {
            let slots = slots.clone();
            async move {
                let length = request.headers().get(header::CONTENT_LENGTH);
                let length = length.and_then(|v| v.to_str().ok()?.parse::<usize>().ok());
                if length.is_some_and(|n| n > max_bytes) {
                    let message = format!("Upload is too large (max {} MB in total).", max_bytes / MB);
                    return ApiError(StatusCode::PAYLOAD_TOO_LARGE, message).into_response();
                }
                let Ok(slot) = slots.try_acquire_owned() else {
                    let busy = ApiError(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "The server is busy — try again in a moment.".into(),
                    );
                    return ([(header::RETRY_AFTER, "5")], busy).into_response();
                };
                // A separate task keeps the slot taken until the work is really
                // done, even when the visitor disconnects.
                let work = tokio::spawn(async move {
                    let _slot = slot;
                    next.run(request).await
                });
                work.await.unwrap_or_else(|e| Error::Internal(e.into()).into_api().into_response())
            }
        }))
        .layer(DefaultBodyLimit::max(max_bytes))
}

impl Error {
    fn into_api(self) -> ApiError {
        self.into()
    }
}

async fn health(State(pipeline): State<Arc<Pipeline>>) -> Json<Value> {
    Json(json!({"status": "ok", "device": pipeline.registry.device()}))
}

async fn models(State(pipeline): State<Arc<Pipeline>>) -> Json<Value> {
    let registry = &pipeline.registry;
    Json(json!({
        "models": registry.list(),
        "device": registry.device(),
        "downloads_allowed": registry.downloads == Downloads::All,
    }))
}

async fn download(State(pipeline): State<Arc<Pipeline>>, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let Some(spec) = get_spec(&id, None).ok().filter(|s| s.kind.selectable()) else {
        return fail(StatusCode::NOT_FOUND, format!("Unknown model '{id}'."));
    };
    if !pipeline.registry.start_download(spec) {
        return fail(
            StatusCode::FORBIDDEN,
            "Model downloads are disabled on this server (see ALLOW_MODEL_DOWNLOAD).",
        );
    }
    Ok(Json(pipeline.registry.describe(spec)))
}

// ── Forms ───────────────────────────────────────────────────────────────────

/// The fields of either upload form; each endpoint uses the ones it knows.
struct Form {
    meme: Bytes,
    faces: Vec<Bytes>,
    text: Map<String, Value>,
}

async fn read_image(field: Field<'_>, label: &str) -> ApiResult<Bytes> {
    let kind = field.content_type().unwrap_or("nothing").to_owned();
    if !matches!(kind.as_str(), "image/jpeg" | "image/png" | "image/webp") {
        return fail(StatusCode::BAD_REQUEST, format!("{label} must be JPEG, PNG or WebP (got {kind})."));
    }
    let data = field.bytes().await?;
    if data.len() > MAX_UPLOAD {
        return fail(StatusCode::PAYLOAD_TOO_LARGE, format!("{label} exceeds the 20 MB limit."));
    }
    Ok(data)
}

impl<S: Send + Sync> FromRequest<S> for Form {
    type Rejection = ApiError;

    async fn from_request(request: Request, state: &S) -> ApiResult<Self> {
        let mut parts = match Multipart::from_request(request, state).await {
            Ok(parts) => parts,
            Err(e) => return fail(StatusCode::UNPROCESSABLE_ENTITY, e.body_text()),
        };
        let (mut meme, mut faces, mut text) = (None, Vec::new(), Map::new());
        while let Some(field) = parts.next_field().await? {
            match field.name().unwrap_or_default().to_owned().as_str() {
                "meme_file" => meme = Some(read_image(field, "meme_file").await?),
                "face_file" if faces.len() == MAX_SOURCE_FACES => {
                    return fail(
                        StatusCode::BAD_REQUEST,
                        format!("At most {MAX_SOURCE_FACES} source photos are allowed."),
                    );
                }
                "face_file" => faces.push(read_image(field, "face_file").await?),
                name => {
                    let value = field.text().await?;
                    text.insert(name.into(), value.into());
                }
            }
        }
        let Some(meme) = meme else {
            return fail(StatusCode::UNPROCESSABLE_ENTITY, "meme_file is required.");
        };
        Ok(Self { meme, faces, text })
    }
}

impl Form {
    fn text(&self, name: &str) -> Option<&str> {
        self.text.get(name).and_then(Value::as_str).filter(|v| !v.is_empty())
    }

    fn json(&self, name: &str) -> ApiResult<Option<Value>> {
        let parse = |v| {
            serde_json::from_str(v)
                .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("Invalid {name} JSON: {e}")))
        };
        self.text(name).map(parse).transpose()
    }

    fn options(&self) -> ApiResult<SwapOptions> {
        let defaults = SwapOptions::default();
        let enhancer_blend = match self.text("enhancer_blend").map(str::parse::<f32>) {
            None => defaults.enhancer_blend,
            Some(Ok(v)) if (0.0..=1.0).contains(&v) => v,
            _ => return fail(StatusCode::UNPROCESSABLE_ENTITY, "enhancer_blend must be a number from 0 to 1."),
        };
        let occlusion = match self.text("occlusion").map(str::to_lowercase).as_deref() {
            None | Some("false" | "0" | "off" | "no" | "f" | "n") => false,
            Some("true" | "1" | "on" | "yes" | "t" | "y") => true,
            _ => return fail(StatusCode::UNPROCESSABLE_ENTITY, "occlusion must be true or false."),
        };
        let string = |name, default: String| self.text(name).map_or(default, str::to_owned);
        Ok(SwapOptions {
            swap_model: string("swap_model", defaults.swap_model),
            enhancer: string("enhancer", defaults.enhancer),
            upscaler: string("upscaler", defaults.upscaler),
            enhancer_blend,
            occlusion,
        })
    }
}

/// Inference blocks for a while, so keep it off the async threads.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T, Error> + Send + 'static) -> ApiResult<T> {
    match tokio::task::spawn_blocking(work).await {
        Ok(result) => Ok(result?),
        Err(panic) => Err(Error::Internal(panic.into()).into()),
    }
}

async fn detect_faces(State(pipeline): State<Arc<Pipeline>>, form: Form) -> ApiResult<Json<Value>> {
    let source = form.text("purpose") == Some("source");
    let faces = blocking(move || pipeline.detect(&form.meme, source)).await?;
    Ok(Json(json!({"faces": faces})))
}

/// Swap faces and return the result as a PNG labelled "AI-edited".
///
/// Without `face_map`, every person in the meme gets a source face in turn
/// (the same person appearing twice gets the same face). Indices in `face_map`
/// cover detected faces first, then `manual_faces`.
async fn swap(State(pipeline): State<Arc<Pipeline>>, form: Form) -> ApiResult<Response> {
    if form.faces.is_empty() {
        return fail(StatusCode::UNPROCESSABLE_ENTITY, "face_file is required.");
    }
    let options = form.options()?;
    let wrong_shape = |name| fail(StatusCode::BAD_REQUEST, format!("{name} has the wrong shape."));
    let face_map = match form.json("face_map")? {
        None => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => return wrong_shape("face_map"),
    };
    let manual = match form.json("manual_faces")? {
        None => Vec::new(),
        Some(Value::Array(boxes)) => boxes,
        Some(_) => return wrong_shape("manual_faces"),
    };
    let (png, info) =
        blocking(move || pipeline.swap(&form.meme, &form.faces, face_map.as_ref(), &manual, &options)).await?;
    let headers = [
        (header::CONTENT_TYPE, "image/png".to_owned()),
        (header::CONTENT_DISPOSITION, "inline; filename=swapped.png".to_owned()),
        (HeaderName::from_static("x-cmeme-info"), info.to_string()),
    ];
    Ok((headers, png).into_response())
}
