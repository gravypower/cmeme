//! HTTP behaviour that doesn't need any models installed.

use std::path::PathBuf;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use cmeme_api::api::{MAX_UPLOAD, router};
use cmeme_api::img::Img;
use cmeme_api::pipeline::Pipeline;
use cmeme_api::registry::{Downloads, Registry};
use serde_json::Value;
use tower::ServiceExt;

fn app(downloads: Downloads) -> axum::Router {
    let registry = Registry::new(PathBuf::from("no-such-folder"), downloads, 4, "auto").unwrap();
    router(Arc::new(Pipeline::new(Arc::new(registry))))
}

type Part<'a> = (&'a str, Option<&'a str>, &'a [u8]);

fn form(parts: &[Part]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, mime, data) in parts {
        body.extend(format!("--b\r\nContent-Disposition: form-data; name=\"{name}\"").bytes());
        if let Some(mime) = mime {
            body.extend(format!("; filename=\"f\"\r\nContent-Type: {mime}").bytes());
        }
        body.extend(b"\r\n\r\n");
        body.extend(*data);
        body.extend(b"\r\n");
    }
    body.extend(b"--b--\r\n");
    body
}

fn request(path: &str, body: impl Into<Body>) -> Request<Body> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "multipart/form-data; boundary=b")
        .body(body.into())
        .unwrap()
}

async fn send(app: axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&body).unwrap_or_default())
}

async fn post(path: &str, parts: &[Part<'_>]) -> (StatusCode, String) {
    let (status, body) = send(app(Downloads::Never), request(path, form(parts))).await;
    (status, body["detail"].as_str().unwrap_or_default().to_owned())
}

#[tokio::test]
async fn catalog_and_download_rules() {
    let get = |path: &str| Request::get(path).body(Body::empty()).unwrap();
    let (status, body) = send(app(Downloads::Core), get("/models")).await;
    assert_eq!((status, &body["downloads_allowed"]), (StatusCode::OK, &Value::Bool(false)));
    assert_eq!(body["models"].as_array().unwrap().len(), 13);
    assert_eq!(send(app(Downloads::Never), get("/health")).await.1["status"], "ok");

    let try_download = |id: &str| send(app(Downloads::Core), request(&format!("/models/{id}/download"), ""));
    assert_eq!(try_download("codeformer").await.0, StatusCode::FORBIDDEN);
    assert_eq!(try_download("scrfd_10g").await.0, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn bad_forms_are_explained() {
    let png = Img::filled(20, 20, [9; 3]).encode_png().unwrap();
    let meme: Part = ("meme_file", Some("image/png"), &png);
    let face: Part = ("face_file", Some("image/png"), &png);

    assert_eq!(post("/detect_faces", &[]).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(post("/detect_faces", &[("meme_file", Some("image/gif"), b"x")]).await.0, StatusCode::BAD_REQUEST);
    let garbage = post("/detect_faces", &[("meme_file", Some("image/png"), b"x")]).await;
    assert_eq!(garbage.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(garbage.1.starts_with("Could not decode image"));

    assert_eq!(post("/swap", &[meme]).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(post("/swap", &[&[meme][..], &[face; 9]].concat()).await.0, StatusCode::BAD_REQUEST);
    for (name, value, status) in [
        ("face_map", "[1]", 400), ("face_map", "{", 400), ("manual_faces", "{}", 400),
        ("enhancer_blend", "1.5", 422), ("occlusion", "maybe", 422), ("swap_model", "nope", 422),
        ("swap_model", "", 409), // valid, but the default model isn't installed here
    ] {
        let got = post("/swap", &[meme, face, (name, None, value.as_bytes())]).await;
        assert_eq!(got.0.as_u16(), status, "{name}={value}: {}", got.1);
    }
}

#[tokio::test]
async fn upload_size_is_limited_with_and_without_a_length() {
    let big = vec![0; MAX_UPLOAD + 1];
    let (status, message) = post("/detect_faces", &[("meme_file", Some("image/png"), &big)]).await;
    assert_eq!((status, message.as_str()), (StatusCode::PAYLOAD_TOO_LARGE, "meme_file exceeds the 20 MB limit."));

    let body = form(&[("meme_file", Some("image/png"), &vec![0; MAX_UPLOAD + (1 << 21)])]);
    let mut declared = request("/detect_faces", Body::empty());
    declared.headers_mut().insert(header::CONTENT_LENGTH, body.len().into());
    assert_eq!(send(app(Downloads::Never), declared).await.0, StatusCode::PAYLOAD_TOO_LARGE);
    // No Content-Length header here, as with a chunked upload.
    assert_eq!(send(app(Downloads::Never), request("/detect_faces", body)).await.0, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn a_busy_server_refuses_more_uploads() {
    let app = app(Downloads::Never);
    // Uploads that never finish, each holding a slot.
    let (senders, stalled): (Vec<_>, Vec<_>) = (0..4)
        .map(|_| {
            let (sender, receiver) = tokio::io::duplex(8);
            let app = app.clone();
            let body = Body::new(Stalled(receiver));
            (sender, tokio::spawn(app.oneshot(request("/swap", body))))
        })
        .unzip();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let refused = app.clone().oneshot(request("/swap", "")).await.unwrap();
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused.headers()[header::RETRY_AFTER], "5");

    drop(senders);
    for upload in stalled {
        upload.await.unwrap().unwrap();
    }
    assert_ne!(app.oneshot(request("/swap", "")).await.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// A request body that stays open until the other end is dropped.
struct Stalled(tokio::io::DuplexStream);

impl axum::body::HttpBody for Stalled {
    type Data = axum::body::Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let mut bytes = [0; 8];
        let mut buffer = tokio::io::ReadBuf::new(&mut bytes);
        std::task::ready!(tokio::io::AsyncRead::poll_read(std::pin::Pin::new(&mut self.0), cx, &mut buffer))?;
        std::task::Poll::Ready(None)
    }
}
