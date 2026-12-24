use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use cmeme_api::pipeline::Pipeline;
use cmeme_api::registry::{Downloads, Kind, Registry, default_id};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

fn setting(name: &str, default: &str) -> String {
    std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.into())
}

/// `cmeme-api healthcheck`: lets a container check itself without curl.
fn healthcheck(port: u16) -> Result<()> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.write_all(b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply)?;
    ensure!(reply.split(' ').nth(1) == Some("200"), "unhealthy");
    Ok(())
}

/// Fetch missing core models and warm them up so the first request isn't slow.
fn prepare(registry: &Registry) -> Result<()> {
    let missing = registry.ensure_core_models();
    if missing.is_empty() {
        for id in ["scrfd_10g", "arcface_w600k_r50", default_id(Kind::Swapper)] {
            registry.model(id, 0)?;
        }
        info!("Models loaded ({}).", registry.device());
    } else {
        warn!("Core models missing: {} — swaps will fail until they are installed.", missing.join(", "));
    }
    Ok(())
}

async fn shutdown() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn main() -> Result<()> {
    let port: u16 = setting("PORT", "8001").parse().context("PORT must be a port number")?;
    if std::env::args().nth(1).as_deref() == Some("healthcheck") {
        return healthcheck(port);
    }
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info,ort=error")))
        .init();

    let registry = Arc::new(Registry::new(
        PathBuf::from(setting("MODELS_DIR", "models")),
        Downloads::parse(&setting("ALLOW_MODEL_DOWNLOAD", "1")),
        setting("MAX_LOADED_MODELS", "4").parse().context("MAX_LOADED_MODELS must be a number")?,
        &setting("ORT_PROVIDERS", "auto"),
    )?);
    prepare(&registry)?;
    let pipeline = Arc::new(Pipeline::new(registry));

    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async move {
        let sweeper = pipeline.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(10));
            loop {
                tick.tick().await;
                sweeper.drop_expired();
            }
        });
        let listener = tokio::net::TcpListener::bind((setting("HOST", "127.0.0.1"), port)).await?;
        info!("Listening on http://{}", listener.local_addr()?);
        axum::serve(listener, cmeme_api::api::router(pipeline)).with_graceful_shutdown(shutdown()).await?;
        Ok(())
    })
}
