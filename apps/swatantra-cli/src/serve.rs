//! `serve` command: start the OpenAI-compatible HTTP API.

use std::io::Write;
use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use swr_core::{Backend, Config};
use swr_registry::Registry;
use swr_server::{AppState, ModelManager};

use crate::cli::ServeArgs;

pub fn run(args: ServeArgs) -> Result<()> {
    let registry = Registry::open_default()?;
    let hw = swr_hw::detect();

    let config = Config {
        host: args.host.clone(),
        port: args.port,
        max_queue: args.max_queue,
        default_ctx: args.ctx,
    };

    let backend: Arc<dyn Backend> = if args.fake {
        eprintln!("using the fake backend (no model is loaded)");
        Arc::new(swr_backend_fake::FakeBackend::new())
    } else {
        Arc::new(
            swr_backend_llamacpp::LlamaCppBackend::with_default_worker()
                .context("could not start swatantra-worker")?,
        )
    };

    let manager = Arc::new(ModelManager::new(registry, hw, config.default_ctx));
    let state = AppState::new(backend, manager, config);

    let address: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .with_context(|| format!("invalid listen address {}:{}", args.host, args.port))?;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("could not build the async runtime")?;

    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await?;
        let bound = listener.local_addr()?;
        println!("listening on http://{bound}");
        std::io::stdout().flush()?;
        swr_server::serve_listener(state, listener).await
    })?;
    Ok(())
}
