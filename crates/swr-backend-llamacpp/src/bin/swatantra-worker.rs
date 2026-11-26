//! Worker process entry point. Logs go to stderr; stdout is protocol only.

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    if let Err(error) = swr_backend_llamacpp::worker::run() {
        eprintln!("swatantra-worker: {error}");
        std::process::exit(1);
    }
}
