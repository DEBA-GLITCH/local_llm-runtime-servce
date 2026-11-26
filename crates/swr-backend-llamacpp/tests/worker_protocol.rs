//! Worker supervision tests in fake mode.
//!
//! `SWATANTRA_FAKE_WORKER=1` makes the real `swatantra-worker` binary use the
//! deterministic engine, so the stdio protocol, cancellation, crash detection,
//! and respawn/reload paths are exercised without a model or a GPU.

use std::path::PathBuf;
use std::time::Duration;

use swr_backend_llamacpp::{WorkerConfig, WorkerHandle};
use swr_core::{
    CancelToken, FinishReason, GenerateRequest, LoadRequest, SamplingParams, TokenSink,
};

fn config() -> WorkerConfig {
    WorkerConfig {
        program: PathBuf::from(env!("CARGO_BIN_EXE_swatantra-worker")),
        args: Vec::new(),
        startup_timeout: Duration::from_secs(15),
        load_timeout: Duration::from_secs(15),
        unload_timeout: Duration::from_secs(3),
    }
}

fn request(id: &str, prompt: &str, max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        id: id.into(),
        prompt: Some(prompt.into()),
        messages: None,
        sampling: SamplingParams {
            max_tokens,
            temperature: 0.0,
            seed: Some(1),
            ..SamplingParams::default()
        },
    }
}

#[derive(Default)]
struct Collect(Vec<String>);

impl TokenSink for Collect {
    fn on_token(&mut self, text: &str) {
        self.0.push(text.to_string());
    }
}

#[test]
fn fake_worker_protocol_cancel_and_crash_recovery() {
    std::env::set_var("SWATANTRA_FAKE_WORKER", "1");
    std::env::set_var("SWATANTRA_FAKE_TOKEN_DELAY_MS", "20");
    std::env::set_var("SWATANTRA_FAKE_MAX_TOKENS", "64");

    let worker = WorkerHandle::new(config()).expect("spawn worker");

    let info = worker
        .load(LoadRequest {
            path: PathBuf::from("/fake/model.gguf"),
            n_gpu_layers: 0,
            ctx: 512,
            threads: 2,
        })
        .expect("load");
    assert_eq!(info.n_ctx, 512);
    assert_eq!(info.name, "fake");

    // Normal generation over the stdio protocol.
    let mut sink = Collect::default();
    let done = worker
        .generate(request("g1", "hello", 8), &mut sink, &CancelToken::new())
        .expect("generate");
    assert_eq!(done.finish_reason, FinishReason::Length);
    assert_eq!(done.usage.completion_tokens, 8);
    assert!(!done.text.is_empty());
    assert!(!sink.0.is_empty(), "tokens must stream to the sink");

    // Cancellation stops generation early.
    let cancel = CancelToken::new();
    let canceller = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        canceller.cancel();
    });
    let mut sink = Collect::default();
    let done = worker
        .generate(request("g2", "hello", 64), &mut sink, &cancel)
        .expect("generate");
    assert_eq!(done.finish_reason, FinishReason::Cancelled);
    assert!(done.usage.completion_tokens < 64);

    // Kill the worker mid-generation: the parent must report a protocol error.
    let pid = worker.pid().expect("worker pid");
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(60));
        let status = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status()
            .expect("run kill");
        assert!(status.success(), "kill failed");
    });
    let mut sink = Collect::default();
    let error = worker
        .generate(request("g3", "hello", 64), &mut sink, &CancelToken::new())
        .expect_err("generation must fail when the worker is killed");
    killer.join().expect("killer thread");
    let message = error.to_string();
    assert!(
        message.contains("worker"),
        "unexpected error after crash: {message}"
    );

    // The next request respawns the worker and reloads the model.
    let mut sink = Collect::default();
    let done = worker
        .generate(request("g4", "hello", 4), &mut sink, &CancelToken::new())
        .expect("worker must recover");
    assert_eq!(done.usage.completion_tokens, 4);
    assert!(!done.text.is_empty());
    assert_eq!(worker.model_info().map(|info| info.n_ctx), Some(512));

    worker.shutdown().expect("shutdown");
}
