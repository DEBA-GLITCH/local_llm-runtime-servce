//! Real-model end-to-end test.
//!
//! Ignored by default. Point `SWATANTRA_TEST_MODEL` at a GGUF file and run:
//!
//! ```text
//! SWATANTRA_TEST_MODEL=/path/to/model.gguf cargo test -p swr-backend-llamacpp \
//!     --test real_model -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::time::Duration;

use swr_backend_llamacpp::{WorkerConfig, WorkerHandle};
use swr_core::{
    CancelToken, FinishReason, GenerateRequest, LoadRequest, SamplingParams, TokenSink,
};

struct CountingSink {
    pieces: usize,
}

impl TokenSink for CountingSink {
    fn on_token(&mut self, text: &str) {
        if !text.is_empty() {
            self.pieces += 1;
        }
    }
}

#[test]
#[ignore = "requires SWATANTRA_TEST_MODEL=/absolute/path/to/model.gguf"]
fn real_model_loads_and_generates() {
    let path = std::env::var("SWATANTRA_TEST_MODEL")
        .expect("set SWATANTRA_TEST_MODEL to an absolute path to a .gguf file");

    let worker = WorkerHandle::new(WorkerConfig {
        program: PathBuf::from(env!("CARGO_BIN_EXE_swatantra-worker")),
        args: Vec::new(),
        startup_timeout: Duration::from_secs(30),
        load_timeout: Duration::from_secs(600),
        unload_timeout: Duration::from_secs(10),
    })
    .expect("spawn worker");

    let info = worker
        .load(LoadRequest {
            path: PathBuf::from(&path),
            n_gpu_layers: 0,
            ctx: 512,
            threads: 4,
        })
        .expect("load model");
    assert!(info.n_params > 0, "model reported no parameters");
    assert!(info.n_ctx_train > 0, "model reported no trained context");

    let request = GenerateRequest {
        id: "real-1".into(),
        prompt: Some("The capital of France is".into()),
        messages: None,
        sampling: SamplingParams {
            max_tokens: 16,
            temperature: 0.0,
            seed: Some(1),
            ..SamplingParams::default()
        },
    };
    let mut sink = CountingSink { pieces: 0 };
    let done = worker
        .generate(request, &mut sink, &CancelToken::new())
        .expect("generate");

    eprintln!("generated: {:?}", done.text);
    assert!(!done.text.trim().is_empty(), "generated text is empty");
    assert!(done.usage.prompt_tokens > 0, "prompt token count is zero");
    assert!(sink.pieces > 0, "no token pieces were streamed");
    assert!(matches!(
        done.finish_reason,
        FinishReason::Stop | FinishReason::Length
    ));

    worker.shutdown().expect("shutdown");
}
