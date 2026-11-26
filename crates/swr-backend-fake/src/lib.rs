//! A deterministic backend for tests. No model, no GPU, no filesystem.
//!
//! The same prompt and seed always produce the same words. Token delays are
//! configurable so tests can exercise cancellation and the bounded queue.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use swr_core::{
    Backend, CancelToken, ChatTemplateSource, FinishReason, GenerateRequest, GenerationResult,
    LoadRequest, ModelInfo, Result, SwatantraError, Timings, TokenSink, Usage,
};

const WORDS: [&str; 24] = [
    "the", "quick", "brown", "fox", "jumps", "over", "a", "lazy", "dog", "and", "then", "keeps",
    "running", "through", "quiet", "fields", "while", "the", "sun", "sets", "behind", "distant",
    "hills", "slowly",
];

/// Knobs for tests.
#[derive(Debug, Clone)]
pub struct FakeConfig {
    /// Delay between tokens.
    pub token_delay: Duration,
    /// Upper bound on generated tokens, regardless of `max_tokens`.
    pub max_tokens: usize,
    /// Name reported by [`Backend::model_info`].
    pub model_name: String,
}

impl Default for FakeConfig {
    fn default() -> Self {
        Self {
            token_delay: Duration::from_millis(2),
            max_tokens: 16,
            model_name: "fake".into(),
        }
    }
}

/// Deterministic backend.
pub struct FakeBackend {
    config: FakeConfig,
    state: Mutex<Option<ModelInfo>>,
    cancel_count: AtomicU64,
    generate_count: AtomicU64,
    fail_next: AtomicBool,
}

impl FakeBackend {
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(FakeConfig::default())
    }

    #[must_use]
    pub fn with_config(config: FakeConfig) -> Self {
        Self {
            config,
            state: Mutex::new(None),
            cancel_count: AtomicU64::new(0),
            generate_count: AtomicU64::new(0),
            fail_next: AtomicBool::new(false),
        }
    }

    /// How many generations observed a cancellation.
    #[must_use]
    pub fn cancel_count(&self) -> u64 {
        self.cancel_count.load(Ordering::SeqCst)
    }

    /// How many generations started.
    #[must_use]
    pub fn generate_count(&self) -> u64 {
        self.generate_count.load(Ordering::SeqCst)
    }

    /// Make the next generation return an error.
    pub fn fail_next_generation(&self) {
        self.fail_next.store(true, Ordering::SeqCst);
    }
}

impl Default for FakeBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for FakeBackend {
    fn load(&self, req: LoadRequest) -> Result<ModelInfo> {
        let info = ModelInfo {
            name: self.config.model_name.clone(),
            path: req.path,
            n_ctx_train: 4096,
            n_ctx: req.ctx,
            n_params: 1_000_000,
            n_gpu_layers: req.n_gpu_layers,
            architecture: Some("fake".into()),
            chat_template: ChatTemplateSource::None,
        };
        *self
            .state
            .lock()
            .map_err(|_| SwatantraError::Internal("fake backend state poisoned".into()))? =
            Some(info.clone());
        Ok(info)
    }

    fn unload(&self) -> Result<()> {
        *self
            .state
            .lock()
            .map_err(|_| SwatantraError::Internal("fake backend state poisoned".into()))? = None;
        Ok(())
    }

    fn model_info(&self) -> Option<ModelInfo> {
        self.state.lock().ok().and_then(|state| state.clone())
    }

    fn generate(
        &self,
        req: GenerateRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancelToken,
    ) -> Result<GenerationResult> {
        req.sampling.validate()?;
        if self.fail_next.swap(false, Ordering::SeqCst) {
            return Err(SwatantraError::Backend(
                "fake backend was told to fail".into(),
            ));
        }
        self.generate_count.fetch_add(1, Ordering::SeqCst);

        let prompt = req
            .prompt
            .clone()
            .or_else(|| {
                req.messages.as_ref().map(|messages| {
                    messages
                        .iter()
                        .map(|message| message.content.as_str())
                        .collect::<Vec<_>>()
                        .join("\n")
                })
            })
            .unwrap_or_default();
        let seed = req.sampling.seed.unwrap_or(42);
        let mut state = fnv1a(prompt.as_bytes()) ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let wanted = usize::try_from(req.sampling.max_tokens)
            .unwrap_or(usize::MAX)
            .min(self.config.max_tokens);

        let started = Instant::now();
        let mut text = String::new();
        let mut finish_reason = FinishReason::Length;

        for index in 0..wanted {
            if cancel.is_cancelled() {
                self.cancel_count.fetch_add(1, Ordering::SeqCst);
                finish_reason = FinishReason::Cancelled;
                break;
            }
            if !self.config.token_delay.is_zero() {
                std::thread::sleep(self.config.token_delay);
            }
            state = splitmix64(state);
            let word = WORDS[usize::try_from(state % WORDS.len() as u64).unwrap_or(0)];
            let piece = if index == 0 {
                word.to_string()
            } else {
                format!(" {word}")
            };

            let previous_len = text.len();
            text.push_str(&piece);
            if let Some(position) = find_stop(&text, &req.sampling.stop) {
                if position > previous_len {
                    sink.on_token(&text[previous_len..position]);
                }
                text.truncate(position);
                finish_reason = FinishReason::Stop;
                break;
            }
            sink.on_token(&piece);
        }

        let decode_ms = started.elapsed().as_secs_f64() * 1000.0;
        let completion_tokens = u32::try_from(text.split_whitespace().count()).unwrap_or(0);
        let prompt_tokens = u32::try_from(prompt.split_whitespace().count()).unwrap_or(0);
        Ok(GenerationResult {
            id: req.id,
            text,
            finish_reason,
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            timings: Timings {
                prompt_ms: 0.0,
                decode_ms,
                tokens_per_second: if decode_ms > 0.0 {
                    f64::from(completion_tokens) / (decode_ms / 1000.0)
                } else {
                    0.0
                },
            },
        })
    }
}

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn splitmix64(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use swr_core::{ChatMessage, Role, SamplingParams};

    struct Collector(Vec<String>);

    impl TokenSink for Collector {
        fn on_token(&mut self, text: &str) {
            self.0.push(text.to_string());
        }
    }

    fn load(backend: &FakeBackend) {
        backend
            .load(LoadRequest {
                path: PathBuf::from("/fake/model.gguf"),
                n_gpu_layers: 0,
                ctx: 2048,
                threads: 2,
            })
            .expect("load");
    }

    fn request(prompt: &str, seed: u64) -> GenerateRequest {
        GenerateRequest {
            id: "t".into(),
            prompt: Some(prompt.into()),
            messages: None,
            sampling: SamplingParams {
                seed: Some(seed),
                max_tokens: 8,
                ..SamplingParams::default()
            },
        }
    }

    #[test]
    fn same_prompt_and_seed_are_deterministic() {
        let backend = FakeBackend::new();
        load(&backend);
        let mut first = Collector(Vec::new());
        let mut second = Collector(Vec::new());
        let a = backend
            .generate(request("hello", 7), &mut first, &CancelToken::new())
            .expect("first");
        let b = backend
            .generate(request("hello", 7), &mut second, &CancelToken::new())
            .expect("second");
        assert_eq!(a.text, b.text);
        assert_eq!(first.0, second.0);
        assert!(!a.text.is_empty());
    }

    #[test]
    fn different_seeds_differ() {
        let backend = FakeBackend::new();
        load(&backend);
        let mut a = Collector(Vec::new());
        let mut b = Collector(Vec::new());
        let first = backend
            .generate(request("hello", 1), &mut a, &CancelToken::new())
            .expect("first");
        let second = backend
            .generate(request("hello", 2), &mut b, &CancelToken::new())
            .expect("second");
        assert_ne!(first.text, second.text);
    }

    #[test]
    fn cancellation_stops_early_and_is_counted() {
        let backend = FakeBackend::with_config(FakeConfig {
            token_delay: Duration::from_millis(20),
            max_tokens: 32,
            ..FakeConfig::default()
        });
        load(&backend);
        let cancel = CancelToken::new();
        let canceller = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(45));
            canceller.cancel();
        });
        let mut sink = Collector(Vec::new());
        let result = backend
            .generate(request("hello", 1), &mut sink, &cancel)
            .expect("generate");
        assert_eq!(result.finish_reason, FinishReason::Cancelled);
        assert_eq!(backend.cancel_count(), 1);
    }

    #[test]
    fn stop_string_truncates_output() {
        let backend = FakeBackend::new();
        load(&backend);
        let mut sink = Collector(Vec::new());
        let mut req = request("hello", 1);
        req.sampling.stop = vec![" fox".into()];
        let result = backend
            .generate(req, &mut sink, &CancelToken::new())
            .expect("generate");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert!(!result.text.contains(" fox"));
    }

    #[test]
    fn load_and_unload_track_model_info() {
        let backend = FakeBackend::new();
        assert!(backend.model_info().is_none());
        load(&backend);
        assert_eq!(backend.model_info().expect("loaded").n_ctx, 2048);
        backend.unload().expect("unload");
        assert!(backend.model_info().is_none());
    }

    #[test]
    fn fail_next_generation_returns_an_error_once() {
        let backend = FakeBackend::new();
        load(&backend);
        backend.fail_next_generation();
        let mut sink = Collector(Vec::new());
        assert!(backend
            .generate(request("x", 1), &mut sink, &CancelToken::new())
            .is_err());
        assert!(backend
            .generate(request("x", 1), &mut sink, &CancelToken::new())
            .is_ok());
    }

    #[test]
    fn messages_are_used_when_prompt_is_absent() {
        let backend = FakeBackend::new();
        load(&backend);
        let mut sink = Collector(Vec::new());
        let req = GenerateRequest {
            id: "m".into(),
            prompt: None,
            messages: Some(vec![ChatMessage {
                role: Role::User,
                content: "hi".into(),
            }]),
            sampling: SamplingParams {
                seed: Some(3),
                max_tokens: 4,
                ..SamplingParams::default()
            },
        };
        let result = backend
            .generate(req, &mut sink, &CancelToken::new())
            .expect("generate");
        assert_eq!(result.usage.prompt_tokens, 1);
        assert_eq!(result.usage.completion_tokens, 4);
    }
}
