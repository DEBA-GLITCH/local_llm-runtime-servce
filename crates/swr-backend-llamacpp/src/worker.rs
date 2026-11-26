//! The worker process: owns llama.cpp and speaks the stdio protocol.
//!
//! `SWATANTRA_FAKE_WORKER=1` swaps the llama.cpp engine for the deterministic
//! fake backend. Tests use that mode to exercise supervision, cancellation, and
//! crash recovery without a model.

use std::io::{self, BufRead, Write};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use encoding_rs::Decoder;
use llama_cpp_backend::llama_backend::LlamaBackend;
use llama_cpp_bindings_types::chat_message::ChatMessage as LlamaChatMessage;
use llama_cpp_bindings_types::chat_message_content::ChatMessageContent;
use llama_cpp_chat::chat_assistant_turn::ChatAssistantTurn;
use llama_cpp_chat::chat_session::ChatSession;
use llama_cpp_chat::chat_session_options::ChatSessionOptions;
use llama_cpp_chat::chat_tool_choice::ChatToolChoice;
use llama_cpp_context::llama_batch::LlamaBatch;
use llama_cpp_context::llama_context::LlamaContext;
use llama_cpp_model::add_bos::AddBos;
use llama_cpp_model::llama_model::LlamaModel;
use llama_cpp_model::llama_token::LlamaToken;
use llama_cpp_model::parse_special_tokens::ParseSpecialTokens;
use llama_cpp_model::sampled_token::SampledToken;
use llama_cpp_params::llama_context_params::LlamaContextParams;
use llama_cpp_params::llama_model_params::LlamaModelParams;
use llama_cpp_sampler::llama_sampler::LlamaSampler;
use swr_backend_fake::FakeBackend;
use swr_core::{
    Backend, CancelToken, ChatMessage, ChatTemplateSource, ErrorKind, FinishReason,
    GenerateRequest, GenerationResult, LoadRequest, ModelInfo, SamplingParams, Timings, TokenSink,
    Usage, WorkerEvent, WorkerRequest, PROTOCOL_VERSION,
};

/// What the protocol loop needs from an engine.
pub trait WorkerEngine {
    fn load(&mut self, request: &LoadRequest) -> Result<ModelInfo, String>;
    fn unload(&mut self);
    fn generate(
        &mut self,
        request: &GenerateRequest,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(&str),
    ) -> Result<GenerationResult, String>;
}

/// Run the worker until `Unload`, `Shutdown`, or EOF on stdin.
pub fn run() -> Result<(), String> {
    let fake = std::env::var("SWATANTRA_FAKE_WORKER")
        .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut engine: Box<dyn WorkerEngine> = if fake {
        tracing::info!("worker starting in fake mode");
        Box::new(FakeEngine::new())
    } else {
        Box::new(LlamaEngine::new()?)
    };

    send_event(&WorkerEvent::Ready {
        protocol_version: PROTOCOL_VERSION,
    })?;

    let (sender, receiver) = mpsc::channel::<WorkerRequest>();
    let flags = Arc::new(Flags {
        cancel: CancelToken::new(),
        shutdown: AtomicBool::new(false),
    });
    let current_id = Arc::new(Mutex::new(None::<String>));

    let reader_flags = flags.clone();
    let reader_id = current_id.clone();
    thread::spawn(move || {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(line) => line,
                Err(_) => break,
            };
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<WorkerRequest>(&line) {
                Ok(WorkerRequest::Cancel { id }) => {
                    let current = reader_id.lock().ok().and_then(|current| current.clone());
                    if current.as_deref() == Some(id.as_str()) {
                        reader_flags.cancel.cancel();
                    }
                }
                Ok(WorkerRequest::Shutdown) => {
                    reader_flags.shutdown.store(true, Ordering::SeqCst);
                    reader_flags.cancel.cancel();
                    let _ = sender.send(WorkerRequest::Shutdown);
                }
                Ok(request) => {
                    if sender.send(request).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = send_event(&WorkerEvent::Error {
                        id: None,
                        kind: ErrorKind::Protocol,
                        message: format!("invalid request line: {error}"),
                    });
                }
            }
        }
    });

    while let Ok(request) = receiver.recv() {
        if flags.shutdown.load(Ordering::SeqCst) {
            break;
        }
        match request {
            WorkerRequest::Hello { protocol_version } => {
                if protocol_version != PROTOCOL_VERSION {
                    send_event(&WorkerEvent::Error {
                        id: None,
                        kind: ErrorKind::Protocol,
                        message: format!(
                            "parent protocol_version {protocol_version} does not match worker {PROTOCOL_VERSION}"
                        ),
                    })?;
                    break;
                }
            }
            WorkerRequest::Load {
                path,
                n_gpu_layers,
                ctx,
                threads,
            } => {
                let load = LoadRequest {
                    path,
                    n_gpu_layers,
                    ctx,
                    threads,
                };
                match engine.load(&load) {
                    Ok(info) => send_event(&WorkerEvent::Loaded { info })?,
                    Err(message) => send_event(&WorkerEvent::Error {
                        id: None,
                        kind: ErrorKind::ModelLoad,
                        message,
                    })?,
                }
            }
            WorkerRequest::Generate {
                id,
                prompt,
                messages,
                sampling,
            } => {
                flags.cancel.reset();
                if let Ok(mut current) = current_id.lock() {
                    *current = Some(id.clone());
                }
                let request = GenerateRequest {
                    id: id.clone(),
                    prompt,
                    messages,
                    sampling,
                };
                let emit_id = id.clone();
                let result = engine.generate(&request, &flags.cancel, &mut |text| {
                    let _ = send_event(&WorkerEvent::Token {
                        id: emit_id.clone(),
                        text: text.to_string(),
                    });
                });
                if let Ok(mut current) = current_id.lock() {
                    *current = None;
                }
                match result {
                    Ok(done) => send_event(&WorkerEvent::Done {
                        id,
                        finish_reason: done.finish_reason,
                        usage: done.usage,
                        timings: done.timings,
                    })?,
                    Err(message) => send_event(&WorkerEvent::Error {
                        id: Some(id),
                        kind: ErrorKind::Generation,
                        message,
                    })?,
                }
            }
            WorkerRequest::Unload => {
                engine.unload();
                break;
            }
            WorkerRequest::Shutdown => break,
            WorkerRequest::Cancel { .. } => {}
        }
    }

    Ok(())
}

struct Flags {
    cancel: CancelToken,
    shutdown: AtomicBool,
}

fn send_event(event: &WorkerEvent) -> Result<(), String> {
    let line = serde_json::to_string(event).map_err(|error| error.to_string())?;
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    handle
        .write_all(line.as_bytes())
        .map_err(|error| error.to_string())?;
    handle.write_all(b"\n").map_err(|error| error.to_string())?;
    handle.flush().map_err(|error| error.to_string())?;
    Ok(())
}

struct LoadedModel {
    model: LlamaModel,
    load: LoadRequest,
}

/// Real llama.cpp engine. A fresh context is created per generation, so there
/// is no KV cache to clear between requests.
pub struct LlamaEngine {
    backend: LlamaBackend,
    loaded: Option<LoadedModel>,
}

impl LlamaEngine {
    pub fn new() -> Result<Self, String> {
        let backend = LlamaBackend::init()
            .map_err(|error| format!("llama.cpp backend init failed: {error:?}"))?;
        Ok(Self {
            backend,
            loaded: None,
        })
    }
}

impl WorkerEngine for LlamaEngine {
    fn load(&mut self, request: &LoadRequest) -> Result<ModelInfo, String> {
        let params = LlamaModelParams::default().with_n_gpu_layers(request.n_gpu_layers);
        let model = LlamaModel::load_from_file(&self.backend, &request.path, &params)
            .map_err(|error| format!("could not load {:?}: {error:?}", request.path))?;

        let n_ctx_train = model.n_ctx_train().unwrap_or(request.ctx);
        let n_params = model.n_params();
        let architecture = model.meta_val_str("general.architecture").ok();
        let chat_template = if model.chat_templates().is_ok() {
            ChatTemplateSource::Model
        } else {
            ChatTemplateSource::ChatMlFallback
        };
        let name = request
            .path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string());

        let info = ModelInfo {
            name,
            path: request.path.clone(),
            n_ctx_train,
            n_ctx: request.ctx,
            n_params,
            n_gpu_layers: request.n_gpu_layers,
            architecture,
            chat_template,
        };
        self.loaded = Some(LoadedModel {
            model,
            load: request.clone(),
        });
        Ok(info)
    }

    fn unload(&mut self) {
        self.loaded = None;
    }

    fn generate(
        &mut self,
        request: &GenerateRequest,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(&str),
    ) -> Result<GenerationResult, String> {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| "no model loaded".to_string())?;

        let (prompt_tokens, _source) = build_prompt(&loaded.model, request)?;
        if prompt_tokens.is_empty() {
            return Err("prompt tokenized to nothing".to_string());
        }

        let ctx_size = loaded.load.ctx.max(1);
        let n_batch = ctx_size.clamp(1, 2048);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(ctx_size))
            .with_n_threads(i32::try_from(loaded.load.threads).unwrap_or(4).max(1))
            .with_n_batch(n_batch);
        let mut ctx = LlamaContext::from_model(&loaded.model, &self.backend, params)
            .map_err(|error| format!("could not create context: {error:?}"))?;

        let prompt_len = prompt_tokens.len();
        if prompt_len >= ctx.n_ctx() as usize {
            return Err(format!(
                "prompt has {prompt_len} tokens but the context is {}",
                ctx.n_ctx()
            ));
        }

        let mut batch = LlamaBatch::new(ctx.limits());
        let prompt_start = Instant::now();
        let chunk_size = usize::try_from(ctx.n_batch()).unwrap_or(512).max(1);
        let mut position: i32 = 0;
        for chunk in prompt_tokens.chunks(chunk_size) {
            batch.clear();
            for (offset, token) in chunk.iter().enumerate() {
                let index = position + i32::try_from(offset).unwrap_or(0);
                let is_last = usize::try_from(index).unwrap_or(0) + 1 == prompt_len;
                batch
                    .add(SampledToken::Content(*token), index, &[0], is_last)
                    .map_err(|error| format!("batch add failed: {error:?}"))?;
            }
            ctx.decode(&batch)
                .map_err(|error| format!("prompt decode failed: {error:?}"))?;
            position += i32::try_from(chunk.len()).unwrap_or(0);
        }
        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = build_sampler(&loaded.model, &request.sampling)?;
        let mut decoder: Decoder = encoding_rs::UTF_8.new_decoder();
        let mut text = String::new();
        let mut completion_tokens: u32 = 0;
        let mut finish_reason = FinishReason::Length;
        let mut next_position = position;
        let decode_start = Instant::now();

        while completion_tokens < request.sampling.max_tokens {
            if cancel.is_cancelled() {
                finish_reason = FinishReason::Cancelled;
                break;
            }

            let token = sampler
                .sample(&ctx, -1)
                .map_err(|error| format!("sampling failed: {error:?}"))?;
            let sampled = SampledToken::Content(token);
            if loaded.model.is_eog_token(&sampled) {
                finish_reason = FinishReason::Stop;
                break;
            }

            let piece = loaded
                .model
                .token_to_piece(sampled, &mut decoder, false, None)
                .map_err(|error| format!("detokenize failed: {error:?}"))?;

            let previous_len = text.len();
            text.push_str(&piece);
            if let Some(stop_position) = find_stop(&text, &request.sampling.stop) {
                if stop_position > previous_len {
                    emit(&text[previous_len..stop_position]);
                }
                text.truncate(stop_position);
                finish_reason = FinishReason::Stop;
                break;
            }
            if !piece.is_empty() {
                emit(&piece);
            }
            completion_tokens = completion_tokens.saturating_add(1);

            batch.clear();
            batch
                .add(sampled, next_position, &[0], true)
                .map_err(|error| format!("batch add failed: {error:?}"))?;
            next_position = next_position.saturating_add(1);
            ctx.decode(&batch)
                .map_err(|error| format!("decode failed: {error:?}"))?;
        }

        if completion_tokens >= request.sampling.max_tokens {
            finish_reason = FinishReason::Length;
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let prompt_tokens = u32::try_from(prompt_len).unwrap_or(u32::MAX);
        Ok(GenerationResult {
            id: request.id.clone(),
            text,
            finish_reason,
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            timings: Timings {
                prompt_ms,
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

/// Fake engine used by the worker in test mode.
pub struct FakeEngine {
    backend: FakeBackend,
}

impl FakeEngine {
    #[must_use]
    pub fn new() -> Self {
        // Test knobs, read from the worker's inherited environment.
        let token_delay = std::env::var("SWATANTRA_FAKE_TOKEN_DELAY_MS")
            .ok()
            .and_then(|value| value.parse().ok())
            .map(Duration::from_millis)
            .unwrap_or(Duration::from_millis(2));
        let max_tokens = std::env::var("SWATANTRA_FAKE_MAX_TOKENS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(16);
        Self {
            backend: FakeBackend::with_config(swr_backend_fake::FakeConfig {
                token_delay,
                max_tokens,
                model_name: "fake".into(),
            }),
        }
    }
}

impl Default for FakeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerEngine for FakeEngine {
    fn load(&mut self, request: &LoadRequest) -> Result<ModelInfo, String> {
        self.backend
            .load(request.clone())
            .map_err(|error| error.to_string())
    }

    fn unload(&mut self) {
        let _ = self.backend.unload();
    }

    fn generate(
        &mut self,
        request: &GenerateRequest,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(&str),
    ) -> Result<GenerationResult, String> {
        struct Sink<'a>(&'a mut dyn FnMut(&str));
        impl TokenSink for Sink<'_> {
            fn on_token(&mut self, text: &str) {
                (self.0)(text);
            }
        }
        let mut sink = Sink(emit);
        self.backend
            .generate(request.clone(), &mut sink, cancel)
            .map_err(|error| error.to_string())
    }
}

fn build_prompt(
    model: &LlamaModel,
    request: &GenerateRequest,
) -> Result<(Vec<LlamaToken>, ChatTemplateSource), String> {
    if let Some(messages) = &request.messages {
        match chat_template_tokens(model, messages) {
            Ok(tokens) => return Ok((tokens, ChatTemplateSource::Model)),
            Err(error) => {
                tracing::warn!("model chat template failed ({error}); falling back to ChatML");
            }
        }
        let prompt = chatml(messages);
        let tokens = model
            .str_to_token(&prompt, AddBos::Always, ParseSpecialTokens::Always)
            .map_err(|error| format!("ChatML tokenize failed: {error:?}"))?;
        return Ok((tokens, ChatTemplateSource::ChatMlFallback));
    }

    if let Some(prompt) = &request.prompt {
        let tokens = model
            .str_to_token(prompt, AddBos::Always, ParseSpecialTokens::Always)
            .map_err(|error| format!("tokenize failed: {error:?}"))?;
        return Ok((tokens, ChatTemplateSource::None));
    }

    Err("generate request has neither prompt nor messages".to_string())
}

fn chat_template_tokens(
    model: &LlamaModel,
    messages: &[ChatMessage],
) -> Result<Vec<LlamaToken>, String> {
    let templates = model
        .chat_templates()
        .map_err(|error| format!("no chat template: {error:?}"))?;
    let options = ChatSessionOptions {
        assistant_turn: ChatAssistantTurn::New,
        enable_thinking: false,
        parallel_tool_calls: false,
        tool_choice: ChatToolChoice::None,
    };
    let messages: Vec<LlamaChatMessage> = messages
        .iter()
        .map(|message| LlamaChatMessage::Message {
            role: message.role.as_str().to_string(),
            content: ChatMessageContent::Text(message.content.clone()),
            reasoning_content: None,
        })
        .collect();
    let session = ChatSession::new(model, &templates, &messages, &[], &options)
        .map_err(|error| format!("chat session failed: {error:?}"))?;
    session
        .tokenize_prompt(model)
        .map_err(|error| format!("chat tokenize failed: {error:?}"))
}

fn chatml(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(message.role.as_str());
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn build_sampler(model: &LlamaModel, sampling: &SamplingParams) -> Result<LlamaSampler, String> {
    if sampling.temperature <= 0.0 {
        return LlamaSampler::greedy().map_err(|error| format!("greedy sampler: {error:?}"));
    }

    let mut samplers = Vec::new();
    samplers.push(
        LlamaSampler::penalties(model.n_vocab(), 64, sampling.repetition_penalty, 0.0, 0.0)
            .map_err(|error| format!("penalties sampler: {error:?}"))?,
    );
    samplers.push(
        LlamaSampler::temp(sampling.temperature)
            .map_err(|error| format!("temperature sampler: {error:?}"))?,
    );
    if sampling.top_k > 0 {
        samplers.push(
            LlamaSampler::top_k(sampling.top_k)
                .map_err(|error| format!("top-k sampler: {error:?}"))?,
        );
    }
    if sampling.top_p < 1.0 {
        samplers.push(
            LlamaSampler::top_p(sampling.top_p, 1)
                .map_err(|error| format!("top-p sampler: {error:?}"))?,
        );
    }
    if sampling.min_p > 0.0 {
        samplers.push(
            LlamaSampler::min_p(sampling.min_p, 1)
                .map_err(|error| format!("min-p sampler: {error:?}"))?,
        );
    }
    let seed = sampling
        .seed
        .map(|seed| seed as u32)
        .unwrap_or_else(random_seed);
    samplers.push(
        LlamaSampler::dist(seed).map_err(|error| format!("distribution sampler: {error:?}"))?,
    );
    LlamaSampler::chain(samplers).map_err(|error| format!("sampler chain: {error:?}"))
}

fn random_seed() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or(0)
}

fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
}
