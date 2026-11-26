//! Chat, load, and generation types shared by the backend, server, and CLI.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Who authored a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    /// Role name as used by OpenAI-style APIs and chat templates.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// One chat message. v0 supports text content only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    Error,
}

impl FinishReason {
    /// OpenAI-compatible finish reason string.
    #[must_use]
    pub const fn as_openai(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

/// Token counts for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Wall-clock measurements for one request. These are observations, not
/// benchmark claims.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Timings {
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub tokens_per_second: f64,
}

/// Everything the worker needs to load a model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadRequest {
    pub path: PathBuf,
    pub n_gpu_layers: i32,
    pub ctx: u32,
    pub threads: u32,
}

/// Facts about the currently loaded model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub path: PathBuf,
    pub n_ctx_train: u32,
    pub n_ctx: u32,
    pub n_params: u64,
    pub n_gpu_layers: i32,
    pub architecture: Option<String>,
    pub chat_template: ChatTemplateSource,
}

/// Where the prompt formatting came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateSource {
    /// The model's own template, applied by llama.cpp.
    Model,
    /// The model had no usable template, so ChatML was used.
    ChatMlFallback,
    /// A raw prompt was supplied; no template was applied.
    None,
}

/// One generation request. Exactly one of `prompt` and `messages` is used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub id: String,
    pub prompt: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub sampling: crate::SamplingParams,
}

/// The result of a completed generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationResult {
    pub id: String,
    pub text: String,
    pub finish_reason: FinishReason,
    pub usage: Usage,
    pub timings: Timings,
}
