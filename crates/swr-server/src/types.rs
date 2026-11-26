//! OpenAI-compatible request and response shapes.
//!
//! Unknown request fields are ignored (serde's default). The fields v0
//! deliberately refuses are parsed so they can produce a clear 400 instead of
//! being silently dropped.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use swr_core::{
    ChatMessage, FinishReason, GenerateRequest, GenerationResult, Result, Role, SamplingParams,
    SwatantraError, Usage,
};

/// Incoming chat completion request.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    #[serde(default)]
    pub messages: Vec<InMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stop: Option<Stop>,
    pub seed: Option<u64>,
    /// Refused in v0.
    pub tools: Option<Value>,
    /// Refused in v0.
    pub functions: Option<Value>,
    /// Refused in v0.
    pub response_format: Option<Value>,
}

/// One message from the client. `content` is kept as JSON so a non-string can
/// produce a specific error rather than a generic deserialization failure.
#[derive(Debug, Deserialize)]
pub struct InMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
}

/// `stop` may be a string or an array of strings.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

impl ChatRequest {
    /// Validate and convert into a backend request.
    pub fn into_generate(self, id: String) -> Result<GenerateRequest> {
        if self.tools.is_some() {
            return Err(SwatantraError::NotSupported("tools".into()));
        }
        if self.functions.is_some() {
            return Err(SwatantraError::NotSupported("functions".into()));
        }
        if self.response_format.is_some() {
            return Err(SwatantraError::NotSupported("response_format".into()));
        }
        if self.messages.is_empty() {
            return Err(SwatantraError::InvalidInput(
                "messages must contain at least one message".into(),
            ));
        }

        let mut messages = Vec::with_capacity(self.messages.len());
        for message in self.messages {
            messages.push(convert_message(message)?);
        }

        let mut sampling = SamplingParams::default();
        if let Some(temperature) = self.temperature {
            sampling.temperature = temperature;
        }
        if let Some(top_p) = self.top_p {
            sampling.top_p = top_p;
        }
        if let Some(max_tokens) = self.max_tokens {
            sampling.max_tokens = max_tokens;
        }
        if let Some(stop) = self.stop {
            sampling.stop = stop.into_vec();
        }
        if let Some(seed) = self.seed {
            sampling.seed = Some(seed);
        }
        sampling.validate()?;

        Ok(GenerateRequest {
            id,
            prompt: None,
            messages: Some(messages),
            sampling,
        })
    }
}

fn convert_message(message: InMessage) -> Result<ChatMessage> {
    let role = match message.role.as_str() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => {
            return Err(SwatantraError::InvalidInput(format!(
                "unsupported message role '{other}'"
            )))
        }
    };
    let content = match message.content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text,
        Some(_) => {
            return Err(SwatantraError::NotSupported(
                "non-string message content (images/parts)".into(),
            ))
        }
    };
    Ok(ChatMessage { role, content })
}

/// Non-streaming response.
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: OutMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct OutMessage {
    pub role: &'static str,
    pub content: String,
}

impl ChatResponse {
    #[must_use]
    pub fn from_result(id: String, model: String, created: u64, result: GenerationResult) -> Self {
        Self {
            id,
            object: "chat.completion",
            created,
            model,
            choices: vec![Choice {
                index: 0,
                message: OutMessage {
                    role: "assistant",
                    content: result.text,
                },
                finish_reason: result.finish_reason.as_openai().to_string(),
            }],
            usage: result.usage,
        }
    }
}

/// One streaming chunk.
#[derive(Debug, Serialize)]
pub struct ChatChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

impl ChatChunk {
    #[must_use]
    pub fn role(id: String, model: String, created: u64) -> Self {
        Self {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant"),
                    content: Some(String::new()),
                },
                finish_reason: None,
            }],
            usage: None,
        }
    }

    #[must_use]
    pub fn token(id: String, model: String, created: u64, text: String) -> Self {
        Self {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some(text),
                },
                finish_reason: None,
            }],
            usage: None,
        }
    }

    #[must_use]
    pub fn final_chunk(
        id: String,
        model: String,
        created: u64,
        finish_reason: FinishReason,
        usage: Usage,
    ) -> Self {
        Self {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(finish_reason.as_openai().to_string()),
            }],
            usage: Some(usage),
        }
    }
}

/// `/v1/models` entry.
#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

/// `/v1/models` response.
#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}
