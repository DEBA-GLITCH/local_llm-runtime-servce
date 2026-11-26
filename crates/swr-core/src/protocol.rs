//! Newline-delimited JSON protocol between the parent process and
//! `swatantra-worker`.
//!
//! Every line is one JSON object. The worker sends [`WorkerEvent::Ready`] with
//! its [`PROTOCOL_VERSION`] before accepting requests. The parent validates the
//! version and refuses to continue on a mismatch.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::ErrorKind;
use crate::sampling::SamplingParams;
use crate::types::{ChatMessage, FinishReason, ModelInfo, Timings, Usage};

/// Bump when a change would break an older parent or worker.
pub const PROTOCOL_VERSION: u32 = 1;

/// Parent-to-worker messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequest {
    /// Optional explicit handshake. The worker also sends `ready` on startup.
    Hello {
        protocol_version: u32,
    },
    Load {
        path: PathBuf,
        n_gpu_layers: i32,
        ctx: u32,
        threads: u32,
    },
    Generate {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        messages: Option<Vec<ChatMessage>>,
        sampling: SamplingParams,
    },
    Cancel {
        id: String,
    },
    Unload,
    Shutdown,
}

/// Worker-to-parent messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    /// First line after startup.
    Ready { protocol_version: u32 },
    /// A model finished loading.
    Loaded { info: ModelInfo },
    /// One decoded piece for the request named by `id`.
    Token { id: String, text: String },
    /// Generation finished.
    Done {
        id: String,
        finish_reason: FinishReason,
        usage: Usage,
        timings: Timings,
    },
    /// A load, generation, or protocol failure.
    Error {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        kind: ErrorKind,
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatTemplateSource;

    fn round_trip_request(req: WorkerRequest) {
        let line = serde_json::to_string(&req).expect("serialize request");
        assert!(!line.contains('\n'), "a request must be one line");
        let back: WorkerRequest = serde_json::from_str(&line).expect("deserialize request");
        assert_eq!(req, back);
    }

    fn round_trip_event(event: WorkerEvent) {
        let line = serde_json::to_string(&event).expect("serialize event");
        assert!(!line.contains('\n'), "an event must be one line");
        let back: WorkerEvent = serde_json::from_str(&line).expect("deserialize event");
        assert_eq!(event, back);
    }

    #[test]
    fn requests_round_trip() {
        round_trip_request(WorkerRequest::Hello {
            protocol_version: PROTOCOL_VERSION,
        });
        round_trip_request(WorkerRequest::Load {
            path: PathBuf::from("/tmp/model.gguf"),
            n_gpu_layers: 12,
            ctx: 2048,
            threads: 4,
        });
        round_trip_request(WorkerRequest::Generate {
            id: "req-1".into(),
            prompt: None,
            messages: Some(vec![ChatMessage {
                role: crate::Role::User,
                content: "hello".into(),
            }]),
            sampling: SamplingParams::default(),
        });
        round_trip_request(WorkerRequest::Cancel { id: "req-1".into() });
        round_trip_request(WorkerRequest::Unload);
        round_trip_request(WorkerRequest::Shutdown);
    }

    #[test]
    fn events_round_trip() {
        round_trip_event(WorkerEvent::Ready {
            protocol_version: PROTOCOL_VERSION,
        });
        round_trip_event(WorkerEvent::Loaded {
            info: ModelInfo {
                name: "m".into(),
                path: PathBuf::from("/tmp/m.gguf"),
                n_ctx_train: 4096,
                n_ctx: 2048,
                n_params: 1_000_000,
                n_gpu_layers: 0,
                architecture: Some("llama".into()),
                chat_template: ChatTemplateSource::ChatMlFallback,
            },
        });
        round_trip_event(WorkerEvent::Token {
            id: "req-1".into(),
            text: "hi".into(),
        });
        round_trip_event(WorkerEvent::Done {
            id: "req-1".into(),
            finish_reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 3,
                completion_tokens: 5,
                total_tokens: 8,
            },
            timings: Timings {
                prompt_ms: 1.0,
                decode_ms: 2.0,
                tokens_per_second: 2.5,
            },
        });
        round_trip_event(WorkerEvent::Error {
            id: Some("req-1".into()),
            kind: ErrorKind::Generation,
            message: "boom".into(),
        });
    }

    #[test]
    fn unknown_event_type_is_an_error() {
        let result = serde_json::from_str::<WorkerEvent>(r#"{"type":"nope"}"#);
        assert!(result.is_err());
    }

    #[test]
    fn error_id_is_optional_on_the_wire() {
        let event: WorkerEvent =
            serde_json::from_str(r#"{"type":"error","kind":"internal","message":"x"}"#)
                .expect("parse error event");
        assert!(matches!(event, WorkerEvent::Error { id: None, .. }));
    }
}
