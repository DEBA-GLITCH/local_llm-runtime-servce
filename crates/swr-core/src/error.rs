//! Typed errors shared by every crate.
//!
//! Binaries may wrap these in `anyhow`; library code returns [`SwatantraError`]
//! so callers can decide whether a failure is retryable, a bad request, or a
//! missing feature.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Stable category for an error, safe to put on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The caller sent something malformed or contradictory.
    InvalidRequest,
    /// A real feature that v0 deliberately does not implement.
    NotSupported,
    /// The model file could not be parsed or loaded.
    ModelLoad,
    /// Generation failed after the model was loaded.
    Generation,
    /// The caller cancelled the request.
    Cancelled,
    /// The bounded queue is full.
    QueueFull,
    /// The worker protocol was violated or the worker died.
    Protocol,
    /// A bug or an environmental failure.
    Internal,
}

/// Errors produced by the runtime.
#[derive(Debug, Error)]
pub enum SwatantraError {
    #[error("not supported in v0: {0}")]
    NotSupported(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("gguf error: {0}")]
    Gguf(String),

    #[error("planner error: {0}")]
    Planner(String),

    #[error("registry error: {0}")]
    Registry(String),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("queue is full; try again when the current generation finishes")]
    QueueFull,

    #[error("generation cancelled")]
    Cancelled,

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl SwatantraError {
    /// Category for protocol and HTTP responses.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::NotSupported(_) => ErrorKind::NotSupported,
            Self::InvalidInput(_) => ErrorKind::InvalidRequest,
            Self::ModelNotFound(_) => ErrorKind::ModelLoad,
            Self::Io(_) => ErrorKind::Internal,
            Self::Gguf(_) | Self::Planner(_) | Self::Registry(_) => ErrorKind::ModelLoad,
            Self::Backend(_) => ErrorKind::Generation,
            Self::Protocol(_) => ErrorKind::Protocol,
            Self::QueueFull => ErrorKind::QueueFull,
            Self::Cancelled => ErrorKind::Cancelled,
            Self::Timeout(_) => ErrorKind::Internal,
            Self::Internal(_) => ErrorKind::Internal,
        }
    }

    /// A short, actionable hint for CLI and HTTP error bodies.
    #[must_use]
    pub fn suggestion(&self) -> Option<String> {
        match self {
            Self::ModelNotFound(name) => Some(format!(
                "run `swatantra model add <path> --name {name}` first, or `swatantra model list`"
            )),
            Self::Gguf(_) => {
                Some("the file is not a valid GGUF v2/v3 model; re-download it".to_string())
            }
            Self::QueueFull => {
                Some("wait for the active generation to finish and retry".to_string())
            }
            Self::NotSupported(_) => Some("see docs/STATUS.md for what v0 implements".to_string()),
            _ => None,
        }
    }
}

/// Convenience alias used across the workspace.
pub type Result<T> = std::result::Result<T, SwatantraError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn not_supported_has_a_kind_and_hint() {
        let error = SwatantraError::NotSupported("tools".into());
        assert_eq!(error.kind(), ErrorKind::NotSupported);
        assert!(error.suggestion().is_some());
    }

    #[test]
    fn model_not_found_suggests_add() {
        let error = SwatantraError::ModelNotFound("qwen".into());
        let hint = error.suggestion().unwrap_or_default();
        assert!(hint.contains("model add"));
        assert!(hint.contains("qwen"));
    }
}
