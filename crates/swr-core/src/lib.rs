//! Shared vocabulary for the SWATANTRA runtime.
//!
//! This crate owns the types that cross crate and process boundaries: errors,
//! sampling parameters, chat messages, the [`Backend`] trait, and the
//! newline-delimited JSON worker protocol. It deliberately has no model or
//! hardware dependencies so the server and the CLI can depend on it cheaply.

pub mod backend;
pub mod config;
pub mod error;
pub mod protocol;
pub mod sampling;
pub mod types;

pub use backend::{Backend, CancelToken, TokenSink};
pub use config::Config;
pub use error::{ErrorKind, Result, SwatantraError};
pub use protocol::{WorkerEvent, WorkerRequest, PROTOCOL_VERSION};
pub use sampling::SamplingParams;
pub use types::{
    ChatMessage, ChatTemplateSource, FinishReason, GenerateRequest, GenerationResult, LoadRequest,
    ModelInfo, Role, Timings, Usage,
};
