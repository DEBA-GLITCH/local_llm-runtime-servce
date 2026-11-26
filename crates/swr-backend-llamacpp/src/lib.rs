//! llama.cpp backend.
//!
//! The parent process never links model state directly: it spawns
//! `swatantra-worker`, which owns the llama.cpp model and context and speaks
//! newline-delimited JSON over stdio. [`WorkerHandle`] supervises that process;
//! [`LlamaCppBackend`] implements the [`swr_core::Backend`] trait on top of it.
//!
//! The worker also has a deterministic fake mode (`SWATANTRA_FAKE_WORKER=1`)
//! used by tests, so the supervision and protocol paths can be exercised
//! without a model or a GPU.

pub mod handle;
pub mod worker;

pub use handle::{LlamaCppBackend, WorkerConfig, WorkerHandle};
