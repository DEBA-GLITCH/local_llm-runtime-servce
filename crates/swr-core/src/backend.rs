//! The backend boundary: one model, one generation at a time.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::error::Result;
use crate::types::{GenerateRequest, GenerationResult, LoadRequest, ModelInfo};

/// A cooperative cancellation flag. The caller flips it; the backend checks it
/// between tokens and stops cleanly.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    /// Reuse a token for a later request.
    pub fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Receives generated text as it becomes available.
pub trait TokenSink {
    /// Called once per token (or per decoded piece). Implementations should be
    /// cheap; they run on the generation thread.
    fn on_token(&mut self, text: &str);
}

/// A backend owns the model and turns requests into streamed tokens.
///
/// Implementations must be safe to call from multiple threads, but they are
/// allowed to serialize generations internally (v0 allows one at a time).
pub trait Backend: Send + Sync {
    /// Load a model, replacing any currently loaded model.
    fn load(&self, req: LoadRequest) -> Result<ModelInfo>;

    /// Drop the loaded model. Idempotent.
    fn unload(&self) -> Result<()>;

    /// Facts about the loaded model, if any.
    fn model_info(&self) -> Option<ModelInfo>;

    /// Generate text, forwarding pieces to `sink`. Returns when generation
    /// finishes, is cancelled, or fails.
    fn generate(
        &self,
        req: GenerateRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancelToken,
    ) -> Result<GenerationResult>;
}
