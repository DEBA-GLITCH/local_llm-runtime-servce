//! Resolve a model name to a load request using the registry, GGUF metadata,
//! hardware, and the planner.

use std::path::PathBuf;

use swr_core::{Backend, LoadRequest, ModelInfo, Result, SwatantraError};
use swr_hw::HwInfo;
use swr_planner::{plan, Fits, Overrides, Plan};
use swr_registry::{ModelEntry, Registry};

/// A model resolved to a path and an estimated plan.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub name: String,
    pub path: PathBuf,
    pub plan: Plan,
}

/// Registry + hardware + planner, used for auto-loading.
#[derive(Debug, Clone)]
pub struct ModelManager {
    registry: Registry,
    hw: HwInfo,
    default_ctx: u32,
}

impl ModelManager {
    #[must_use]
    pub fn new(registry: Registry, hw: HwInfo, default_ctx: u32) -> Self {
        Self {
            registry,
            hw,
            default_ctx,
        }
    }

    #[must_use]
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    #[must_use]
    pub fn entries(&self) -> &[ModelEntry] {
        self.registry.list()
    }

    /// Re-validate the file and estimate a plan. No model is loaded here.
    pub fn resolve(&self, name: &str) -> Result<ResolvedModel> {
        let entry = self
            .registry
            .inspect(name)
            .map_err(|error| SwatantraError::ModelNotFound(format!("{name}: {error}")))?;
        let path = self
            .registry
            .validate(name)
            .map_err(|error| SwatantraError::Registry(error.to_string()))?;
        let plan = plan(
            &entry.metadata,
            entry.size,
            &self.hw,
            self.default_ctx,
            &Overrides::default(),
        );
        Ok(ResolvedModel {
            name: entry.name.clone(),
            path,
            plan,
        })
    }

    /// Load `name` if it is not already the loaded model.
    ///
    /// Refuses to load when the estimate says even CPU-only will not fit, so a
    /// request cannot OOM the machine by surprise.
    ///
    /// The already-loaded check compares canonical paths, not names: a model
    /// may be registered under a name that differs from its file stem.
    pub fn ensure_loaded(&self, backend: &dyn Backend, name: &str) -> Result<ModelInfo> {
        let resolved = self.resolve(name)?;
        if let Some(info) = backend.model_info() {
            if info.path == resolved.path {
                return Ok(info);
            }
        }

        if resolved.plan.fits == Fits::No {
            return Err(SwatantraError::InvalidInput(format!(
                "model '{name}' does not fit: {}",
                resolved.plan.reasons.join("; ")
            )));
        }
        backend.load(LoadRequest {
            path: resolved.path,
            n_gpu_layers: resolved.plan.n_gpu_layers,
            ctx: resolved.plan.ctx,
            threads: resolved.plan.threads,
        })
    }
}
