//! The handful of metadata keys the planner and registry need.
//!
//! Missing keys stay `None`. The planner must not guess an architecture's
//! context length or head count from another architecture.

use serde::{Deserialize, Serialize};

use crate::parser::{GgufFile, GgufValue};

/// Model facts extracted from GGUF metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMeta {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub context_length: Option<u64>,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
}

impl ModelMeta {
    /// Extract the supported keys from a parsed file. Unknown architectures
    /// simply yield `None` for the architecture-specific fields.
    #[must_use]
    pub fn from_gguf(file: &GgufFile) -> Self {
        let architecture = file
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);

        let architecture_for_keys = architecture.clone();
        let get = |suffix: &str| -> Option<u64> {
            let key = format!("{}.{}", architecture_for_keys.as_deref()?, suffix);
            file.metadata.get(&key).and_then(GgufValue::as_u64)
        };

        Self {
            architecture,
            name: file
                .metadata
                .get("general.name")
                .and_then(GgufValue::as_str)
                .map(str::to_owned),
            file_type: file
                .metadata
                .get("general.file_type")
                .and_then(GgufValue::as_u64)
                .and_then(|value| u32::try_from(value).ok()),
            context_length: get("context_length"),
            block_count: get("block_count"),
            embedding_length: get("embedding_length"),
            head_count: get("attention.head_count"),
            head_count_kv: get("attention.head_count_kv"),
        }
    }

    /// Whether the planner has enough metadata to estimate a KV cache.
    #[must_use]
    pub fn has_kv_shape(&self) -> bool {
        self.block_count.is_some()
            && self.embedding_length.is_some()
            && self.head_count.is_some()
            && self.head_count_kv.is_some()
    }
}
