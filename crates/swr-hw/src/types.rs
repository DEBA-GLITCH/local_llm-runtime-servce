//! Hardware facts and how much to trust them.

use serde::{Deserialize, Serialize};

/// How sure the detector is about a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Read directly from an authoritative source.
    High,
    /// Parsed from a source that may omit optional fields.
    Medium,
    /// Best-effort (for example, a vendor string from `lspci`).
    Low,
    /// Platform convention, not measured (for example, Metal on Apple Silicon).
    Assumed,
    /// Present but not identifiable.
    Unknown,
}

/// CPU facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    pub model: String,
    pub physical_cores: Option<u32>,
    pub logical_cores: u32,
    pub confidence: Confidence,
}

/// Which acceleration API a GPU would use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Cuda,
    Metal,
    Vulkan,
    Unknown,
}

/// One GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub backend: GpuBackend,
    pub vram_total_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub driver: Option<String>,
    pub confidence: Confidence,
}

/// Everything the planner needs to know about this machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwInfo {
    pub platform: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub notes: Vec<String>,
}

impl HwInfo {
    /// Total free VRAM across GPUs the planner is willing to use.
    ///
    /// GPUs with `Unknown` confidence or no free-VRAM number contribute zero;
    /// guessing would produce a plan that cannot load.
    #[must_use]
    pub fn usable_vram_free_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .filter(|gpu| gpu.confidence != Confidence::Unknown)
            .filter_map(|gpu| gpu.vram_free_bytes)
            .sum()
    }

    /// Total VRAM, for display only.
    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpus
            .iter()
            .filter_map(|gpu| gpu.vram_total_bytes)
            .sum()
    }
}
