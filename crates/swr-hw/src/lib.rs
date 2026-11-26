//! Hardware detection for the planner.
//!
//! CPU and RAM come from `sysinfo`. NVIDIA GPUs come from `nvidia-smi`. Apple
//! Silicon reports Metal as "assumed" because unified memory is not VRAM in the
//! sense the planner needs. Other vendors are reported as `unknown` rather than
//! guessed. Every detected item carries a [`Confidence`].

pub mod detect;
pub mod lspci;
pub mod nvidia;
pub mod types;

pub use detect::detect;
pub use types::{Confidence, CpuInfo, GpuBackend, GpuInfo, HwInfo};
