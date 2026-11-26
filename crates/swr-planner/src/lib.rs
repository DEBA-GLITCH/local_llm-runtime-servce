//! Estimate memory and choose an offload plan.
//!
//! Everything here is an estimate. The formulas are deliberately simple and
//! documented; they are good enough to avoid an obviously impossible load, not
//! a substitute for measuring. User overrides always win.

use serde::{Deserialize, Serialize};
use swr_gguf::ModelMeta;
use swr_hw::HwInfo;

/// 1 MiB in bytes.
pub const MIB: u64 = 1024 * 1024;
/// Overhead floor: 512 MiB.
pub const OVERHEAD_FLOOR: u64 = 512 * MIB;
/// Context size used when the caller passes zero.
pub const FALLBACK_CTX: u32 = 4096;

/// User choices that override the planner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Overrides {
    /// `--ngl`: number of layers to offload. Negative means "all".
    pub n_gpu_layers: Option<i32>,
    /// `--ctx`: context size.
    pub ctx: Option<u32>,
    /// `--threads`: CPU threads.
    pub threads: Option<u32>,
}

/// How well the model fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fits {
    /// Every layer fits on the GPU.
    Full,
    /// Some layers fit on the GPU; the rest run on the CPU.
    Partial,
    /// The machine can run it, but entirely on the CPU.
    CpuOnly,
    /// The estimate says even CPU-only will not fit in available RAM.
    No,
}

/// The plan handed to the worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub n_gpu_layers: i32,
    pub ctx: u32,
    pub threads: u32,
    pub est_weights: u64,
    pub est_kv: u64,
    pub est_overhead: u64,
    pub fits: Fits,
    pub reasons: Vec<String>,
}

impl Plan {
    /// Human-readable lines. Every size is explicitly labelled an estimate.
    #[must_use]
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = vec![
            format!("fit: {:?} (estimate)", self.fits),
            format!("n_gpu_layers: {} (estimate)", self.n_gpu_layers),
            format!("ctx: {}", self.ctx),
            format!("threads: {}", self.threads),
            format!("weights: ~{} MiB (estimate)", self.est_weights / MIB),
            format!("kv cache: ~{} MiB (estimate)", self.est_kv / MIB),
            format!("overhead: ~{} MiB (estimate)", self.est_overhead / MIB),
        ];
        lines.extend(self.reasons.iter().cloned());
        lines
    }
}

/// Estimate a plan. This function is pure: it does not touch the filesystem or
/// the GPU.
#[must_use]
pub fn plan(
    model_meta: &ModelMeta,
    file_size: u64,
    hw: &HwInfo,
    ctx: u32,
    overrides: &Overrides,
) -> Plan {
    let ctx = overrides.ctx.unwrap_or(ctx).max(1);
    let threads = overrides
        .threads
        .unwrap_or_else(|| hw.cpu.physical_cores.unwrap_or(hw.cpu.logical_cores).max(1))
        .max(1);

    let est_weights = file_size;
    let est_overhead = overhead_for(est_weights);
    let mut reasons = vec!["all sizes are estimates".to_string()];

    let (est_kv, kv_known) = match kv_bytes(model_meta, ctx) {
        Some(bytes) => (bytes, true),
        None => {
            reasons.push(
                "missing GGUF metadata (block_count / embedding_length / head_count / \
                 attention.head_count_kv); KV estimate unavailable, not guessed"
                    .to_string(),
            );
            (0, false)
        }
    };

    let block_count = model_meta.block_count;
    let vram_free = hw.usable_vram_free_bytes();
    let mut fits;
    let mut n_gpu_layers;

    if vram_free == 0 {
        n_gpu_layers = 0;
        fits = Fits::CpuOnly;
        reasons.push("no usable GPU VRAM reported; all layers on CPU".to_string());
    } else if !kv_known || block_count.is_none() || est_weights == 0 {
        n_gpu_layers = 0;
        fits = Fits::CpuOnly;
        reasons.push(
            "cannot size layers without complete metadata and a known file size; CPU-only"
                .to_string(),
        );
    } else {
        // `block_count` is Some and non-zero enough for division below.
        let block_count = block_count.unwrap_or(0).max(1);
        let per_layer = est_weights / block_count;
        let reserve = est_kv.saturating_add(est_overhead);
        let available = vram_free.saturating_sub(reserve);
        let layers = available
            .checked_div(per_layer)
            .unwrap_or(0)
            .min(block_count);
        n_gpu_layers = i32::try_from(layers).unwrap_or(i32::MAX);
        fits = if layers >= block_count {
            Fits::Full
        } else if layers > 0 {
            Fits::Partial
        } else {
            Fits::CpuOnly
        };
        reasons.push(format!(
            "estimate: {layers} of {block_count} layers fit in {} MiB free VRAM after \
             reserving {} MiB KV and {} MiB overhead",
            vram_free / MIB,
            est_kv / MIB,
            est_overhead / MIB
        ));
        if fits != Fits::Full {
            reasons.push(
                "partial offload: the remaining layers and their KV cache run on the CPU"
                    .to_string(),
            );
        }
    }

    // Overrides always win.
    if let Some(override_ngl) = overrides.n_gpu_layers {
        n_gpu_layers = override_ngl;
        let effective = effective_gpu_layers(override_ngl, block_count);
        fits = match (effective, block_count) {
            (Some(effective), Some(total)) if effective >= total => Fits::Full,
            (Some(0), _) => Fits::CpuOnly,
            (Some(_), _) => Fits::Partial,
            (None, _) => Fits::CpuOnly,
        };
        reasons.push(format!(
            "user override --ngl {override_ngl} wins (estimate)"
        ));
    }
    if let Some(override_ctx) = overrides.ctx {
        reasons.push(format!("user override --ctx {override_ctx} wins"));
    }
    if let Some(override_threads) = overrides.threads {
        reasons.push(format!("user override --threads {override_threads} wins"));
    }

    // RAM check for the part that runs on the CPU.
    let cpu_layers = match (block_count, effective_gpu_layers(n_gpu_layers, block_count)) {
        (Some(total), Some(gpu)) => total.saturating_sub(gpu),
        _ => block_count.unwrap_or(0),
    };
    let cpu_weights = if let (Some(total), true) = (block_count, total_nonzero(block_count)) {
        est_weights.saturating_mul(cpu_layers) / total
    } else {
        est_weights
    };
    let kv_on_cpu = if n_gpu_layers <= 0 { est_kv } else { 0 };
    let ram_needed = cpu_weights
        .saturating_add(est_overhead)
        .saturating_add(kv_on_cpu);
    let ram_available = hw.ram_available_bytes;

    if ram_available > 0 && ram_needed > ram_available {
        fits = Fits::No;
        reasons.push(format!(
            "estimate: not enough available RAM: need ~{} MiB, have {} MiB. \
             Try a smaller --ctx (currently {ctx}) or a more quantized model",
            ram_needed / MIB,
            ram_available / MIB
        ));
    } else if ram_available == 0 {
        reasons.push("available RAM was not reported; RAM fit is unverified".to_string());
    } else {
        reasons.push(format!(
            "estimate: CPU-side need ~{} MiB, {} MiB available",
            ram_needed / MIB,
            ram_available / MIB
        ));
    }

    Plan {
        n_gpu_layers,
        ctx,
        threads,
        est_weights,
        est_kv,
        est_overhead,
        fits,
        reasons,
    }
}

fn total_nonzero(block_count: Option<u64>) -> bool {
    block_count.is_some_and(|total| total > 0)
}

/// Negative `--ngl` means "all layers". Returns `None` when the layer count is
/// unknown and the override is negative.
fn effective_gpu_layers(n_gpu_layers: i32, block_count: Option<u64>) -> Option<u64> {
    if n_gpu_layers < 0 {
        block_count
    } else {
        Some(n_gpu_layers as u64)
    }
}

/// Overhead = max(10% of weights, 512 MiB).
#[must_use]
pub fn overhead_for(weights: u64) -> u64 {
    weights.saturating_div(10).max(OVERHEAD_FLOOR)
}

/// KV bytes = 2 * block_count * ctx * head_count_kv * head_dim * 2 (f16).
///
/// `head_dim = embedding_length / head_count`. Returns `None` if any required
/// metadata is missing or zero, rather than guessing.
#[must_use]
pub fn kv_bytes(meta: &ModelMeta, ctx: u32) -> Option<u64> {
    let block_count = meta.block_count?;
    let embedding_length = meta.embedding_length?;
    let head_count = meta.head_count?;
    let head_count_kv = meta.head_count_kv?;
    if head_count == 0 || block_count == 0 {
        return None;
    }
    let head_dim = embedding_length / head_count;
    let ctx = u64::from(ctx);
    let mut bytes = 2u64;
    bytes = bytes.checked_mul(block_count)?;
    bytes = bytes.checked_mul(ctx)?;
    bytes = bytes.checked_mul(head_count_kv)?;
    bytes = bytes.checked_mul(head_dim)?;
    bytes = bytes.checked_mul(2)?;
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use swr_hw::{Confidence, CpuInfo, GpuBackend, GpuInfo};

    fn meta() -> ModelMeta {
        ModelMeta {
            architecture: Some("llama".into()),
            name: Some("test".into()),
            file_type: Some(2),
            context_length: Some(4096),
            block_count: Some(32),
            embedding_length: Some(4096),
            head_count: Some(32),
            head_count_kv: Some(8),
        }
    }

    fn hw(vram_free: u64, ram_available: u64) -> HwInfo {
        HwInfo {
            platform: "linux".into(),
            arch: "x86_64".into(),
            cpu: CpuInfo {
                model: "test cpu".into(),
                physical_cores: Some(8),
                logical_cores: 16,
                confidence: Confidence::High,
            },
            ram_total_bytes: 32 * 1024 * MIB,
            ram_available_bytes: ram_available,
            gpus: if vram_free == 0 {
                vec![]
            } else {
                vec![GpuInfo {
                    name: "test gpu".into(),
                    backend: GpuBackend::Cuda,
                    vram_total_bytes: Some(vram_free),
                    vram_free_bytes: Some(vram_free),
                    driver: Some("1".into()),
                    confidence: Confidence::High,
                }]
            },
            notes: vec![],
        }
    }

    #[test]
    fn kv_formula_matches_the_spec() {
        // 2 * 32 * 4096 * 8 * 128 * 2 = 512 MiB
        let bytes = kv_bytes(&meta(), 4096).expect("known shape");
        assert_eq!(bytes, 512 * MIB);
    }

    #[test]
    fn overhead_is_max_of_ten_percent_and_512_mib() {
        assert_eq!(overhead_for(1024 * MIB), OVERHEAD_FLOOR);
        assert_eq!(overhead_for(8 * 1024 * MIB), 819 * MIB + (2 * MIB) / 10);
        assert_eq!(overhead_for(0), OVERHEAD_FLOOR);
    }

    #[test]
    fn full_offload_when_vram_is_plentiful() {
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &hw(24 * 1024 * MIB, 16 * 1024 * MIB),
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::Full);
        assert_eq!(p.n_gpu_layers, 32);
        assert_eq!(p.threads, 8);
        assert!(p.reasons.iter().any(|r| r.contains("estimate")));
    }

    #[test]
    fn partial_offload_when_vram_is_tight() {
        // Reserve 512 MiB KV + 512 MiB overhead = 1 GiB; 2 GiB free leaves
        // ~1 GiB for layers; each of 32 layers is ~128 MiB.
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &hw(2 * 1024 * MIB, 16 * 1024 * MIB),
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::Partial);
        assert!(
            p.n_gpu_layers > 0 && p.n_gpu_layers < 32,
            "ngl={}",
            p.n_gpu_layers
        );
    }

    #[test]
    fn cpu_only_without_a_gpu() {
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &hw(0, 16 * 1024 * MIB),
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::CpuOnly);
        assert_eq!(p.n_gpu_layers, 0);
    }

    #[test]
    fn nothing_fits_when_ram_is_tiny() {
        let p = plan(
            &meta(),
            8 * 1024 * MIB,
            &hw(0, 256 * MIB),
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::No);
        assert!(p
            .reasons
            .iter()
            .any(|r| r.contains("not enough available RAM")));
        assert!(p.reasons.iter().any(|r| r.contains("smaller --ctx")));
    }

    #[test]
    fn missing_metadata_is_cpu_only_and_not_guessed() {
        let missing = ModelMeta {
            architecture: Some("llama".into()),
            ..ModelMeta::default()
        };
        let p = plan(
            &missing,
            4 * 1024 * MIB,
            &hw(24 * 1024 * MIB, 16 * 1024 * MIB),
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::CpuOnly);
        assert_eq!(p.n_gpu_layers, 0);
        assert_eq!(p.est_kv, 0);
        assert!(p
            .reasons
            .iter()
            .any(|r| r.contains("missing GGUF metadata")));
    }

    #[test]
    fn overrides_always_win() {
        let overrides = Overrides {
            n_gpu_layers: Some(7),
            ctx: Some(512),
            threads: Some(2),
        };
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &hw(24 * 1024 * MIB, 16 * 1024 * MIB),
            4096,
            &overrides,
        );
        assert_eq!(p.n_gpu_layers, 7);
        assert_eq!(p.ctx, 512);
        assert_eq!(p.threads, 2);
        assert_eq!(p.fits, Fits::Partial);
        // KV is recomputed with the overridden context.
        assert_eq!(p.est_kv, 512 * MIB / 8);
    }

    #[test]
    fn negative_ngl_means_all_layers() {
        let overrides = Overrides {
            n_gpu_layers: Some(-1),
            ..Overrides::default()
        };
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &hw(24 * 1024 * MIB, 16 * 1024 * MIB),
            4096,
            &overrides,
        );
        assert_eq!(p.n_gpu_layers, -1);
        assert_eq!(p.fits, Fits::Full);
    }

    #[test]
    fn threads_fall_back_to_logical_cores() {
        let mut machine = hw(0, 16 * 1024 * MIB);
        machine.cpu.physical_cores = None;
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &machine,
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.threads, 16);
    }

    #[test]
    fn unknown_confidence_gpu_does_not_count_as_vram() {
        let mut machine = hw(0, 16 * 1024 * MIB);
        machine.gpus = vec![GpuInfo {
            name: "mystery".into(),
            backend: GpuBackend::Unknown,
            vram_total_bytes: Some(8 * 1024 * MIB),
            vram_free_bytes: Some(8 * 1024 * MIB),
            driver: None,
            confidence: Confidence::Unknown,
        }];
        let p = plan(
            &meta(),
            4 * 1024 * MIB,
            &machine,
            4096,
            &Overrides::default(),
        );
        assert_eq!(p.fits, Fits::CpuOnly);
    }
}
