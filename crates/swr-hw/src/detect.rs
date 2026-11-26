//! Environment probing. The parsers above are pure; this module runs commands.

use std::process::Command;

use sysinfo::System;

use crate::lspci::parse_lspci;
use crate::nvidia::parse_nvidia_smi;
use crate::types::{Confidence, CpuInfo, GpuBackend, GpuInfo, HwInfo};

/// Probe the machine. Never fails: missing tools become notes and lower
/// confidence, not errors.
#[must_use]
pub fn detect() -> HwInfo {
    let mut notes = Vec::new();

    let system = match System::new_all() {
        Ok(system) => Some(system),
        Err(error) => {
            notes.push(format!("sysinfo could not read CPU/RAM: {error}"));
            None
        }
    };

    let logical_cores = system
        .as_ref()
        .map_or(0, |system| u32::try_from(system.cpus().len()).unwrap_or(0));
    let model = system
        .as_ref()
        .and_then(|system| system.cpus().first())
        .map(|cpu| cpu.brand().trim().to_owned())
        .filter(|brand| !brand.is_empty())
        .unwrap_or_else(|| "unknown CPU".to_string());

    let physical_cores = System::physical_core_count()
        .ok()
        .and_then(|count| u32::try_from(count).ok());

    let cpu = CpuInfo {
        model,
        physical_cores,
        logical_cores,
        confidence: if logical_cores > 0 {
            Confidence::High
        } else {
            Confidence::Low
        },
    };

    let mut gpus = detect_nvidia(&mut notes);
    let is_apple_silicon = cfg!(target_os = "macos") && cfg!(target_arch = "aarch64");

    if is_apple_silicon {
        gpus.push(GpuInfo {
            name: "Apple Silicon (Metal)".into(),
            backend: GpuBackend::Metal,
            vram_total_bytes: None,
            vram_free_bytes: None,
            driver: None,
            confidence: Confidence::Assumed,
        });
        notes.push(
            "Metal is assumed on Apple Silicon; unified memory is not reported as VRAM".into(),
        );
    } else if gpus.is_empty() {
        // nvidia-smi missing or failed: ask lspci whether any display device
        // exists, so the CLI can say "GPU present, unsupported" instead of
        // "no GPU".
        let other = detect_lspci(&mut notes);
        if other.is_empty() {
            notes.push("no GPU detected; planning CPU-only".into());
        } else {
            notes.push(
                "a display device was found but no supported VRAM query succeeded; \
                 planning CPU-only"
                    .into(),
            );
        }
        gpus = other;
    }

    HwInfo {
        platform: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu,
        ram_total_bytes: system.as_ref().map_or(0, sysinfo::System::total_memory),
        ram_available_bytes: system.as_ref().map_or(0, sysinfo::System::available_memory),
        gpus,
        notes,
    }
}

fn detect_nvidia(notes: &mut Vec<String>) -> Vec<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    match output {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            let gpus = parse_nvidia_smi(&text);
            if gpus.is_empty() {
                notes.push("nvidia-smi ran but reported no GPUs".into());
            }
            gpus
        }
        Ok(output) => {
            notes.push(format!(
                "nvidia-smi exited with {}; NVIDIA VRAM unavailable",
                output.status
            ));
            Vec::new()
        }
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                notes.push(format!("nvidia-smi could not run: {error}"));
            }
            Vec::new()
        }
    }
}

fn detect_lspci(notes: &mut Vec<String>) -> Vec<GpuInfo> {
    match Command::new("lspci").output() {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(&output.stdout);
            parse_lspci(&text)
        }
        Ok(output) => {
            notes.push(format!("lspci exited with {}", output.status));
            Vec::new()
        }
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_never_panics_and_reports_platform() {
        let info = detect();
        assert!(!info.platform.is_empty());
        assert!(!info.arch.is_empty());
        assert!(info.cpu.logical_cores > 0, "this machine has cores");
        assert!(info.ram_total_bytes > 0, "this machine has RAM");
    }
}
