//! Best-effort GPU discovery for vendors without a query tool.
//!
//! `lspci` output is not a stable API, so this parser only extracts a display
//! device name and marks it `unknown`. It is used to say "a GPU exists but the
//! runtime cannot use it", never to plan an offload.

use crate::types::{Confidence, GpuBackend, GpuInfo};

/// Parse `lspci` output, keeping VGA/3D/display controllers.
#[must_use]
pub fn parse_lspci(output: &str) -> Vec<GpuInfo> {
    output.lines().filter_map(parse_line).collect()
}

fn parse_line(line: &str) -> Option<GpuInfo> {
    let lower = line.to_ascii_lowercase();
    if !(lower.contains("vga compatible controller")
        || lower.contains("3d controller")
        || lower.contains("display controller"))
    {
        return None;
    }

    // Typical line: "01:00.0 VGA compatible controller: NVIDIA Corporation GA102 [GeForce RTX 3090] (rev a1)"
    let name = line
        .split_once(':')
        .map(|(_, rest)| rest.trim())
        .unwrap_or_else(|| line.trim());

    Some(GpuInfo {
        name: name.to_owned(),
        backend: GpuBackend::Unknown,
        vram_total_bytes: None,
        vram_free_bytes: None,
        driver: None,
        confidence: Confidence::Low,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_display_controllers() {
        let output = "\
00:00.0 Host bridge: Intel Corporation Device 1234
00:02.0 VGA compatible controller: Intel Corporation Raptor Lake-P [Iris Xe Graphics] (rev 04)
01:00.0 3D controller: NVIDIA Corporation GA102 [GeForce RTX 3090] (rev a1)
";
        let gpus = parse_lspci(output);
        assert_eq!(gpus.len(), 2);
        assert!(gpus[0].name.contains("Iris Xe"));
        assert!(gpus[1].name.contains("RTX 3090"));
        assert_eq!(gpus[0].backend, GpuBackend::Unknown);
        assert_eq!(gpus[0].confidence, Confidence::Low);
    }

    #[test]
    fn ignores_non_display_devices() {
        let output = "00:1f.3 Audio device: Intel Corporation Raptor Lake\n";
        assert!(parse_lspci(output).is_empty());
    }
}
