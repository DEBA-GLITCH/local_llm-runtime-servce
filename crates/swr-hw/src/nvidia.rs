//! Parse `nvidia-smi` output.
//!
//! The command used by [`crate::detect`] is:
//!
//! ```text
//! nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version \
//!            --format=csv,noheader,nounits
//! ```

use crate::types::{Confidence, GpuBackend, GpuInfo};

/// Parse one GPU per line. Lines that do not have at least a name are skipped.
/// Memory fields are MiB and are converted to bytes.
#[must_use]
pub fn parse_nvidia_smi(output: &str) -> Vec<GpuInfo> {
    output.lines().filter_map(parse_line).collect::<Vec<_>>()
}

fn parse_line(line: &str) -> Option<GpuInfo> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }

    // The query asks for exactly four fields: name, total, free, driver. A
    // line without all four is not an nvidia-smi row (for example, an error
    // message), so skip it instead of inventing a GPU.
    let fields: Vec<&str> = line.splitn(4, ',').collect();
    if fields.len() < 4 {
        return None;
    }
    let name = fields[0].trim();
    if name.is_empty() {
        return None;
    }

    let vram_total_bytes = parse_mib(fields[1]);
    let vram_free_bytes = parse_mib(fields[2]);
    let driver = Some(fields[3].trim())
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("[N/A]"))
        .map(str::to_owned);

    let confidence = if vram_total_bytes.is_some() && vram_free_bytes.is_some() {
        Confidence::High
    } else {
        Confidence::Medium
    };

    Some(GpuInfo {
        name: name.to_owned(),
        backend: GpuBackend::Cuda,
        vram_total_bytes,
        vram_free_bytes,
        driver,
        confidence,
    })
}

fn parse_mib(value: &str) -> Option<u64> {
    let value = value.trim();
    if value.is_empty()
        || value.eq_ignore_ascii_case("[N/A]")
        || value.eq_ignore_ascii_case("not supported")
    {
        return None;
    }
    let mib: u64 = value.parse().ok()?;
    mib.checked_mul(1024 * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_one_gpu() {
        let output = "NVIDIA GeForce RTX 4090, 24564, 23000, 550.54.14\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vram_total_bytes, Some(24564 * 1024 * 1024));
        assert_eq!(gpus[0].vram_free_bytes, Some(23000 * 1024 * 1024));
        assert_eq!(gpus[0].driver.as_deref(), Some("550.54.14"));
        assert_eq!(gpus[0].backend, GpuBackend::Cuda);
        assert_eq!(gpus[0].confidence, Confidence::High);
    }

    #[test]
    fn parses_two_gpus_and_skips_blank_lines() {
        let output =
            "\nNVIDIA A100, 40960, 40000, 535.104.05\nNVIDIA T4, 15360, 15000, 535.104.05\n\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[1].name, "NVIDIA T4");
    }

    #[test]
    fn missing_memory_fields_are_none_and_confidence_is_medium() {
        let output = "NVIDIA H100, [N/A], [N/A], 550.54.14\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vram_total_bytes, None);
        assert_eq!(gpus[0].vram_free_bytes, None);
        assert_eq!(gpus[0].confidence, Confidence::Medium);
    }

    #[test]
    fn malformed_lines_are_skipped() {
        let output = "not a gpu line at all\n,\n\nNVIDIA RTX 3060, 12288, 12000, 550.54.14\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA RTX 3060");
    }

    #[test]
    fn empty_output_is_empty() {
        assert!(parse_nvidia_smi("").is_empty());
        assert!(parse_nvidia_smi("\n\n").is_empty());
    }

    #[test]
    fn driver_na_is_none() {
        let output = "NVIDIA L4, 23034, 22000, [N/A]\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus[0].driver, None);
    }

    #[test]
    fn name_with_spaces_and_commas_keeps_first_three_commas_as_separators() {
        // splitn(4, ',') keeps the rest in the driver field; the common case is
        // a name without commas, which this asserts stays intact.
        let output = "NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 16000, 551.23\n";
        let gpus = parse_nvidia_smi(output);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4070 Ti SUPER");
    }
}
