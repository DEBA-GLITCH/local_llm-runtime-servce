//! `detect`, `model`, and `plan` commands.

use anyhow::{Context, Result};
use swr_hw::{detect as detect_hw, HwInfo};
use swr_planner::{plan as make_plan, Fits, Overrides, Plan};
use swr_registry::Registry;

use crate::cli::{DetectArgs, ModelArgs, ModelCommand, PlanArgs};

pub fn detect(args: DetectArgs) -> Result<()> {
    let info = detect_hw();
    if args.json {
        println!("{}", serde_json::to_string_pretty(&info)?);
        return Ok(());
    }

    println!("platform: {} ({})", info.platform, info.arch);
    println!(
        "cpu: {} ({} physical / {} logical)",
        info.cpu.model,
        info.cpu
            .physical_cores
            .map_or_else(|| "?".to_string(), |cores| cores.to_string()),
        info.cpu.logical_cores
    );
    println!(
        "ram: {:.1} GiB total, {:.1} GiB available",
        gib(info.ram_total_bytes),
        gib(info.ram_available_bytes)
    );
    if info.gpus.is_empty() {
        println!("gpu: none detected");
    } else {
        for gpu in &info.gpus {
            println!(
                "gpu: {} [{:?}, {:?}] vram {:.1} GiB free / {:.1} GiB total",
                gpu.name,
                gpu.backend,
                gpu.confidence,
                gpu.vram_free_bytes.map_or(0.0, gib),
                gpu.vram_total_bytes.map_or(0.0, gib),
            );
        }
    }
    for note in &info.notes {
        println!("note: {note}");
    }
    Ok(())
}

pub fn model(args: ModelArgs) -> Result<()> {
    match args.command {
        ModelCommand::Add(add) => {
            let mut registry = Registry::open_default()?;
            let entry = registry
                .add(&add.path, add.name.as_deref(), add.copy, add.hash)
                .with_context(|| format!("could not add {:?}", add.path))?;
            println!(
                "added '{}' ({} bytes, {}{})",
                entry.name,
                entry.size,
                entry.metadata.block_count.map_or_else(
                    || "unknown layers".to_string(),
                    |blocks| format!("{blocks} layers")
                ),
                if entry.copied { ", copied" } else { "" }
            );
            Ok(())
        }
        ModelCommand::AddOllama(add) => {
            let stores = match &add.store {
                Some(store) => vec![store.clone()],
                None => swr_registry::ollama::default_stores(),
            };
            let resolved = swr_registry::ollama::resolve_in(&stores, &add.model)
                .with_context(|| format!("could not resolve Ollama model '{}'", add.model))?;

            let default_name = ollama_default_name(&resolved.reference);
            let name = add.name.as_deref().unwrap_or(&default_name);
            let copy_file_name = format!("{}.gguf", swr_registry::slugify(name));

            let mut registry = Registry::open_default()?;
            let entry = registry
                .add_with_file_name(
                    &resolved.path,
                    Some(name),
                    add.copy,
                    add.hash,
                    Some(&copy_file_name),
                )
                .with_context(|| format!("could not add {:?}", resolved.path))?;
            println!(
                "added '{}' from ollama {} ({} bytes, {}{})",
                entry.name,
                resolved.reference,
                entry.size,
                entry.metadata.block_count.map_or_else(
                    || "unknown layers".to_string(),
                    |blocks| format!("{blocks} layers")
                ),
                if entry.copied { ", copied" } else { "" }
            );
            Ok(())
        }
        ModelCommand::List(list) => {
            let registry = Registry::open_default()?;
            if list.json {
                println!("{}", serde_json::to_string_pretty(registry.data())?);
                return Ok(());
            }
            if registry.list().is_empty() {
                println!("no models registered in {}", registry.home().display());
                return Ok(());
            }
            for entry in registry.list() {
                println!(
                    "{:<24} {:>8.1} MiB  {}{}",
                    entry.name,
                    mib(entry.size),
                    entry.path.display(),
                    if entry.copied { "  (copied)" } else { "" }
                );
            }
            Ok(())
        }
        ModelCommand::Inspect(inspect) => {
            let registry = Registry::open_default()?;
            let entry = registry.inspect(&inspect.name)?;
            if inspect.json {
                println!("{}", serde_json::to_string_pretty(entry)?);
                return Ok(());
            }
            println!("name: {}", entry.name);
            println!("path: {}", entry.path.display());
            println!("size: {:.1} MiB ({} bytes)", mib(entry.size), entry.size);
            println!("copied: {}", entry.copied);
            println!(
                "sha256: {}",
                entry.sha256.as_deref().unwrap_or("(not computed)")
            );
            let meta = &entry.metadata;
            println!(
                "architecture: {}",
                meta.architecture.as_deref().unwrap_or("?")
            );
            println!("name (gguf): {}", meta.name.as_deref().unwrap_or("?"));
            println!(
                "context length: {}",
                meta.context_length
                    .map_or_else(|| "?".to_string(), |value| value.to_string())
            );
            println!(
                "layers: {}",
                meta.block_count
                    .map_or_else(|| "?".to_string(), |value| value.to_string())
            );
            println!(
                "embedding: {}",
                meta.embedding_length
                    .map_or_else(|| "?".to_string(), |value| value.to_string())
            );
            println!(
                "heads: {} (kv {})",
                meta.head_count
                    .map_or_else(|| "?".to_string(), |value| value.to_string()),
                meta.head_count_kv
                    .map_or_else(|| "?".to_string(), |value| value.to_string())
            );
            Ok(())
        }
        ModelCommand::Rm(rm) => {
            let mut registry = Registry::open_default()?;
            let removed = registry.remove(&rm.name)?;
            println!(
                "removed '{}'{}",
                removed.name,
                if removed.copied {
                    " and deleted the copied file"
                } else {
                    ""
                }
            );
            Ok(())
        }
    }
}

pub fn plan(args: PlanArgs) -> Result<()> {
    let registry = Registry::open_default()?;
    let entry = registry.inspect(&args.name)?;
    let hw = detect_hw();
    let overrides = Overrides {
        n_gpu_layers: args.ngl,
        ctx: args.ctx,
        threads: args.threads,
    };
    // Plan for the same default context `serve` and `chat` use, unless the
    // caller overrides it. The trained context length is shown for reference.
    let planned = make_plan(
        &entry.metadata,
        entry.size,
        &hw,
        swr_core::config::DEFAULT_CTX,
        &overrides,
    );

    if args.json {
        println!("{}", serde_json::to_string_pretty(&planned)?);
        return Ok(());
    }

    println!("model: {}", entry.name);
    if let Some(trained) = entry.metadata.context_length {
        println!("trained context: {trained} tokens");
    }
    for line in planned.summary_lines() {
        println!("{line}");
    }
    if planned.fits == Fits::No {
        anyhow::bail!("this model does not fit on this machine (estimate)");
    }
    Ok(())
}

/// Re-validate a registered model and estimate its plan.
pub fn resolve_plan(
    registry: &Registry,
    name: &str,
    hw: &HwInfo,
    overrides: &Overrides,
    default_ctx: u32,
) -> Result<Plan> {
    let entry = registry.inspect(name)?;
    registry.validate(name)?;
    Ok(make_plan(
        &entry.metadata,
        entry.size,
        hw,
        default_ctx,
        overrides,
    ))
}

/// `dolphin-mistral:latest` becomes `dolphin-mistral`; other tags are kept.
fn ollama_default_name(reference: &str) -> String {
    reference
        .strip_suffix(":latest")
        .unwrap_or(reference)
        .to_string()
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}
