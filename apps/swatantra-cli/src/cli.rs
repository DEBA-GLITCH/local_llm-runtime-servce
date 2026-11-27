//! Argument definitions.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

/// A local LLM runtime: import GGUF, plan offload, chat, and serve.
#[derive(Debug, Parser)]
#[command(name = "swatantra", version, about, long_about = None)]
pub struct Cli {
    /// Increase log verbosity (-v info, -vv debug, -vvv trace).
    #[arg(short, long, action = clap::ArgAction::Count, global = true)]
    pub verbose: u8,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Detect CPU, RAM, and GPU hardware.
    Detect(DetectArgs),
    /// Add, list, inspect, and remove models.
    Model(ModelArgs),
    /// Estimate a load plan for a model.
    Plan(PlanArgs),
    /// Chat with a model in the terminal.
    Chat(ChatArgs),
    /// Serve an OpenAI-compatible HTTP API.
    Serve(ServeArgs),
}

#[derive(Debug, Args)]
pub struct DetectArgs {
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ModelArgs {
    #[command(subcommand)]
    pub command: ModelCommand,
}

#[derive(Debug, Subcommand)]
pub enum ModelCommand {
    /// Register a GGUF file.
    Add(ModelAddArgs),
    /// Register a model that Ollama has already downloaded.
    AddOllama(ModelAddOllamaArgs),
    /// List registered models.
    List(ModelListArgs),
    /// Show one model's metadata.
    Inspect(ModelInspectArgs),
    /// Remove a model from the registry.
    Rm(ModelRmArgs),
}

#[derive(Debug, Args)]
pub struct ModelAddArgs {
    /// Path to a .gguf file.
    pub path: PathBuf,
    /// Name to register it under (default: the file stem).
    #[arg(long)]
    pub name: Option<String>,
    /// Copy the file into $SWATANTRA_HOME/models instead of referencing it.
    #[arg(long)]
    pub copy: bool,
    /// Compute a SHA-256 while adding (slower, but records the hash).
    #[arg(long)]
    pub hash: bool,
}

#[derive(Debug, Args)]
pub struct ModelAddOllamaArgs {
    /// Ollama model reference, e.g. `llama3.1:8b` or `qwen2.5:0.5b`.
    pub model: String,
    /// Name to register it under (default: derived from the reference).
    #[arg(long)]
    pub name: Option<String>,
    /// Copy the blob into $SWATANTRA_HOME/models instead of referencing it.
    #[arg(long)]
    pub copy: bool,
    /// Compute a SHA-256 while adding (slower, but records the hash).
    #[arg(long)]
    pub hash: bool,
    /// Ollama store to search instead of the default locations.
    #[arg(long)]
    pub store: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct ModelListArgs {
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ModelInspectArgs {
    /// Registered model name.
    pub name: String,
    /// Print JSON instead of a table.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ModelRmArgs {
    /// Registered model name.
    pub name: String,
}

#[derive(Debug, Args)]
pub struct PlanArgs {
    /// Registered model name.
    pub name: String,
    /// Context size to plan for.
    #[arg(long)]
    pub ctx: Option<u32>,
    /// Layers to offload to the GPU (negative means all).
    #[arg(long)]
    pub ngl: Option<i32>,
    /// CPU threads.
    #[arg(long)]
    pub threads: Option<u32>,
    /// Print JSON instead of text.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct ChatArgs {
    /// Registered model name.
    pub name: String,
    /// Run a single turn with this prompt, then exit.
    #[arg(short, long)]
    pub prompt: Option<String>,
    /// Read one prompt per line from stdin and answer each (batch mode).
    #[arg(long)]
    pub batch: bool,
    /// Context size to load with.
    #[arg(long)]
    pub ctx: Option<u32>,
    /// Layers to offload to the GPU (negative means all).
    #[arg(long)]
    pub ngl: Option<i32>,
    /// CPU threads.
    #[arg(long)]
    pub threads: Option<u32>,
    /// Maximum tokens to generate per turn.
    #[arg(long)]
    pub max_tokens: Option<u32>,
    /// Sampling temperature (0 means greedy).
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Nucleus sampling probability.
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Random seed for reproducible sampling.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Use the deterministic fake backend instead of llama.cpp.
    #[arg(long)]
    pub fake: bool,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Address to bind. Defaults to loopback only.
    #[arg(long, default_value = swr_core::config::DEFAULT_HOST)]
    pub host: String,
    /// Port to bind.
    #[arg(long, default_value_t = swr_core::config::DEFAULT_PORT)]
    pub port: u16,
    /// How many requests may wait behind the active generation before 429.
    #[arg(long, default_value_t = swr_core::config::DEFAULT_MAX_QUEUE)]
    pub max_queue: usize,
    /// Default context size when a request does not override it.
    #[arg(long, default_value_t = swr_core::config::DEFAULT_CTX)]
    pub ctx: u32,
    /// Use the deterministic fake backend instead of llama.cpp.
    #[arg(long)]
    pub fake: bool,
}
