//! `chat` command: one-shot, batch, or interactive terminal chat.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result};
use swr_core::{
    Backend, CancelToken, ChatMessage, GenerateRequest, LoadRequest, Role, SamplingParams,
    TokenSink,
};
use swr_planner::{Fits, Overrides};
use swr_registry::Registry;

use crate::cli::ChatArgs;
use crate::commands::resolve_plan;

pub fn run(args: ChatArgs) -> Result<()> {
    let registry = Registry::open_default()?;
    let hw = swr_hw::detect();
    let overrides = Overrides {
        n_gpu_layers: args.ngl,
        ctx: args.ctx,
        threads: args.threads,
    };
    let planned = resolve_plan(
        &registry,
        &args.name,
        &hw,
        &overrides,
        swr_core::config::DEFAULT_CTX,
    )
    .with_context(|| format!("could not plan model '{}'", args.name))?;

    if planned.fits == Fits::No {
        anyhow::bail!(
            "model '{}' does not fit (estimate): {}",
            args.name,
            planned.reasons.join("; ")
        );
    }
    for line in planned.summary_lines() {
        eprintln!("{line}");
    }

    let entry = registry.inspect(&args.name)?;
    let backend: Box<dyn Backend> = if args.fake {
        eprintln!("using the fake backend (no model is loaded)");
        Box::new(swr_backend_fake::FakeBackend::new())
    } else {
        Box::new(
            swr_backend_llamacpp::LlamaCppBackend::with_default_worker()
                .context("could not start swatantra-worker")?,
        )
    };

    backend.load(LoadRequest {
        path: entry.path.clone(),
        n_gpu_layers: planned.n_gpu_layers,
        ctx: planned.ctx,
        threads: planned.threads,
    })?;

    let mut sampling = SamplingParams::default();
    if let Some(temperature) = args.temperature {
        sampling.temperature = temperature;
    }
    if let Some(top_p) = args.top_p {
        sampling.top_p = top_p;
    }
    if let Some(max_tokens) = args.max_tokens {
        sampling.max_tokens = max_tokens;
    }
    sampling.seed = args.seed;
    sampling.validate()?;

    let session = Session {
        backend: &*backend,
        sampling,
        system: None,
    };

    if let Some(prompt) = args.prompt {
        let mut sink = StdoutSink;
        session.single_turn(&prompt, &mut sink)?;
        println!();
        return Ok(());
    }

    if args.batch {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line?;
            let prompt = line.trim();
            if prompt.is_empty() {
                continue;
            }
            let mut sink = StdoutSink;
            session.single_turn(prompt, &mut sink)?;
            println!();
        }
        return Ok(());
    }

    interactive(&session)
}

struct Session<'a> {
    backend: &'a dyn Backend,
    sampling: SamplingParams,
    system: Option<String>,
}

impl Session<'_> {
    fn single_turn(&self, prompt: &str, sink: &mut dyn TokenSink) -> Result<String> {
        let mut messages = Vec::new();
        if let Some(system) = &self.system {
            messages.push(ChatMessage {
                role: Role::System,
                content: system.clone(),
            });
        }
        messages.push(ChatMessage {
            role: Role::User,
            content: prompt.to_string(),
        });
        self.generate(messages, sink)
    }

    fn generate(&self, messages: Vec<ChatMessage>, sink: &mut dyn TokenSink) -> Result<String> {
        let request = GenerateRequest {
            id: next_id(),
            prompt: None,
            messages: Some(messages),
            sampling: self.sampling.clone(),
        };
        let cancel = CancelToken::new();
        install_interrupt(cancel.clone());
        let result = self.backend.generate(request, sink, &cancel);
        clear_interrupt();
        let result = result?;
        Ok(result.text)
    }
}

fn interactive(session: &Session<'_>) -> Result<()> {
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(system) = &session.system {
        history.push(ChatMessage {
            role: Role::System,
            content: system.clone(),
        });
    }

    let stdin = std::io::stdin();
    println!("type a message, or 'exit' to quit");
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if prompt == "exit" || prompt == "quit" {
            break;
        }

        history.push(ChatMessage {
            role: Role::User,
            content: prompt.to_string(),
        });
        let mut sink = StdoutSink;
        match session.generate(history.clone(), &mut sink) {
            Ok(text) => {
                println!();
                history.push(ChatMessage {
                    role: Role::Assistant,
                    content: text,
                });
            }
            Err(error) => {
                println!();
                eprintln!("error: {error}");
                // Drop the unanswered turn so history stays valid.
                history.pop();
            }
        }
    }
    Ok(())
}

/// Writes tokens straight to stdout and flushes, so output appears live.
#[derive(Default)]
struct StdoutSink;

impl TokenSink for StdoutSink {
    fn on_token(&mut self, text: &str) {
        print!("{text}");
        let _ = std::io::stdout().flush();
    }
}

static GENERATING: AtomicBool = AtomicBool::new(false);
static CURRENT_CANCEL: std::sync::Mutex<Option<CancelToken>> = std::sync::Mutex::new(None);
static HANDLER_INSTALLED: std::sync::Once = std::sync::Once::new();

fn install_interrupt(cancel: CancelToken) {
    GENERATING.store(true, Ordering::SeqCst);
    if let Ok(mut current) = CURRENT_CANCEL.lock() {
        *current = Some(cancel);
    }
    // Install the handler exactly once; it cancels whatever token is current.
    HANDLER_INSTALLED.call_once(|| {
        let _ = ctrlc::set_handler(|| {
            if GENERATING.load(Ordering::SeqCst) {
                if let Ok(current) = CURRENT_CANCEL.lock() {
                    if let Some(cancel) = current.as_ref() {
                        cancel.cancel();
                    }
                }
            } else {
                eprintln!("\ninterrupted");
                std::process::exit(130);
            }
        });
    });
}

fn clear_interrupt() {
    GENERATING.store(false, Ordering::SeqCst);
    if let Ok(mut current) = CURRENT_CANCEL.lock() {
        *current = None;
    }
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_id() -> String {
    let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("cli-{counter}")
}
