//! Spawn and supervise `swatantra-worker`.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use swr_core::{
    Backend, CancelToken, ErrorKind, GenerateRequest, GenerationResult, LoadRequest, ModelInfo,
    Result, SwatantraError, TokenSink, WorkerEvent, WorkerRequest, PROTOCOL_VERSION,
};

/// How to launch the worker and how patient to be.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub startup_timeout: Duration,
    pub load_timeout: Duration,
    pub unload_timeout: Duration,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            program: resolve_worker_program(),
            args: Vec::new(),
            startup_timeout: Duration::from_secs(20),
            load_timeout: Duration::from_secs(600),
            unload_timeout: Duration::from_secs(5),
        }
    }
}

/// Find the worker next to the current executable, then fall back to `PATH`.
#[must_use]
pub fn resolve_worker_program() -> PathBuf {
    if let Some(program) = std::env::var_os("SWATANTRA_WORKER") {
        if !program.is_empty() {
            return PathBuf::from(program);
        }
    }
    if let Ok(executable) = std::env::current_exe() {
        if let Some(directory) = executable.parent() {
            let sibling = directory.join("swatantra-worker");
            if sibling.exists() {
                return sibling;
            }
        }
    }
    PathBuf::from("swatantra-worker")
}

/// A supervised worker process.
pub struct WorkerHandle {
    config: WorkerConfig,
    stdin: Mutex<Option<ChildStdin>>,
    child: Mutex<Option<Child>>,
    events: Mutex<Option<Receiver<WorkerEvent>>>,
    info: Mutex<Option<ModelInfo>>,
    last_load: Mutex<Option<LoadRequest>>,
    generation: Mutex<()>,
    alive: AtomicBool,
}

impl WorkerHandle {
    /// Spawn a worker and wait for its handshake.
    pub fn new(config: WorkerConfig) -> Result<Self> {
        let handle = Self {
            config,
            stdin: Mutex::new(None),
            child: Mutex::new(None),
            events: Mutex::new(None),
            info: Mutex::new(None),
            last_load: Mutex::new(None),
            generation: Mutex::new(()),
            alive: AtomicBool::new(false),
        };
        handle.spawn_process()?;
        Ok(handle)
    }

    /// Spawn with the default command.
    pub fn with_default_command() -> Result<Self> {
        Self::new(WorkerConfig::default())
    }

    /// Load a model, replacing any current one.
    pub fn load(&self, request: LoadRequest) -> Result<ModelInfo> {
        let _generation = lock(&self.generation)?;
        self.ensure_ready(false)?;
        let info = self.send_load_and_wait(&request)?;
        *lock(&self.last_load)? = Some(request);
        *lock(&self.info)? = Some(info.clone());
        Ok(info)
    }

    /// Ask the worker to exit, killing it if it does not within the timeout.
    pub fn unload(&self) -> Result<()> {
        let _generation = lock(&self.generation)?;
        if self.alive.load(Ordering::SeqCst) {
            let _ = self.send(&WorkerRequest::Unload);
            self.wait_for_exit(self.config.unload_timeout);
        }
        *lock(&self.info)? = None;
        Ok(())
    }

    /// Ask the worker to exit and clear the remembered load request.
    pub fn shutdown(&self) -> Result<()> {
        let _generation = lock(&self.generation)?;
        if self.alive.load(Ordering::SeqCst) {
            let _ = self.send(&WorkerRequest::Shutdown);
            self.wait_for_exit(self.config.unload_timeout);
        }
        self.alive.store(false, Ordering::SeqCst);
        *lock(&self.info)? = None;
        *lock(&self.last_load)? = None;
        Ok(())
    }

    /// Currently loaded model, if the worker is alive and has one.
    #[must_use]
    pub fn model_info(&self) -> Option<ModelInfo> {
        lock(&self.info).ok().and_then(|info| info.clone())
    }

    /// The worker process id, if it is running. Useful for diagnostics and for
    /// tests that need to simulate a crash.
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        lock(&self.child)
            .ok()
            .and_then(|child| child.as_ref().map(std::process::Child::id))
    }

    /// Send `Cancel` for `id` without waiting for the generation lock.
    pub fn cancel(&self, id: &str) -> Result<()> {
        self.send(&WorkerRequest::Cancel { id: id.to_string() })
    }

    /// Generate, forwarding tokens to `sink`.
    pub fn generate(
        &self,
        request: GenerateRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancelToken,
    ) -> Result<GenerationResult> {
        let _generation = lock(&self.generation)?;
        self.ensure_ready(true)?;

        let events = lock(&self.events)?;
        let receiver = events
            .as_ref()
            .ok_or_else(|| SwatantraError::Protocol("worker event channel missing".into()))?;

        self.send(&WorkerRequest::Generate {
            id: request.id.clone(),
            prompt: request.prompt.clone(),
            messages: request.messages.clone(),
            sampling: request.sampling.clone(),
        })?;

        let mut text = String::new();
        let mut cancel_sent = false;
        loop {
            if cancel.is_cancelled() && !cancel_sent {
                let _ = self.send(&WorkerRequest::Cancel {
                    id: request.id.clone(),
                });
                cancel_sent = true;
            }

            match receiver.recv_timeout(Duration::from_millis(50)) {
                Ok(WorkerEvent::Token { id, text: piece }) if id == request.id => {
                    text.push_str(&piece);
                    sink.on_token(&piece);
                }
                Ok(WorkerEvent::Done {
                    id,
                    finish_reason,
                    usage,
                    timings,
                }) if id == request.id => {
                    return Ok(GenerationResult {
                        id,
                        text,
                        finish_reason,
                        usage,
                        timings,
                    });
                }
                Ok(WorkerEvent::Error { id, message, .. }) => {
                    if id.as_deref().is_none_or(|error_id| error_id == request.id) {
                        return Err(SwatantraError::Backend(message));
                    }
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.alive.store(false, Ordering::SeqCst);
                    *lock(&self.info)? = None;
                    return Err(SwatantraError::Protocol(
                        "worker died during generation".into(),
                    ));
                }
            }
        }
    }

    fn spawn_process(&self) -> Result<()> {
        let (child, stdin, receiver) = spawn_process(&self.config)?;
        *lock(&self.child)? = Some(child);
        *lock(&self.stdin)? = Some(stdin);
        *lock(&self.events)? = Some(receiver);
        self.alive.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn ensure_ready(&self, reload: bool) -> Result<()> {
        if self.is_alive() {
            return Ok(());
        }

        self.alive.store(false, Ordering::SeqCst);
        if let Some(mut child) = lock(&self.child)?.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        *lock(&self.stdin)? = None;
        *lock(&self.events)? = None;
        *lock(&self.info)? = None;

        self.spawn_process()?;

        if reload {
            if let Some(load) = lock(&self.last_load)?.clone() {
                let info = self.send_load_and_wait(&load)?;
                *lock(&self.info)? = Some(info);
            }
        }
        Ok(())
    }

    fn is_alive(&self) -> bool {
        if !self.alive.load(Ordering::SeqCst) {
            return false;
        }
        match lock(&self.child) {
            Ok(mut child) => match child.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(None)),
                None => false,
            },
            Err(_) => false,
        }
    }

    fn send(&self, request: &WorkerRequest) -> Result<()> {
        let mut guard = lock(&self.stdin)?;
        let stdin = guard
            .as_mut()
            .ok_or_else(|| SwatantraError::Protocol("worker stdin is closed".into()))?;
        let line = serde_json::to_string(request).map_err(|error| {
            SwatantraError::Protocol(format!("could not encode request: {error}"))
        })?;
        stdin.write_all(line.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        Ok(())
    }

    fn send_load_and_wait(&self, request: &LoadRequest) -> Result<ModelInfo> {
        self.send(&WorkerRequest::Load {
            path: request.path.clone(),
            n_gpu_layers: request.n_gpu_layers,
            ctx: request.ctx,
            threads: request.threads,
        })?;

        let events = lock(&self.events)?;
        let receiver = events
            .as_ref()
            .ok_or_else(|| SwatantraError::Protocol("worker event channel missing".into()))?;
        let deadline = Instant::now() + self.config.load_timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(SwatantraError::Timeout("worker load timed out".into()));
            }
            match receiver.recv_timeout(remaining.min(Duration::from_millis(200))) {
                Ok(WorkerEvent::Loaded { info }) => return Ok(info),
                Ok(WorkerEvent::Error { message, .. }) => {
                    return Err(SwatantraError::Backend(message))
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.alive.store(false, Ordering::SeqCst);
                    return Err(SwatantraError::Protocol("worker died during load".into()));
                }
            }
        }
    }

    fn wait_for_exit(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            let exited = match lock(&self.child) {
                Ok(mut child) => match child.as_mut() {
                    Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                    None => true,
                },
                Err(_) => true,
            };
            if exited {
                self.alive.store(false, Ordering::SeqCst);
                return;
            }
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        if let Ok(mut child) = lock(&self.child) {
            if let Some(mut child) = child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        self.alive.store(false, Ordering::SeqCst);
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        if let Ok(mut child) = self.child.lock() {
            if let Some(mut child) = child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    mutex
        .lock()
        .map_err(|_| SwatantraError::Internal("worker lock poisoned".into()))
}

fn spawn_process(config: &WorkerConfig) -> Result<(Child, ChildStdin, Receiver<WorkerEvent>)> {
    let mut child = Command::new(&config.program)
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            SwatantraError::Backend(format!(
                "could not spawn worker {:?}: {error}; set SWATANTRA_WORKER to the worker path",
                config.program
            ))
        })?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| SwatantraError::Protocol("worker stdin was not piped".into()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| SwatantraError::Protocol("worker stdout was not piped".into()))?;
    if let Some(stderr) = child.stderr.take() {
        thread::spawn(move || {
            for line in BufReader::new(stderr)
                .lines()
                .map_while(std::result::Result::ok)
            {
                tracing::debug!(target: "swatantra_worker", "{line}");
            }
        });
    }

    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let line = match line {
                Ok(line) => line,
                Err(_) => break,
            };
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<WorkerEvent>(&line) {
                Ok(event) => {
                    if sender.send(event).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.send(WorkerEvent::Error {
                        id: None,
                        kind: ErrorKind::Protocol,
                        message: format!("invalid worker event: {error}: {line}"),
                    });
                    break;
                }
            }
        }
    });

    match receiver.recv_timeout(config.startup_timeout) {
        Ok(WorkerEvent::Ready { protocol_version }) if protocol_version == PROTOCOL_VERSION => {
            Ok((child, stdin, receiver))
        }
        Ok(WorkerEvent::Ready { protocol_version }) => {
            kill(&mut child);
            Err(SwatantraError::Protocol(format!(
                "worker protocol_version {protocol_version} does not match parent {PROTOCOL_VERSION}"
            )))
        }
        Ok(WorkerEvent::Error { message, .. }) => {
            kill(&mut child);
            Err(SwatantraError::Backend(message))
        }
        Ok(other) => {
            kill(&mut child);
            Err(SwatantraError::Protocol(format!(
                "expected ready handshake, got {other:?}"
            )))
        }
        Err(RecvTimeoutError::Timeout) => {
            kill(&mut child);
            Err(SwatantraError::Timeout(
                "worker did not send its ready handshake".into(),
            ))
        }
        Err(RecvTimeoutError::Disconnected) => {
            kill(&mut child);
            Err(SwatantraError::Protocol(
                "worker exited before its ready handshake".into(),
            ))
        }
    }
}

fn kill(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// The [`Backend`] implementation used by the CLI and server.
pub struct LlamaCppBackend {
    handle: WorkerHandle,
}

impl LlamaCppBackend {
    /// Spawn a worker with `config`.
    pub fn new(config: WorkerConfig) -> Result<Self> {
        Ok(Self {
            handle: WorkerHandle::new(config)?,
        })
    }

    /// Spawn the worker next to the current executable.
    pub fn with_default_worker() -> Result<Self> {
        Self::new(WorkerConfig::default())
    }

    #[must_use]
    pub fn handle(&self) -> &WorkerHandle {
        &self.handle
    }
}

impl Backend for LlamaCppBackend {
    fn load(&self, request: LoadRequest) -> Result<ModelInfo> {
        self.handle.load(request)
    }

    fn unload(&self) -> Result<()> {
        self.handle.unload()
    }

    fn model_info(&self) -> Option<ModelInfo> {
        self.handle.model_info()
    }

    fn generate(
        &self,
        request: GenerateRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancelToken,
    ) -> Result<GenerationResult> {
        self.handle.generate(request, sink, cancel)
    }
}
