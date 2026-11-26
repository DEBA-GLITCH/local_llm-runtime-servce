//! OpenAI-compatible HTTP surface.
//!
//! v0 serves one model at a time and one generation at a time. The queue is
//! bounded; a request that cannot even wait gets a 429. Streaming uses
//! server-sent events with `data: {json}\n\n` chunks and a final `data: [DONE]`.

pub mod error;
pub mod manager;
pub mod queue;
pub mod types;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{json, Value};
use swr_core::{
    Backend, CancelToken, Config, GenerateRequest, GenerationResult, SwatantraError, TokenSink,
};
use tokio::sync::mpsc;

pub use error::ApiError;
pub use manager::{ModelManager, ResolvedModel};
pub use queue::GenerationQueue;
pub use types::{
    ChatChunk, ChatRequest, ChatResponse, Choice, ChunkChoice, Delta, InMessage, ModelCard,
    ModelList, OutMessage, Stop,
};

/// Everything a handler needs.
#[derive(Clone)]
pub struct AppState {
    pub backend: Arc<dyn Backend>,
    pub manager: Arc<ModelManager>,
    pub queue: Arc<GenerationQueue>,
    pub config: Config,
}

impl AppState {
    #[must_use]
    pub fn new(backend: Arc<dyn Backend>, manager: Arc<ModelManager>, config: Config) -> Self {
        let queue = Arc::new(GenerationQueue::new(config.max_queue));
        Self {
            backend,
            manager,
            queue,
            config,
        }
    }
}

/// Build the router. Kept separate from [`serve`] so tests can use `oneshot`.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Bind and serve until the process is stopped.
pub async fn serve(state: AppState, address: std::net::SocketAddr) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(address).await?;
    serve_listener(state, listener).await
}

/// Serve on an already-bound listener. Binding first lets the caller report the
/// real address only after it succeeded.
pub async fn serve_listener(
    state: AppState,
    listener: tokio::net::TcpListener,
) -> std::io::Result<()> {
    let address = listener.local_addr()?;
    tracing::info!(%address, "swatantra server listening");
    axum::serve(listener, router(state)).await
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let model = state.backend.model_info().map(|info| info.name);
    Json(json!({
        "status": "ok",
        "model": model,
        "waiting": state.queue.waiting(),
    }))
}

async fn models(State(state): State<AppState>) -> Json<ModelList> {
    let created = now_secs();
    let mut data: Vec<ModelCard> = state
        .manager
        .entries()
        .iter()
        .map(|entry| ModelCard {
            id: entry.name.clone(),
            object: "model",
            created: entry.added_at,
            owned_by: "local",
        })
        .collect();

    if let Some(info) = state.backend.model_info() {
        if !data.iter().any(|card| card.id == info.name) {
            data.push(ModelCard {
                id: info.name,
                object: "model",
                created,
                owned_by: "local",
            });
        }
    }

    Json(ModelList {
        object: "list",
        data,
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let id = next_id();
    let model = request.model.clone();
    let stream = request.stream;
    let generate = request.into_generate(id.clone()).map_err(ApiError::from)?;
    let permit = state.queue.acquire().await.map_err(ApiError::from)?;

    if stream {
        Ok(stream_response(state, generate, model, id, permit).await)
    } else {
        Ok(non_stream_response(state, generate, model, id, permit).await)
    }
}

async fn non_stream_response(
    state: AppState,
    generate: GenerateRequest,
    model: String,
    id: String,
    permit: queue::QueuePermit,
) -> Response {
    let cancel = CancelToken::new();
    let mut guard = CancelOnDrop::new(cancel.clone());
    let backend = state.backend.clone();
    let manager = state.manager.clone();
    let response_model = model.clone();

    let joined = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        manager.ensure_loaded(&*backend, &model)?;
        let mut sink = NullSink;
        backend.generate(generate, &mut sink, &cancel)
    })
    .await;
    guard.disarm();

    match joined {
        Ok(Ok(done)) => Json(ChatResponse::from_result(
            id,
            response_model,
            now_secs(),
            done,
        ))
        .into_response(),
        Ok(Err(error)) => ApiError::from(error).into_response(),
        Err(join_error) => ApiError::new(
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            format!("generation task failed: {join_error}"),
        )
        .into_response(),
    }
}

async fn stream_response(
    state: AppState,
    generate: GenerateRequest,
    model: String,
    id: String,
    permit: queue::QueuePermit,
) -> Response {
    let cancel = CancelToken::new();
    let (sender, receiver) = mpsc::channel::<StreamItem>(64);
    let backend = state.backend.clone();
    let manager = state.manager.clone();
    let task_cancel = cancel.clone();
    let task_model = model.clone();

    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let result = (|| -> swr_core::Result<GenerationResult> {
            manager.ensure_loaded(&*backend, &task_model)?;
            let mut sink = ChannelSink {
                sender: sender.clone(),
            };
            backend.generate(generate, &mut sink, &task_cancel)
        })();
        let _ = sender.blocking_send(StreamItem::Finished(result));
    });

    let created = now_secs();
    let stream = async_stream::stream! {
        let _guard = CancelOnDrop::new(cancel);
        let mut receiver = receiver;
        let mut sent_role = false;

        while let Some(item) = receiver.recv().await {
            match item {
                StreamItem::Token(text) => {
                    if !sent_role {
                        sent_role = true;
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json_string(&ChatChunk::role(
                            id.clone(),
                            model.clone(),
                            created,
                        ))));
                    }
                    yield Ok::<_, std::convert::Infallible>(Event::default().data(json_string(&ChatChunk::token(
                        id.clone(),
                        model.clone(),
                        created,
                        text,
                    ))));
                }
                StreamItem::Finished(result) => {
                    if !sent_role {
                        yield Ok::<_, std::convert::Infallible>(Event::default().data(json_string(&ChatChunk::role(
                            id.clone(),
                            model.clone(),
                            created,
                        ))));
                    }
                    match result {
                        Ok(done) => {
                            yield Ok::<_, std::convert::Infallible>(Event::default().data(json_string(
                                &ChatChunk::final_chunk(
                                    id.clone(),
                                    model.clone(),
                                    created,
                                    done.finish_reason,
                                    done.usage,
                                ),
                            )));
                        }
                        Err(error) => {
                            let body = json!({
                                "error": {
                                    "message": error.to_string(),
                                    "type": "server_error",
                                }
                            });
                            yield Ok::<_, std::convert::Infallible>(Event::default().data(body.to_string()));
                        }
                    }
                    break;
                }
            }
        }

        yield Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]"));
    };

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

enum StreamItem {
    Token(String),
    Finished(swr_core::Result<GenerationResult>),
}

struct ChannelSink {
    sender: mpsc::Sender<StreamItem>,
}

impl TokenSink for ChannelSink {
    fn on_token(&mut self, text: &str) {
        // The receiver may be gone if the client disconnected; that is fine,
        // the cancel token will stop generation.
        let _ = self
            .sender
            .blocking_send(StreamItem::Token(text.to_string()));
    }
}

struct NullSink;

impl TokenSink for NullSink {
    fn on_token(&mut self, _text: &str) {}
}

/// Cancels generation if the handler or stream is dropped before completion.
struct CancelOnDrop {
    token: CancelToken,
    armed: bool,
}

impl CancelOnDrop {
    fn new(token: CancelToken) -> Self {
        Self { token, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel();
        }
    }
}

fn json_string<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|_| r#"{"error":{"message":"serialization failed"}}"#.to_string())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0)
}

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_id() -> String {
    let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{counter:08x}{:x}", now_nanos())
}

/// Convert a runtime error into an API error, for handlers that need it.
#[must_use]
pub fn api_error(error: SwatantraError) -> ApiError {
    ApiError::from(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_ids_are_unique() {
        let a = next_id();
        let b = next_id();
        assert_ne!(a, b);
        assert!(a.starts_with("chatcmpl-"));
    }
}
