//! HTTP integration tests against the deterministic fake backend.
//!
//! These exercise the real router, the real queue, and the real auto-load path
//! (registry -> GGUF metadata -> planner). Only the model itself is fake.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use swr_backend_fake::{FakeBackend, FakeConfig};
use swr_core::{Backend, Config};
use swr_hw::{Confidence, CpuInfo, HwInfo};
use swr_registry::Registry;
use swr_server::{router, AppState, ModelManager};
use tempfile::TempDir;
use tower::ServiceExt;

struct Harness {
    app: axum::Router,
    backend: Arc<FakeBackend>,
    _dir: TempDir,
}

fn harness(token_delay_ms: u64, max_tokens: usize, max_queue: usize) -> Harness {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_path = dir.path().join("tiny.gguf");
    swr_gguf::test_support::write_synthetic_model(
        &model_path,
        &swr_gguf::ModelMeta {
            architecture: Some("llama".into()),
            name: Some("tiny".into()),
            file_type: Some(2),
            context_length: Some(2048),
            block_count: Some(16),
            embedding_length: Some(2048),
            head_count: Some(16),
            head_count_kv: Some(4),
        },
        2,
    )
    .expect("write synthetic model");

    let home = dir.path().join("home");
    let mut registry = Registry::open(&home).expect("open registry");
    registry
        .add(&model_path, Some("tiny"), false, false)
        .expect("add model");

    let hw = HwInfo {
        platform: "linux".into(),
        arch: "x86_64".into(),
        cpu: CpuInfo {
            model: "test cpu".into(),
            physical_cores: Some(4),
            logical_cores: 8,
            confidence: Confidence::High,
        },
        ram_total_bytes: 32 * 1024 * 1024 * 1024,
        ram_available_bytes: 24 * 1024 * 1024 * 1024,
        gpus: Vec::new(),
        notes: Vec::new(),
    };

    let config = Config {
        host: "127.0.0.1".into(),
        port: 0,
        max_queue,
        default_ctx: 2048,
    };

    let backend = Arc::new(FakeBackend::with_config(FakeConfig {
        token_delay: Duration::from_millis(token_delay_ms),
        max_tokens,
        model_name: "fake".into(),
    }));
    let dyn_backend: Arc<dyn Backend> = backend.clone();
    let manager = Arc::new(ModelManager::new(registry, hw, config.default_ctx));
    let app = router(AppState::new(dyn_backend, manager, config));

    Harness {
        app,
        backend,
        _dir: dir,
    }
}

fn chat_request(stream: bool) -> Request<Body> {
    let body = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        "max_tokens": 4,
        "seed": 7
    });
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request")
}

async fn wait_for_generation(backend: &FakeBackend) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while backend.generate_count() == 0 {
        assert!(Instant::now() < deadline, "generation never started");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn non_streaming_completion_has_openai_shape_and_auto_loads() {
    let harness = harness(1, 8, 8);
    let response = harness
        .app
        .clone()
        .oneshot(chat_request(false))
        .await
        .expect("response");

    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let value: Value = serde_json::from_slice(&bytes).expect("json");

    assert_eq!(value["object"], "chat.completion");
    assert_eq!(value["choices"][0]["index"], 0);
    assert_eq!(value["choices"][0]["message"]["role"], "assistant");
    assert_eq!(value["choices"][0]["finish_reason"], "length");
    let content = value["choices"][0]["message"]["content"]
        .as_str()
        .expect("content is a string");
    assert!(!content.is_empty(), "generated text must not be empty");
    assert!(value["usage"]["total_tokens"].as_u64().expect("usage") > 0);
    assert!(
        harness.backend.model_info().is_some(),
        "the request must auto-load the model"
    );
    assert_eq!(harness.backend.generate_count(), 1);
}

#[tokio::test]
async fn streaming_returns_sse_chunks_and_done() {
    let harness = harness(1, 8, 8);
    let response = harness
        .app
        .clone()
        .oneshot(chat_request(true))
        .await
        .expect("response");

    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    assert!(
        content_type.starts_with("text/event-stream"),
        "unexpected content-type: {content_type}"
    );

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let text = String::from_utf8(bytes.to_vec()).expect("utf8");

    let data_lines: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    assert!(!data_lines.is_empty(), "no SSE data lines: {text}");
    assert_eq!(
        data_lines.last().copied(),
        Some("[DONE]"),
        "stream must end with [DONE]: {text}"
    );

    let chunks: Vec<Value> = data_lines
        .iter()
        .filter(|line| **line != "[DONE]")
        .map(|line| serde_json::from_str(line).expect("chunk json"))
        .collect();
    assert!(chunks
        .iter()
        .all(|chunk| chunk["object"] == "chat.completion.chunk"));

    let has_content = chunks.iter().any(|chunk| {
        chunk["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|content| !content.is_empty())
    });
    assert!(has_content, "no content delta in {text}");

    let finish = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["finish_reason"].as_str())
        .next_back();
    assert_eq!(finish, Some("length"));
}

#[tokio::test]
async fn unknown_model_is_404() {
    let harness = harness(1, 8, 8);
    let body = json!({
        "model": "nope",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let response = harness
        .app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let value: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(value["error"]["type"], "model_not_found");
    assert!(value["error"]["message"]
        .as_str()
        .expect("message")
        .contains("nope"));
}

#[tokio::test]
async fn tools_are_rejected_with_a_clear_400() {
    let harness = harness(1, 8, 8);
    let body = json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function"}]
    });
    let response = harness
        .app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    let value: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .expect("message")
        .contains("tools"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_full_returns_429() {
    // No queueing allowed: one active request, everything else is rejected.
    let harness = harness(30, 32, 0);

    let app = harness.app.clone();
    let first = tokio::spawn(async move { app.oneshot(chat_request(false)).await });
    wait_for_generation(&harness.backend).await;

    let second = harness
        .app
        .clone()
        .oneshot(chat_request(false))
        .await
        .expect("second response");
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    let bytes = second.into_body().collect().await.expect("body").to_bytes();
    let value: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(value["error"]["type"], "rate_limit_error");

    let first = first.await.expect("join").expect("first response");
    assert_eq!(first.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_the_stream_cancels_generation() {
    let harness = harness(40, 100, 8);
    let response = harness
        .app
        .clone()
        .oneshot(chat_request(true))
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::OK);

    let mut body = response.into_body();
    // Read one SSE frame so the stream has actually started, then hang up.
    let first_frame = body.frame().await;
    assert!(first_frame.is_some(), "stream ended before its first frame");
    drop(body);

    let deadline = Instant::now() + Duration::from_secs(5);
    while harness.backend.cancel_count() == 0 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        harness.backend.cancel_count() >= 1,
        "dropping the response body must cancel generation"
    );
}

#[tokio::test]
async fn health_and_model_listing_work() {
    let harness = harness(1, 8, 8);

    let health = harness
        .app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("health response");
    assert_eq!(health.status(), StatusCode::OK);

    let models = harness
        .app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("models response");
    assert_eq!(models.status(), StatusCode::OK);
    let bytes = models.into_body().collect().await.expect("body").to_bytes();
    let value: Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(value["object"], "list");
    assert!(value["data"]
        .as_array()
        .expect("data")
        .iter()
        .any(|card| card["id"] == "tiny"));
}
