//! CLI integration tests. Each test uses its own temporary `SWATANTRA_HOME`.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};

use assert_cmd::Command;
use serde_json::Value;
use swr_gguf::ModelMeta;

fn command(home: &Path) -> Command {
    let mut command = Command::cargo_bin("swatantra").expect("binary");
    command.env("SWATANTRA_HOME", home);
    command
}

fn write_model(dir: &Path) -> PathBuf {
    let path = dir.join("tiny.gguf");
    swr_gguf::test_support::write_synthetic_model(
        &path,
        &ModelMeta {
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
    path
}

/// Build a minimal Ollama store: one manifest plus the weights blob.
fn write_ollama_store(root: &Path, model: &Path, name: &str, tag: &str) -> PathBuf {
    let hex = "a".repeat(64);
    let blob = root.join("blobs").join(format!("sha256-{hex}"));
    fs::create_dir_all(blob.parent().expect("blob parent")).expect("mkdir blobs");
    fs::copy(model, &blob).expect("copy blob");

    let manifest = root
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library")
        .join(name)
        .join(tag);
    fs::create_dir_all(manifest.parent().expect("manifest parent")).expect("mkdir manifest");
    let size = fs::metadata(&blob).expect("blob metadata").len();
    fs::write(
        &manifest,
        format!(
            r#"{{"schemaVersion":2,"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":{size}}}]}}"#
        ),
    )
    .expect("write manifest");
    blob
}

fn register(home: &Path, model: &Path) {
    let output = command(home)
        .args(["model", "add"])
        .arg(model)
        .args(["--name", "tiny"])
        .output()
        .expect("run model add");
    assert!(
        output.status.success(),
        "model add failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn detect_json_reports_this_machine() {
    let dir = tempfile::tempdir().expect("tempdir");
    let output = command(dir.path())
        .args(["detect", "--json"])
        .output()
        .expect("run detect");
    assert!(
        output.status.success(),
        "detect failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let value: Value = serde_json::from_slice(&output.stdout).expect("detect json");
    assert!(value["platform"].is_string());
    assert!(value["arch"].is_string());
    assert!(value["cpu"]["logical_cores"].as_u64().expect("cores") > 0);
    assert!(value["ram_total_bytes"].as_u64().expect("ram") > 0);
}

#[test]
fn model_add_list_inspect_rm_round_trip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let model = write_model(dir.path());

    let add = command(&home)
        .args(["model", "add"])
        .arg(&model)
        .args(["--name", "tiny"])
        .output()
        .expect("run model add");
    assert!(
        add.status.success(),
        "model add failed: {}",
        String::from_utf8_lossy(&add.stderr)
    );
    assert!(String::from_utf8_lossy(&add.stdout).contains("added 'tiny'"));

    let list = command(&home)
        .args(["model", "list", "--json"])
        .output()
        .expect("run model list");
    assert!(list.status.success());
    let value: Value = serde_json::from_slice(&list.stdout).expect("registry json");
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["models"][0]["name"], "tiny");
    assert_eq!(value["models"][0]["metadata"]["block_count"], 16);
    assert_eq!(value["models"][0]["metadata"]["architecture"], "llama");

    let inspect = command(&home)
        .args(["model", "inspect", "tiny"])
        .output()
        .expect("run model inspect");
    assert!(inspect.status.success());
    let text = String::from_utf8_lossy(&inspect.stdout);
    assert!(text.contains("architecture: llama"), "stdout: {text}");
    assert!(text.contains("layers: 16"), "stdout: {text}");
    assert!(text.contains("context length: 2048"), "stdout: {text}");

    let rm = command(&home)
        .args(["model", "rm", "tiny"])
        .output()
        .expect("run model rm");
    assert!(
        rm.status.success(),
        "model rm failed: {}",
        String::from_utf8_lossy(&rm.stderr)
    );

    let list = command(&home)
        .args(["model", "list", "--json"])
        .output()
        .expect("run model list");
    let value: Value = serde_json::from_slice(&list.stdout).expect("registry json");
    assert!(value["models"].as_array().expect("models").is_empty());
}

#[test]
fn model_add_ollama_registers_the_store_blob() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let store = dir.path().join("ollama");
    let model = write_model(dir.path());
    let blob = write_ollama_store(&store, &model, "tiny", "latest");

    // No --name: the default comes from the Ollama reference, not the blob name.
    let output = command(&home)
        .args(["model", "add-ollama", "tiny", "--store"])
        .arg(&store)
        .output()
        .expect("run model add-ollama");
    assert!(
        output.status.success(),
        "model add-ollama failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("added 'tiny' from ollama tiny:latest"),
        "stdout: {text}"
    );

    let list = command(&home)
        .args(["model", "list", "--json"])
        .output()
        .expect("run model list");
    let value: Value = serde_json::from_slice(&list.stdout).expect("registry json");
    assert_eq!(value["models"][0]["name"], "tiny");
    assert_eq!(value["models"][0]["metadata"]["block_count"], 16);
    assert_eq!(
        value["models"][0]["path"].as_str().expect("path"),
        blob.canonicalize()
            .expect("canonical blob")
            .to_str()
            .expect("utf8 path")
    );
}

#[test]
fn model_add_ollama_copy_uses_a_readable_file_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let store = dir.path().join("ollama");
    let model = write_model(dir.path());
    let blob = write_ollama_store(&store, &model, "tiny", "latest");

    let output = command(&home)
        .args(["model", "add-ollama", "tiny:latest", "--store"])
        .arg(&store)
        .args(["--name", "tiny", "--copy"])
        .output()
        .expect("run model add-ollama --copy");
    assert!(
        output.status.success(),
        "model add-ollama --copy failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let list = command(&home)
        .args(["model", "list", "--json"])
        .output()
        .expect("run model list");
    let value: Value = serde_json::from_slice(&list.stdout).expect("registry json");
    assert_eq!(value["models"][0]["copied"], true);
    let copied = home.join("models").join("tiny.gguf");
    assert_eq!(
        value["models"][0]["path"].as_str().expect("path"),
        copied
            .canonicalize()
            .expect("canonical copy")
            .to_str()
            .expect("utf8 path")
    );
    assert!(copied.exists(), "copied file should exist");
    assert!(blob.exists(), "the Ollama blob must not be moved");
}

#[test]
fn plan_reports_an_estimate_and_is_explicit_about_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let model = write_model(dir.path());
    register(&home, &model);

    let output = command(&home)
        .args(["plan", "tiny"])
        .output()
        .expect("run plan");
    assert!(
        output.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("fit:"), "stdout: {text}");
    assert!(text.contains("n_gpu_layers:"), "stdout: {text}");
    assert!(text.contains("(estimate)"), "stdout: {text}");
    assert!(text.contains("trained context: 2048"), "stdout: {text}");
}

#[test]
fn chat_with_the_fake_backend_produces_text() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let model = write_model(dir.path());
    register(&home, &model);

    let output = command(&home)
        .args([
            "chat",
            "tiny",
            "--fake",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--seed",
            "1",
        ])
        .output()
        .expect("run chat");
    assert!(
        output.status.success(),
        "chat failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(!text.trim().is_empty(), "chat produced no text");
    assert!(
        text.split_whitespace().count() >= 1,
        "unexpected chat output: {text:?}"
    );
}

struct ChildGuard(StdChild);

type StdChild = std::process::Child;

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn serve_with_the_fake_backend_answers_health() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");

    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        listener.local_addr().expect("local addr").port()
    };

    let child = StdCommand::new(env!("CARGO_BIN_EXE_swatantra"))
        .env("SWATANTRA_HOME", &home)
        .args([
            "serve",
            "--fake",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn server");
    let _guard = ChildGuard(child);

    let address = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match TcpStream::connect(&address) {
            Ok(mut stream) => {
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .expect("read timeout");
                write!(
                    stream,
                    "GET /health HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
                )
                .expect("write request");
                let mut response = String::new();
                stream.read_to_string(&mut response).expect("read response");
                assert!(
                    response.starts_with("HTTP/1.1 200"),
                    "unexpected response: {response}"
                );
                assert!(
                    response.contains("\"status\":\"ok\""),
                    "unexpected body: {response}"
                );
                return;
            }
            Err(error) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
                let _ = error;
            }
            Err(error) => panic!("server never accepted a connection: {error}"),
        }
    }
}
