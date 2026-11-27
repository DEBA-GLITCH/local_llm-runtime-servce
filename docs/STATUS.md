# STATUS

Honesty legend: `NOT STARTED | IMPLEMENTED (untested) | TESTED with FakeBackend | TESTED with real model | BROKEN | CUT`.

## Feature matrix

| Feature | Status | Notes |
|---|---|---|
| Workspace + crate boundaries | TESTED with FakeBackend | `cargo check/build/test` ran across workspace with libclang env. |
| GGUF metadata parser (bounds-checked) | TESTED (unit) | Valid parse, missing metadata, malformed/bad magic/version, oversized counts/strings/arrays, invalid UTF8, truncation sweep, random bytes never panic. |
| Hardware detection (`sysinfo`, `nvidia-smi`, `lspci`) | TESTED (unit) | Parsers unit-tested; `detect()` smoke test passes on this machine. No NVIDIA GPU present; detection reports no GPU. |
| Planner (KV/overhead/offload/fits/overrides) | TESTED (unit) | Table-driven tests for full/partial/cpu-only/no-fit, missing metadata, overrides, negative `--ngl`, unknown-confidence GPU ignored. Estimates only. |
| Registry (`$SWATANTRA_HOME`, schema v1, add/list/inspect/rm, copy/hash/revalidate) | TESTED (unit, tempdir) | Invalid GGUF rejected before save; stale file detected by size/mtime; copy mode deletes copied file on rm. |
| Ollama import (`model add-ollama`) | TESTED (unit + real store) | Resolves `name[:tag]` through Ollama manifests to the weights blob, supports `manifests/` and `manifests-v2/`, `hf.co/...` references, `--store`, `--copy`, `--hash`. Ran against the real `/var/lib/ollama` store (`dolphin-mistral:latest`). |
| Worker protocol (NDJSON, version handshake) | TESTED with FakeBackend | Real worker binary exercised in fake mode. |
| Worker supervision (spawn, cancel, crash recovery, reload) | TESTED with FakeBackend | `kill -9` during generation produces error; next generation respawns and reloads last model. |
| Fake backend | TESTED (unit) | Deterministic, cancel-aware, configurable delay/fail-next. |
| llama.cpp real backend | TESTED with real model | Loaded Qwen2.5 0.5B Instruct GGUF (24 layers, 397 MB) on CPU; CLI chat, ignored real-model test, and HTTP non-stream + SSE all produced text. No GPU in this environment. |
| HTTP `/health`, `/v1/models`, `/v1/chat/completions` non-stream | TESTED with FakeBackend | OpenAI-shaped response, auto-load through registry/planner. |
| HTTP SSE streaming + `[DONE]` | TESTED with FakeBackend | Content chunks, final finish_reason/usage chunk, `[DONE]`. |
| Queue full => 429 | TESTED with FakeBackend | `max_queue=0` allows one active request; second gets 429. |
| Cancel on client disconnect | TESTED with FakeBackend | Dropping SSE body cancels generation (observed via fake backend cancel count). |
| Unsupported fields (`tools/functions/response_format`) => clear 400 | TESTED with FakeBackend |  |
| CLI detect/model/plan/chat/serve | TESTED with FakeBackend / temp HOME | `chat --fake` and `serve --fake` exercise CLI paths without a model. |
| CUDA/Vulkan/Metal offload | IMPLEMENTED (untested) | Cargo features forwarded; no GPU/toolchain for those backends in this environment. |
| Windows/macOS support | CUT / NOT STARTED | Linux primary; other platforms unclaimed. |

## Verification (ran in this session)

Environment notes: Linux x86_64, no NVIDIA GPU, no system libclang. llama.cpp build used:

```bash
export LIBCLANG_PATH=/tmp/opencode/libclang/clang/native
export BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-pc-linux-gnu/16/include -isystem /usr/include/c++/16 -isystem /usr/include/c++/16/x86_64-pc-linux-gnu"
```

### `cargo fmt --check`

```text
$ cargo fmt --check
(clean after running cargo fmt; exit 0)
```

### `cargo clippy --workspace --all-targets -- -D warnings`

```text
    Checking swatantra-cli v0.1.0 (/home/vex/Projects/llm-run-time_v0.1/apps/swatantra-cli)
    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.38s
```

### `cargo test --workspace`

```text
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.06s   (swr-backend-fake)
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s   (swr-backend-llamacpp lib)
test result: ok. 0 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.00s   (real_model, ignored)
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.44s   (worker_protocol)
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s  (swr-core)
test result: ok. 15 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s  (swr-gguf)
test result: ok. 10 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.10s  (swr-hw)
test result: ok. 11 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s  (swr-planner)
test result: ok. 24 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s  (swr-registry)
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s   (swr-server lib)
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s   (swr-server http_api)
test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.20s   (swatantra-cli)
Doc-tests: all 0 passed / 0 failed across workspace crates.
```

### `cargo build --workspace --release`

```text
   Compiling swatantra-cli v0.1.0 (/home/vex/Projects/llm-run-time_v0.1/apps/swatantra-cli)
    Finished `release` profile [optimized] target(s) in 6m 13s
```

### Real-model verification (ran in this session)

Model: Qwen2.5 0.5B Instruct GGUF (Qwen2 architecture, 24 layers, embedding 896, 14 heads / 2 KV heads, 397,807,936 bytes), CPU-only, Ollama blob imported by reference.

```text
$ swatantra model add <blob> --name qwen2
added 'qwen2' (397807936 bytes, 24 layers tensors)

$ swatantra plan qwen2
fit: CpuOnly (estimate)
n_gpu_layers: 0 (estimate)
ctx: 4096
threads: 4
weights: ~379 MiB (estimate)
kv cache: ~48 MiB (estimate)
overhead: ~512 MiB (estimate)
estimate: CPU-side need ~939 MiB, 7400 MiB available

$ swatantra chat qwen2 --prompt "Say hello in one short sentence." --max-tokens 32 --temperature 0
Hello! How can I assist you today?
```

```text
$ SWATANTRA_TEST_MODEL=<blob> cargo test -p swr-backend-llamacpp --test real_model -- --ignored --nocapture
generated: " ______. A. Paris B. London C. Rome D. Berlin\nAnswer"
test real_model_loads_and_generates ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

Real HTTP server:

```text
$ curl -s http://127.0.0.1:11500/health
{"status":"ok","model":null,"waiting":0}

$ curl -s http://127.0.0.1:11500/v1/models
{"object":"list","data":[{"id":"qwen2","object":"model","created":...,"owned_by":"local"}]}

$ curl -s .../v1/chat/completions -d '{"model":"qwen2","messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":24,"temperature":0}'
{"id":"chatcmpl-...","object":"chat.completion",...,"content":"Hello! How can I assist you today?","finish_reason":"stop","usage":{"prompt_tokens":36,"completion_tokens":9,"total_tokens":45}}

$ curl -sN .../v1/chat/completions -d '{... "stream":true}'
data: {"object":"chat.completion.chunk",...,"delta":{"role":"assistant","content":""},"finish_reason":null}
data: {"object":"chat.completion.chunk",...,"delta":{"content":"Sure"},"finish_reason":null}
... (SSE chunks continue)
```

## Not verified

- GPU offload on CUDA/Vulkan/Metal hardware.
- Other model architectures/sizes, quantizations, and chat templates beyond the tested Qwen2.5 0.5B Instruct model.
- Performance/latency/throughput claims (no benchmark run).
- Windows/macOS behavior.
- Long-context behavior (tested at ctx 4096; trained context is 32768).

## Known gaps / risks

- `ModelManager::ensure_loaded` compares canonical paths; symlink/duplicate-path edge cases may need more coverage.
- Planner KV estimate assumes f16 K+V and common llama-like metadata; quantized KV / unusual architectures are not specially modeled.
- Worker fake mode is selected by env var in the worker process; real worker mode is only compile-checked here, not e2e-verified.
- Queue `max_waiting` semantics are "requests waiting behind the active one"; documented in code/tests but worth revisiting if API expectations differ.
- No auth/TLS/rate limiting beyond single-user loopback default and bounded queue.
- Registry re-validation uses size+mtime, not hash by default; `--hash` records SHA-256 but validate does not currently re-hash.
- `sysinfo 0.40` API behavior required defensive handling; hardware detection confidence should be treated as best-effort.
