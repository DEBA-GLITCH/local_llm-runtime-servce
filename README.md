# SWATANTRA Runtime

Personal local-LLM runtime in Rust. v0 imports GGUF models, detects hardware, plans GPU offload, runs llama.cpp in a separate worker process, chats via CLI, and serves an OpenAI-compatible HTTP API.

## Status

v0 is **TESTED with a real model** on CPU: Qwen2.5 0.5B Instruct (GGUF, 24 layers, 397 MB) loaded and generated through the real `swatantra-worker`, both via the CLI and the HTTP API (non-stream and SSE stream). It is also **TESTED with FakeBackend** for the CLI, HTTP API, queue/cancellation, and worker supervision/protocol paths. GPU offload, long-context behavior, and performance/quality claims are **NOT verified**. See [`docs/STATUS.md`](docs/STATUS.md).

## Workspace

| Crate | Role | Status |
|---|---|---|
| `swr-core` | shared types, errors, backend trait, worker protocol | TESTED with FakeBackend |
| `swr-hw` | CPU/RAM/GPU detection, confidence-tagged facts | TESTED (unit) |
| `swr-gguf` | bounds-checked GGUF metadata parser | TESTED (unit + malformed/truncation/random) |
| `swr-planner` | VRAM/KV/overhead estimates and offload plan | TESTED (unit) |
| `swr-registry` | `$SWATANTRA_HOME` model registry + Ollama store import | TESTED (unit, tempdir) |
| `swr-backend-fake` | deterministic backend for tests | TESTED (unit) |
| `swr-backend-llamacpp` | llama.cpp worker + supervision | TESTED with real model (Qwen2.5 0.5B Instruct, CPU); fake-worker mode also tested |
| `swr-server` | axum OpenAI-compatible `/v1/*` | TESTED with FakeBackend |
| `swatantra-cli` | `detect/model/plan/chat/serve` | TESTED with FakeBackend / temp HOME; `model add-ollama` tested against a real Ollama store |

## Build

Requires Rust stable, a C compiler, CMake, and libclang for the llama.cpp binding build.

```bash
export LIBCLANG_PATH=/path/to/libclang
export BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/<ver>/include -isystem /usr/include/c++/<ver> -isystem /usr/include/c++/<ver>/<triple>"
cargo build --workspace --release
```

## CLI

```bash
# Hardware
swatantra detect --json

# Registry
swatantra model add /path/to/model.gguf --name my-model
swatantra model add-ollama dolphin-mistral:latest --name dolphin
swatantra model list --json
swatantra model inspect my-model
swatantra model rm my-model

# Plan (estimates; no model loaded)
swatantra plan my-model --ctx 4096

# Chat (real llama.cpp worker)
swatantra chat my-model --prompt "hello" --max-tokens 64

# Chat with deterministic fake backend (no model/GPU)
swatantra chat my-model --fake --prompt "hello"

# Serve OpenAI-compatible API (loopback by default)
swatantra serve --host 127.0.0.1 --port 11500
```

## Importing models Ollama already downloaded

`model add-ollama` resolves an Ollama reference to the GGUF blob in Ollama's
store and registers it by reference (no copy, no re-download):

```bash
swatantra model add-ollama llama3.1:8b
swatantra model add-ollama qwen2.5:0.5b --name qwen
swatantra model add-ollama dolphin-mistral:latest --copy   # own a copy instead
```

It searches `$OLLAMA_MODELS`, `/var/lib/ollama`, `~/.ollama/models`, and
`~/.local/share/ollama/models`. Use `--store <path>` to point at another store.
A missing model error lists what that store actually contains.

## HTTP API (v0)

- `GET /health` - status, loaded model, queue waiters.
- `GET /v1/models` - registered models.
- `POST /v1/chat/completions` - non-streaming and SSE streaming (`stream: true`).

Unsupported in v0 and rejected with a clear 400: `tools`, `functions`, `response_format`, non-string message content. Unknown models return 404. Queue full returns 429.

## Safety / boundaries

- `unsafe` is only permitted inside `swr-backend-llamacpp` and every block must carry a `SAFETY` comment. Current implementation uses no `unsafe` blocks in workspace code; llama.cpp FFI is behind the binding crates.
- No runtime network access except the optional local HTTP server.
- GGUF parsing is bounds-checked and never panics on malformed input.
- No reachable `todo!()`/`unimplemented!()` in shipped paths; unsupported features return `NotSupported`.

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/STATUS.md`](docs/STATUS.md)
- [`docs/TESTING.md`](docs/TESTING.md)
- [`docs/adr/0001-backend-binding.md`](docs/adr/0001-backend-binding.md)
- Diagrams in [`docs/diagrams/`](docs/diagrams/)
