# Architecture

## Shape

SWATANTRA v0 is a single-user, local runtime. The CLI and HTTP server share the same domain crates. Model inference runs in a separate `swatantra-worker` process so a llama.cpp crash does not take down the server.

```mermaid
%% See docs/diagrams/components.mmd
flowchart LR
  CLI[swatantra-cli] --> SRV[swr-server]
  CLI --> REG[swr-registry]
  CLI --> PLAN[swr-planner]
  SRV --> REG
  SRV --> PLAN
  SRV --> BE[swr-backend-llamacpp]
  BE -->|NDJSON stdio| WK[swatantra-worker]
  WK --> LCPP[llama-cpp-bindings]
  REG --> GGUF[swr-gguf]
  PLAN --> HW[swr-hw]
  PLAN --> GGUF
  CORE[swr-core types/protocol/errors] --- SRV
  CORE --- BE
```

## Crates

| Crate | Responsibility |
|---|---|
| `swr-core` | shared types, `Backend` trait, `CancelToken`, sampling validation, worker protocol, error kinds |
| `swr-hw` | CPU/RAM via `sysinfo`, NVIDIA VRAM via `nvidia-smi`, best-effort `lspci`, confidence tags |
| `swr-gguf` | bounds-checked GGUF v2/v3 header/metadata/tensor-descriptor parse; no tensor data read |
| `swr-planner` | pure estimate: weights=file size, KV from metadata, overhead=max(10%,512MiB), per-layer offload, fits/reasons |
| `swr-registry` | `$SWATANTRA_HOME/registry.json` schema v1, add/list/inspect/rm, reference or copy, SHA-256 optional, re-validation; resolves Ollama manifests to weight blobs (`model add-ollama`) |
| `swr-backend-fake` | deterministic in-process backend for tests |
| `swr-backend-llamacpp` | `LlamaCppBackend`/`WorkerHandle` supervisor + `swatantra-worker` binary; fake mode via `SWATANTRA_FAKE_WORKER=1` |
| `swr-server` | axum routes, SSE, bounded FIFO queue/429, auto-load, cancel-on-disconnect |
| `swatantra-cli` | clap commands: detect, model, plan, chat, serve |

## Request flow

1. Client calls `POST /v1/chat/completions`.
2. Server validates request shape and unsupported fields (`tools/functions/response_format` => 400).
3. Server acquires the bounded queue slot. If no slot is available, returns 429.
4. `ModelManager` resolves the requested model in the registry, re-validates file size/mtime, computes a plan, and refuses if estimate says `No`.
5. Backend loads model if needed. Real backend spawns/owns `swatantra-worker`; worker owns llama.cpp model/context.
6. Backend generates tokens. Non-stream returns one JSON response; stream sends SSE `chat.completion.chunk` events and `[DONE]`.
7. If the client disconnects, `CancelOnDrop` flips a `CancelToken`; worker receives `cancel` and stops cleanly.

## Worker protocol

NDJSON over stdio. Parent validates `protocol_version` on `ready`. Events: `ready`, `loaded`, `token`, `done`, `error`. Requests: `hello`, `load`, `generate`, `cancel`, `unload`, `shutdown`.

Crash recovery: `WorkerHandle` detects dead worker, respawns, and reloads the last `LoadRequest` before retrying generation.

## Planner

All outputs are estimates. Formula:

- `est_weights = file_size`
- `est_kv = 2 * block_count * ctx * head_count_kv * head_dim * 2` (f16 K+V), where `head_dim = embedding_length / head_count`
- `est_overhead = max(weights/10, 512 MiB)`
- per-layer weight = `weights / block_count`
- GPU layers = `(vram_free - kv - overhead) / per_layer`, clamped to block count

Missing metadata means no KV guess; plan becomes CPU-only with explicit reason. User `--ngl/--ctx/--threads` overrides win.

## Security / trust boundaries

- GGUF files and HTTP request bodies are untrusted input.
- No public bind by default (`127.0.0.1`).
- No runtime network access beyond local HTTP serving.
- Worker is a process boundary; only protocol messages cross it.
