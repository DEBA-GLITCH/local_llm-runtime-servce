# Testing

## Commands (verified in this session)

Run from the workspace root. The llama.cpp bindings require libclang and C++ headers:

```bash
export LIBCLANG_PATH=/tmp/opencode/libclang/clang/native
export BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-pc-linux-gnu/16/include -isystem /usr/include/c++/16 -isystem /usr/include/c++/16/x86_64-pc-linux-gnu"

cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

## What is covered

### Unit tests

- `swr-core`: sampling validation, protocol serde round-trip, error kinds/suggestions.
- `swr-gguf`: valid parse, missing metadata, bad magic/version, oversized counts/strings/arrays, invalid UTF8, unknown type, truncation sweep, random-byte no-panic.
- `swr-hw`: `nvidia-smi` parser, `lspci` parser, detect smoke test (never panics, reports platform/cores/RAM).
- `swr-planner`: KV formula, overhead, full/partial/cpu-only/no-fit, missing metadata, overrides, negative ngl, unknown-confidence GPU ignored.
- `swr-registry`: add/list/inspect/rm, duplicate, missing file, invalid GGUF rejected before save, stale re-validation, copy mode, schema mismatch, default slug name.

### Integration tests (FakeBackend / fake worker mode)

- `swr-server/tests/http_api.rs`: non-stream completion shape + auto-load, SSE chunks + `[DONE]`, unknown model 404, unsupported `tools` 400, queue-full 429, stream drop cancels generation, health/models.
- `swr-backend-llamacpp/tests/worker_protocol.rs`: real worker binary in `SWATANTRA_FAKE_WORKER=1` mode; handshake/load/generate, cancel, kill -9 during generation reports error, next request respawns and reloads.
- `apps/swatantra-cli/tests/cli.rs`: `detect --json`, model add/list/inspect/rm round-trip, plan estimate text, `chat --fake`, `serve --fake` health check. Each test uses isolated `SWATANTRA_HOME`.

### Real-model e2e (not run here)

`crates/swr-backend-llamacpp/tests/real_model.rs` is `#[ignore]` and gated by `SWATANTRA_TEST_MODEL`:

```bash
SWATANTRA_TEST_MODEL=/absolute/path/to/model.gguf \
  cargo test -p swr-backend-llamacpp --test real_model -- --ignored --nocapture
```

Not verified in this session: no GGUF model file available in the environment.

## Not covered / gaps

- Real llama.cpp load/generate on an actual GGUF model (env has no model file).
- CUDA/Vulkan/Metal offload paths (no GPU in this environment; build uses default openmp feature only).
- Long-context behavior, prompt formatting against real model templates, throughput/latency benchmarks.
- Concurrent HTTP load beyond bounded-queue behavior.
- Windows/macOS runtime behavior.
