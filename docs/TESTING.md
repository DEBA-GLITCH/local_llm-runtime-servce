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
- `swr-registry::ollama`: library and `hf.co/...` manifest layouts, `:latest` defaulting, registry-port parsing, missing model lists what is available, missing blob, manifest without weights, path-traversal digest rejection, no-store error, `OLLAMA_MODELS` precedence, model listing.

### Integration tests (FakeBackend / fake worker mode)

- `swr-server/tests/http_api.rs`: non-stream completion shape + auto-load, SSE chunks + `[DONE]`, unknown model 404, unsupported `tools` 400, queue-full 429, stream drop cancels generation, health/models.
- `swr-backend-llamacpp/tests/worker_protocol.rs`: real worker binary in `SWATANTRA_FAKE_WORKER=1` mode; handshake/load/generate, cancel, kill -9 during generation reports error, next request respawns and reloads.
- `apps/swatantra-cli/tests/cli.rs`: `detect --json`, model add/list/inspect/rm round-trip, `model add-ollama` from a synthetic Ollama store (by reference and `--copy`), plan estimate text, `chat --fake`, `serve --fake` health check. Each test uses isolated `SWATANTRA_HOME`.

### Real-model e2e (ran in this session)

`crates/swr-backend-llamacpp/tests/real_model.rs` is `#[ignore]` and gated by `SWATANTRA_TEST_MODEL`:

```bash
SWATANTRA_TEST_MODEL=/absolute/path/to/model.gguf \
  cargo test -p swr-backend-llamacpp --test real_model -- --ignored --nocapture
```

Verified with a Qwen2.5 0.5B Instruct GGUF on CPU: the test loaded the model, tokenized the prompt, generated 16 tokens, and streamed pieces to the sink. The CLI and real HTTP server (non-stream + SSE) were also exercised against the same model. See `docs/STATUS.md` for the exact output.

## Not covered / gaps

- GPU offload on CUDA/Vulkan/Metal (no GPU in this environment; build uses default openmp feature only).
- Long-context behavior beyond ctx 4096, and architectures/quantizations other than the tested Qwen2.5 0.5B Instruct.
- Throughput/latency benchmarks (timings are reported per request but are not benchmark claims).
- Concurrent HTTP load beyond bounded-queue behavior.
- Windows/macOS runtime behavior.
