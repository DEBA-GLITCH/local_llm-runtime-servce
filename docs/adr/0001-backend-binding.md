# ADR 0001: llama.cpp binding

## Status

Accepted (v0)

## Context

v0 needs local GGUF inference through llama.cpp from Rust. The backend must be behind a small Rust trait, support CPU, and expose feature flags for CUDA/Vulkan/Metal. The binding must build in this Linux environment.

## Candidates evaluated

| Crate | Build | Notes |
|---|---:|---|
| `llama-cpp-2 0.1.161` | built (4m12s, CPU) | high-level, but no `vulkan` feature; older API |
| `llama-cpp-bindings 0.35.0` (intentee) | built | modular crates (`model/context/sampler/chat/params/backend`), has `cuda/vulkan/metal/openmp`, chat-template/session API, published crates.io package |
| `llama_cpp` | not built to completion | bindgen-heavy, older style |
| `llama-cpp-4` | not built to completion | prebuilt path still invokes bindgen in this config |

Build probe used the same libclang workaround required in this environment:

```bash
export LIBCLANG_PATH=/tmp/opencode/libclang/clang/native
export BINDGEN_EXTRA_CLANG_ARGS="-isystem /usr/lib/gcc/x86_64-pc-linux-gnu/16/include -isystem /usr/include/c++/16 -isystem /usr/include/c++/16/x86_64-pc-linux-gnu"
```

## Decision

Use **`llama-cpp-bindings = "=0.35.0"`** (and matching `llama-cpp-*` crates at 0.35.0), default features off, `openmp` default in `swr-backend-llamacpp`, with `cuda/vulkan/metal/openmp` forwarded as cargo features.

Pin `llguidance = "=1.8.0"` because `llama-cpp-sampler 0.35.0` failed to compile against `llguidance 1.9.1` (`StopReason::Cancelled` non-exhaustive).

## Consequences

- Good: modular API matches the planned worker boundary; chat template support exists; GPU feature flags map cleanly.
- Good: API probe confirmed load/model params/context/batch/decode/sampler/tokenize/chat session calls compile and run.
- Bad: bindgen/libclang build precondition; first build is slow.
- Bad: version pinning needed for transitive llguidance compatibility.
- Risk: real-model behavior not verified in this session (no model file/GPU). The real integration test is `#[ignore]`.
