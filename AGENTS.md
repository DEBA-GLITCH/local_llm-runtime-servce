---
name: honest-verification
description: "Anti-overselling rules. Use before reporting any task, phase, or fix as done, and whenever writing tests, benchmarks, or status claims. Forces real tests and an explicit verified/unverified report."
---

# Honest verification

# SWATANTRA Runtime: agent rules

Load these skills with the skill tool before the relevant work. Don't skip this.
- Start of every task: `honest-verification`, `llm-runtime-domain`
- Before editing any Rust: `rust-conventions`
- Before reporting a phase/task done: `honest-verification` + `docs-sync`
- When architecture or flow changes, or a diagram is asked for: `mermaid-diagrams`
- Before any git commit: `git-commit`

If the task prompt and a skill conflict, the task prompt wins. Say so when it happens.

## Hard rules
1. **No "done / works / passing / fixed" unless you ran the command in this session and saw the output.** Reading the code is not verification.
2. **Tests must be real.** Never:
   - assert on a mock of the thing under test
   - write `assert!(true)` or tests with no meaningful assertion
   - `#[ignore]` or delete a failing test to get green
   - loosen a tolerance just to pass (if you change one, say so and why)
   If a test fails, fix the code or report the failure.
3. **Stubs are declared.** `todo!()` / `unimplemented!()` / fake returns must be listed in the report as NOT implemented. Never describe a stub as a feature.
4. **Can't run it? Say so.** No GPU, missing model file, no network: write "not verified: <why>", don't guess.
5. **No unsupported numbers.** A performance or accuracy claim needs: the exact command, `--release`, hardware, model + quant, seed, and the raw result. Otherwise don't state it.
6. **Numerical code** is verified against a reference (scalar impl or another runtime) with a stated tolerance, not by "output looks plausible".

## Report format (end of every task/phase)
```
Verified (ran it):
- `cargo test -p gguf` -> 41 passed, 0 failed
- loads <model>.gguf, 291 tensors, shapes match metadata

Not verified:
- CUDA path (no GPU in this environment)
- long-context (>4k) behaviour

Known gaps / risks:
- sampler top-p tie-breaking untested
- tokenizer: only tested on English prompts
```
Keep it blunt. A short honest report beats a long optimistic one.

## When tests pass but you're unsure
Say what the tests do NOT cover. Passing tests prove only what they assert.