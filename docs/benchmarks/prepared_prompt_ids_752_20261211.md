# Issue #752: Request-Scoped Prepared `prompt_ids` Ownership & Single-Encode HTTP Admission (`2026-12-11`)

## Summary

Previously, every accepted HTTP request on `Qwen4BatchServingBackend` (and `InklingBatchServingBackend` / `Qwen4GpuServingBackend`) ran full BPE tokenization **twice**:
1. Inside `validate_request()` prior to slot acquisition / `HTTP 200 OK` SSE headers (to check `prompt_ids.len() + max_new <= max_ctx`), discarding the `Vec<u32>`.
2. Again inside `generate_stream_cancellable()` / `generate()`, followed by `prompt_ids.clone()` (`256 KiB` at `64K` tokens) when enqueuing `Q4Job`.

### Changes
- **`crates/leansonic-core/src/serving/mod.rs`**: Added backwards-compatible `ServingBackend::prepare_request()` returning `Result<Option<Vec<u32>>, PreStreamError>` and `ServingBackend::generate_prepared_stream_cancellable()` taking ownership of `Option<Vec<u32>>`.
- **`crates/leansonic-core/src/serving/http_server.rs`**: Retained request-scoped `prepared_prompt_ids` on the connection stack (automatically dropped on `400` / `429` / disconnect), reused `prepared_prompt_ids.len()` for `continuous_usage_stats`, and moved `prepared_prompt_ids` directly into both `stream: true` and `stream: false` generation calls.
- **`crates/leansonic-cli/src/{serve_qwen4.rs,serve_batch.rs,main.rs}`**: Implemented `prepare_request` + `generate_prepared_stream_cancellable`, saving `prompt_len = prompt_ids.len()` before moving `prompt_ids` into scheduler jobs (`0` full clones; `1` BPE encode per accepted HTTP request).
- **Gate 1 (`spec/LeanSonic/Proofs/ServingAndPrompt.lean`)**: Added `prepared_prompt_ids_single_encode_and_ctx_bound_752` (`2,647` Lean 4 theorems, `0 sorry`, `0` custom axioms).
- **Gate 3/5 Test (`crates/leansonic-core/src/serving/http_server.rs`)**: Added `http_prepared_prompt_ids_single_encode_stream_and_nonstream_752` verifying `encode_calls == 1` for both `stream=true` and `stream=false`, exact `max_ctx` acceptance, pre-stream `400 context_length_exceeded` on `max_ctx + 1` (`0` generate calls), and zero cross-request bleed across efforts.

## Hardware Verification (`NVIDIA RTX PRO 5000 72GB Blackwell`, Multi-Slot HTTP `LEANSONIC_SEQS=4`, `NVFP4 KV`, `DFlash 2`, `N = 5` Interleaved `ABBA`)

| Workload (`stream=true`, mixed EN/JA/JSON) | Samples / Arm | Arm A (`140a8f1`) Median / p95 TTFT | Arm B (`#752`) Median / p95 TTFT | Median / p95 Delta (Saved ms) | `ABBA` Wins | `0-ULP` Parity |
|---|---:|---:|---:|---:|---:|---|
| `64K` (`65,316` tok) | `100` (`5 × 20`) | `3,149.72 ms` / `3,158.12 ms` | **`3,034.65 ms`** / **`3,041.99 ms`** | **`-3.65%` / `-3.68%`** (**`-115.1 ms`**) | **5/5** | **`100% Exact`** |
| `32K` (`32,668` tok) | `100` (`5 × 20`) | `1,537.95 ms` / `1,548.57 ms` | **`1,479.24 ms`** / **`1,488.75 ms`** | **`-3.82%` / `-3.86%`** (**`-58.7 ms`**) | **5/5** | **`100% Exact`** |
| `64K` Cold Unique (`65,316` tok) | `5` (`5 × 1`) | `3,087.4 ms` | **`2,974.7 ms`** | **`-3.65%`** (**`-112.7 ms`**) | **5/5** | **`100% Exact`** |
| Short Control (`max_tokens=16`) | `100` (`5 × 20`) | `25.36 ms` / `25.53 ms` | **`25.30 ms`** / **`25.47 ms`** | **`-0.24%` / `-0.24%`** (`-0.06 ms`) | **4/5** | **`100% Exact`** |

- **BPE Passes per Accepted HTTP Request**: `2 → 1` (`-50.0%` CPU BPE work: `~115 ms` saved per `64K` request, `~59 ms` saved per `32K` request).
- **Job Enqueue `prompt_ids.clone()`**: `1 → 0` (`256 KiB` copy eliminated at `64K`).
- **GPU VRAM Delta**: `0 B` additional GPU allocations.
- **Parity & Rejection**: `stream A == stream B == non-stream A == non-stream B` (`100%` byte-exact content & `prompt_tokens`), and `> max_ctx` returns `HTTP 400 context_length_exceeded` prior to SSE headers across all `5/5` runs.
