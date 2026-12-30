# `Dory2.0-4B` Incremental Token-by-Token SSE Streaming & CLI `bench`/`prompt` Dispatch (`#1681`, `2026-12-30`)

## Summary

- **Issue**: `#1681`
- **Lean 4 SSOT Module**: `spec/LeanSonic/Proofs/Dory2IncrementalStream1681.lean` (`13,113` Lean 4 theorems across `235` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `11` modularity warnings, Aeneas `11/11`)
- **Generated LowRustIR & SSOT Constants**:
  - `dory2_stream_latch_tool_xml_1681_ir`
  - `dory2_stream_safe_vis_limit_1681_ir`
  - `dory2_bench_spec_gamma_1681_ir`
  - `DORY2_TOOL_OPEN_TAG_BYTES_1681_SSOT = 11`, `DORY2_TOOL_TAG_HOLDBACK_BYTES_1681_SSOT = 10`
  - `DORY2_BENCH_DEFAULT_LOOPS_1681_SSOT = 4`, `DORY2_BENCH_DEFAULT_DRAFT_LOOPS_1681_SSOT = 1`, `DORY2_BENCH_DEFAULT_GAMMA_1681_SSOT = 4`
- **VRAM / Graph Impact**: `+0 B` GPU VRAM, `0` extra CUDA Graphs, `0` kernel changes.

## Root Cause & Fix

1. **End-of-Turn SSE Buffering in `Dory2ServingBackend` (`crates/leansonic-cli/src/serve_dory2.rs`)**:
   - Previously, `Dory2ServingBackend::generate_stream_cancellable` accumulated `100%` of `reasoning_ids` and `visible_ids` until all `max_tokens` finished generating before emitting a single `StreamDelta` at turn exit (`median_ttft = 2,646.69 ms` on a `60`-token prompt with `max_tokens = 256`).
   - Replaced with `Dory2ChannelStreamer1681`, wired through `dory2_observe_and_stream_token_1681` across all 4 decode paths (`max1_host_sel`, `CompiledGrammar` + `#1480` batch verify, `ToolChoiceEnforcer` + `#1514` batch verify, and `decode_loop_draft_streaming_with_options_1473`).
   - When `!tools_active`, complete UTF-8 prefixes flush immediately on every committed token (`0 B` holdback). When `tools_active`, trailing prefixes of `"<tool_call>"` hold back `<= 10 B` and latch monotonically at `open_tag_pos` once `DORY2_TOK_TOOL_CALL` or `"<tool_call>"` appears (`0` raw XML bytes leaked to `delta.content`, fail-closed `#1483` undeclared-tool flush at `finalize`).
2. **CLI `bench` & `prompt` Dispatch for `Dory2.0-4B` (`crates/leansonic-cli/src/main.rs`)**:
   - Unified `is_dory2_weights_path` across `serve`, `bench`, and `prompt` supporting `--num-loops 1..4`, `--draft-loops 1..3`, `--recurrent-kv-mode per_loop|last_loop`, `--spec 0|loop_draft|auto|1..7`, and `csv|@file|synth:N|chat:...|chat_high:...` prompts with separated `(step_ms, accepted_len)` telemetry.

## Physical Blackwell Verification (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `Dory2.0-4B-Q8_K_XL.gguf`)

### 1. Interleaved `ABBA` (`N = 6` per arm, `K = 4`, `--spec loop_draft`, `max_tokens = 256`, `stream = true`)

| Arm | Median Streaming `TTFT` (`ms`) | All `6` `TTFT` Runs (`ms`) | SSE Chunks / Turn | Median E2E (`tok/s`) | Median Pure Decode (`tok/s`) | `0-ULP` Text Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | :---: |
| **A (pre-`#1681`)** | `2,646.69` | `[2645.77, 2646.64, 2648.72, 2633.92, 2646.78, 2646.74]` | `1` | `96.72` | *(collapsed to turn end)* | Reference |
| **B (`#1681`)** | **`8.51`** (**`311.0×` faster**, `-99.68%`, `6/6` wins) | `[8.61, 8.53, 8.48, 8.30, 8.49, 8.53]` | **`256`** | **`96.73`** (`+0.01%`) | **`96.67`** | **`100%` Exact** |

### 2. Stream vs Non-Stream `0-ULP` Parity & Tool-Call Zero-XML-Leak (`K = 4`, `--spec loop_draft`)

| Workload | Cold `TTFT` (`ms`) | Pure Decode (`tok/s`) | E2E (`tok/s`) | SSE Chunks | `stream == non_stream` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `conv` (`256` tok) | `97.12` | `95.77` | `92.77` | `256` | **PASS (`0-ULP`)** |
| `struct` (`256` tok JSON) | `109.51` | **`148.33`** | `139.99` | `256` | **PASS (`0-ULP`)** |
| `prose` (`256` tok) | `95.32` | `99.15` | `95.98` | `256` | **PASS (`0-ULP`)** |
| `tool_call` (`get_weather`) | `< 95` | — | — | `0` visible XML (`tool_calls = 1`) | **PASS (`0` XML leak)** |

### 3. CLI `leansonic bench` `0-ULP` Solo vs `loop_draft` (`struct`, `256` tok)

- `--spec 0` (`K = 4` Solo): `decode = 83.6 tok/s` (`11.97 ms/tok`)
- `--spec loop_draft` (`K = 4`, `g = 4`): **`decode = 149.0 tok/s`** (`6.71 ms/tok`, `step_ms = 32.92 ms`, `accepted_len = 4.90`, `accept = 84.6%`, `rounds = 52`, `suffix_rounds = 11`, **`100% 0-ULP` token ID equality vs `--spec 0`**)

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LEANSONIC_CTX=8192 \
  ./target/release/leansonic bench \
  --weights /models/canonical/dory2.0-4b-q8_k_xl.gguf \
  --num-loops 4 --spec loop_draft \
  --tokens 'chat:Output a JSON array of 200 objects with id and name.' \
  --gen 256 --repeat 3
```
