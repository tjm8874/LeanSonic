# Issue #801 — Cached-Prefix Short-Suffix Ragged Folding & Yielded-vs-Restored Cursor Separation

- **Date**: 2026-12-13
- **Branch**: `perf/cached-prefix-ragged-fold-801`
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs, 72 GB GDDR7, Resident 40/40 VRAM) + 16 GB Spilled Tier (`LEANSONIC_VRAM_BUDGET_MIB=15360` on NVIDIA RTX PRO 4500 Blackwell)
- **Model**: `Qwen4-35B-A3B` (NVFP4 + PresetB-Q6Q8 dense/HC + DFlash 2 `K=7`, `int8` & `nvfp4` KV)
- **Clean-Room Attribution**: `jesdga95/basalt#2429` & `PR #2434` (MIT License), recorded in `CREDITS.md`.

## Summary of Changes

1. **Delta-Length Short-Prompt Folding (`crates/leansonic-core/src/serving/prefill_yield.rs`, `crates/leansonic-cli/src/serve_qwen4.rs`)**:
   - Added `PendingPrefillMeta::has_yielded: bool` and `can_fold_prefill_delta(prompt_len, cursor, has_yielded, interior_ckpt_pos)` so cached-prefix jobs (`cursor = reuse_len > 0`, `!has_yielded`, `1 <= prompt_len - cursor <= 512`, no interior checkpoint inside `(cursor, prompt_len)`) fold into a single `prefill_ragged_slots` wave (`1x` 40-layer weight read) instead of falling back to `C` serial `prefill_slot_chunk` calls.
   - Separated yielded-long prioritization (`has_yielded`) from restored-cache progress (`cursor > 0`) in `select_next_pending_prefill` and `yielded_reinsert_index`, preserving Half-Length Pass non-starvation (`2 * len(R) < len(A)`) and `wait_rounds >= 3` preemption.
   - Split folded-wave first-token delivery in `serve_qwen4.rs` into two passes so all `C` clients receive their first SSE token before synchronous `save_prompt_end` D2H captures run.
2. **`0-ULP` Ragged/Sequential Parity Alignment (`crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs`, `ragged_prefill.rs`)**:
   - Unified single-slot GDN Chunk-64 WY threshold (`can_wy_gdn`: `b >= 32` with `moe_down_out` capacity guard) with all other `b >= 32` prefill fast paths, eliminating sub-64 FP32-vs-WY divergence on `32..63`-token cached suffixes (`0` impact on decode `b = 1` or verify `b = 8`).
   - Gated ragged `nvfp4` QSA Tensor Core fusion on per-slot length (`slot_meta.iter().all(|sm| sm.len >= 512)`) so `C = 2..32` folded cached-prefix waves match sequential `C = 1` `prefill_slot_chunk` bit-for-bit (`0-ULP` SHA-256 logits).
3. **Formal Verification (`spec/LeanSonic/Proofs/ServingAndPrompt.lean`)**:
   - Proved `cached_prefix_ragged_fold_and_yielded_sep_801` (`3,043` audited theorems across `42` modules, `0 sorry`, `0` custom axioms).

## Gate 3 & Gate 4 — `N = 5` Interleaved ABBA (`RTX PRO 5000 72 GB`, Resident, DFlash 2 ON, `32..128` tok suffixes)

All 8 configurations verified **100% `0-ULP`** (exact first token + exact post-prefill decode token + full 248,320-float logits SHA-256 match across every slot):

| KV Mode | `C` | Shared Prefix (`reuse_len`) | Total Suffix Toks | Wall A -> B (ms) | Wall Gain | Mean TTFT A -> B (ms) | Mean TTFT Gain | Agg Suffix `tok/s` A -> B | ABBA Wins | `0-ULP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `int8` | 16 | 256 | 1,337 | 346.03 -> 76.32 | **-77.95% (`4.53x`)** | 182.56 -> 76.32 | **-58.20% (`2.39x`)** | 3,863.8 -> 17,519.2 | 5/5 | 100% |
| `int8` | 16 | 4,096 | 1,337 | 364.01 -> 93.29 | **-74.37% (`3.90x`)** | 192.15 -> 93.29 | **-51.45% (`2.06x`)** | 3,673.0 -> 14,332.3 | 5/5 | 100% |
| `int8` | 32 | 256 | 2,591 | 690.25 -> 155.11 | **-77.53% (`4.45x`)** | 355.59 -> 155.11 | **-56.38% (`2.29x`)** | 3,753.7 -> 16,704.6 | 5/5 | 100% |
| `int8` | 32 | 4,096 | 2,591 | 726.83 -> 188.69 | **-74.04% (`3.85x`)** | 374.56 -> 188.69 | **-49.62% (`1.99x`)** | 3,564.8 -> 13,731.6 | 5/5 | 100% |
| `nvfp4` | 16 | 256 | 1,337 | 368.50 -> 95.99 | **-73.95% (`3.84x`)** | 194.28 -> 95.99 | **-50.59% (`2.02x`)** | 3,628.2 -> 13,928.1 | 5/5 | 100% |
| `nvfp4` | 16 | 4,096 | 1,337 | 459.59 -> 186.10 | **-59.51% (`2.47x`)** | 242.67 -> 186.10 | **-23.31% (`1.30x`)** | 2,909.1 -> 7,184.5 | 5/5 | 100% |
| `nvfp4` | 32 | 256 | 2,591 | 735.53 -> 194.44 | **-73.56% (`3.78x`)** | 378.95 -> 194.44 | **-48.69% (`1.95x`)** | 3,522.6 -> 13,325.5 | 5/5 | 100% |
| `nvfp4` | 32 | 4,096 | 2,591 | 917.13 -> 374.48 | **-59.17% (`2.45x`)** | 472.53 -> 374.48 | **-20.75% (`1.26x`)** | 2,825.1 -> 6,918.9 | 5/5 | 100% |

## 16 GB Spilled SKU Parity (`LEANSONIC_VRAM_BUDGET_MIB=15360`, `C=8`, `reuse=4096`)

| KV Mode | Wall A -> B (ms) | Wall Gain | Agg Suffix `tok/s` A -> B | `0-ULP` |
|---|---:|---:|---:|:---:|
| `int8` | 805.52 -> 662.29 | **-17.78% (`1.22x`)** | 737.4 -> 896.9 | 100% |
| `nvfp4` | 852.27 -> 709.70 | **-16.73% (`1.20x`)** | 697.0 -> 837.0 | 100% |

## Gate 5 — Memory Safety & Live `leansonic serve` Parallel HTTP E2E

- **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`** (`C=8`, `reuse=4096`, DFlash 2 ON):
  - `--kv int8`: **`0 errors`**, `0-ULP=100% PASS`
  - `--kv nvfp4`: **`0 errors`**, `0-ULP=100% PASS`
- **Regression (`q4_prefill_ragged_slots_full_model_parity_755`)**: **PASS**
- **Live `leansonic serve` Parallel HTTP E2E** (`LEANSONIC_SEQS=32`, `--kv nvfp4`, `--ctx 8192`, `--spec 7`, shared 4K system prompt interior checkpoint at `4,096` tok, `temperature=0.0`, `max_tokens=16`, SSE streaming):
  - Solo `C=1` cached (16 reqs, `ExactFp32`): `median_ttft = 40.4 ms`
  - `C=16` concurrent cached folded burst (3 rounds): `min_ttft = 267.4..267.5 ms`, `mean_ttft = 269.3..269.5 ms`, `max_ttft = 271.1..271.6 ms` (`3.6 ms` spread across all 16 clients), **`16/16` (`100%`) exact `0-ULP` text parity vs Solo `C=1`**
  - `C=32` concurrent cached folded burst (3 rounds): `min_ttft = 537.8..539.5 ms`, `mean_ttft = 541.6..543.4 ms`, `max_ttft = 545.0..547.2 ms` (`7.2 ms` spread across all 32 clients), **`16/16` (`100%`) exact `0-ULP` text parity vs Solo `C=1`**
  - `C=16` uncached short control (`cursor == 0`): `min_ttft = 587.0 ms`, `max_ttft = 588.6 ms`, `16/16` HTTP 200 OK
