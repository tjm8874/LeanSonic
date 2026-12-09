# Issue #651 — High-Concurrency `C = 16 / 32` Optimization (`Qwen4-35B-A3B`)

- **Date**: 2026-12-09
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `300 W`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `INT8` & `NVFP4` QSA KV, `DFlash 2` `--spec 7`, `struct.ids`, `gen = 256`, `cycles = 3`)
- **Clean-room inspiration**: `jesdga95/basalt` (`cc674b300` / `67bf76a6f`, MIT License) — zero external code copied.

## Implemented Optimizations (All `100% 0-ULP`)

1. **Track 1 — Batched `DFlash 2` CUDA-Graph Tap Commit & 1-Launch Selector** (`kernels/qwen4_dflash2_sm120.cu`, `crates/leansonic-core/src/qwen4_dflash2.rs`, `multiseq_verify.rs`):
   - `commit_tap_range_batch(slots, m_per, keeps)`: collapses `32×` per-slot serial `commit_tap_range` (`160` ungraphed launches, `32×` weight reads of `fc`/`wqkv`) into `5` CUDA-Graph-captured launches (`q4_df2_tap_quant_batch` -> `gemm_sk_batch(fc)` -> `rmsnorm_quant` -> `gemm_sk_batch(wqkv)` -> `q4_df2_qk_prep_commit_batch`, `1×` weight read).
   - `q4_df2_select_batch`: collapses `C` sequential 1-CTA `q4_df2_select` launches into `1` parallel `(C, 1, 1)` launch inside `draft_tokens_batch`'s CUDA Graph.
   - Re-tuned `#648` `gdn_commit_persist_ctas` default to `220` across all `C` after `DFlash 2` speedup (`+120 tok/s` at `C = 16`).
2. **Track 2 — Short-Prompt Folding Admission & Serving DFlash 2 Wiring** (`crates/leansonic-core/src/serving/prefill_yield.rs`, `crates/leansonic-cli/src/serve_qwen4.rs`):
   - `SHORT_PROMPT_FOLD_MAX_TOKS = 512` (`should_fold_short_prompt`): drains & prefills all queued short prompts (`<= 512` tokens, bounded by `n_slots`) together before starting the decode wave so `C = 16 / 32` waves immediately run at full slot occupancy (`16/16`, `32/32`) while preserving `#596` conditional `8192`-row yielding for long prompts (`> 16,384` tokens).
   - Connected `spec_decode_batch_slots` into `Qwen4BatchServingBackend` (`serve_qwen4.rs`) whenever `can_verify_batch_slots` holds.
3. **Track 3 — `R >= 64` `BM = 64` `BK = 128` 2-Stage `0-ULP` MoE Verify + `shared_down_proj` TC Dispatch** (`kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh`, `crates/leansonic-core/src/qwen4_gpu/mod.rs`, `qwen4_mtp.rs`):
   - Routed `b >= 64` (`C >= 8`, `R = 64..256`) NVFP4 MoE verify from `n8` kernels (`11.81 ms/win`) to `q4_pf_moe_nvfp4_up_w4a4_bm64` (`is_2t = 1`) + `q4_pf_moe_nvfp4_down_w4a4_bm64` (`is_2t = 2` exact unweighted FP32 epilogue, `5.75 ms/win`, **`2.05×` faster**, **`100% 0-ULP`**).
   - Fixed `qwen4_mtp.rs` `b < 32` guard so `shared_down_proj` (`2048 × 512`) routes to Tensor Core (`pf_bq_gemm_tc_64x128` / `vf_bq_gemm_tc_m16`) instead of scalar `bq_gemv_1r_b8` (`-2.54 ms/win`).
   - **ABBA Reverted Experiment**: `b64` HC Up / `b32` small_pair regressed `-1.3%` due to register pressure on L2-resident weights and was reverted per Gate 4.

## Benchmark Summary (`N = 5` Median, `RTX PRO 5000 72 GB`, `300 W`, `gen = 256`, `--spec 7`)

| Concurrency & KV | Pre-`#648` (`main@3f94f58`) | Post-`#648` (`main@98cf8b3`) | **`#651` Candidate (`N = 5` Median)** | Delta vs `98cf8b3` | Delta vs `3f94f58` | 0-ULP Parity |
|---|---:|---:|---:|---:|---:|:---:|
| **`C = 16`, `INT8` KV** | `3,568.2 tok/s` | `3,664.4 tok/s` | **`4,074.3 tok/s`** (`1,001.4 ms`) | **`+11.19%`** (`+409.9`) | **`+14.18%`** (`+506.1`) | `100% 0-ULP` |
| **`C = 32`, `INT8` KV** | `3,926.4 tok/s` | `3,978.7 tok/s` | **`5,028.7 tok/s`** (`1,622.7 ms`, peak `5,114.2`) | **`+26.39%`** (`+1,050.0`) | **`+28.07%`** (`+1,102.3`) | `100% 0-ULP` |
| **`C = 32`, `NVFP4` KV** | — | — | **`5,035.8 tok/s`** (`1,620.4 ms`, `94.8%` acc) | — | — | `100% 0-ULP` |

## Correctness, Resource Usage, Sanitizer & Formal Verification

- **`0-ULP` SHA-256 Parity (`C = 4, 16, 32`, `gen = 128`, `--spec 7`)**:
  - `first_diff = None`, `logits_0ulp = true` across every slot (`MULTISEQ CHECK PASS`)
  - `tokens_sha256 = 22563b0cab2539f0be682292ee43d6a5364bed959981af5b0392313fd4c4a875`
  - `logits_sha256 = 9c28ef28ab6b38186917574ef1791fb63a588842fedb3d92b1fa4cd444a8bd8b`
- **`cuobjdump --dump-resource-usage` (`sm_120a`)**:
  - `q4_df2_tap_quant_batch`: `REG:18 STACK:0 SHARED:0 LOCAL:0`
  - `q4_df2_qk_prep_commit_batch`: `REG:48 STACK:0 SHARED:1536 LOCAL:0`
  - `q4_df2_select_batch`: `REG:64 STACK:0 SHARED:9484 LOCAL:0`
  - `q4_pf_moe_nvfp4_down_w4a4_bm64`: `REG:121 STACK:0 SHARED:48128 LOCAL:0`
- **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`**: `0 errors` (`MULTISEQ CHECK PASS`)
- **Lean 4 Proofs** (`spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`):
  - `q4_v2210_high_conc_df2_kernels_sm120_valid`
  - `q4_df2_commit_tap_batch_bounds`
  - `q4_short_prompt_folding_slot_bounds`
