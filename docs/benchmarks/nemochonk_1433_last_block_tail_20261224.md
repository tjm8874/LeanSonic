# NemoChonk (`Mistral-5-Nano-95B-A7B`) Block-39 Tail-Subbatch Pruning Receipt (`#1433`)

- **Date**: `2026-12-24`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`40` blocks = `32` GDP + `8` DSA, `28` MoE + `4` Dense, Block `39` = `M-` GDP + Dense, `INT8` KV, `sm_120a`)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/NemoChonkLastBlockTail1433.lean` (`10,231` theorems / `159` modules, `0 sorry`, `0` custom axioms)
- **Extra Device VRAM**: **`+0 B`**
- **CUDA Kernel Delta**: **`0` lines** (Part B kept; Part C state-only GDP scan reverted per Keep-or-Revert discipline)

## 1. Optimization & Keep-or-Revert Summary

- **Part B (KEPT)**: On Block 39 (`bi + 1 == n_blocks`) when `prefill_early_stop = true` and `!(sync_mtp_kv && has_mtp)`:
  - GDP input projection, causal Conv1d, and recurrent scan (`gdp_wy_scan_c16` / `gdp_householder3_recur_split8`) run across **100% of prompt rows `[0, prompt_len)`**, preserving exact recurrent state for subsequent decode turns.
  - Output gating/RMSNorm, `Wo` projection, wide residual writeback, and final-macro Dense FFN (`w1`/`w2`) are restricted strictly to the final tail sub-batch `[s0, cur_b)` where `s0 = ((cur_b - 1) / 512) * 512` (`<= 512` rows, preserving exact sub-batch shape and alignment).
- **Part C (REVERTED)**: Guarding Steps 3–4 of `nc_gdp_wy_scan_c16` (`o_raw == nullptr`) added only `+0.07–0.11%` on `RTX PRO 5000` resident and regressed `-0.11%` (`2/6` wins) on `RTX PRO 4500` offload; reverted cleanly so `kernels/nemochonk_sm120.cu` remains untouched.

## 2. Dual-Blackwell Interleaved ABBA Results (Arm A = `#1348` Baseline vs Arm B = `#1433` Part B)

Parity verified on real Tekken-encoded English prompts across `AA` / `BB` / `AB` (all within upstream 28-layer MoE `atomicAdd` baseline envelope, `100%` greedy token match across `9` steps + MTP sync bypass exact match):

| GPU (`sm_120a`) & Mode | Prompt Len | Baseline `#1348` (`A`) | `#1433` Part B (`B`) | Gain | ABBA Wins | Token Parity |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| **RTX PRO 5000 72GB** (Resident `512/512`) | `4,096` (`N=6`) | `9,593.0 tok/s` | **`9,674.5 tok/s`** | **`+0.85%`** | **`6/6`** | **EXACT (`9/9`)** |
| **RTX PRO 5000 72GB** (Resident `512/512`) | `16,384` (`N=12`) | `9,278.0 tok/s` | **`9,313.2 tok/s`** | **`+0.38%`** | **`12/12`** | **EXACT (`9/9`)** |
| **RTX PRO 5000 72GB** (Resident `512/512`) | `32,768` (`N=12`) | `8,789.9 tok/s` | **`8,807.4 tok/s`** | **`+0.20%`** | **`12/12`** | **EXACT (`9/9`)** |
| **RTX PRO 4500 32GB** (Offload `229/512`) | `4,096` (`N=6`) | `4,177.5 tok/s` | **`4,197.8 tok/s`** | **`+0.49%`** | **`6/6`** | **EXACT (`9/9`)** |
| **RTX PRO 4500 32GB** (Offload `229/512`) | `16,384` (`N=6`) | `5,012.5 tok/s` | `5,012.1 tok/s` | `-0.01%` | `4/6` | **EXACT (`9/9`)** |
| **RTX PRO 4500 32GB** (Offload `229/512`) | `32,768` (`N=6`) | `5,393.7 tok/s` | **`5,424.1 tok/s`** | **`+0.56%`** | **`5/6`** | **EXACT (`9/9`)** |
