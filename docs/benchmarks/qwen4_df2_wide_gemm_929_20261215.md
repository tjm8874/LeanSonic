# Issue #929: Wide Batched DFlash 2 `cp.async` GEMM (`q4_df2_gemm_sk_wide_batch`) + Lean 4 `LowRustIR` Launch Planner

- **Date**: `2026-12-15`
- **Model**: `Qwen4-35B-A3B` NVFP4 (`40/40 VRAM`) + `Q8` `DFlash 2` (`spec=7`, `INT8 KV`)
- **Kernel**: `q4_df2_gemm_sk_wide_batch` (`kernels/qwen4_dflash2_sm120.cu`) — clean-room `CS=2 × NT=4` (`Block=256`, `8` warps, `8` slots = `64` tokens/CTA, `2`-stage `cp.async.ca` double-buffered `sA`/`sB`/`sws`/`sxs`, `17,408 B` static / `18,432 B` total SMEM → `3 CTAs/SM` inside Blackwell's `64 KiB` carveout, `REG: 75`, `STACK: 0`, `LOCAL: 0`, `0` odd-UR `LDGSTS`).
  - Empirical `sm_120a` comparison proved `CS=2 × NT=4` (`256` threads, `3 CTAs/SM`, `REG: 75`, `STACK: 0`, half the `sA` `ldmatrix.x4` SMEM traffic) dominates `CS=4 × NT=2` (`512` threads, `2 CTAs/SM`, `REG: 64`) across every `C = 1..32` on both `RTX PRO 5000 72GB` and `RTX PRO 4500 32GB`.
- **Lean 4 SSOT**: `plan_df2_wide_gemm_929_packed_ir` (`29/29` `LowRustIR` functions universally proved exact via `ir_plan_df2_wide_gemm_929_exact`), `df2_wide_gemm_929_smem_and_weight_read_bounds`, `evidence/qwen4_df2_wide_gemm_929_v3.v1.json`, `Core/Hypotheses.lean`.

## 1. Correctness, SASS & Memory Safety
- **SASS (`cuobjdump`)**: `REG: 75`, `STACK: 0`, `SHARED: 18,432 B`, `LOCAL: 0`, `LDGSTS` exclusively `desc[UR16]` (`0` odd-UR `LDGSTS`, `0` spills).
- **Isolated `0-ULP` Parity**: `0` differing elements across all 56 `(shape × C × GPU)` matrices (`fc`, `kv5`, `q`, `wo`, `gu`, `down`, `sel` × `C = 1..32`).
- **E2E `C=1 == C=8` Parity**: `MULTISEQ CHECK PASS` (`first_diff=None`, `logits_0ulp=true`, identical `tokens_sha256` & `logits_sha256` vs legacy `q4_df2_gemm_sk_batch`).
- **Compute Sanitizer**: `memcheck --padding 65536`: **`0 errors`**, `synccheck`: **`0 errors`**.
- **VRAM**: `0 B` delta (`22.18 / 71.12 GiB` identical across Arm A and Arm B).

## 2. Isolated Weighted DFlash 2 Round GEMM ABBA (`N = 10`, All 7 Shapes)

| Concurrency (`T` tok) | RTX PRO 5000 72GB (`110` SM) A → B | Δ (Speedup) | RTX PRO 4500 32GB (`82` SM) A → B | Δ (Speedup) |
|---|---:|---:|---:|---:|
| `C = 1` (`8` tok) | `0.3525 → 0.2364 ms` | **`-32.9%`** (`1.49×`) | `0.3479 → 0.2496 ms` | **`-28.3%`** (`1.39×`) |
| `C = 2` (`16` tok) | `0.3872 → 0.2559 ms` | **`-33.9%`** (`1.51×`) | `0.3808 → 0.2734 ms` | **`-28.2%`** (`1.39×`) |
| `C = 4` (`32` tok) | `0.4554 → 0.3132 ms` | **`-31.2%`** (`1.45×`) | `0.4556 → 0.3409 ms` | **`-25.2%`** (`1.34×`) |
| `C = 5` (`40` tok) | `0.5326 → 0.3602 ms` | **`-32.4%`** (`1.48×`) | `0.5335 → 0.3953 ms` | **`-25.9%`** (`1.35×`) |
| `C = 8` (`64` tok) | `0.5498 → 0.4345 ms` | **`-21.0%`** (`1.27×`) | `0.5743 → 0.5009 ms` | **`-12.8%`** (`1.15×`) |
| `C = 16` (`128` tok) | `0.7795 → 0.6777 ms` | **`-13.1%`** (`1.15×`) | `1.0049 → 0.8087 ms` | **`-19.5%`** (`1.24×`) |
| `C = 32` (`256` tok) | `1.3266 → 1.0817 ms` | **`-18.5%`** (`1.23×`) | `1.8810 → 1.4673 ms` | **`-22.0%`** (`1.28×`) |

## 3. End-to-End `Qwen4-35B-A3B` + `DFlash 2` (`spec=7`, `INT8 KV`, `gen=256`, `N = 6` ABBA, RTX PRO 5000)

| Suite | Arm A (Legacy) | Arm B (`#929` Wide `cp.async`) | Median Δ | 95% CI | Wins |
|---|---:|---:|---:|---|---:|
| `mixed C = 8` | `874.4 tok/s` | **`878.2 tok/s`** | **`+0.43%`** | `[+0.33%, +0.46%]` | **`6/6`** |
| `mixed C = 16` | `1,436.0 tok/s` | **`1,441.6 tok/s`** | **`+0.39%`** | `[+0.32%, +0.42%]` | **`6/6`** |
| `mixed C = 32` | `2,071.3 tok/s` | **`2,081.8 tok/s`** | **`+0.51%`** | `[+0.45%, +0.56%]` | **`6/6`** |
| `code C = 8` | `819.5 tok/s` | **`821.0 tok/s`** | **`+0.18%`** | `[+0.17%, +0.19%]` | **`6/6`** |
| `code C = 16` | `1,202.7 tok/s` | **`1,206.2 tok/s`** | **`+0.30%`** | `[+0.26%, +0.34%]` | **`6/6`** |
| `code C = 32` | `1,666.1 tok/s` | **`1,674.2 tok/s`** | **`+0.49%`** | `[+0.46%, +0.53%]` | **`6/6`** |

**Verdict**: **ADOPTED** (default ON via `plan_df2_wide_gemm_929_packed_ir`, kill-switch `LEANSONIC_DF2_WIDE_GEMM=0`; `36/36` unanimous E2E ABBA wins, `0-ULP`, `0` sanitizer errors, `0 B` VRAM).
