# Issue #841 — Adaptive Copy-Paste (`Suffix`) Drafter × `DFlash 2` Paired `N=5` ABBA Receipt

- **Date**: `2026-12-13`
- **Issue**: `#841` (Model-free intra-request copy-paste suffix drafter layered on top of `DFlash 2`; adapted from SuffixDecoding `arXiv:2411.04975` & TensorFold copy-paste bursting, strictly intra-request prompt + self-generated tokens, zero extra VRAM)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `NVFP4 KV`, `DFlash 2 K=7`, greedy, `gen = 256`)
- **Decision**: **ADOPTED BY DEFAULT ACROSS `C = 1..=32`** (`LEANSONIC_SUFFIX_BURST=1`, `LEANSONIC_SUFFIX_BATCH_MAX_C=32`, opt-out `0`):
  - `C = 1`: match-length-adaptive burst width (`8..15` drafts = up to `B = 16` single-tile Blackwell verify), fast 2-token pre-filter, multi-occurrence divergence truncation, and reject cooldown (`acc <= 1` -> `4`-window cooldown).
  - `C = 2..=32`: zero-extra-column per-slot suffix overlay (`eff_m <= 8`, bypassing `DFlash 2` completely when all active slots match and overlaying matching slots without widening verify batch when mixed — avoiding the vLLM v0.34.0 `C=64` high-concurrency MoE slowdown).

## 1. 5-Workload × 3-Concurrency (`C = 1 / 8 / 32`) Paired `N = 5` Interleaved `ABBA`

- **Every `C = 1` run** verifies **`100% 0-ULP` bit-exact token equality against `--spec 0` plain greedy decode**.
- **Every `C = 8` and `C = 32` run** verifies **`100% 0-ULP` per-slot token sequence equality** (`OFF == ON`).

| Workload | `C = 1` `OFF → ON` (`Wins`) | `C = 1` `avg_acc` (`suf_steps`) | `C = 8` `OFF → ON` (`Wins`) | `C = 32` `OFF → ON` (`Wins`) | `0-ULP` |
| :--- | ---: | :---: | ---: | ---: | :---: |
| **`code_edit`** | `822.9 →` **`978.4 tok/s`** (**`+18.89%`**, `5/5`) | `5.24 → 8.14` (`16/29`) | `1,447.9 →` **`1,584.6 tok/s`** (**`+9.44%`**, `5/5`) | `2,950.3 →` **`3,124.3 tok/s`** (**`+5.90%`**, `5/5`) | **PASS** |
| **`multiturn_refactor`** | `707.6 →` **`768.4 tok/s`** (**`+8.58%`**, `5/5`) | `4.10 → 5.14` (`12/43`) | `1,510.3 →` **`1,559.8 tok/s`** (**`+3.28%`**, `5/5`) | `2,692.2 →` **`2,822.8 tok/s`** (**`+4.85%`**, `5/5`) | **PASS** |
| **`rag_extract`** | `853.0 →` **`897.1 tok/s`** (**`+5.18%`**, `5/5`) | `5.42 → 6.14` (`10/36`) | `2,106.9 →` **`2,123.6 tok/s`** (**`+0.79%`**, `5/5`) | `3,446.9 →` **`3,518.6 tok/s`** (**`+2.08%`**, `5/5`) | **PASS** |
| **`prose`** (control) | `356.6 → 356.6 tok/s` (`-0.01%`) | `0.69 → 0.69` (`0/151`) | `623.7 → 623.4 tok/s` (`-0.03%`) | `1,062.2 → 1,062.0 tok/s` (`-0.02%`) | **PASS** |
| **`chat`** (control) | `369.4 → 369.4 tok/s` (`-0.01%`) | `0.77 → 0.77` (`0/144`) | `666.1 → 662.6 tok/s` (`-0.52%`) | `1,118.0 → 1,116.2 tok/s` (`-0.16%`) | **PASS** |

## 2. Formal & Sanitizer Gates

- **Gate 1 (Lean 4)**: `3,125` theorems across `42` modules (`0 sorry`, `0` custom axioms), adding `adaptiveSuffixRaw841`, `adaptiveSuffixBurstK841`, and `suffix_copy_burst_bounds_monotonic_and_0ulp_841` in `spec/LeanSonic/Proofs/SpecVerify.lean`.
- **Gate 5 (`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`)**: `code_edit` (`C=1`, `gen=96`, `suffix_wins=6`, `B=16` bursts, `0-ULP` vs Plain Decode) -> **`0 errors`**.
