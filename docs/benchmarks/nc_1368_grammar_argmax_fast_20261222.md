# Issue #1368 — NemoChonk Grammar-Constrained GPU Argmax Short-Circuit (`1 MiB → 1 KiB`)

- **Date**: 2026-12-22
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`NC_VOCAB = 262,144`, `40` blocks: `32 GDP + 8 DSA`, `INT8 KV`, `C=1` greedy, `ctx=8192`)
- **Feature Flag**: `LEANSONIC_NC_GRAMMAR_ARGMAX_FAST=1` (**Default ON** — all dual-GPU adoption criteria exceeded by 2–3×)
- **Additional VRAM**: **`+0 B`** (reads existing `argmax_vals[256]` `1,024 B` buffer written by `nc_argmax_stage1`, zero new GPU allocations, zero kernel changes)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/ServingHardening1275_1276.lean` (`nc_grammar_subset_argmax_exact_1368`, `ir_nc_grammar_argmax_block_in_bounds_1368`, `ir_nc_grammar_fast_argmax_rejects_non_normal_1368`, `ir_nc_grammar_fast_argmax_rejects_disallowed_or_oob_1368`) + `LowRustIR` (`nc_grammar_argmax_block_idx_1368_ir`, `nc_grammar_fast_argmax_ok_1368_ir`)

## 1. Exhaustive FTZ Differential & Boundary Verification (`CPU`)
- **`red_green_1368_grammar_argmax_ftz_exhaustive_and_boundaries`**:
  - Exhaustive sweep over all `13^4 × 16 = 456,976` combinations of 13 IEEE-754 edge values (`NaN`, `±Inf`, `-3.4e38`, `-1.0e30`, `±1.0`, `±MIN_POSITIVE`, `±min_subnormal`, `±0.0`) under NVRTC `--use_fast_math` FTZ vs exact IEEE-754 CPU masked argmax:
    - Unguarded ID-only short-circuit: **FTZ mismatches detected** (confirmed fail-closed necessity).
    - Lean 4 SSOT finite-normal guard (`1 <= exp <= 254`): **`0` mismatches** across all `456,976` cases.
  - Verified vocab boundaries (`0, 31, 32, 1023, 1024, 262143, 262144, 0xFFFFFFFF`), empty mask fallback (`TOK_EOS`), and `None` candidate rejection.

## 2. Physical Dual-GPU Blackwell ABBA (`N = 6` Interleaved Pairs, `max_new = 256`)

### 2a. NVIDIA RTX PRO 5000 72 GB Blackwell (`dense=nvfp4`, Full On-VRAM, `48.48 GiB` weights)
| Workload | Tokens | Baseline A (`1 MiB` D2H) | Fast B (`1 KiB` Short-Circuit) | Gain (`N=6` Wins) | `N / H / S` | Grammar D2H Bytes (`Red %`) | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| **`free_json_en_ja`** (`json_object`) | 256 | `226.44 tok/s` | **`240.45 tok/s`** | **`+6.18%` (`6/6`)** | `256 / 255 / 255` | `268.44 MB → 1.31 MB` (**`-99.5%`**) | `step_0ulp=EXACT`, `aa_exact=true` |
| **`strict_schema`** (enums + numbers) | 26 | `204.93 tok/s` | **`215.54 tok/s`** | **`+5.18%` (`6/6`)** | `27 / 25 / 25` | `28.31 MB → 2.12 MB` (**`-92.5%`**) | `step_0ulp=EXACT`, `aa_exact=true` |
| **`high_reject_schema`** (adversarial) | 36 | `212.07 tok/s` | **`215.64 tok/s`** | **`+1.68%` (`6/6`)** | `37 / 12 / 12` | `38.80 MB → 26.23 MB` (**`-32.4%`**) | `step_0ulp=EXACT`, `aa_exact=true` |
| **`no_grammar_ctrl`** (control) | 252 | `240.12 tok/s` | `240.09 tok/s` | `-0.01%` | `0 / 0 / 0` | `0 → 0 B` | `aa_exact=true` |

### 2b. NVIDIA RTX PRO 4500 32 GB Blackwell (`dense=nvfp4`, Offload Clock-LFU `291/512`, `cpu_cold=12t/avx512`)
| Workload | Tokens | Baseline A (`1 MiB` D2H) | Fast B (`1 KiB` Short-Circuit) | Gain (`N=6` Wins) | `N / H / S` | Grammar D2H Bytes (`Red %`) | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| **`free_json_en_ja`** (`json_object`) | 256 | `157.72 tok/s` | **`164.06 tok/s`** | **`+4.02%` (`6/6`)** | `256 / 255 / 255` | `268.44 MB → 1.31 MB` (**`-99.5%`**) | `step_0ulp=EXACT` |
| **`strict_schema`** (enums + numbers) | 26 | `152.74 tok/s` | **`158.12 tok/s`** | **`+3.52%` (`6/6`)** | `27 / 25 / 25` | `28.31 MB → 2.12 MB` (**`-92.5%`**) | `step_0ulp=EXACT`, `aa_exact=true` |
| **`high_reject_schema`** (adversarial) | 37 | `149.95 tok/s` | **`152.40 tok/s`** | **`+1.64%` (`5/6`)** | `38 / 11 / 11` | `38.80 MB → 28.32 MB` (**`-27.0%`**) | `step_0ulp=EXACT` |
| **`no_grammar_ctrl`** (control) | 228 | `164.98 tok/s` | `165.71 tok/s` | `+0.44%` | `0 / 0 / 0` | `0 → 0 B` | `step_0ulp=EXACT` |

### 2c. BF16 Dense Control (`RTX PRO 5000 72 GB` On-VRAM, `dense=bf16`)
| Workload | Baseline A | Fast B | Gain (`N=6` Wins) | D2H Reduction | Parity |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **`free_json_en_ja`** | `110.05 tok/s` | **`113.25 tok/s`** | **`+2.91%` (`6/6`)** | **`-99.5%`** | `step_0ulp=EXACT`, `aa_exact=true` |
| **`strict_schema`** | `104.47 tok/s` | **`107.29 tok/s`** | **`+2.70%` (`6/6`)** | **`-92.5%`** | `step_0ulp=EXACT`, `aa_exact=true` |
| **`high_reject_schema`** | `105.86 tok/s` | **`106.86 tok/s`** | **`+0.94%` (`6/6`)** | **`-36.1%`** | `step_0ulp=EXACT`, `aa_exact=true` |
| **`no_grammar_ctrl`** | `113.40 tok/s` | `113.40 tok/s` | `+0.00%` | `0.0%` | `aa_exact=true` |

## 3. Adoption Criteria Verdict
- Free-string JSON D2H reduction `>= 50%`: **PASS (`-99.5%` on both GPUs)**.
- Free-string JSON median `tok/s` gain `>= +2.0%` & `>= 5/6` wins on both GPUs: **PASS (`+6.18%` `6/6` on PRO 5000; `+4.02%` `6/6` on PRO 4500)**.
- Adversarial high-rejection & no-grammar regression `<= 1.0%`: **PASS (actually `+1.68%` / `+1.64%` faster on high-reject; `-0.01%` / `+0.44%` on no-grammar)**.
- Additional VRAM = `0 B`, `0` kernel changes, `step_0ulp=EXACT` on 100% of steps: **PASS** -> **Enabled by default (`LEANSONIC_NC_GRAMMAR_ARGMAX_FAST=1`)**.
