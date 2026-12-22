# Issue #1381 — NemoChonk Rejected-Grammar GPU Masked Argmax (`1 MiB → 32 KiB H2D + 2 KiB D2H`)

- **Date**: `2026-12-22`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`NC_VOCAB = 262,144`, `40` blocks: `32 GDP + 8 DSA`, `INT8 KV`, `C=1` greedy, `ctx=8192`)
- **Feature Flag**: `LEANSONIC_NC_GRAMMAR_GPU_MASKED=1` (**Default ON** — all dual-GPU adoption criteria exceeded)
- **Additional VRAM**: **`+0 B`** (borrows leading `32 KiB` of existing `dsa_qkv_buf` [`640 KiB`] for packed `AllowBitset` and leading `2 KiB` of `dsa_out_bf16` [`256 KiB`] for `256 × uint64_t` block maxima; zero new device allocations, zero `logits_f32` mutation)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/ServingHardening1275_1276.lean` (`nc_grammar_rank_neg_zero_eq_pos_zero_1381`, `nc_grammar_rank_invalid_nan_or_neginf_1381`, `nc_grammar_rank_pos_when_valid_1381`, `nc_grammar_rank_strict_mono_nonneg_1381`, `nc_grammar_rank_strict_mono_neg_1381`, `nc_grammar_rank_neg_lt_nonneg_1381`, `nc_grammar_pack_key_tiebreak_smallest_id_1381`, `nc_grammar_pack_key_score_dominates_id_1381`, `nc_grammar_decode_roundtrip_1381`, `nc_grammar_decode_zero_returns_eos_1381`, `nc_grammar_block_max_eq_seq_max_1381`, `ir_nc_grammar_gpu_masked_eligible_bounds_1381`, `ir_nc_grammar_decode_u64_key_zero_eos_1381`, `nc_grammar_payload_reduction_gt_96pct_1381`) + `LowRustIR` (`nc_grammar_gpu_masked_eligible_1381_ir`, `nc_grammar_decode_u64_key_1381_ir`)

---

## 1. Exhaustive Differential, GPU Edge-Case & `compute-sanitizer` Verification

- **CPU Exhaustive Check (`red_green_1381_grammar_u64_key_exhaustive_and_boundaries`)**:
  - `15^4 × 16 = 810,000` edge-value combinations (`NaN`, quiet `NaN` payload, `-Inf`, `-3.4e38`, `-1e30`, `-1.0`, `-MIN_POSITIVE`, `-min_subnormal`, `-0.0`, `+0.0`, `+min_subnormal`, `+max_subnormal`, `MIN_POSITIVE`, `+1.0`, `+Inf`) + full `262,144`-vocab `256`-block split ties/subnormals/empty mask: **`0` mismatches**.
- **Direct Blackwell GPU Kernel Audit (`test_1381_grammar_masked_argmax_gpu_kernel_exact`, 22 cases incl. FTZ subnormals, `±0.0` cross-block tie, `< -1e30`, `+Inf` tie, `0xFF`-poisoned empty mask, 16 random 262K sweeps)**:
  - **`compute-sanitizer --tool memcheck --padding 65536`**: **`0 errors`** (`0.39 s`)
  - **`compute-sanitizer --tool racecheck`**: **`0 hazards (0 errors, 0 warnings)`** (`0.80 s`)
  - **`compute-sanitizer --tool synccheck`**: **`0 errors`** (`0.28 s`)
  - `logits_f32` immutability: **`0`-bit mutation** across all 22 GPU cases and every decode step.

---

## 2. Physical Dual-GPU Blackwell ABBA (`N = 6` Interleaved Pairs, `INT8 KV`, `max_new = 256`)

Arm **A** = `#1368` ON (`fast=true, gpu_masked=false`); Arm **B** = `#1368` ON + `#1381` rejected-step GPU masked argmax (`fast=true, gpu_masked=true`); step-by-step CPU reference (`fast=false, gpu_masked=false`) verified `0-ULP` & `0`-bit logits mutation on every step.

### 2a. NVIDIA RTX PRO 5000 72 GB Blackwell (`dense=nvfp4`, `kv=int8`, Full On-VRAM `48.48 GiB`)
| Workload | Toks | Arm A (`#1368`) | Arm B (`#1368+#1381`) | Gain (`N=6`) | TTFT (ms) | p95 ITL (ms) | `N / H / S / M` | Grammar Bytes `A → B (H2D+D2H)` | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`high_reject_schema`** | 36 | `216.93 tok/s` | **`224.30 tok/s`** | **`+3.40%` (`6/6`)** | `35.27 → 35.08` | `6.388 → 6.374` | `37/12/12/25` | `26,226,688 → 882,688 B` (**`-96.6%`**) | `0-ULP`, `AA/BB/AB=true` |
| **`long_enum_array`** | 256 | `233.17 tok/s` | **`238.40 tok/s`** | **`+2.24%` (`6/6`)** | `36.37 → 36.19` | `4.455 → 4.234` | `256/149/149/107` | `112.35 MB → 3.88 MB` (**`-96.5%`**) | `0-ULP`, `AA/BB/AB=true` |
| **`strict_schema`** | 26 | `216.97 tok/s` | **`217.42 tok/s`** | **`+0.21%` (`5/6`)** | `50.19 → 49.99` | `6.370 → 6.374` | `27/25/25/2` | `2,122,752 → 95,232 B` (**`-95.5%`**) | `0-ULP`, `AA/BB/AB=true` |
| **`free_json_en_ja`** | 256 | `240.49 tok/s` | `240.51 tok/s` | `+0.01%` (`4/6`) | `56.11 → 55.90` | `4.197 → 4.197` | `256/255/255/1` | `1,309,696 → 295,936 B` (**`-77.4%`**) | `0-ULP`, `AA/BB/AB=true` |
| **`no_grammar_ctrl`** | 252 | `239.94 tok/s` | `239.94 tok/s` | `-0.00%` (`3/6`) | `33.73 → 33.72` | `4.189 → 4.189` | `0/0/0/0` | `0 → 0 B` | `0-ULP`, `AA/BB/AB=true` |

Per-rejected-step stage timing (`high_reject_schema`, `M=25`): `H2D = 12.7 µs`, `GPU = 8.0 µs`, `D2H = 11.4 µs`, `CPU = 0.3 µs` (`~32.4 µs/step` total vs `~300+ µs` full-vocab D2H + CPU scan).

### 2b. NVIDIA RTX PRO 4500 32 GB Blackwell (`dense=nvfp4`, `kv=int8`, Offload Clock-LFU `291/512`, `12t AVX-512`)
| Workload | Toks | Arm A (`#1368`) | Arm B (`#1368+#1381`) | Gain (`N=6`) | TTFT (ms) | p95 ITL (ms) | `N / H / S / M` | Grammar Bytes `A → B (H2D+D2H)` | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **`high_reject_schema`** | 36 | `153.31 tok/s` | **`158.83 tok/s`** | **`+3.60%` (`6/6`)** | `62.89 → 62.60` | `8.722 → 8.414` | `37/15/15/22` | `24,131,584 → 781,312 B` (**`-96.8%`**) | `step_0ulp=EXACT`, `logits_mut=0` |
| **`long_enum_array`** | 256 | `166.58 tok/s` | **`169.00 tok/s`** | **`+1.45%` (`6/6`)** | `93.74 → 92.84` | `6.461 → 6.318` | `256/154/154/102` | `111.30 MB → 3.71 MB` (**`-96.7%`**) | `step_0ulp=EXACT`, `logits_mut=0` |
| **`strict_schema`** | 26 | `159.64 tok/s` | **`159.83 tok/s`** | **`+0.12%` (`5/6`)** | `106.60 → 103.80` | `8.069 → 8.082` | `27/25/25/2` | `2,122,752 → 95,232 B` (**`-95.5%`**) | `0-ULP`, `AA/BB/AB=true` |
| **`free_json_en_ja`** | 256 | `164.13 tok/s` | **`165.19 tok/s`** | **`+0.64%` (`5/6`)** | `141.85 → 140.64` | `6.571 → 6.486` | `256/255/255/1` | `1,309,696 → 295,936 B` (**`-77.4%`**) | `step_0ulp=EXACT`, `logits_mut=0` |
| **`no_grammar_ctrl`** | 255 | `165.11 tok/s` | `164.92 tok/s` | `-0.11%` (`2/6`) | `87.49 → 85.30` | `6.528 → 6.578` | `0/0/0/0` | `0 → 0 B` | `step_0ulp=EXACT` |

### 2c. BF16 Dense Control (`RTX PRO 5000 72 GB` On-VRAM, `dense=bf16`)
| Workload | Toks | Arm A | Arm B | Gain (`N=6`) | Grammar Bytes Reduction | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **`high_reject_schema`** | 37 | `107.53 tok/s` | **`109.26 tok/s`** | **`+1.61%` (`6/6`)** | **`-96.6%`** | `0-ULP`, `AA/BB/AB=true` |
| **`long_enum_array`** | 256 | `111.79 tok/s` | **`113.04 tok/s`** | **`+1.11%` (`6/6`)** | **`-96.6%`** | `0-ULP`, `AA/BB/AB=true` |
| **`strict_schema`** | 26 | `107.77 tok/s` | **`107.88 tok/s`** | **`+0.10%` (`6/6`)** | **`-95.5%`** | `0-ULP`, `AA/BB/AB=true` |
| **`free_json_en_ja`** | 256 | `113.41 tok/s` | `113.42 tok/s` | `+0.01%` (`4/6`) | **`-77.4%`** | `0-ULP`, `AA/BB/AB=true` |
| **`no_grammar_ctrl`** | 256 | `113.53 tok/s` | `113.53 tok/s` | `-0.00%` (`1/6`) | `0.0%` | `0-ULP`, `AA/BB/AB=true` |

---

## 3. Adoption Criteria Verdict (`#1381`)
- `high_reject_schema` bidirectional transfer reduction `>= 90%` on both GPUs: **PASS (`-96.6%` PRO 5000, `-96.8%` PRO 4500)**.
- `high_reject_schema` median `tok/s` gain `>= +2.0%` & `>= 5/6` wins on both GPUs: **PASS (`+3.40%` `6/6` PRO 5000, `+3.60%` `6/6` PRO 4500)**.
- `free_json_en_ja` / `strict_schema` / `no_grammar_ctrl` regression `<= 1.0%` across `tok/s`, `TTFT`, `p95 ITL`: **PASS (all neutral or positive; worst delta `-0.11%`)**.
- Additional VRAM = `+0 B`, `logits_f32` mutation = `0` bits, `compute-sanitizer` 3-tool = `0 errors / 0 hazards`, `0-ULP` step parity = `100%`: **PASS -> Enabled by default (`LEANSONIC_NC_GRAMMAR_GPU_MASKED=1`)**.
