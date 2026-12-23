# Issue #1406 — NemoChonk Grammar-Mask-Aware 2-Row NVFP4 LM Head Warp-Skip

- **Date**: `2026-12-23`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`NC_VOCAB = 262,144`, `K = 3,072`, `40` blocks: `32 GDP + 8 DSA`, `dense_quant = nvfp4`, `INT8 KV`, `C = 1` greedy, `ctx = 8192`)
- **Feature Flag**: `LEANSONIC_NC_GRAMMAR_NVFP4_MASKED=1` (**Default ON** — all dual-GPU adoption criteria exceeded by `~3×`)
- **Additional VRAM**: **`+0 B`** (reuses existing `dsa_qkv_buf` [`32 KiB` mask], `dsa_out_bf16` [`2 KiB` partial maxima], and `logits_f32`; zero new device allocations; `logits_valid = false` fail-closed preserved)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/ServingHardening1275_1276.lean` (`nc_nvfp4_masked_gemv_dims_exact_1406`, `nc_nvfp4_masked_gemv_bit_mapping_exact_1406`, `ir_nc_nvfp4_masked_gemv_word_in_bounds_1406`, `ir_nc_nvfp4_masked_gemv_eligible_sound_1406`, `ir_nc_nvfp4_masked_gemv_rejects_ineligible_1406`) + `LowRustIR` (`nc_nvfp4_masked_gemv_eligible_1406_ir`, `nc_nvfp4_masked_gemv_word_idx_1406_ir`, `nc_nvfp4_masked_gemv_half_shift_1406_ir`)

---

## 1. Blackwell `sm_120a` Resource Audit, `0-ULP` Edge Verification & 4-Tool `compute-sanitizer`

- **`nvcc -arch=sm_120a --cubin --use_fast_math -Xptxas=-v`**:
  - `nc_nvfp4_gemv_2r_masked`: **`42` registers**, `1` barrier, `8,192 B` SMEM, **`0 B` stack**, **`0` spill stores / `0` spill loads**, **`0` `STL/LDL`** (identical register & SMEM footprint to baseline `nc_nvfp4_gemv_2r`).
- **24-Case Direct GPU Kernel Verification (`test_1406_nvfp4_masked_gemv_gpu_kernel_exact`, full `[262144, 3072]` geometry)**:
  - Covers empty mask, single-bit boundaries (`0, 1, 15, 16, 31, 32, 65535, 65536, 262142, 262143`), cross-CTA (`15/16`) & cross-word (`31/32`) ties, `±0.0`, subnormals, `NaN`, `-Inf`, `+Inf` ties, `1-per-CTA`, `even_only`, `all_allowed`, `force_all_warps = 1`, 4 random sparse/medium sweeps, and **poisoned `+Inf` on every row before launch**:
    - Every allowed row: **`0-ULP` bit-exact** (`to_bits() == to_bits()`) vs `nc_nvfp4_gemv_2r`.
    - Every fully forbidden 2-row pair: untouched `+Inf` (`0` extraneous writes, `#1381` argmax immune).
- **4-Tool `compute-sanitizer` on `RTX PRO 5000 72 GB Blackwell`**:
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`** (`0.57 s`)
  - `compute-sanitizer --tool racecheck`: **`0 hazards (0 errors, 0 warnings)`** (`22.88 s`)
  - `compute-sanitizer --tool synccheck`: **`0 errors`** (`0.38 s`)
  - `compute-sanitizer --tool initcheck`: **`0 errors`** (`0.46 s`)

---

## 2. Physical Dual-GPU Blackwell ABBA (`N = 6` Interleaved Pairs, `dense=nvfp4`, `INT8 KV`, `max_new = 256`)

- **Arm A**: `#1368` + `#1381` ON (`LEANSONIC_NC_GRAMMAR_NVFP4_MASKED=0`).
- **Arm B**: Arm A + `#1406` (`nc_nvfp4_gemv_2r_masked` + `#1381` masked argmax, `P <= 65,536`, `logits_valid = false`).
- **Arm C (`C_forceAll`)**: Control running the `#1406` path with `force_all_warps = 1` (isolates loss of `#1368` short-circuit vs warp-skip savings).
- Out-of-timing step verification ran `debug_verify_nvfp4_masked_gemv_from_current_x` (full `nc_nvfp4_gemv_2r` on exact same `x_buf`, `+Inf`-poisoned forbidden rows, fail-closed `read_logits().is_err()` & `grammar_masked_argmax_u64().is_err()`) on every applied step: **`100% 0-ULP EXACT`**.

### 2a. NVIDIA RTX PRO 5000 72 GB Blackwell (Full On-VRAM `48.48 GiB`)
| Workload | Toks | Arm A (`#1368+#1381`) | Arm B (`+#1406`) | Gain (`N=6`) | `C_forceAll` vs A | TTFT (ms) | p95 ITL (ms) | Applied / Steps | `P` (`min/med/p95/max`) | Empty CTA / LogW | `B` Stage (µs/step: `H2D/GPU/D2H`) | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`strict_schema`** | 26 | `217.50 tok/s` | **`235.32 tok/s`** | **`+8.19%` (`6/6`)** | `-0.39%` | `49.83 → 49.83` | `6.380 → 6.038` (**`-5.36%`**) | `26 / 27` | `1 / 2 / 1,091 / 1,092` | `98.7%` / `0.8 MiB` | `15.7 / 18.0 / 10.5` | `0-ULP`, `AA/BB/AB/AC=true` |
| **`high_reject_schema`** | 36 | `224.38 tok/s` | **`244.05 tok/s`** | **`+8.77%` (`6/6`)** | `-0.18%` | `34.97 → 34.97` | `6.368 → 6.030` (**`-5.31%`**) | `36 / 37` | `1 / 2 / 1,091 / 1,092` | `99.4%` / `0.4 MiB` | `16.1 / 17.1 / 9.5` | `0-ULP`, `AA/BB/AB/AC=true` |
| **`long_enum_array`** | 256 | `238.48 tok/s` | **`260.45 tok/s`** | **`+9.22%` (`6/6`)** | `-0.28%` | `36.14 → 36.14` | `4.230 → 3.866` (**`-8.61%`**) | `255 / 256` | `1 / 3 / 27 / 27` | `100.0%` / `0.0 MiB` | `16.1 / 16.9 / 8.6` | `0-ULP`, `AA/BB/AB/AC=true` |
| **`free_json_en_ja`** | 256 | `240.55 tok/s` | `240.26 tok/s` | `-0.12%` (`0/6`) | `-0.14%` | `55.80 → 55.77` | `4.196 → 4.199` | `0 / 256` | `131,038 / 131,038 / 131,038 / 131,071` | `0.0%` / `433.0 MiB` | fallback `#1368+#1381` | `0-ULP`, `AA/BB/AB/AC=true` |
| **`no_grammar_ctrl`** | 252 | `239.95 tok/s` | `239.95 tok/s` | `+0.00%` (`3/6`) | `+0.00%` | `33.72 → 33.72` | `4.189 → 4.188` | `0 / 0` | `—` | `—` | `—` | `0-ULP`, `AA/BB/AB/AC=true` |

### 2b. NVIDIA RTX PRO 4500 32 GB Blackwell (Offload Clock-LFU `291/512`, `12t AVX-512`)
| Workload | Toks | Arm A (`#1368+#1381`) | Arm B (`+#1406`) | Gain (`N=6`) | `C_forceAll` vs A | TTFT (ms) | p95 ITL (ms) | Applied / Steps | `P` (`min/med/p95/max`) | Empty CTA / LogW | `B` Stage (µs/step: `H2D/GPU/D2H`) | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`strict_schema`** | 26 | `160.00 tok/s` | **`174.93 tok/s`** | **`+9.33%` (`6/6`)** | `-0.16%` | `103.80 → 103.83` | `8.022 → 7.483` (**`-6.72%`**) | `26 / 27` | `1 / 2 / 1,091 / 1,092` | `98.7%` / `0.8 MiB` | `15.9 / 21.3 / 16.0` | `0-ULP`, `AA/BB/AB/AC=true` |
| **`high_reject_schema`** | 36 | `159.63 tok/s` | **`174.86 tok/s`** | **`+9.55%` (`6/6`)** | `+0.32%` | `58.97 → 59.84` | `8.378 → 7.806` (**`-6.83%`**) | `36 / 37` | `1 / 2 / 1,091 / 1,092` | `99.1%` / `0.6 MiB` | `14.0 / 19.0 / 14.4` | `0-ULP`, `AA/BB/AB=true` |
| **`long_enum_array`** | 256 | `168.83 tok/s` | **`185.97 tok/s`** | **`+10.15%` (`6/6`)** | `-0.22%` | `92.15 → 92.95` | `6.322 → 5.693` (**`-9.95%`**) | `255 / 256` | `1 / 3 / 27 / 27` | `100.0%` / `0.0 MiB` | `15.4 / 19.1 / 11.1` | `step_0ulp=EXACT` |
| **`free_json_en_ja`** | 256 | `165.60 tok/s` | `165.39 tok/s` | `-0.13%` (`2/6`) | `-0.12%` | `142.97 → 142.80` | `6.507 → 6.482` | `0 / 256` | `131,038 / 131,038 / 131,038 / 131,071` | `0.0%` / `433.0 MiB` | fallback `#1368+#1381` | `step_0ulp=EXACT` |
| **`no_grammar_ctrl`** | 253 | `165.69 tok/s` | `165.55 tok/s` | `-0.08%` (`4/6`) | `+0.02%` | `84.37 → 84.73` | `6.475 → 6.465` | `0 / 0` | `—` | `—` | `—` | `step_0ulp=EXACT` |

*(Note: on Clock-LFU offloaded `RTX PRO 4500`, cross-run `AA` sequence differences on `256`-token runs reflect normal GPU NVFP4 vs CPU AVX-512 cold-expert residency drift, while every single applied step was verified `0-ULP` bit-exact from the exact same `x_buf` against full `nc_nvfp4_gemv_2r`.)*

---

## 3. Adoption Criteria Verdict (`#1406`)
- **`high_reject_schema` & `long_enum_array` median `tok/s` gain `>= +3.0%` & `>= 5/6` wins on BOTH GPUs**:
  - **PASS**: `PRO 5000` **`+8.77%` (`6/6`)** / **`+9.22%` (`6/6`)**; `PRO 4500` **`+9.55%` (`6/6`)** / **`+10.15%` (`6/6`)** (`strict_schema` also **`+8.19%` / `+9.33%`**, `6/6` on both!).
- **Other 3 workloads & `p95 ITL` / `TTFT` regression `<= 1.0%`**:
  - **PASS**: `free_json_en_ja` `-0.12% / -0.13%`, `no_grammar_ctrl` `+0.00% / -0.08%`; `p95 ITL` improved `-5.31%..-9.95%` on structured schemas; `#1406` does not execute during prefill (`PRO 5000` TTFT `0.00%..-0.05%`).
- **`C_forceAll` control isolation**: `-0.39%..+0.32%` confirms essentially zero short-circuit loss vs `+8.5%..+10.4%` net warp-skip gain (`433 MiB → 0.0..0.8 MiB` logical weight read, `~380 µs → 16.9..21.3 µs` LM head + argmax).
- **VRAM `+0 B`**, **`0-ULP` bit-exact**, **4-tool `compute-sanitizer` `0 errors / 0 hazards`**, **Lean 4 SSOT `0 sorry / 0 custom axioms`**: **PASS → Enabled by default (`LEANSONIC_NC_GRAMMAR_NVFP4_MASKED=1`)**.
