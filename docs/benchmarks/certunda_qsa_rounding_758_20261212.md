# Issue `#758`: Certunda (`arXiv:2612.12468`) — Integer Base-2 Online Softmax Max & Certified Rounding Benchmark Receipt

- **Date**: `2026-12-12`
- **Issue**: `#758` (`Certunda` clean-room adaptation)
- **Target GPUs**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
  - `NVIDIA GeForce RTX 5070 Ti 16GB` (`sm_120a`, `70 SMs`, Driver `595.99.02`)
- **Target Model**: `Qwen4-35B-A3B` (`NVFP4` MoE, `PresetB-Q6Q8` & `BF16` dense, `NVFP4` & `FP16` KV)
- **Formal Verification (Gate 1)**: `2,952` Lean 4 theorems across `42` modules (`0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified` passed), adding `5` theorems in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`:
  - `q4_v2250_certunda_sm120_resources_758`
  - `certunda_int_base2_pow2_rescale_exact_758`
  - `certunda_certified_rounding_interval_sound_758`
  - `certunda_rne_grid_monotone_758`
  - `certunda_fp32_sum_order_counterexample_758`
- **SASS & Memory Safety (Gate 2 & 3)**:
  - `ci/audit_sass.py` on both `sm_120a` and `sm_121a`: **PASS** (`STACK: 0`, `STL/LDL: 0`, `CALL.REL.NOINC: 0`, `odd_UR_LDGSTS: 0`)
    - `q4_lm_head_certified_bf16`: `48` regs, `0 B` SMEM, `0` stack/spills (`sm_120a` & `sm_121a`)
    - `q4_lm_head_certified_q8`: `51` regs, `0 B` SMEM, `0` stack/spills (`sm_120a` & `sm_121a`)
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**

## 1. Track 1 — Integer Base-2 Running Maximum (`--qsa-int-max` / `LEANSONIC_QSA_INT_MAX=1`)

Replaces running FP32 maximum `m` with `M = ceil(score * log2(e))` and exact IEEE-754 power-of-2 bit-shift rescaling `2^(M_old - M_new)` (`0` mantissa rounding error in normal binary32 range, `0` SFU ops) across all QSA FlashAttention Prefill & Decode kernels (`q4_qsa_attn_decode`, `q4_qsa_attn_verify_dense_2q`, `q4_qsa_attn_reduce`, `q4_pf_qsa_flash_attn`, `q4_pf_qsa_flash_attn_2q`, `q4_pf_qsa_flash_attn_nvfp4`, `q4_pf_qsa_flash_attn_2q_sparse`, `q4_pf_qsa_flash_attn_2q_sparse_i8`, `q4_pf_qsa_flash_attn_2q_sparse_fp4`, `q4_pf_qsa_flash_attn_2q_pdl`).

### `N = 5` Interleaved ABBA Performance (`RTX PRO 5000 72GB`, `Qwen4-35B-A3B`)

| Workload | Profile | OFF Median (`tok/s`) | ON Median (`tok/s`) | Delta | Budget (`<= 1%`) |
| --- | --- | ---: | ---: | ---: | :---: |
| `16K` Cold Prefill | `PresetB` + `NVFP4` KV | `27,929.0` | `27,960.9` | **`+0.11%`** | PASS |
| `16K` Cold Prefill | `PresetB` + `FP16` KV | `25,467.7` | `25,495.1` | **`+0.11%`** | PASS |
| `16K` Cold Prefill | `BF16` dense + `FP16` KV | `21,883.3` | `21,847.3` | **`-0.16%`** | PASS |
| `C=1` Solo Decode (`128` tok) | `PresetB` + `NVFP4` KV | `279.91` | `278.17` | **`-0.62%`** | PASS |
| `C=1` Solo Decode (`128` tok) | `PresetB` + `FP16` KV | `280.88` | `278.16` | **`-0.97%`** | PASS |
| `C=1` Solo Decode (`128` tok) | `BF16` dense + `FP16` KV | `197.78` | `196.71` | **`-0.54%`** | PASS |

### Accuracy, `eval-kld` & Cross-Split-K (`S = 1` vs `4, 16, 32`) + Scope Caveat

- **Single-kernel OFF vs ON parity**:
  - `q4_qsa_attn_decode` (`S = 1`, `seq_len = 512`): `max_abs = 8.196e-8` (~1 ULP FP32)
  - `q4_pf_qsa_flash_attn` & `q4_pf_qsa_flash_attn_2q_pdl` (`B = 64`): `max_abs = 2.564e-5`
- **`eval-kld` (`BF16` dense, `FP16` KV)**:
  - OFF: `ppl = 13.665872`, `mean_kld = 1.004109`, `top1_agreement = 12/16 (0.75)`
  - ON: `ppl = 13.665919` (`+0.0003%`), `mean_kld = 1.004108` (`delta = -1.13e-6`), `top1_agreement = 12/16 (0.75)`
- **Cross-Split-K (`S = 1` vs `S = 4 / 16 / 32`)**:
  - `max_abs` reduced by **`-17.6%`** (`6.333e-8 -> 5.215e-8`).
  - **Empirical Confirmation of FP32 Non-Associativity Caveat**: Exact bit match across distinct split counts remains `5.1%–6.5%` in both modes (`~5.2e-8` residual), confirming `certunda_fp32_sum_order_counterexample_758` (`(2^24 + 1) - 2^24 != 2^24 + (1 - 2^24)`): exact power-of-2 rescaling eliminates rescaling rounding drift, while full split-order bit-invariance also requires fixed summation order or higher-precision accumulators.

## 2. Track 2 — Opt-In `--certified-rounding` (`LEANSONIC_CERTIFIED_ROUNDING=1`)

Two-pass certified BF16 rounding on `Qwen4` `lm_head` (`BF16` and `Q8`):
1. **Pass 1**: Fast FP32 warp-parallel dot product (depth `64 + 5 = 69` FMAs/adds for `D = 2048`) + running `S_abs = sum |w_k||x_k|`, sound outward-rounded interval `[__fsub_rd(y_fast, eps), __fadd_ru(y_fast, eps)]` (`eps = 1.0e-5 * S_abs + 1e-35`, `> 2.39×` above `gamma_70 / (1 - gamma_70)`).
2. **Pass 2**: Warp-cooperative 106-bit FP64 Knuth `TwoSum` double-double recomputation + true single-rounding `q4_f64_dd_to_bf16_rn` for boundary/cancellation rows, with atomic 64-bit `[recomputed, undecided_ties, total]` telemetry.

### Exact Oracle, Cross-Batch (`M = 1` vs `M = 16`) & Cross-SKU (`RTX PRO 5000` vs `RTX 5070 Ti 16 GB`)

| Kernel | Rows (`cols=2048`) | Oracle Mismatches | `M=1 == M=16` Diffs | `PRO 5000` Hash | `RTX 5070 Ti` Hash | Cross-SKU Match | Crafted Exact Ties |
| --- | ---: | ---: | ---: | --- | --- | :---: | ---: |
| `q4_lm_head_certified_bf16` | `4,096` (incl. midpoint/cancel) | **`0`** | **`0`** | `67dddae56462a3d3` | `67dddae56462a3d3` | **BIT-EXACT** | `2 / 2` |
| `q4_lm_head_certified_q8` | `4,096` | **`0`** | **`0`** | `449c25e8008ddfeb` | `449c25e8008ddfeb` | **BIT-EXACT** | `0` |

### `N = 5` Interleaved ABBA Performance & Real `248,320`-Vocab Telemetry (`RTX PRO 5000 72GB`, `128` decode tokens = `32,033,280` rows)

| Profile | `lm_head` Format | OFF Median (`tok/s`) | ON Median (`tok/s`) | Speed Ratio | Pass-2 Recompute Rate | `undecided_ties` | Greedy Match (`128` tok) | Full-Vocab KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `PresetB` + `NVFP4` KV | `Q8` | `279.92` | `168.22` | `0.601×` | `24.40%` (`7,815,142 / 32,033,280`) | `0` | **`128/128`** | `3.404e-5` |
| `PresetB` + `FP16` KV | `Q8` | `280.91` | `164.04` | `0.584×` | `25.80%` (`8,264,561 / 32,033,280`) | `0` | **`128/128`** | `3.871e-5` |
| `BF16` dense + `FP16` KV | `BF16` | `197.78` | `135.75` | `0.686×` | `23.89%` (`7,652,634 / 32,033,280`) | `0` | **`128/128`** | `3.150e-5` |
| Default OFF Overhead | `Q8` / `BF16` | `279.92` / `197.78` | — | **`1.000×` (`0.0%`)** | `0%` | `0` | **`128/128`** | `0.0` |
