# Issue #741 Benchmark Receipt — Qwen4 MoE Combine PDL Chain, HC Read Preload & 2-Stage Q6/Q8 MMA (`2026-12-11`)

Clean-room Blackwell (`sm_120a`) adaptation of `jesdga95/basalt` (MIT) commits `0d61bea73` / `9724cb601` / `774515b8f` / `354868317` for `Qwen4-35B-A3B`. Every lever was evaluated independently on `NVIDIA RTX PRO 5000 72GB Blackwell` (`N = 5` interleaved ABBA, `100% 0-ULP` bit-exact SHA-256 parity) plus non-regression verified on `NVIDIA GeForce RTX 5070 Ti (16 GB)`.

## Per-Track Keep / Revert Decisions

| Track | Lever | Independent ABBA (RTX PRO 5000) | Decision |
|---|---|---|:---:|
| **Track 1** | MoE Combine PDL chain (`q4_pf_quant_nvfp4_2term` → `q4_vf_moe_nvfp4_down_mxf4_n8` / `q4_pf_moe_nvfp4_down_w4a4_bm64` → `q4_vf_moe_reduce8_shared` → `q4_hc_norm4`, `q4_pf_bq_gemm_tc_64x128`) + pre-`pdl_wait` independent preloads | `C1 Solo +0.87% (5/5)`, `C1 DF2 +0.22% (5/5)`, `C32 NVFP4 +0.14% (5/5)`, `C16 INT8 +0.06% (4/5)` | **KEEP** |
| **Track 2 (v1)** | `cp.async` + 15 `__syncthreads()` in `multi4_tc_b8` + `BK=64` split in `tc_m16` | `C1 DF2 -1.51% (0/5)` (`PresetB-Q6Q8` Dense is `Q6`, barriers hurt independent warps) | **REVERT** |
| **Track 2A** | `q4_vf_bq_gemm_tc_m16` `small_m` 2-stage `sr.m8` (`15,360 B` SMEM, `4 CTAs/SM` in `64 KiB` L1, 1 barrier/step across Q8/Q6/Q4) + pre-`pdl_wait` & zero-`__syncthreads()` `w_sc_f16` prefetch in `multi4_tc_b8` | `C1 DF2 struct +0.95% (5/5)` on top of Track 1 | **KEEP** |
| **Track 2B** | `pf64_ctas >= 64` SM-saturation guard routing L2-hot `rows <= 1024` shapes at `C=16/C=32` from `16–20`-CTA `pf_bq_gemm_tc_64x128` to `q4_vf_bq_gemm_tc_m16` (`>= 32×` CTA parallelism, `100% 0-ULP`) | `C32 NVFP4 +1.07% (5/5)` on top of Track 1 | **KEEP** |
| **Track 3** | `DFlash 2` parallel candidate walk (`q4_df2_select` / `q4_df2_select_batch`) | Already 512-thread (16-warp) parallel; `nsys` GPU share is `1.12 ms (0.3%)` at `C=1` and `1.28 ms (0.1%)` at `C=32` (`< +0.5%` theoretical ceiling) | **SKIP** |

## Cumulative Final `N = 5` Interleaved ABBA (`v2.24.0` vs `#741`, `RTX PRO 5000 72 GB`)

| Workload (`gen = 256`) | `v2.24.0` Median | `#741` Median | Delta | ABBA Wins | `0-ULP` Parity |
|---|---:|---:|---:|:---:|:---:|
| `C1_SOLO_nvfp4` | `274.50 tok/s` | **`276.50 tok/s`** | **`+0.73%`** | **`5/5`** | Exact SHA-256 (`26614f08...` / `5658c2ce...`) |
| `C1_DF2_struct` | `357.70 tok/s` | **`361.90 tok/s`** | **`+1.17%`** | **`5/5`** | Exact SHA-256 (`e67398ef...` / `07087bea...`) |
| `C1_DF2_conv` | `390.00 tok/s` | **`394.60 tok/s`** | **`+1.18%`** | **`5/5`** | Exact SHA-256 (`edb3b7c5...` / `1fea45b6...`) |
| `C1_DF2_prose` | `297.60 tok/s` | **`301.10 tok/s`** | **`+1.18%`** | **`5/5`** | Exact SHA-256 (`916b9be5...` / `67c81365...`) |
| `C32_DF2_code_nvfp4` | `1,697.20 tok/s` | **`1,717.70 tok/s`** | **`+1.21%`** | **`5/5`** | `MULTISEQ CHECK PASS` (`0-ULP`) |
| `C16_DF2_code_int8` | `1,182.90 tok/s` | **`1,208.70 tok/s`** | **`+2.18%`** | **`5/5`** | `MULTISEQ CHECK PASS` (`0-ULP`) |

**Total**: **`30/30` ABBA wins**, **`100% 0-ULP` bit-exact parity**.

## Secondary 16 GB GPU Non-Regression (`RTX 5070 Ti 16 GB`)

- `Qwen4-35B-A3B` FLIST `3.0 bpw` (`PresetA-Q8FP8`, `--kv nvfp4`, Solo `gen = 256`, `repeat = 3`):
  - **`40/40 VRAM` Zero-Spill (`14.62 / 15.47 GiB`)**, `0 OOM`
  - Decode throughput: **`159.9 / 160.5 / 160.6 tok/s`** (`100%` bit-exact deterministic `tokens_sha256=6db306cc...`, `final_logits_sha256=fe76c3f2...`)

## 5 Machine Gates Summary

- **Gate 1 (Lean 4)**: `2,674` theorems across `41` modules (`0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS`, symbol isolation clean) — added `q4_pdl_chain_preload_safe`, `mutation_hc_norm4_null_branch_preload_rejected`, `q4_vf_bq_gemm_tc_m16_2stage_safe`, and `q4_pf64_sm_saturation_dispatch_safe` in `spec/LeanSonic/Proofs/PtxKernelSafety.lean`.
- **Gate 2 (SASS & Sanitizers)**:
  - `sm_120a` `cuobjdump -res-usage`: `STACK: 0`, `LOCAL: 0` on all 7 modified kernels (`q4_hc_norm4` `REG:40`, `q4_vf_moe_reduce8_shared` `REG:32`, `q4_pf_bq_gemm_tc_64x128` `REG:117`, `q4_vf_bq_gemm_tc_m16` `REG:118 SHARED:15360`, `q4_vf_bq_gemm_multi4_tc_b8` `REG:70`, `q4_vf_moe_nvfp4_down_mxf4_n8` `REG:64`, `q4_pf_quant_nvfp4_2term` `REG:55`).
  - `CALL.REL.NOINC`: `0`; odd-UR `LDGSTS.L2::cache_hint`: `0`.
  - `compute-sanitizer --tool memcheck --padding 65536`: `0 errors` (`C=1 DF2` & `C=32 DF2`).
  - `compute-sanitizer --tool racecheck` (`q4_bq_kernels_0ulp_solo_verify_and_prefill_tc`): `0 hazards (0 errors, 0 warnings)`.
- **Gate 3/4/5**: Full `30/30` ABBA + `100% 0-ULP` + `RTX 5070 Ti 16 GB` Zero-Spill non-regression + `./tools/check_all_gates.sh` pass.
