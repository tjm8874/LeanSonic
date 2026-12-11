# Issue #742 Benchmark Receipt — QSA Long-Context Radix Decode/Verify, GDN 32-Row / `sm_121` 2-Warp `float4`, `DFlash 2` `LDS.128` & High-`M` Suffix Warmup (`2026-12-11`)

Clean-room Blackwell (`sm_120a` / `sm_121a`) adaptation of `kindlingai/tessera` (MIT) `#2931` / `#2933` / `#2928` / `#2889` for `Qwen4-35B-A3B`. Every track was evaluated independently on `NVIDIA RTX PRO 5000 72GB Blackwell` (`N = 5` interleaved ABBA, `100% 0-ULP` bit-exact SHA-256 parity) plus non-regression verified on `NVIDIA GeForce RTX 5070 Ti (16 GB)`.

## Per-Track Keep / Revert Decisions

| Track | Lever | Independent `N = 5` ABBA (`RTX PRO 5000 72 GB`) | `0-ULP` Parity | Decision |
|---|---|---|:---:|:---:|
| **Track 1** | Route all 4 QSA decode/verify Top-512 radix sites onto `q4_pf_qsa_select_top512_fast` (`21,696 B` SMEM, `2 CTAs/SM`, 3-pass `12+10+10` `float4` parallel radix with CUDA Graph device `step_meta`) + `__ldcs` & next-block prefetch on FP16 `idx_block_k` in `q4_vf_qsa_score_blocks` / `q4_ms_qsa_score_blocks_m` (exact FP16 preserved — no MXFP8 Top-K drift) | `64K DF2 +4.31% (5/5)`, `128K DF2 +8.67% (5/5)`, `64K Solo +6.53% (5/5)`, `C1 DF2 struct +0.04%` (non-regression) | Exact SHA-256 (`100%`) | **KEEP** |
| **Track 2** | Extend `q4_ms_gdn_verify_8col` to 32-lane warp-ballot ceiling (`M <= 32`, single-pass read-once `S_head`, `11,328 B` SMEM `4 CTAs/SM`) + `__ldcs`/next-tile prefetch + SM120 PDL chain (`ms_gdn_conv_norm_verify` → `ms_gdn_verify_8col` → `pf_gdn_out_norm`) + `q4_gdn_decode_step_sm121` (2-warp `64`-thread `float4` for `sm_121`) | `C32 NVFP4 +0.12% (4/5)`, `C16 INT8 +0.22% (5/5)` on top of Track 1 | `MULTISEQ CHECK PASS` + GPU `0-ULP` tests | **KEEP** |
| **Track 3** | `DFlash 2` `q4_df2_top16_part` `alignas(16)` `LDS.128` (`6` `LDS.128` instructions replacing scalar `LDS.32`) + High-`M` Dirac suffix verify bucket pre-warmup (`M = 16..=min(suffix_max + 1, chunk_cap, max_ctx, 256)`) at drafter load time | `C1 DF2 first-jump gen=16 +8.23% (37.72 → 34.85 ms, 5/5)`, `C1 DF2 struct gen=256 +0.80% (5/5)` on top of Track 2 | Exact SHA-256 (`100%`) | **KEEP** |

## Cumulative Final `N = 5` Interleaved ABBA (`main @ da5f0f9` vs `#742`, `RTX PRO 5000 72 GB`)

| Workload | Baseline Median | `#742` Median | Delta | ABBA Wins | `0-ULP` Parity |
|---|---:|---:|---:|:---:|:---:|
| `64K_DF2` (`spec=7, gen=64`, cumulative) | `885.40 tok/s` (`72.28 ms`) | **`968.00 tok/s`** (`66.12 ms`) | **`+9.33%`** | **`5/5`** | Exact SHA-256 (`5a4c5bec2fa9` / `85ac88d9bbea`) |
| `128K_DF2` (`spec=7, gen=64`, Track 1) | `786.20 tok/s` (`81.40 ms`) | **`854.40 tok/s`** (`74.90 ms`) | **`+8.67%`** | **`5/5`** | Exact SHA-256 (`4a1eaf5b9fec` / `7bb35cde7841`) |
| `64K_SOLO` (`spec=0, gen=64`, Track 1) | `217.60 tok/s` (`294.14 ms`) | **`231.80 tok/s`** (`276.04 ms`) | **`+6.53%`** | **`5/5`** | Exact SHA-256 (`5a4c5bec2fa9` / `04765c15a73b`) |
| `C1_DF2_firstjump_gen16` (Track 3 vs Track 2) | `424.20 tok/s` (`37.72 ms`) | **`459.10 tok/s`** (`34.85 ms`) | **`+8.23%`** | **`5/5`** | Exact SHA-256 (`8b551243aca7` / `da82170649e4`) |
| `C1_DF2_struct_gen256` (Track 3 vs Track 2) | `462.10 tok/s` (`553.99 ms`) | **`465.80 tok/s`** (`549.63 ms`) | **`+0.80%`** | **`5/5`** | Exact SHA-256 (`882773869ed3` / `5f57b4024bd1`) |
| `C32_DF2_code_nvfp4` (`gen=256`, cumulative) | `1,718.00 tok/s` (`4749.7 ms`) | **`1,720.40 tok/s`** (`4743.1 ms`) | **`+0.14%`** | **`5/5`** | `MULTISEQ CHECK PASS` (`5402/15706`) |
| `C16_DF2_code_int8` (`gen=256`, Track 2 vs Track 1) | `1,209.10 tok/s` (`3374.3 ms`) | **`1,211.80 tok/s`** (`3366.9 ms`) | **`+0.22%`** | **`5/5`** | `MULTISEQ CHECK PASS` (`2686/8425`) |

## Secondary 16 GB GPU Non-Regression (`RTX 5070 Ti 16 GB`)

- `Qwen4-35B-A3B` FLIST `3.0 bpw` (`PresetA-Q8FP8`, `--kv nvfp4`, Solo `gen = 256`, `repeat = 3`):
  - **`40/40 VRAM` Zero-Spill (`14.62 / 15.47 GiB`)**, `0 OOM`
  - Decode throughput: **`159.2 / 159.1 / 159.1 tok/s`** (`100%` bit-exact deterministic `tokens_sha256=dd93cb11...`, `final_logits_sha256=70d9faa1...`)

## 5 Machine Gates Summary

- **Gate 1 (Lean 4)**: `2,683` theorems across `41` modules (`0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS`, `leanchecker` + `con-ron --verified` accepted) — added `q4_qsa_radix_12_10_10_smem_2cta_safe`, `q4_ms_gdn_verify_32row_warp_ballot_safe`, `q4_gdn_decode_sm121_2warp_float4_coverage_safe`, `dirac_suffix_warmup_buckets_bounded_safe`, `dirac_suffix_warmup_buckets_concrete_742`, and `q4_df2_top16_lds128_alignment_safe` in `spec/LeanSonic/Proofs/PtxKernelSafety.lean`.
- **Gate 2 (SASS & Sanitizers & Attribution)**:
  - `sm_120a` & `sm_121a` `cuobjdump -res-usage`: `STACK: 0`, `LOCAL: 0` across all modified/added kernels (`q4_pf_qsa_select_top512_fast` `REG:51 SHARED:21696`, `q4_vf_qsa_score_blocks` `REG:64 SHARED:17408`, `q4_ms_gdn_verify_8col` `REG:63 SHARED:11328`, `q4_ms_gdn_conv_norm_verify` `REG:30 SHARED:1040`, `q4_pf_gdn_out_norm` `REG:22 SHARED:1040`, `q4_gdn_decode_step_sm121` `REG:66 SHARED:3120`, `q4_df2_top16_part` `REG:37 SHARED:2112` with `6` `LDS.128` instructions).
  - `CALL.REL.NOINC`: `0` on both `sm_120a` and `sm_121a`; odd-UR `LDGSTS.L2::cache_hint`: `0`.
  - `compute-sanitizer --tool memcheck --padding 65536`: `0 errors` (`C=1 DF2` & `C=16 MULTISEQ`).
  - `CREDITS.md` updated with `kindlingai/tessera` (`#2931`, `#2933`, `#2928`, `#2889`, MIT).
- **Gate 3/4/5**: `100% 0-ULP` SHA-256 parity + 4 new unit/GPU parity tests (`q4_pf_qsa_select_top512_fast_device_meta_0ulp_ties_742`, `q4_gdn_decode_step_sm121_0ulp_parity_742`, `q4_ms_gdn_verify_8col_m32_0ulp_parity_742`, `dirac_suffix_warmup_buckets_bounded_and_monotone_742`) + `RTX 5070 Ti 16 GB` Zero-Spill non-regression + `./tools/check_all_gates.sh` pass.
