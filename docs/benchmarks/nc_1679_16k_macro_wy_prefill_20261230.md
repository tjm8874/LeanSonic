# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) `16K` Resident Macro-Prefill `2 CTAs/SM` 8-Warp GDP WY Recurrence Optimization (`#1679`, `2026-12-30`)

## 1. Nsight Systems (`nsys`) Hotspot Diagnosis (`NVIDIA RTX PRO 5000 72 GB`)

- **Model**: `/models/canonical/nemochonk-nano-95b-a7b-preview` (`Mistral-5-Nano` / `NemoChonk-Nano-95B-A7B`, `40` blocks: `32` GDP + `8` DSA, `28` `512`-expert MoE + `4` Dense + native `3`-depth MTP, `dense = nvfp4+fp8head`, `kv = int8`, `b_macro = 16384`)
- **Lean 4 SSOT Module**: `spec/LeanSonic/Proofs/NemoChonkMacroWy1679.lean` (`13,271` Lean 4 theorems across `238` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `11` modularity warnings, Critical Domain `100.0%` / `0` magic literals, Aeneas `11/11`)
- **Pre-`#1679` `16,384`-Token Resident Macro-Prefill `nsys` Top Kernels (`wall = 1,274.82 ms`, `12,852.0 tok/s`, `98.5%` GPU busy)**:
  1. **`nc_gdp_wy_scan_c16` (`#1` kernel)**: **`193.73 ms` (`15.2%`)**, `n = 1,024`, `avg = 189.2 us`, `reg = 48`, **`userSmem = 40,512 B`**, `grid = (24, 4) = 96 CTAs`, `blk = 128`
  2. `nc_moe_grouped_w2_tc`: `185.24 ms` (`14.5%`), `n = 1,344`, `avg = 137.8 us`
  3. `cutlass3x_sm120_bstensorop_s16864gemm_...` (`cuBLASLt` NVFP4): `178.75 ms` (`14.0%`), `n = 6,307`
  4. `nc_dsa_mqa_prefill_fused16_int8`: `141.17 ms` (`11.1%`), `n = 256`, `avg = 551.4 us`
  5. **`nc_gdp_wy_prep_c16` (`#5` kernel)**: **`128.38 ms` (`10.1%`)**, `n = 1,024`, `avg = 125.4 us`, `reg = 94`, **`userSmem = 44,032 B`**, `grid = (24, 32) = 768 CTAs`, `blk = 128`
  - **Combined `#1 + #5` (`32`-layer GDP WY recurrence)**: **`322.11 ms` (`25.3%` of `16K` prefill, #1 subsystem)**!
  - **Root Cause**: Both `nc_gdp_wy_scan_c16` (`40,512 + 1,024 = 41,536 B`) and `nc_gdp_wy_prep_c16` (`44,032 + 1,024 = 45,056 B`) exceeded Blackwell `sm_120`'s `32,768 B` (`31,744 B` user + `1,024 B` driver-reserved) `2 CTAs/SM` threshold within the `64 KiB` L1-preserving SMEM carveout (`nc_gdp_wy_old_smem_violated_2cta_cliff_1679`), dropping residency to `1 CTA/SM` (`4 warps/SM = 8.3%` warp occupancy) and splitting `nc_gdp_wy_scan_c16`'s `96`-CTA grid across **2 serial waves** (`80 + 16` CTAs, leaving `64/80 = 80%` of SMs idle throughout Wave 2) with `10` unpipelined global-to-SMEM barriers per chunk (`320` stalls/launch).

---

## 2. Single-Lever Clean-Room Fix, SASS & Keep-or-Revert Log

1. **`nc_gdp_wy_prep_c16` (`__launch_bounds__(256, 2)`, `userSmem = 27,840 B`, `SHARED = 28,864 B <= 32,768 B`, `REG = 65`, `STACK = 0`, `STL/LDL = 0`, `CALL.REL.NOINC = 0` on `sm_120a` & `sm_121a`)**:
   - Tiles `s_k[48][68]` (`13,056 B`) + `s_q[16][68]` (`4,352 B`) + `s_a[48][52]` (`9,984 B`) + `s_beta/s_scale_m/s_g` (`448 B`) = `27,840 B <= 31,744 B` (`nc_gdp_wy_prep_smem_decomposition_exact_1679`), unlocking **`2 CTAs/SM` × `8 warps/CTA` = `16 warps/SM` (`4.0×` occupancy)** while preserving the full `64 KiB` L1 cache.
   - Restricts Step 2 `K @ K^T` to the `12` provably complete lower-triangular `m16n8` tiles (`nc_gdp_wy_lower_triangular_tile_filter_complete_1679`), runs Step 3 `(I + L)^-1` rows `m = 1..32` inside Warp 0 (`__syncwarp`) and `m = 33..47` across Warps `0..1` (`bar.sync 1, 64`, `nc_gdp_wy_two_warp_barsync_inversion_disjoint_1679`) while Warps `2..7` (`192` threads) concurrently preload `K` & `Q` (**`94 -> 1` full-CTA barrier**), and reuses resident `K[:, 64..127]` across Step 4 -> Step 5a.
   - *Keep-or-Revert Note*: Also tested register-prefetching `pf_k[0..2]` (`12` regs/thread) inside `nc_gdp_wy_prep_c16` (`REG: 65 -> 91`), which regressed isolated `1,024`-call `prep` from `91.45 ms -> 105.27 ms` because `768 CTAs` (`4.8` waves at `16 warps/SM`) already hid DRAM latency at `65` regs; reverted `prep` register-prefetch and kept `bar.sync 1, 64` (`130.00 -> 91.50 ms`, **`1.42×`**).
2. **`nc_gdp_wy_scan_c16` (`__launch_bounds__(256, 2)`, `userSmem = 31,744 B`, `SHARED = 32,768 B <= 32,768 B`, `REG = 128`, `STACK = 0`, `STL/LDL = 0`, `CALL.REL.NOINC = 0` on `sm_120a` & `sm_121a`)**:
   - Tiles `s_s[16][132]` (`8,448 B`) + `s_wk[32][132]` (`16,896 B`) + conflict-free odd-stride `s_ut[16][49]` (`3,136 B`) + dedicated `s_tqk[16][49]` (`3,136 B`) + `s_exp_g/s_exp_end[16]` (`128 B`) = exact `31,744 B` user SMEM (`32,768 B` total with `1,024 B` driver-reserved, `nc_gdp_wy_scan_odd_stride_bank_free_and_16b_aligned_1679`), collapsing all `24 × 4 = 96` CTAs from **`2` waves into `1` single wave** across all `48 <= sm < 96` Blackwell GPUs (`nc_gdp_wy_scan_single_wave_across_blackwell_skus_1679`).
   - Uses Warps `4..7` (`128` threads) to register-prefetch `Q_scaled`, `W_ch[32..47]`, and `K[0..31]` concurrently behind Warps `0..3` TF32 MMAs, scales `s_ut * s_exp_end` on the fly in registers (`-1` barrier, `0-ULP` exact), and pipelines chunk `c + 1`'s `W_{c+1}` / `T_{c+1}` / `G_{c+1}` across Stages 6–7 (**`190.95 -> 94.85 ms` isolated, `2.01×`**; **`193.73 -> 115.81 ms` in live `nsys` `16K` prefill, dropping from `#1` to `#5`**).
   - Also upgrades resident (`!is_offloaded()`) lazy `NcMacroPrefillScratch` growth cap to `NC_MACRO_B_XL_1387_SSOT` (`16,384`) so an earlier intermediate-length prompt (`513..1,536` tokens) never pins subsequent `16K`/`64K` prefills to `b_macro = 1,536`.

---

## 3. Gate 3 (`0-ULP` & Exact-Size `compute-sanitizer`) and Gate 4 (`N = 6` Interleaved Cold-Prefill `ABBA`)

- **Isolated Differential `0-ULP` & Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`**:
  - `B = 16`: `wy_ws` `0 / 240,000` diffs (`max_ulp = 0`), `state` `0 / 196,608` diffs (`max_ulp = 0`), `o_raw` `0 / 24,576` diffs (`max_ulp = 0`)
  - `B = 37` (non-multiple-of-16 partial tail): `wy_ws` `0 / 720,000` diffs (`max_ulp = 0`), `state` `0 / 196,608` diffs (`max_ulp = 0`), `o_raw` `0 / 56,832` diffs (`max_ulp = 0`)
  - `B = 512` (full macro sub-batch): `wy_ws` `0 / 7,680,000` diffs (`max_ulp = 0`), `state` `0 / 196,608` diffs (`max_ulp = 0`), `o_raw` `0 / 786,432` diffs (`max_ulp = 0`)
  - Exact-size `memcheck`: **Green = `0 errors` (`rc = 0`)**; Planted-fault `-16 B` **Red `prep` = `rc = 77`**; Planted-fault `-16 B` **Red `scan` = `rc = 77`**.

| Workload (`NVIDIA RTX PRO 5000 72 GB`, `dense = nvfp4+fp8head`, `kv = int8`) | Control (`HEAD` Baseline) | **Candidate (`#1679` `2 CTAs/SM` 8-Warp WY)** | Delta (`Wins`, Parity) |
| :--- | :---: | :---: | :---: |
| **Isolated `1,024×` `nc_gdp_wy_prep_c16` (`B = 512`)** | `130.00 ms` (`126.95 us`) | **`91.50 ms` (`89.35 us`)** | **`1.42×` (`-38.50 ms`, `100% 0-ULP`)** |
| **Isolated `1,024×` `nc_gdp_wy_scan_c16` (`B = 512`)** | `190.95 ms` (`186.48 us`) | **`94.85 ms` (`92.62 us`)** | **`2.01×` (`-96.11 ms`, `100% 0-ULP`)** |
| **Cold Prefill `16,384` Tokens (`N = 6` Interleaved `ABBA`, fresh uncached prefixes)** | `1,269.71 ms` (`12,903.8 tok/s`) | **`1,154.48 ms` (`14,191.6 tok/s`; warm `14,265.2`)** | **`+9.98%` (`-115.23 ms`, `6/6` wins)** |
| **Cold Prefill `65,536` (`64K`) Tokens** | `5,549.20 ms` (`11,810.0 tok/s`) | **`5,138.14 ms` (`12,754.8 tok/s`)** | **`+8.00%` (`-411.06 ms`)** |
| **Short Prefill `512` Tokens** | `70.29 ms` (`7,284.2 tok/s`) | **`67.03 ms` (`7,638.8 tok/s`)** | **`+4.87%` (`-3.26 ms`)** |
| **`Decode Solo 1` (`--spec 0`, `256` gen tokens)** | `242.2 tok/s` (`4.13 ms/tok`) | **`242.2 tok/s` (`4.13 ms/tok`)** | **`0.00%` (`100% 0-ULP` exact `out_ids`)** |
| **`Decode Spec 1` (`--spec 1`, `256` gen tokens)** | `795.6 tok/s` (`acc = 98.8%`, `step = 23.18`) | **`795.7 tok/s` (`acc = 98.8%`, `step = 23.18`)** | **`+0.01%` (`100% 0-ULP` exact `out_ids`)** |

### Cross-SKU Verification (`NVIDIA RTX PRO 4500 Blackwell 32 GB`, `56` SMs, Offloaded `291/512` Clock-LFU)

- `16,384`-token `kv = int8` macro-prefill (`b_macro = 16384`, `cold_ring = 8`): **`1,771.61 → 1,664.89 ms` (`9,248.1 → 9,840.9 tok/s`, `+6.41%`, `-106.72 ms`, `100% 0-ULP` exact `out_ids`)**, empirically confirming `nc_gdp_wy_scan_single_wave_across_blackwell_skus_1679` (`48 <= sm < 96`) on `56`-SM silicon.

---

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_NC_KV_INT8=1 \
  NC_MODEL_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview \
  cargo test --release -p leansonic-core --lib gpu_1679_nemochonk_16k_macro_prefill_wy_parity_and_perf -- --ignored --nocapture
```
