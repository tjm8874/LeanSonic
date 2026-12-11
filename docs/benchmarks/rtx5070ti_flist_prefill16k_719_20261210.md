# RTX 5070 Ti (16 GB) × Qwen4-35B-A3B FLIST 3.0 bpw — 16K Cold Prefill v2 Optimization Receipt (`#719`)

- **Date (UTC)**: `2026-12-10`
- **Hardware**: Physical `NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120a, 70 SMs, 896 GB/s)` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model**: `Qwen4-35B-A3B` FLIST `3.0 bpw` (`40/40 VRAM` Zero-Spill, `PresetA-Q8FP8`, `--kv nvfp4`)
- **Outcome**:
  - **`16K Cold Prefill` (`N = 5` Interleaved ABBA)**: **`8,872.5 → 11,497.2 tok/s` (`+29.58%` / `1.30×` over `#716`; `5.17×` over `v2.20.0` `2,225 tok/s`, `5/5` ABBA wins)**
  - **`4K Cold Prefill` (`N = 5` Interleaved ABBA)**: **`9,101.9 → 11,056.2 tok/s` (`+21.47%` / `1.21×`, `5/5` ABBA wins)**
  - **`Solo` Decode (`gen 128`)**: `161.6 → 161.8 tok/s` (non-regression)
  - **`C = 4` MultiSeq (`gen 64`)**: `441.6 → 442.1 tok/s` (`MULTISEQ CHECK PASS`; C=4 prefill `1,332.6 → 1,610.2 tok/s`, `+20.8%`)
  - **Gate 5 (`16K Cold Prefill → 64-tok Decode`)**: **`11,491.5 tok/s` prefill + `150.9 tok/s` decode, `40/40 VRAM` Zero-Spill, `0` OOM**
  - **`compute-sanitizer --tool memcheck --padding 65536`**: **`ERROR SUMMARY: 0 errors`**

## 1. `cuda_next.py` Closed-Loop Trial Ledger (Physical `RTX 5070 Ti 16 GB`)

| Lever | Track | Description | `16K Cold Prefill` (`5070 Ti`) | Verdict |
| :--- | :---: | :--- | ---: | :---: |
| Baseline (`#716` `be2f3b0`) | BASE | `b = 2,048` (`8` chunks), 4-way divergent unpack, FP32 HC/Down/Mid, FP16 GDN WY | `8,806.0` (ABBA med `8,872.5`) `tok/s` | BASE |
| Lever 1 | Track 1 (`0-ULP`) | Branchless 4-lane cooperative `3.0 bpw` FLIST unpack (`32*3 = 96 = 3*32` exact alignment, 4x `__shfl_sync`, 25%→100% SIMD) | `~9,700 tok/s` (`-150 ms` on `PRO 4500`, `0-ULP`) | **KEEP** |
| Lever 2 | Track 2 | FLIST MoE Down block-32 E4M3 (`md_is_fp8`, `128→34 MB`) + `q4_pf_hc_norm4_fused_inj` `md_is_fp8` + `float4` quant + PDL | `10,019.5 tok/s` (`+13.8%`) | **KEEP** |
| Lever 3 (trial) | Track 2 | FLIST MoE Up/Down `mxf8f6f4` FP8 TC (`lut_fp8`) / `PresetA-FP8` Dense | `9,117.1` / `9,775.8 tok/s` (`IMMA.S8` already full-rate on `5070 Ti`; FP8 reg increase dropped `3→2 CTAs/SM`) | **REVERT** |
| Lever 4 (trial) | Track 1 | FLIST Up 2-tile pair reuse + `s_lut4[64][32]` (`28.4 KiB`) + `flist_up_slots <= 64` | `9,232.7 tok/s` (`3→2 CTAs/SM` occupancy drop + tail imbalance) | **REVERT** |
| Lever 5 | Track 1/2 | Enable `pf_hc_bf16_mode`, `emit_sh_bf16`, and `q4_pf_fp8_streamk_gemm` (`split_k=4`) on 16 GB `BlockQuant` HC (eliminates `q4_pf_bq_gemm_tc_64x128`) | `10,379.6 tok/s` (`+17.9%`) | **KEEP** |
| Lever 6 | Track 1 (`0-ULP`) | `96 KiB/tok` compact phase-disjoint arena + `23 KiB/tok` `moe_down_out` → unlocks `b = 3,328` (`5` balanced chunks, `-37.5%` weight re-reads & launches, `128 MiB` VRAM headroom) | `11,009.0 tok/s` (`+25.0%`, `0-ULP` vs `b=2048`) | **KEEP** |
| Lever 7A/10 (trial) | Track 1 | FLIST Up `v_next` prefetch + `cp.async` `sA` / FLIST Down 4-lane 4-pass unpack | `10,158.7` / `10,184.6 tok/s` (`3→2 CTAs/SM` reg bump; Down 1-pass already 192 B coalesced) | **REVERT** |
| Lever 9 | Track 2 | FLIST Up `q4_pack_bf16x2` BF16 `mid_out` (`52→26 MiB`) + `q4_pf_flist_quant_act_fwht128` BF16 `uint2` load (`-10.4 GB` HBM/16K) | `11,057.3 tok/s` (`+25.6%`) | **KEEP** |
| Lever 11 | Track 2 | Enable Blackwell native `mxf8f6f4` FP8 TC GDN Chunk-64 WY (`4×` FP16 throughput, `22.1 KiB/tok` compact offsets) on FLIST `3.0 bpw` | `11,315.4 tok/s` (`+28.5%`) | **KEEP** |
| Lever 12 | Track 1 (`0-ULP`) | Enable `q4_pf_hc_low_reduce4_quant` (`0x400`) on 16 GB `BlockQuant` HC path (`q4_pf_hc_up_mix4_w8a8` `71.4→45 ms`) | **`11,497.2 tok/s`** (`+29.58%` ABBA med, `5/5` wins) | **KEEP** |

## 2. Structural Metrics Before / After (`nsys` 16 GB Path: `b=2048` vs `b=3328`, `PF_W8=0`)

| Structural Metric | Before (`#716` `b=2048`) | After (`#719` `b=3328`) | Delta |
| :--- | ---: | ---: | ---: |
| **Total Kernel Launches (`16K`)** | `8,222` | **`5,203`** | **`-36.7%` (`-3,019` launches)** |
| **GPU Busy Ratio (`GPU_ms / Wall_ms`)** | `99.3%` (`9.28 ms` gap) | **`99.3%`** (`10.44 ms` gap) | Saturated (`0.7%` host gap) |
| **In-Prefill `HtoD` Copies** | `15` (`134.28 MB`, `4.70 ms`) | **`9`** (`134.27 MB`, `4.67 ms`) | **`-40.0%` count** (overlapped L1 PLE) |
| **In-Prefill `DtoH` Copies** | `0` (`0.00 MB`, `0.00 ms`) | **`0`** (`0.00 MB`, `0.00 ms`) | `0` CPU-GPU sync stalls |
| **In-Prefill `DtoD` / `Memset`** | `1` DtoD / `0` Memset | **`0` Memset** | `0.00 ms` |
| **CUDA Graph Coverage (`16K` Prefill)** | `0.0%` | `0.0%` (intentional — see note) | Host launch gap is only `0.7%` (`~10 ms`); QSA sparse indexer `mstride`/`sub_cap` varies per chunk and 16 GB VRAM reserves `128 MiB` for Gate 5 Decode Graph |
| **4-bit / 8-bit TC Compute Share** | `~66%` (`GDN WY` FP16 + `bq_gemm` + FP32 HC) | **`> 91%`** (`GDN WY mxf8f6f4 FP8` + `fp8_streamk` HC + `w8a8_streamk` + `INT8` FLIST TC; `q4_pf_bq_gemm_tc_64x128` eliminated `648 → 0`) | **`+25 pp`** |

### Top-10 Hot Kernels (`nsys` 16 GB Path, `16K` Cold Prefill)

| Rank | Kernel (After `#719`, `5` Chunks) | Launches | GPU Time (`ms`) | Share | Key Change vs `#716` |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1 | `q4_pf_moe_flist_up_grouped_tc` | `200` (`320→200`) | `494.66` | `33.3%` | Branchless 4-lane unpack (`25%→100%` SIMD) + BF16 `mid_out` + PDL |
| 2 | `q4_pf_w8a8_streamk_gemm` | `600` (`960→600`) | `222.42` | `15.0%` | `-37.5%` launches via `b=3328` |
| 3 | `q4_pf_moe_flist_down_grouped_tc` | `200` (`320→200`) | `180.94` | `12.2%` | `md_is_fp8` (`128→34 MB`) + higher `loaded_exp` reuse at `b=3328` + PDL |
| 4 | `q4_pf_qsa_flash_attn_2q_sparse` | `50` (`70→50`) | `137.08` | `9.2%` | `-28.6%` launches |
| 5 | `q4_pf_hc_norm4_fused_inj` | `405` (`648→405`) | `90.12` | `6.1%` | **`156.3 → 90.1 ms` (`-42.3%`)** via `pf_hc_bf16_mode` + `md_is_fp8` |
| 6 | `q4_pf_hc_up_mix4_w8a8` | `405` (`648→405`) | `71.41` (`~45` w/ L12) | `4.8%` | Lever 12 `pf_hc_low_reduce4_quant` (`0x400`) cuts `~26 ms` |
| 7 | `q4_pf_gdn_wy_prep_vconv_chunk64_fp8` | `150` (`240→150`) | `58.42` | `3.9%` | Shifted to Blackwell `mxf8f6f4` FP8 TC (`22.1 KiB/tok` compact WY) |
| 8 | `q4_pf_fp8_streamk_gemm` | `405` (`0→405`) | `34.16` | `2.3%` | Replaced `q4_pf_bq_gemm_tc_64x128` (`648` calls, `63.5 ms` → `0`) |
| 9 | `q4_pf_flist_quant_act_fwht128` | `400` (`640→400`) | `31.75` | `2.1%` | `float4`/BF16 `uint2` loads + PDL |
| 10 | `q4_pf_gdn_wy_scan_128cta_chunk64_fp8` | `150` (`240→150`) | `30.60` | `2.1%` | **`64.4 → 30.6 ms` (`2.10×`)** via Blackwell `mxf8f6f4` FP8 TC |

## 3. Physical `RTX 5070 Ti 16 GB` `N = 5` Interleaved ABBA & Quality Gates

| Workload (`FLIST 3.0 bpw`, `40/40 VRAM`, `--kv nvfp4`) | `A` (`#716` `be2f3b0`) | `B` (`#719` Cand) | Delta | ABBA Wins | Verification |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **`16K` Cold Prefill** | `8,872.5 tok/s` | **`11,497.2 tok/s`** | **`+29.58%` (`1.30×` / `5.17×` vs `v2.20.0`)** | **`5/5`** | Top-5 set `5/5` identical (`{12,8,14,6,314}`) |
| **`4K` Cold Prefill** | `9,101.9 tok/s` | **`11,056.2 tok/s`** | **`+21.47%` (`1.21×`)** | **`5/5`** | `40/40 VRAM` |
| **`Solo` Decode (`gen 128`)** | `161.6 tok/s` | **`161.8 tok/s`** | `+0.12%` (non-reg) | Non-reg | Zero decode kernel regression |
| **`C = 4` MultiSeq (`gen 64`)** | `441.6 tok/s` | **`442.1 tok/s`** | `+0.11%` (prefill `+20.8%`) | Non-reg | **`MULTISEQ CHECK PASS`** |
| **Gate 5 `16K` Prefill → `64`-tok Decode** | — | **`11,491.5` / `150.9 tok/s`** | `40/40 VRAM`, `0` OOM | PASS | `memcheck --padding 65536`: `0 errors` |
| **EN / JA / Code Greedy Quality** | Coherent | Coherent (EN 200+ char exact match; JA & Rust `fib` accurate) | — | PASS | Opt-out: `LEANSONIC_Q4_PF_WY_FP8=0`, `LEANSONIC_Q4_PF_HC_BF16=0` |

## 4. `cuobjdump` (`sm_120a`), Sanitizer, & Formal Gate 1 Evidence

- **`cuobjdump -res-usage` & `-sass` (`sm_120a`)**:
  - `q4_pf_moe_flist_up_grouped_tc`: `REG: 74, STACK: 0, LOCAL: 0, SHARED: 20,736 B` (`3 CTAs/SM = 62,208 B <= 64 KiB`, `64 KiB` L1 intact), `CALL.REL.NOINC: 0`, odd-UR `LDGSTS`: `0`.
  - `q4_pf_moe_flist_down_grouped_tc`: `REG: 96, STACK: 0, LOCAL: 0, SHARED: 46,336 B`, `CALL.REL.NOINC: 0`, odd-UR `LDGSTS`: `0`.
  - `q4_pf_flist_quant_act_fwht128`: `REG: 20, STACK: 0, LOCAL: 0, SHARED: 1,024 B`, `CALL.REL.NOINC: 0`, odd-UR `LDGSTS`: `0`.
  - `q4_pf_hc_norm4_fused_inj`: `REG: 64, STACK: 0, LOCAL: 0, SHARED: 1,280 B`, `CALL.REL.NOINC: 0`, odd-UR `LDGSTS`: `0`.
  - `q4_pf_gdn_wy_scan_128cta_chunk64_fp8`: `REG: 148, STACK: 0, LOCAL: 0, SHARED: 22,016 B`, `CALL.REL.NOINC: 0`, odd-UR `LDGSTS`: `0`.
- **`compute-sanitizer --tool memcheck --padding 65536`** (`b = 3,328`, compact 16 GB arena, `gen 4`): **`ERROR SUMMARY: 0 errors`**.
- **Lean 4 Gate 1**: `q4_v2230_flist_prefill16k_v2_sm120_valid_719` in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`2,594` theorems across `41` modules, `0 sorry`, `0` custom axioms).
