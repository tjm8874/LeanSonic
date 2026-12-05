# RTX PRO 5000 (72 GB) 3-Model 16K/2K & Step 5 Roofline Acceleration (`#516`, `v2.9.0`)

![3-Model 16K/2K & Step 5 Roofline Infographic](./pro5000_3model_16k_2k_step5.svg)

- **Release**: `v2.9.0` (`2026-12-05` UTC) — **Closes `#516`** (`Step 5`, *Depends on `#510` / `v2.8.0` & `#511` / `v2.8.1`*)
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`; measured `1,229.0 GB/s` GDDR7 streaming read & `290.3` BF16 / `579.5` MXFP8 / `1,160.1` NVFP4 TFLOPS)
- **Machine-Readable Receipt**: [`pro5000_3model_16k_2k_step5.json`](./pro5000_3model_16k_2k_step5.json)
- **Prior Baselines**: [`pro5000_3model_16k_2k_step1.md`](./pro5000_3model_16k_2k_step1.md) (`v2.6.4`) • [`pro5000_3model_16k_2k_step3.md`](./pro5000_3model_16k_2k_step3.md) (`v2.7.0`) • [`pro5000_3model_16k_2k_step4.md`](./pro5000_3model_16k_2k_step4.md) (`v2.8.0`)

---

## 1. Executive Summary (`Step 1` → `Step 4` → `Step 5`)

Step 5 (`#516`, `v2.9.0`) eliminates the remaining Prefill compute/launch bottlenecks and Speculative/Solo Decode graph & SSM-copy overheads on `Qwen4-35B-A3B NVFP4`, propelling **`Qwen4-35B-A3B` (`20.39 GiB` VRAM + Host Engram `mmap`) to `#1` across all three `16K → 2K` Decode metrics (`Solo B=1`, `Real Technical Code`, and `Speculative Peak`)** on `RTX PRO 5000 (72 GB)` while lifting `16K` / `64K` / `128K` Prefill by **`+25.6%` to `+34.6%`** over `v2.8.0`:

| Model & Release | Memory Placement | `16K` Cold / Warm Prefill (`tok/s`) | `64K` / `128K` Prefill (`tok/s`) | Solo Decode (`B=1`, `tok/s`) | Real-Code `16K→2K` (`tok/s`) | Synth `16K→2K` Peak (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini** (Official NVFP4) | `~20 GB` VRAM (`18.38 GiB`, `0 B` Engram) | **`15,881.0`** / — | — | `194.2` | `238.8` | `713.2` (`DFlash2`) |
| **Qwen3.8-Flash-Next** (FLIST `3.5 bpw`) | `~40 GB` VRAM + `27.6 GiB` HostPinned Engram | `7,911.6–8,080.3` / — | — | `161.5` | `235.3` | `410.5–432.2` (`MTP+Suffix`) |
| **Qwen4-35B-A3B (`v2.6.4` Step 1)** | `22.01 GiB` VRAM + `19.07 GiB` Engram `mmap` | `9,228.0` / — | `9,013.0` / — | `150.5` | `222.3` (`v2.6.5`) | `493.6` (`DF2`) / `416.9` (`MTP`) |
| **Qwen4-35B-A3B (`v2.8.0` Step 4 `Preset A`)** | `20.39 GiB` VRAM + `19.07 GiB` Engram `mmap` | `10,182.9` / `11,114.1` | `10,430.3` / `9,935.0` | `193.7` | `316.8–324.8` | `504.3` (`MTP`) / `211.0` (`DF2`) |
| **Qwen4-35B-A3B (`v2.9.0` Step 5 `Preset A`) ★** | **`20.39 GiB` VRAM (`0 B` extra!)** + Engram `mmap` | **`13,708.6` / `14,301.7`** | **`13,101.1` / `12,045.6`** | **`207.3` (`#1`!)** | **`349.4` auto / `353.3` k=4 (`#1`!)** | **`797.3–809.6` (`DF2` `#1`!) / `604.5` (`MTP`)** |
| **Qwen4-35B-A3B (`v2.9.0` Step 5 `Preset B`)** | **`20.09 GiB` VRAM (`22.32 GiB @ 128K`)** | **`12,534.6`** / — | — | `204+` | **`305.7`** (`+12.1%` vs `v2.8.0`) | **`784.6`** (`+25.9%` vs `v2.8.0`) |

---

## 2. Four-Pillar Roofline Optimization Breakdown

1. **Native SM120a 2-Term `mxf4nvf4.block_scale` (`1,160 TFLOPS`) Prefill MoE (`04_mtp_nvfp4_and_qsa_index.cuh`)**:
   - `q4_pf_quant_nvfp4_2term` (`REG:55`), `q4_pf_moe_nvfp4_up_mxf4` (`REG:128, SMEM:28.50 KiB`), and `q4_pf_moe_nvfp4_down_mxf4` (`REG:96, SMEM:23.50 KiB`) run `2 CTAs/SM` (`16 warps/SM`) inside the default `64 KiB` carveout (`64 KiB` full L1 intact) using 2-term `(x_hi + x_lo)` activations stored inside dead `pf_qkv` / `pf_qkv_norm` (`0 B` extra VRAM, formally proved in Lean 4).
   - **Teacher-Forced `eval-kld` (`--q4-mode prefill-all`, `254` rows vs `Qwen4-35B-A3B BF16`)**: `Mean KLD = 0.1279` (`< 0.1334` solo decode), `P99 KLD = 0.6916` (lower than BF16-unpack `0.7914`), and **`Top-1 Agreement = 85.04%` (`216/254`, `+2` exact top-1 matches over BF16-unpack)**. Fallback: `LEANSONIC_Q4_NVFP4_PREFILL=bf16`.
2. **`0-ULP` Prefill Launch Fusion, Async `BM=128x64` TC & Double-Buffered Pinned PLE HtoD (`02`, `03`, `06`)**:
   - Fuses post-branch residual + RMSNorm + Block-128 INT8/FP8 quantization inside `q4_pf_hc_norm4` (`-80` launches/chunk) and post-SwiGLU quantization inside `q4_pf_shared_swiglu` (`-40` launches/chunk).
   - Upgrades `q4_pf_bq_gemm_tc_64x128` to 2-stage `cp.async.cg` (`BM=128, BN=64, Block=256`, `REG:115 <= 128`, `2 CTAs/SM`) and overlaps next-chunk CPU 128-shard PLE `mmap` gather with GPU execution via double-buffered pinned host buffers.
3. **`0-ULP` Solo & Verify Bandwidth/Occupancy Acceleration (`04`, `06`)**:
   - Adds `q4_bq_gemv_multi4_b8` (`REG:63`, fusing `GDN in_proj_qkv + z + a + b` and `QSA q + k + v + idx_qk` with single activation quantization), `q4_bq_gemv_1r_b8` (`REG:64`, `256` CTAs on `o_proj`/`out_proj`), `258`-CTA `q4_bq_hc_down_inj_b8`, distributed per-lane scalar Verify accumulators (eliminating `s_acc` SMEM stalls), and per-warp `w_hist[8][256]` + candidate-compacted `q4_qsa_select_top512_radix` (`56.14 KiB <= 64 KiB`).
4. **CUDA-Graphed `DFlash2` + `Zero-SSM-Copy` Speculative Verify (`qwen4_dflash2.rs`, `qwen4_mtp.rs`)**:
   - Captures all `68` `DFlash2` kernels per `(slot, n)` into `CapturedGraphExec` via device-resident `d_df2_meta`.
   - Replaces `30 × 4 MiB = 120 MiB` `gdn_ssm0` DtoD rollback copies + `171` eager replay launches with cached `rollback_graphs[k_keep]` (reading immutable `gdn_ssm0` directly via `ssm_in` in `q4_gdn_verify_8col`) and a 30-node `commit_ssm_graph` on full acceptance.
   - Fixes a latent `B = 16` (`--spec 15`) Layer-1 PLE snapshot bug (`ple_snaps` skipping `t = 15`), restoring `100.000%` `0-ULP` parity across all `spec = 0..15, auto`.
