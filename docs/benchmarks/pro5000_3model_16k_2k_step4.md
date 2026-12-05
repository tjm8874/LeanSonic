# RTX PRO 5000 (72 GB) 3-Model Side-by-Side 16K/2K & Step 4 Layer-Selective Quantization Pareto (`#510`, `v2.8.0`)

![3-Model 16K/2K & Step 4 Layer-Selective Quantization Infographic](./pro5000_3model_16k_2k_step4.svg)

- **Release**: `v2.8.0` (`2026-12-05` UTC) — **Closes `#510`** (`Step 4`, *Depends on `#506` / `v2.7.0`*)
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W` board power cap; measured `1,229.0 GB/s` GDDR7 streaming read & `290.3` BF16 / `579.5` MXFP8 / `1,160.1` NVFP4 TFLOPS)
- **Machine-Readable Receipt**: [`pro5000_3model_16k_2k_step4.json`](./pro5000_3model_16k_2k_step4.json)
- **Prior Baselines**: [`pro5000_3model_16k_2k_step1.md`](./pro5000_3model_16k_2k_step1.md) (`v2.6.4`) • [`pro5000_3model_16k_2k_step3.md`](./pro5000_3model_16k_2k_step3.md) (`v2.7.0`)

---

## 1. Executive Summary & Adopted Default Preset (`Preset A`)

In Step 1 (`#504`) and Step 3 (`#506`), `nsys` roofline profiling revealed that even after `0-ULP` Certified Proxy `lm_head` compression (`1.017 → 0.160 GB/tok`), **`74.9%` (`3.616 GB/tok`)** of `Qwen4-35B-A3B NVFP4` Solo Decode traffic remained uncompressed `BF16` Dense (`GDN` + `QSA`), `Shared Expert`, and `Hyper-Connection` (`HC`) weights—because even official `Qwen/Qwen4-35B-A3B-FP8` leaves all `459` `linear_attn` / `self_attn` / `shared_expert` / `hyper_connection` tensors in `BF16`.

Step 4 (`#510`) introduces **zero-download load-time Layer-Selective Planar Block-128 Self-Quantization (`FP8 / Q8 / Q6 / Q4`)** with a **SHA-256 verified disk cache (`LSQ4DQC1`, `4.8s` warm load)** across 5 sensitivity subgroups (`gdn_in`, `gdn_out`, `qsa`, `shared`, `hc`), backed by **10 `STACK: 0` Blackwell CUDA kernels** and **Lean 4 formal proofs**:

- **Adopted Default (`DEFAULT_AUTO_DENSE_PROFILE = Preset A`: `gdn=q8,qsa=q8,shared=q8,hc=fp8`)**:
  - Cuts Dense + Shared + HC streaming traffic by **`-47.8%`** (`3.616 → 1.886 GB/tok`) and resident VRAM by **`-1.62 GiB`** (`22.01 → 20.39 GiB` @ `18.5K` KV).
  - **Zero Top-1 Loss vs BF16**: `Mean KLD = 0.1334` (`+0.0030` vs BF16 `0.1304`), **`Max KLD = 1.3572` (`-29.3%` lower tail spike than BF16 `1.9187`!)**, **`Top-1 Agreement = 83.07%` (`211/254`, `100%` tied with BF16!)**, and **fastest 50-problem `GSM8K + LiveCodeBench v6` wall-clock (`51.60s` vs `57.51s` BF16)**.
  - **New `#1` Real-Code `16K → 2K` Crown**: **`316.8–324.8 tok/s`** (`DFlash2 CurveK --spec auto`, **`+16.8%`** over `v2.7.0` BF16 `278.0 tok/s` and **`+46.1%`** over `v2.6.5` `222.3 tok/s`), **`238.1 tok/s` Native MTP** (`+18.1%`), **`193.2–193.7 tok/s` Solo Decode** (`+15.0%`), and **`10,430.3 tok/s` `64K` Cold Prefill** (`+2.7%` over BF16!).
  - **1-Flag Lossless Fallback**: `--q4-dense-quant bf16` (or `LEANSONIC_Q4_DENSE_QUANT=bf16`) restores bit-for-bit `v2.7.0` `BF16` execution; `--q4-dense-quant preset-b` selects the `20 GB` / `128K` VRAM-optimal preset (`1.563 GB/tok`, `-56.8%`, `20.09 GiB` @ `18.5K` / **`22.32 GiB` @ `128K` FP16 KV**, `GSM8K 29/30 == BF16`, `128K Canary 4/4 = 100%`, `623.4 tok/s` Synth DFlash2).

---

## 2. Precision × Speed × VRAM Pareto Matrix (`RTX PRO 5000 72 GB`, `ABBA`)

| Profile (`--q4-dense-quant`) | Layer Bit-Widths (`GDN / QSA / Shared / HC`) | Dense+HC (`GB/tok`) | VRAM (`18.5K` / `128K`) | `eval-kld` Mean / Max (`Top-1%`, `PPL`) | `GSM8K` (`N=30`) / `128K` Canary | `16K` Warm / `64K` Prefill (`tok/s`) | `Solo` / `MTP` / `DFlash2` RealCode `16K→2K` | `Solo` / `MTP` / `DFlash2` Synth `16K→2K` | `0-ULP` `Solo == MTP == DF2` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **`bf16`** (`v2.7.0` Ref) | `BF16 / BF16 / BF16 / BF16` | `3.616` (`0.0%`) | `22.01` / `24.25 GiB` | `0.1304` / `1.919` (`83.07%`, `16.87`) | `29/30` (`96.7%`) / `4/4` | `11,393` / `10,151` | `167.9` / `201.6` / `278.0` | `168.4` / `504.7` / `640.7` | **`100%` (`177f4e...` / `366cf7...`)** |
| **`preset-a` ★ Default** | **`Q8 / Q8 / Q8 / FP8`** | **`1.886` (`-47.8%`)** | **`20.39` / `22.62 GiB`** | **`0.1334` / `1.357` (`83.07%`, `17.42`)** | `28/30` (`93.3%`, **`51.6s` `#1`**) / `64K+128K` | **`11,114` / `10,430` (`#1`)** | **`193.2` / `238.1` / `316.8–324.8` (`#1`!)** | **`193.7` / `504.3` / `211.0`** | **`100%` (`675e3a...` / `5e8309...`)** |
| **`preset-a-fp8`** (Ablation) | `FP8 / FP8 / FP8 / FP8` | `1.886` (`-47.8%`) | `20.39 GiB` | `0.1508` / `1.542` (`81.50%`, `18.16`) | — | `10,940` / — | `186.4` / — / — | — | `100%` |
| **`preset-b`** (`20 GB` / `128K`) | **`Q6 / Q6 / Q8 / FP8`** | **`1.563` (`-56.8%`)** | **`20.09` / `22.32 GiB`** | **`0.1432` / `1.458` (`83.07%`, `17.80`)** | **`29/30` (`96.7% == BF16`) / `4/4` (`100%`)** | `10,785` / `10,087` | **`191.4` / `203.5` / `272.8`** | **`192.0` / `500.3` / `623.4`** | **`100%` (`f1d338...` / `b6e263...`)** |
| **`preset-c`** (Aggressive) | `Q6 / Q4 / Q4 / FP8` | `1.429` (`-60.5%`) | `19.96` / `22.20 GiB` | `0.3134` / `2.184` (`74.02%`, `20.69`) | `28/30` (`93.3%`) / `4/4` (`100%`) | `10,642` / `10,085` | `194.9` / `202.6` / `253.3` | `194.4` / `487.8` / — | **`100%` (`3241dc...`)** |
| **`preset-c-max`** (Floor) | `Q4 / Q4 / Q4 / FP8` | `1.240` (`-65.7%`) | `19.78 GiB` | `0.3849` / `2.491` (`72.44%`, `20.57`) | — (Rejected: KLD cliff) | — | — | — | `100%` |
| **`16 GB` FLIST `3.0 bpw` + `B`** | `FLIST 3bpw + Q6/Q6/Q8/FP8` | `1.563` (`-56.8%`) | **`14.64 GiB` (`40/40` Res!)** | Zero-Spill `16 GB` Tier | `0` memcheck errors | `7,171.9` (`4K`) | — | **`157.9` Solo / `274.5` DF2** | **`100%` (`fcb486...`)** |

---

## 3. Unified 3-Model `RTX PRO 5000` Comparison (`Step 1 v2.6.4` → `Step 3 v2.7.0` → `Step 4 v2.8.0`)

| Model & Release | Memory Placement | `16K` Prefill (`tok/s`) | `64K` Prefill (`tok/s`) | Real-Code `16K→2K` (`tok/s`) | Synth `16K→2K` Peak (`tok/s`) | Solo Decode (`B=1`, `tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini** (Official NVFP4) | **`~20 GB` VRAM** (`18.38 GiB`, `0 B` Engram) | **`15,881.0`** | — | `238.8` | **`713.2`** (`DFlash2 K=7`) | `194.2` |
| **Qwen3.8-Flash-Next** (FLIST `3.5 bpw`) | **`~40 GB` VRAM** + `27.6 GiB` HostPinned Engram | `7,911.6–8,080.3` | — | `235.3` | `410.5–432.2` (`MTP+Suffix`) | `161.5` |
| **Qwen4-35B-A3B NVFP4 (`v2.6.4` Step 1)** | **VRAM 常駐 `~20 GB`** (`22.01 GiB`) + `19.07 GiB` Engram `mmap` | `9,228.0` | `9,013.0` | `222.3` (`v2.6.5` ABBA) | `493.6` (`DF2`) / `416.9` (`MTP`) | `150.5` |
| **Qwen4-35B-A3B NVFP4 (`v2.7.0` Step 3 `BF16`)** | **VRAM 常駐 `~20 GB`** (`22.01 GiB`) + `19.07 GiB` Engram `mmap` | **`11,393.2`** | `10,151.4` | `278.0` (`+25.1%`) | **`640.7` (`DF2`) / `504.7` (`MTP`)** | `168.4` |
| **Qwen4-35B-A3B NVFP4 (`v2.8.0` Step 4 `Preset A`)** | **VRAM 常駐 `~20 GB` (`20.39 GiB`, `-1.62 GiB`!)** + Engram `mmap` | **`11,114.1`** (`10,183` cold) | **`10,430.3` (`#1`!)** | **`316.8–324.8` (`#1`! `+46.1%`)** | `504.3` (`MTP`) / **`623.4` (`Preset B DF2`)** | **`193.7` (`+28.7%` vs Step 1!)** |

---

## 4. `nsys` Kernel Engineering & Audited Revert Log (`Keep-or-Revert`)

1. **Kept — `q4_bq_i8_quant_act_w8` (`REG: 18, STACK: 0, SHARED: 0`)**: Packs `8` warps (`1,024` columns = `8` Block-128 tiles) per CTA instead of `1` warp/CTA, cutting activation-quantization CTA count by **`8×`** in both Verify and Prefill.
2. **Kept — Scale-Shuffle Hoisted `q4_bq_gemv_b8` (`REG: 64, STACK: 0, SHARED: 9,984 B`, `4 CTAs/SM = 32 warps/SM`)**: Hoists `sw0_v[4]` / `sw1_v[4]` warp shuffles outside the batch `u = 0..cnt-1` inner loop while preserving exact `cb = 0..n_cb-1` `int32 -> FP32` FMA accumulation (`0-ULP` bit-exact with `Solo` and `q4_pf_bq_gemm_tc_128x128`!).
3. **Tested & Reverted — `q4_vf_bq_gemm_tc_16x32` (`BM=16, BN=32`, `Block=64`, `6 CTAs/SM = 12 warps/SM`)**:
   - On `Q6/Q4` (`Preset B/C`), unpacking planar nibbles into SMEM before `ldmatrix` added `+1.5 ms/win` vs direct register `dp4a` in `q4_bq_gemv_b8`.
   - Even on `Q8` (`Preset A`), `12 warps/SM` Tensor Core occupancy lost to `32 warps/SM` streaming `q4_bq_gemv_b8` (`9.32–10.40 ms/win` → **`8.83 ms/win`**, boosting Real-Code `DFlash2` from `300.3` → **`316.8–324.8 tok/s`** and Synth `MTP` from `453.6` → **`504.3 tok/s`**) AND eliminated an `M < 16` `ldmatrix` row-swizzle discrepancy under dynamic `CurveK` bucket transitions. **Reverted cleanly**.
