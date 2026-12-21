# Issue #1303 — Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) 16 GB Consumer GPU Streaming & Live OS Free-VRAM Elastic Resizing

- **Date:** 2026-12-20
- **Issue:** [#1303](https://github.com/tjm8874/LeanSonic/issues/1303)
- **Lean 4 SSOT Module:** `spec/LeanSonic/Proofs/NemoChonkElasticVram1303.lean` (`8,436` total theorems across `135` modules, `0 sorry`, `0` custom axioms)
- **Model Checkpoint:** Official `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`59 GB` disk, official MXFP4 MoE loaded directly via algebraic `MXFP4→NVFP4`, `0.00%` skipped experts, `99.3015%` exact power-of-2 block scales)
- **Test Platforms:**
  - **16 GB Consumer Desktop:** `NVIDIA GeForce RTX 5070 Ti 16 GB` (`15.47 GiB` CUDA driver VRAM, `459 MiB` active desktop compositor) + `Intel Core i5-14400` (`6P+4E = 10` cores / `16` threads, **AVX2 + FMA**, no AVX-512) + `125 GiB` DDR5 Host RAM
  - **32 GB Workstation:** `NVIDIA RTX PRO 4500 32 GB Blackwell` (`31.37 GiB` CUDA driver VRAM) + `AVX-512` Host CPU

---

## 1. Architecture Summary

1. **Zero-Config 16 GB Consumer GPU Auto-Recipe (`<= 20 GiB` Tier, Lean 4 `nc_16gb_tier_active_1303_ir`):**
   - Auto-selects `NVFP4` dense projections (`2.48 GiB` trunk + scratch + `verify_ckpt`), Host-Mapped `tok_embeddings` (`0 MiB` VRAM, `0-ULP`), `INT8` DSA KV (`< 330 MiB` @ 64K), and `1,280 MiB` offload headroom (`nc_offload_headroom_for_vram_1303_ir`), leaving **`119/512` (`23.2%`) VRAM-resident expert slots/layer** (`10.88 GiB` expert cache, `1.19 GiB` live free VRAM at startup, `0 OOM`).
   - Releases idle `NcMacroPrefillScratch` immediately after prefill whenever live free VRAM dips below `low_wm` (`512 MiB`), eliminating `verify_ckpt` OOMs after 8K/16K macro prefill.
2. **AVX2 + FMA Cold-MoE Acceleration (`crates/leansonic-core/src/nemochonk_gpu/cpu_moe.rs`):**
   - Adds runtime-dispatched 8-wide **AVX2 + FMA** (`dot_nvfp4_row_avx2_768` / `dot_nvfp4_row_avx2_4096_sparse`) with `u128` ReLU² zero-block skipping for consumer Intel/AMD CPUs without AVX-512.
   - Auto-selects `16` logical threads on AVX2-only hybrid CPUs (`cpu_max_misses = 16`, `bg_promote_max = 4` on `<= 20 GiB` GPUs), delivering **`+13.4%` to `+18.3%`** decode speedup over `8t / M=8` across all prompts.
3. **Physical Step-Boundary Live OS Free-VRAM Elastic Resizing (`CUDA VMM 2 MiB` Granules):**
   - Backs each offloaded layer's `d_w1_data`, `d_w2_data`, `d_w1_scale`, and `d_w2_scale` with a contiguous `VmmBuffer` (`0` CUDA kernel edits, `0` pointer rebasing) reserved to the GPU's full theoretical slot ceiling (`0 B` physical VRAM for unmapped VA).
   - At **decode step boundaries only** (proven `at_step_boundary = false => Hold` in `nc_elastic_non_boundary_always_holds_1303`), samples `cuMemGetInfo` every `8` steps (`< 1 µs` amortized), applies the Lean-proven hysteresis state machine (`low_wm = 512 MiB`, `high_wm = 1,280 MiB`, `cooldown = 16`, floor `>= 40` slots covering `B=4` MTP verify), and physically calls `cuMemUnmap`+`cuMemRelease` (`step = 8` slots = `6 × 2 MiB` exact granules per weight plane = **`~696 MiB` returned to OS per step** across `29` MoE layers!) or `cuMemCreate`+`cuMemMap` with automatic OOM rollback on Grow.

---

## 2. Real-GPU Throughput (`RTX 5070 Ti 16 GB`, Zero Env Overrides, `0 OOM`)

| Workload (`RTX 5070 Ti 16 GB`, `119/512` = `23.2%` VRAM, `i5-14400` AVX2) | `gen=128` Cold Cache | `gen=512` Sustained | Notes |
| :--- | ---: | ---: | :--- |
| **8K Macro Prefill (`8,192` tok, `INT8` KV, `cuBLASLt` NVFP4)** | **`1.599 s` (`5,121.8 tok/s`)** | **`1.510 s` (`5,425.5 tok/s`)** | **`2.89×` faster** than reported `4.36 s` (`1,879 tok/s`) |
| **Code (`code`, Native 3-tok MTP)** | `63.23 tok/s` (`acc=1.94`) | **`66.36 tok/s`** (warm ABBA **`77.30 tok/s`**) | `hit_rate=67.5%`, `0.00%` skipped experts |
| **Structured JSON (`structured`, Native MTP + `#1297`)** | **`72.41 tok/s`** (`acc=2.95`) | **`70.02 tok/s`** (`acc=3.17`) | `hit_rate=65.2%` |
| **Prose (`prose`, Native MTP)** | `54.50 tok/s` (`acc=1.62`) | **`64.86 tok/s`** (`acc=1.98`) | `hit_rate=68.3%` |
| **Conversation (`conversation`, Native MTP)** | `60.26 tok/s` (`acc=1.88`) | `53.66 tok/s` (`acc=1.90`) | `hit_rate=62.3%` |

### Steady-State Overhead (`N=5` Interleaved ABBA: Elastic VMM OFF vs ON)

| GPU | Elastic OFF (Median) | Elastic ON (Median) | Delta | ABBA Wins |
| :--- | ---: | ---: | ---: | :---: |
| **`RTX 5070 Ti 16 GB` (`gen=512`, `code`)** | `77.30 tok/s` | `77.06 tok/s` | `-0.30%` (noise floor) | `3/5` |
| **`RTX 5070 Ti 16 GB` (`gen=128`, `code`)** | `72.56 tok/s` | `74.66 tok/s` | `+2.89%` | `4/5` |
| **`RTX PRO 4500 32 GB` (`gen=128`, `code`)** | `226.25 tok/s` | `232.93 tok/s` | `+2.95%` | `3/5` |

---

## 3. Live OS VRAM Pressure Simulation & Correctness / Sanitizer Verification

Mid-decode, an external competing `DeviceBuf` allocation is injected on GPU 0 (driving live OS free VRAM to `~256 MiB < 512 MiB` low watermark), then freed mid-generation:

| Test Platform & Mode | Competing Spike | Physical Shrinks / Released | Physical Grows / Reclaimed | Token Parity (`base == elastic`) | Status |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`RTX 5070 Ti 16 GB` (`gen=128`, `16K` ctx)** | `0.50 GiB` | `4` / **`2,784 MiB`** | `3` / **`2,088 MiB`** | **`128/128` (`100% 0-ULP`)** | **PASS (`0 OOM`)** |
| **`RTX 5070 Ti 16 GB` (`gen=512`, `8K` ctx)** | `0.84 GiB` | `11` / **`7,656 MiB`** | `12` / **`7,656 MiB`** | Slots `119 → 120`, `free_end=1.09 GiB` | **PASS (`0 OOM`)** |
| **`RTX PRO 4500 32 GB` (`gen=128`, `CPU=0` pure GPU)** | `1.53 GiB` | `1` / **`696 MiB`** | `1` / **`696 MiB`** | **`128/128` (`100% 0-ULP`)** | **PASS (`0 OOM`)** |
| **`RTX PRO 4500 32 GB` `compute-sanitizer --tool memcheck --padding 65536`** | `16.09 GiB` | `1` / **`696 MiB`** | `1` / **`696 MiB`** | **`48/48` (`100% 0-ULP`)** | **`0 errors`** |
| **`RTX PRO 4500 32 GB` `compute-sanitizer --tool synccheck`** | `16.43 GiB` | `1` / **`696 MiB`** | `1` / **`696 MiB`** | **`48/48` (`100% 0-ULP`)** | **`0 errors`** |

## 4. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_BENCH_NEMOCHONK_DIR=./weights/nemochonk-nano-95b-a7b-preview \
LEANSONIC_BENCH_CTX=8192 LEANSONIC_BENCH_GEN=512 LEANSONIC_NC_1303_MODE=all \
cargo test --release -p leansonic-core --lib \
  nemochonk_gpu::tests::nemochonk_1303_16gb_elastic_vram_bench_and_pressure -- --ignored --exact --nocapture
```
