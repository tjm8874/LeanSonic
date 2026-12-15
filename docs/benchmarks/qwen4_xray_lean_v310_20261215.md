# LeanSonic `v3.1.0` Benchmark Receipt — `Nsys → cuda-xray → Evidence → Lean 4` Closed-Loop Optimization

- **Date:** 2026-12-15
- **Workflow:** `Nsys (--cuda-graph-trace=node)` → `cuda-xray analyze` (`sm_120a`) → `evidence/*.v1.json` → Lean 4 Theorem / `LowRustIR` (`plan_q4_gdn_wy_scan_v310_packed_ir`) → Dual-Blackwell Cold-L2 & E2E ABBA
- **Hardware:**
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `72 GB GDDR7`, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
  - `NVIDIA RTX PRO 4500 Blackwell` (`sm_120a`, `82 SMs`, `32 GB GDDR7`, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model:** `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `22.18–22.19 GiB`) + 5-layer `DFlash 2`
- **Structured Evidence Vault:**
  - [`evidence/qwen4_fp8_streamk_xray_v310.v1.json`](../../evidence/qwen4_fp8_streamk_xray_v310.v1.json)
  - [`evidence/qwen4_gdn_wy_scan_xray_v310.v1.json`](../../evidence/qwen4_gdn_wy_scan_xray_v310.v1.json)
  - [`evidence/qwen4_guided_spec_957_958_v310.v1.json`](../../evidence/qwen4_guided_spec_957_958_v310.v1.json)

## 1. Scientific Falsification & Pivot (`q4_pf_fp8_streamk_gemm`, `29.7%` of 16K Prefill)

`Nsys` identified `q4_pf_fp8_streamk_gemm` (`352.35 ms / 1,188.18 ms = 29.7%`, `402` calls) as #1 in 16K Prefill, and `cuda-xray analyze` flagged `238–240 regs` (`1 CTA/SM`, `16.7%` occupancy, `67,584 B` SMEM). Five `0-ULP` variants (`bit_diffs = 0`) were tested under Cold-L2 on both Blackwell GPUs:

| Candidate | Geometry / `cuda-xray` (`sm_120a`) | Pro 5000 `OutProj_16K` | Pro 5000 `SQ_4096` | Pro 4500 `OutProj_16K` | Verdict |
|---|---|---:|---:|---:|---|
| **`cand0` (Baseline)** | `BM=128 BN=128 BK=128 B=256`, `238 reg`, `16.7% occ`, `2.67 QMMA/ldm` | **`831.5 µs` (`330.6 TFLOP/s`)** | **`442.4 µs` (`310.7 TFLOP/s`)** | **`1,028.1 µs` (`267.4 TFLOP/s`)** | **KEEP (`~92%` SOL)** |
| `cand1` | `B=512 BK=128 2-stg`, `128 reg`, `33.3% occ`, `2.00 QMMA/ldm` | `-1.93%` | `-2.27%` | `-3.83%` | Refuted |
| `cand2` | `B=512 BK=64 3-stg (51.2 KiB <= 64 KiB)`, `126 reg`, `33.3% occ` | `-13.06%` | `-12.90%` | `-14.17%` | Refuted |
| `cand3` | `BM=64 B=256 2 CTA/SM (26.1 KiB <= 64 KiB)`, `128 reg`, `33.3% occ` | `-12.50%` | `-8.86%` | `-16.61%` | Refuted |
| `cand4` | `BM=64 BK=128 B=256 2 CTA/SM (50.2 KiB)`, `124 reg`, `33.3% occ` | `-4.02%` | `-0.92%` | `-9.69%` | Refuted |

**Formal Retraction:** Recorded as `fp8StreamkOccupancyHypRetractedV310` (`.retractedByCounterexample`) in `spec/LeanSonic/Core/Hypotheses.lean`; pivoted per `cuda-xray`'s `88% SOL` saturation veto to the non-saturated GDN WY scan wave-quantization cliff.

## 2. Theory-Verified Optimization (`q4_pf_gdn_wy_scan_128cta_b128` + Lean 4 `plan_q4_gdn_wy_scan_v310_packed_ir`)

`cuda-xray analyze` revealed `q4_pf_gdn_wy_scan_128cta_chunk64` (`Grid=96, Block=192, reg=196, smem=45,824 B, 1 CTA/SM, 12.5% occ`) suffers a **2-wave cliff** (`ceil(96 / smCount) = 2`) on every Blackwell GPU with `64 <= smCount <= 95` (`RTX PRO 4500` `82 SMs`, `RTX 5080` `84 SMs`, `RTX 5070 Ti` `70 SMs`) and 3 waves on `RTX 5060 Ti` (`36 SMs`). Lean 4 `gdn_wy_scan_v310_smem_and_wave_dominance` proves `q4_pf_gdn_wy_scan_128cta_b128` (`Grid=128, Block=128, reg=254, smem=41,984 B, 2 CTAs/SM, 0 wasted warps`) strictly reduces waves (`ceil(64 / smCount) < ceil(96 / smCount)`) while preserving `kid=0` (`64 KiB` L1 intact) on `smCount >= 96`:

| Workload / GPU | Base (`96×192`) | Lean `v3.1.0` (`plan_q4_gdn_wy_scan_v310_packed_ir`) | Delta | Wins | `0-ULP` Parity |
|---|---:|---:|---:|---:|---|
| **Isolated GDN WY Scan `B=16384` (Pro 4500, `82 SMs`)** | `2,102.8 µs` | **`1,275.4 µs`** (`kid=1`, `2→1` wave) | **`-39.35%` (`1.65×`)** | **`6/6`** | `S=0, O=0` bit diffs |
| **Isolated GDN WY Scan `B=4096` (Pro 4500, `82 SMs`)** | `542.7 µs` | **`340.5 µs`** (`kid=1`, `2→1` wave) | **`-37.26%` (`1.59×`)** | **`6/6`** | `S=0, O=0` bit diffs |
| **Isolated GDN WY Scan `B=2048` (Pro 4500, `82 SMs`)** | `283.6 µs` | **`184.8 µs`** (`kid=1`, `2→1` wave) | **`-34.84%` (`1.53×`)** | **`6/6`** | `S=0, O=0` bit diffs |
| **E2E `16K` Cold Prefill `NVFP4 KV` (Pro 4500, `N=5` ABBA)** | `17,513.4 tok/s` (`935.51 ms`) | **`17,916.8 tok/s` (`914.44 ms`)** | **`+2.30%` (`-21.07 ms`)** | **`5/5`** | `50feb7f029eb6d92` |
| **E2E `16K` Cold Prefill `INT8 KV` (Pro 4500, `N=5` ABBA)** | `17,147.2 tok/s` (`955.49 ms`) | **`17,544.9 tok/s` (`933.84 ms`)** | **`+2.32%` (`-21.65 ms`)** | **`5/5`** | `d02dc852628803e3` |
| **E2E `16K` Cold Prefill `NVFP4 KV` (Pro 5000, `N=3` ABBA)** | `27,732.0 tok/s` (`590.80 ms`) | **`27,729.1 tok/s` (`590.86 ms`)** (`kid=0`) | **`-0.01%` (`+0.06 ms`)** | `2/3` | `50feb7f029eb6d92` |

- **Expanded PTX MAP Audit (`sm_120a` & `sm_121a`)**: PASS (`0` violations).
- **Compute Sanitizer on `RTX PRO 4500` (`kid=1`)**: `memcheck --padding 65536` **`0 errors`**, `synccheck` **`0 errors`**.

## 3. `v3.1.0` Headline Benchmarks (`RTX PRO 5000 72GB`, `Qwen4-35B-A3B` Official NVFP4 `PresetB-Q6Q8`)

| Benchmark | `v3.1.0` Throughput | Latency | `0-ULP` SHA-256 Prefix |
|---|---:|---:|---|
| `16K` Cold Prefill (`NVFP4 KV`) | **`27,729.1 tok/s`** | `590.86 ms` | `50feb7f029eb6d92` |
| `16K` Cold Prefill (`INT8 KV`) | **`27,001.4 tok/s`** | `606.78 ms` | `d02dc852628803e3` |
| `64K` Cold Prefill (`NVFP4 KV`) | **`26,162.5 tok/s`** | `2,504.96 ms` | `d496a512b12aeeeb` |
| `C=1` Solo (`NVFP4 KV`, bundled fixture, `gen=256`) | **`298.5 tok/s`** | `3.35 ms/tok` | `9b3d25ab3f39e7b0` |
| `C=1` `DFlash 2` (`INT8 KV`, `spec=7`, bundled fixture, `gen=256`) | **`539.5 tok/s`** | `1.85 ms/tok` | `86116c29d5dc3893` |
| `C=1` Strict JSON Guided `DFlash 2` (`#957 + #958`, `N=10` ABBA) | **`449.33 tok/s`** (**`5.22×`**) | `5.77 ms` p95 ITL | `188/188` exact |
