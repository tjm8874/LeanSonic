# Issue #1402 — NemoChonk `M = 1` CertHead Dynamic Suspect Pool Reuse (`16,384 -> 262,144`, `+0 B` VRAM)

- **Date**: `2026-12-23`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `PCI_BUS_ID` GPU 1)
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`262,144` vocab, `3,072` dim, `KV=INT8`, `max_ctx=8192`)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/NemoChonkLongCertHead1398.lean` (`nc_cert_head_effective_max_suspects_1402_ir`, `nc_cert_head_pool_cap_exact_1402`, `nc_cert_head_max_suspects_zero_oob_1402`, `nc_cert_head_multi_row_disjoint_1402`) — `9,835` theorems / `145` modules (`0 sorry`, `0` custom axioms)
- **VRAM Delta**: **`+0 B`** (`d_suspect_rows` is already allocated as `16 × 16,384 × 4 B = 1,048,576 B = 262,144 i32` slots)
- **Correctness & Safety**:
  - `0-ULP` bit-exact across `cap ∈ {16384, 65536, 131072, 262144}` and forced-overflow `fault_mode=7` (fixed to directly force full-vocab scan independent of `max_suspects`).
  - `compute-sanitizer`: `memcheck --padding 65536` (`0 errors`, synthetic + real weights `P=2044 + fault_mode=7`), `racecheck` (`0 hazards`), `initcheck` (`0 errors`).

## 1. Empirical Suspect-Count Distribution (`M = 1` Greedy, `2,176` Steps per Head Format)

| Head Format | Workload (`n` steps) | `p50` | `p90` | `p95` | `p99` | `max` | `> 16K` Overflow | `> 64K` | `> 128K` | `> 200K` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `P=127` (`320`) | `35` | `12,077` | `42,805` | `122,098` | `162,183` | `27` (`8.4%`) | `12` (`3.8%`) | `3` (`0.9%`) | `0` (`0.0%`) |
| **BF16** | `P=2047` (`512`) | `83` | `19,211` | `82,552` | `132,341` | `176,673` | `55` (`10.7%`) | `33` (`6.4%`) | `6` (`1.2%`) | `0` (`0.0%`) |
| **BF16** | `P=2048` (`512`) | `103` | `18,923` | `83,507` | `136,401` | `166,670` | `55` (`10.7%`) | `31` (`6.1%`) | `7` (`1.4%`) | `0` (`0.0%`) |
| **BF16** | `P=4096` (`320`) | `89` | `8,546` | `67,348` | `104,496` | `142,585` | `28` (`8.8%`) | `17` (`5.3%`) | `1` (`0.3%`) | `0` (`0.0%`) |
| **BF16** | `P=7936` (`512`) | `106` | `20,894` | `70,930` | `141,823` | `165,606` | `53` (`10.4%`) | `32` (`6.2%`) | `6` (`1.2%`) | `0` (`0.0%`) |
| **MXFP8** (`nvfp4_fp8head`) | `P=2047..7936` (`1,856`) | `97–169` | `9.7K–29.2K` | `53.9K–87.9K` | `117.6K–136.3K` | `166,935` | `204` (`9.4%`) | `114` (`5.2%`) | `19` (`0.9%`) | `0` (`0.0%`) |

All `218 / 218` BF16 overflows (`min=16,566`, `p50=71,027`, `p95=149,759`, `max=176,673`) and `204 / 204` MXFP8 overflows (`p50=73,461`, `p95=139,037`, `max=166,935`) fall strictly below `262,144`, eliminating **100%** of full-vocabulary fallback scans on `M = 1` greedy steps.

## 2. Interleaved `N = 6` ABBA (`cap = 16,384` vs `cap = 262,144`, `gen = 64`)

### 2.1 BF16 LM Head (`dense=bf16`, `output_weight=bf16`)

| Case | Arm A `tok/s` (`16,384`) | Arm B `tok/s` (`262,144`) | `tok/s` Delta | Arm A `p95 ITL` | Arm B `p95 ITL` | `p95 ITL` Delta | Wins (`p95`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `P=2047_s77` | `119.10` | `120.61` | **`+1.26%`** | `9.97 ms` | `8.43 ms` | **`-15.47%`** | **`6/6`** |
| `P=2048_s77` | `119.04` | `120.21` | **`+0.98%`** | `9.97 ms` | `8.63 ms` | **`-13.45%`** | **`6/6`** |
| `P=7936_s77` | `118.32` | `119.80` | **`+1.25%`** | `10.00 ms` | `8.77 ms` | **`-12.33%`** | **`6/6`** |
| `P=2048_s202` | `118.26` | `120.29` | **`+1.71%`** | `9.98 ms` | `8.62 ms` | **`-13.62%`** | **`6/6`** |
| `P=127_s77` | `122.85` | `124.86` | **`+1.64%`** | `9.66 ms` | `8.34 ms` | **`-13.67%`** | **`6/6`** |
| `P=4096_s77` | `118.91` | `120.28` | **`+1.15%`** | `9.98 ms` | `8.74 ms` | **`-12.49%`** | **`6/6`** |

### 2.2 Effective MXFP8 LM Head (`LEANSONIC_NC_DENSE_QUANT=nvfp4_fp8head`)

| Case | Arm A `tok/s` (`16,384`) | Arm B `tok/s` (`262,144`) | `tok/s` Delta | Arm A `p95 ITL` | Arm B `p95 ITL` | `p95 ITL` Delta | Wins (`p95`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `P=2047_s77` | `211.69` | `218.74` | **`+3.33%`** | `7.19 ms` | `4.93 ms` | **`-31.42%`** | **`6/6`** |
| `P=2048_s77` | `211.61` | `217.99` | **`+3.01%`** | `7.19 ms` | `4.92 ms` | **`-31.63%`** | **`6/6`** |
| `P=7936_s77` | `217.94` | `219.37` | **`+0.66%`** | `4.56 ms` | `4.56 ms` | `0.00%` | `3/6` |
| `P=2048_s202` | `213.48` | `219.50` | **`+2.82%`** | `7.19 ms` | `4.98 ms` | **`-30.73%`** | **`6/6`** |
| `P=127_s77` | `226.59` | `234.20` | **`+3.36%`** | `6.88 ms` | `4.91 ms` | **`-28.59%`** | **`6/6`** |
| `P=4096_s77` | `213.07` | `218.06` | **`+2.34%`** | `7.19 ms` | `4.88 ms` | **`-32.15%`** | **`6/6`** |

## 3. Verdict & Reproduction

- **Verdict**: **DEFAULT ON** (`NC_CERT_HEAD_POOL_CAP_1402_SSOT = 262,144` for `M = 1` greedy; `M > 1`, Top-K, and `min_p` stay strictly `16,384` per row). Exceeds the `-5% p95 ITL` adoption bar by `2.5x–6.3x` with `+0 B` VRAM and `0-ULP` parity.
- **Repro**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_NC_KV_INT8=1 LEANSONIC_CTX=8192 NC_1402_PAIRS=6 NC_1402_STEPS=64 \
    cargo test --release -p leansonic-core --lib bench_1402_nc_cert_head_m1_cap_audit -- --ignored --nocapture
  ```
