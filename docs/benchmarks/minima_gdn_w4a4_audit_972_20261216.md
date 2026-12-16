# Issue #972 Empirical Audit Receipt: MINIMA GDN Linear-Layer NVFP4 W4A4 Sensitivity & Prefill Ceiling (Qwen3.8-Flash-Next & Qwen4-35B-A3B)

- **Date**: 2026-12-16
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs)
- **Scope**: Clean-room empirical audit of MINIMA (`arXiv:2609.04098`) GDN linear-projection W4A4 quantization and fused global-scale mismatch across all 36 GDN layers of `Qwen3.8-Flash-Next` (`qwen38-z24`) and all 30 GDN layers of `Qwen4-35B-A3B` (`BF16` / `NVFP4`). GDN recurrent state precision (`FP32` / `StateTier`) and KV cache scaling (`--kv` / Hadamard) are explicitly excluded per Issue `#972`.
- **Verdict**: **REJECT / DO NOT IMPLEMENT Qwen3.8 GDN W4A4** (keep existing W4A8/MXFP8 + FP16 gate path on Qwen3.8 and existing opt-in `--prefill-dense-nvfp4` on Qwen4).

---

## 1. Architectural & Checkpoint Storage Findings

1. **`Qwen3.8-Flash-Next` canonical checkpoints are already 4-bit asymmetric affine on disk**:
   - Both `qwen38-z24` and `qwen38-flist-3.5bpw` store all 5 GDN linear projections (`in_proj_qkv` `[10240, 2560]`, `in_proj_z` `[6144, 2560]`, `in_proj_a` `[48, 2560]`, `in_proj_b` `[48, 2560]`, `out_proj` `[2560, 6144]`) as 4-bit affine `group_size=32` (`U32` + BF16 `scales` and `biases`).
   - LeanSonic's current prefill path (`crates/leansonic-core/src/qwen38_gpu/prefill_impl.rs`) already executes `Q, K, V, Z` (`16,384` rows) and `out_proj` (`2,560 × 6,144`) via Blackwell MXFP8 (`q38_prefill_mxfp8_gemm_128`) or Block-32 INT8 (`q38_prefill_i8_gemm_128`), keeping only the `96`-row recurrence gates (`in_proj_b[48] + in_proj_a[48]`) in FP16 (`q38_prefill_packed_gemm_64x128`).
   - Converting these already-4-bit asymmetric weights into symmetric NVFP4 (`E2M1` + `UE4M3` block-16) causes **double quantization**, adding `7.67%–9.23%` relative L2 weight distortion on top of the checkpoint's baseline 4-bit error (14× higher than Block-32 INT8 `0.57%–0.74%` and 3.4× higher than rowwise FP8 `2.50%–2.64%`).
2. **`Qwen4-35B-A3B` already has opt-in selective NVFP4 GDN (`--prefill-dense-nvfp4`)**:
   - `crates/leansonic-core/src/qwen4_gpu/weights.rs` (`quant_pair_bf16_nvfp4`, `quant_bf16_slice_nvfp4`) already runs **`V [4096, 2048] + Z [4096, 2048]` and `out_proj [2048, 4096]` = 74.7% of Qwen4 GDN linear GEMM FLOPs** in native Blackwell `mxf4nvf4` (`q4_pf_nvfp4_streamk_gemm`), while keeping `Q + K` (`24.9%` FLOPs) in FP8 (`2.60%` vs `9.25%` rel-L2) and `in_proj_a + in_proj_b` (`0.39%` FLOPs) in BF16.
3. **Fused Global-Scale Mismatch Audit (MINIMA Section 1.3)**:
   - Across all GDN layers, cross-module `amax` ratios reach `1.77×` (`V+Z` on Qwen4), `4.04×` (`QKVZ` on Qwen4), `2.74×` (`QKVZ` on Qwen3.8), and `2.94×` (`A/B` on Qwen3.8).
   - However, LeanSonic's `q4_pf_quant_nvfp4_1term` (`weights.rs`) allocates **per-row FP32 global scales (`gs[tot_rows]`)** rather than a single shared per-tensor global scale. Consequently, LeanSonic's fused `V + Z` NVFP4 projection (`attn_in_vz`) is **structurally immune to MINIMA's fused global-scale mismatch** (`V` `9.28%` and `Z` `9.31%` remain completely decoupled per output row).

---

## 2. Full-Model Per-Projection Weight Quantization Sensitivity

### 2.1 `Qwen3.8-Flash-Next` (`qwen38-z24`, all 36 GDN layers)

| Projection | Shape | GDN FLOP Share | NVFP4 (per-row) Rel-L2 | NVFP4 (per-tensor) Rel-L2 | INT8 (blk-32) Rel-L2 | FP8 (row) Rel-L2 | Mean `amax` | `amax/rms` | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q` | `[2048, 2560]` | 9.05% | `8.85%` (max `9.20%` @L2) | `8.87%` | `0.63%` | `2.61%` | `0.983` | `43.5` | `17.6` |
| `K` | `[2048, 2560]` | 9.05% | `8.79%` (max `9.16%` @L45) | `8.81%` | `0.64%` | `2.61%` | `1.024` | `46.4` | `19.1` |
| `V` | `[6144, 2560]` | 27.16% | `9.04%` (max `9.24%` @L13) | `9.05%` | `0.60%` | `2.62%` | `0.908` | `48.7` | `12.3` |
| `Z` | `[6144, 2560]` | 27.16% | `9.10%` (max `9.27%` @L13) | `9.11%` | `0.59%` | `2.63%` | `1.004` | `51.8` | `10.9` |
| `in_proj_a` | `[48, 2560]` | **0.21%** | `8.15%` (max `9.06%` @L0) | `8.18%` | `0.72%` | `2.59%` | `0.467` | `23.7` | **`31.4`** |
| `in_proj_b` | `[48, 2560]` | **0.21%** | `7.67%` (max `8.90%` @L0) | `7.72%` | `0.74%` | `2.50%` | `0.535` | `32.4` | **`98.5`** |
| `out_proj` | `[2560, 6144]` | 27.16% | `9.23%` (max `9.34%` @L12) | `9.23%` | `0.57%` | `2.64%` | `1.160` | `62.4` | `15.7` |

- Fused `QKVZ` `amax` ratio: mean `1.65×`, max `2.74×`; `A/B` `amax` ratio: mean `1.40×`, max `2.94×`.

### 2.2 `Qwen4-35B-A3B` (`BF16`, all 30 GDN layers)

| Projection | Shape | GDN FLOP Share | NVFP4 (per-row) Rel-L2 | NVFP4 (per-tensor) Rel-L2 | INT8 (blk-32) Rel-L2 | FP8 (row) Rel-L2 | Mean `amax` | `amax/rms` | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q` | `[2048, 2048]` | 12.45% | `9.25%` (max `9.38%` @L2) | `9.27%` | `0.69%` | `2.60%` | `1.489` | `47.2` | `26.1` |
| `K` | `[2048, 2048]` | 12.45% | `9.25%` (max `9.34%` @L2) | `9.26%` | `0.70%` | `2.60%` | `1.306` | `41.7` | `21.5` |
| `V` | `[4096, 2048]` | 24.90% | `9.28%` (max `9.38%` @L36) | `9.29%` | `0.67%` | `2.61%` | `1.224` | `46.1` | `16.7` |
| `Z` | `[4096, 2048]` | 24.90% | `9.31%` (max `9.37%` @L13) | `9.31%` | `0.64%` | `2.62%` | `1.275` | `47.4` | `13.7` |
| `in_proj_a` | `[32, 2048]` | **0.19%** | `9.13%` (max `9.28%` @L0) | `9.15%` | `0.80%` | `2.56%` | `0.609` | `21.6` | **`34.7`** |
| `in_proj_b` | `[32, 2048]` | **0.19%** | `8.95%` (max `9.27%` @L0) | `8.99%` | `0.87%` | `2.48%` | `0.611` | `27.5` | **`98.9`** |
| `out_proj` | `[2048, 4096]` | 24.90% | `9.37%` (max `9.44%` @L20) | `9.38%` | `0.61%` | `2.63%` | `1.436` | `53.3` | `21.4` |

- Fused `V+Z` `amax` ratio: mean `1.22×`, max `1.77×` (per-row `gs` eliminates fused-tensor degradation: `V=9.28%`, `Z=9.31%`); `QKVZ`: mean `1.70×`, max `4.04×`; `A/B`: mean `1.32×`, max `2.10×`.

---

## 3. 4K Prefill Hardware Ceiling (`nsys` on RTX PRO 5000)

| Model | 4K Prefill Total | Gate Projection Kernel (`in_proj_a + in_proj_b`) | Gate Time (All Layers) | Gate Share | Ideal `2×` Ceiling | Dense GDN/Attn GEMM Kernels |
|---|---:|---|---:|---:|---:|---|
| `Qwen3.8-Flash-Next` (`qwen38-z24`) | `489.78 ms` (`8,362.9 tok/s`) | `q38_prefill_packed_gemm_64x128` (36 calls) | **`1.377 ms`** (`38.2 µs/layer`) | **`0.28%`** | **`+0.14%`** | `q38_prefill_mxfp8_gemm_128`: `83.85 ms` (`17.1%`, already MXFP8) |
| `Qwen4-35B-A3B` (`prefill_dense_nvfp4=1term`) | `161.32 ms` (`25,389.8 tok/s`) | `q4_pf_bf16_inproj_ab_tc` (30 calls) | **`0.867 ms`** (`28.9 µs/layer`) | **`0.54%`** | **`+0.27%`** | `q4_pf_fp8_streamk_gemm` `19.00 ms` + `q4_pf_nvfp4_streamk_gemm` `17.51 ms` (vs `42.61 ms` FP8-only) |

---

## 4. Keep-or-Revert Decision

Per Issue `#972` Ceilings-First & Revert criteria, this candidate is **rejected without code changes**:
1. **Zero practical speedup ceiling for gate-only W4A4**: `in_proj_a + in_proj_b` account for only `0.28%` of Qwen3.8 4K prefill (`0.42%` of GDN GEMM FLOPs) and `0.54%` of Qwen4 4K prefill (`0.39%` of GDN GEMM FLOPs), yielding a theoretical maximum `< 0.14%–0.27%` E2E gain while exhibiting extreme heavy-tailed kurtosis (`98.5–98.9` on `in_proj_b`).
2. **Double-quantization distortion on Qwen3.8**: Canonical Qwen3.8 checkpoints are already asymmetric 4-bit affine (`group_size=32`); re-quantizing `Q/K/V/Z/O` to symmetric NVFP4 adds `8.79%–9.23%` L2 weight error vs `0.57%–0.64%` (INT8) / `2.61%–2.64%` (FP8).
3. **Qwen4 already captures the safe GDN NVFP4 ceiling**: Existing opt-in `--prefill-dense-nvfp4` already accelerates `V + Z + out_proj` (`74.7%` of GDN GEMM FLOPs) with per-row FP32 global scales, leaving zero fused global-scale mismatch.

## References
- MINIMA: *Why Gated DeltaNet Survives 4-Bit Quantization* (`arXiv:2609.04098`, concept-level audit only; zero code copied).
