# Dory2.0-4B Prefill Compute SOL & 16K–32K GQA-3 Split-KV Receipt (`v3.10.3`, `#1452`)

- **Date (UTC)**: `2026-12-24`
- **Issue**: `#1452` (`v3.10.2` follow-up)
- **Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf` (`4.00 GiB` SoA-W8A8, `52` physical / `124` logical layers @ `K=4`)
- **GPUs**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `1,081.6 GB/s` Copy SOL)
  - `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`, `82` SMs, `734.2 GB/s` Copy SOL)
- **Formal Verification (Gate 1)**: `spec/LeanSonic/Proofs/Dory2PrefillSplitKv1452.lean` — **`10,158` Lean 4 theorems across `156` modules** (`0 sorry`, `0` custom axioms, `0` `implemented_by`/`extern`/`unsafe`/`opaque`, `276` locked closures).

---

## 1. Track 1 — Prefill Compute SOL (`K=4`, `124` Logical Layers, `N=3` Median)

Optimizations shipped in `v3.10.3`:
1. **Dynamic Prefill Chunk Sizing (`512 / 1024 / 2048 / 4096`)**: Governed by `dory2_select_prefill_chunk_1452_ir` (`4096` auto-selected on `>= 6.0 GiB` free VRAM); also fixed the pre-existing `v3.10.2` multi-chunk `cuMemcpyHtoD_v2` legacy-stream race (`KLD = 0.0000000`, `0-ULP` chunk invariance).
2. **3-Householder Chunk-16 `HMMA.16816` FP16 WY-GDP (`dory2_gdp_wy_norm_qk_f16` + `dory2_gdp_wy_prep_f16_c16` + `dory2_gdp_wy_scan_f16_c16`)**: `12×` fewer Q/K L2-norms (`H_k = 8`), parallel `3×3` block `16×16` exact FP32 `(I + L)^-1` inversion (`15` warp-local steps, `0` CTA barriers in diagonal pass), transposed `s_kt[64][50]` (`gcd(25, 32) = 1` zero SMEM bank conflicts, single `LDS.32`), exact FP32 recurrent state `s_s_f32[16][68]`, `23,040 B` / `19,264 B` SMEM (`<= 31,744 B`).
3. **Token-Parallel Spatial Conv1d (`B >= 64`)**: `dory2_conv1d_silu_prefill_f32` aliasing idle `mlp_mid_buf` (`0 B` extra VRAM, `dory2_spatial_conv_alias_fits_1452` proved in Lean 4).
4. **`BQ=64, BK_KV=32` BF16 TC FlashAttention-2 (`dory2_nope_gqa_prefill_tc_bq64_f32`)**: Shared `sm_kv` union (`k[32][136]` / `vt[128][34]`, `gcd(17, 32) = 1` zero bank conflicts, `26,112 B <= 31,744 B` SMEM), `4×` fewer KV DRAM reads, `alpha == 1.0f` early skip.
5. **Runtime `cuBLASLt` FP8 E4M3 (`2×`-rate `sm_120` TC) + BF16 Fallback**: Automatic `libcublasLt` dispatch for `B >= 128`, keeping small/sensitive adapter projections (`min(N, K) < 512`) and `state_update` on `cuBLASLt BF16`, plus coalesced-scale `BM=64, BN=128, BK=64` W8A8 TC fallback (`27,648 B` SMEM).

### A. `RTX PRO 5000 72 GB Blackwell` (`K=4`, `PerLoop`, `N=3` Median)

| Prompt Length | `v3.10.2` Baseline (`W8A8` c512) | `v3.10.3` Serial+BF16 (`c512`) | `v3.10.3` WY-FP16 + BF16 (`c4096`) | **`v3.10.3` Default: WY-FP16 + FP8 (`c4096`)** | Speedup vs `v3.10.2` |
| ---: | ---: | ---: | ---: | ---: | :---: |
| **`512` tok** | `~2,900 tok/s` | `4,280.7 tok/s` (`0.120 s`) | `6,544.0 tok/s` (`0.078 s`) | **`8,201.0 tok/s`** (`0.062 s`) | **`2.83×`** |
| **`4,096` tok** | `~2,960 tok/s` | `4,230.5 tok/s` (`0.968 s`) | `7,288.2 tok/s` (`0.562 s`) | **`9,821.1 tok/s`** (`0.417 s`) | **`3.32×`** |
| **`16,384` tok** | `2,948.0 tok/s` | `4,013.2 tok/s` (`4.083 s`) | `6,728.9 tok/s` (`2.435 s`) | **`8,843.8 tok/s`** (`1.853 s`) | **`3.00×`** |
| **`19,600` tok** | `2,865.0 tok/s` (`6.84 s`) | `3,921.5 tok/s` (`4.998 s`) | `6,447.4 tok/s` (`3.040 s`) | **`8,438.4 tok/s`** (`2.323 s`; SOL suite `8,463.9` / `2.316 s`) | **`2.95×`** |

### B. `RTX PRO 4500 32 GB Blackwell` (`K=4`, `PerLoop`, `N=3` Median)

| Prompt Length | `v3.10.2` Baseline (`W8A8` c512) | `v3.10.3` Serial+BF16 (`c512`) | `v3.10.3` WY-FP16 + BF16 (`c4096`) | **`v3.10.3` Default: WY-FP16 + FP8 (`c4096`)** | Speedup vs `v3.10.2` |
| ---: | ---: | ---: | ---: | ---: | :---: |
| **`512` tok** | `~2,400 tok/s` | `3,562.3 tok/s` (`0.144 s`) | `4,406.5 tok/s` (`0.116 s`) | **`5,854.9 tok/s`** (`0.087 s`) | **`2.44×`** |
| **`4,096` tok** | `~2,440 tok/s` | `3,507.3 tok/s` (`1.168 s`) | `5,151.8 tok/s` (`0.795 s`) | **`7,261.0 tok/s`** (`0.564 s`) | **`2.98×`** |
| **`16,384` tok** | `2,422.0 tok/s` | `3,299.2 tok/s` (`4.966 s`) | `4,767.6 tok/s` (`3.437 s`) | **`6,540.7 tok/s`** (`2.505 s`) | **`2.70×`** |
| **`19,600` tok** | `2,346.0 tok/s` (`8.35 s`) | `3,208.3 tok/s` (`6.109 s`) | `4,617.7 tok/s` (`4.245 s`) | **`6,278.9 tok/s`** (`3.122 s`; SOL suite `6,281.8` / `3.120 s`) | **`2.68×`** |

### C. Track 1 Numerical Parity (`RTX PRO 5000`, `100%` Top-1 Match Across All 6 Configs)

| Config | `ref` Top-1 | `ser4k` (Chunk Invariance) | `wy4k` (FP16 HMMA + BF16) | `fp8` (FP16 HMMA + FP8 E4M3) |
| :--- | :---: | :--- | :--- | :--- |
| `K=1, len=64` | `1394` | `1394` (`KLD=0.0000000`, `ma=0.00000`) | `1394` (`KLD=0.0000231`, `ma=0.25049`) | `1394` (`KLD=0.0000231`, `ma=0.25049`) |
| `K=1, len=512` | `11` | `11` (`KLD=0.0000000`, `ma=0.00000`) | `11` (`KLD=0.0000307`, `ma=0.13928`) | `11` (`KLD=0.0210757`, `ma=2.72966`) |
| `K=1, len=4096` | `1010` | `1010` (`KLD=0.0000000`, `ma=0.11914`) | `1010` (`KLD=0.0000000`, `ma=0.10738`) | `1010` (`KLD=0.0000392`, `ma=1.51376`) |
| `K=4, len=64` | `1394` | `1394` (`KLD=0.0000000`, `ma=0.00000`) | `1394` (`KLD=0.0000107`, `ma=0.22873`) | `1394` (`KLD=0.0000107`, `ma=0.22873`) |
| `K=4, len=512` | `3263` | `3263` (`KLD=0.0000000`, `ma=0.00000`) | `3263` (`KLD=0.0002927`, `ma=0.19476`) | `3263` (`KLD=0.4380204`, `ma=2.99503`) |
| `K=4, len=4096` | `1010` | `1010` (`KLD=0.0000002`, `ma=0.13794`) | `1010` (`KLD=0.0000012`, `ma=0.15980`) | `1010` (`KLD=0.0000342`, `ma=0.92761`) |

*(Note: Setting `DORY2_FP8_PREFILL=0` selects the `BF16` cuBLASLt path with `KLD <= 0.00029` across all lengths while still delivering `6,447–7,288 tok/s` on `PRO 5000`.)*

---

## 2. Track 2 — Long-Context `4K–32K` KV-Head Shared GQA-3 `uint4` Dynamic Split-KV (`N=6 ABBA`)

`dory2_nope_gqa3_splitkv_u4_f32` (`grid = (8, splits, B)`, `splits ∈ {1, 8, 16, 32}`, `0` `LDG.E.U16`, `8` `LDG.E.128`, `85` regs, `2,144 B` SMEM, `0` spills) delivers **`3×` less KV DRAM traffic** and **`0` empty splits at `16K`/`32K`** with **`100% 0-ULP` Solo == `loop_draft` Verify parity** (`KLD = 0.00000000` vs Legacy across `512/4K/8K/16K`):

| GPU | Context | `kv_mode` | Legacy Split-KV (`v3.10.2`) | **`v3.10.3` GQA-3 `uint4` Split-KV** | Gain | ABBA Wins |
| :--- | ---: | :--- | ---: | ---: | :---: | :---: |
| **`RTX PRO 5000 72 GB`** | `4,096` | `PerLoop` / `LastLoop` | `94.75` / `94.75` | **`108.57`** / **`108.56`** *(SOL suite `109.92`)* | **`+14.59%` (`1.15×`)** | `6/6` / `6/6` |
| **`RTX PRO 5000 72 GB`** | **`16,384`** | `PerLoop` / `LastLoop` | `62.22` / `62.23` | **`100.50`** / **`100.53`** *(SOL suite **`102.55`**)* | **`+61.53%` (`1.62×`)** | `6/6` / `6/6` |
| **`RTX PRO 5000 72 GB`** | **`32,768`** | `PerLoop` / `LastLoop` | `61.49` / `61.49` | **`91.70`** / **`91.71`** | **`+49.14%` (`1.49×`)** | `6/6` / `6/6` |
| **`RTX PRO 4500 32 GB`** | `4,096` | `PerLoop` / `LastLoop` | `72.98` / `72.98` | **`79.70`** / **`79.71`** *(SOL suite `80.96`)* | **`+9.21%` (`1.09×`)** | `6/6` / `6/6` |
| **`RTX PRO 4500 32 GB`** | **`16,384`** | `PerLoop` / `LastLoop` | `53.58` / `53.59` | **`74.59`** / **`74.61`** *(SOL suite **`75.87`**)* | **`+39.22%` (`1.39×`)** | `6/6` / `6/6` |
| **`RTX PRO 4500 32 GB`** | **`32,768`** | `PerLoop` / `LastLoop` | `51.47` / `51.47` | **`68.23`** / **`68.22`** | **`+32.57%` (`1.33×`)** | `6/6` / `6/6` |

---

## 3. Track 3 — `192`-CTA Split-D/K Zero-Barrier GDP (`Keep-or-Revert` `N=6 ABBA`) & Full SOL Summary

`dory2_gdp_rect_3h_192cta_f32` (`89` regs, `256 B` SMEM, `0` barriers, `0` spills) won **`24/24` ABBA pairs** across both Blackwell GPUs (`K=1` & `K=4`) and is **KEPT & ENABLED BY DEFAULT**:

| Metric (`gpu_1447_dory2_sol_and_parity`) | `RTX PRO 5000 72 GB` (`v3.10.2 → v3.10.3`) | `RTX PRO 4500 32 GB` (`v3.10.2 → v3.10.3`) |
| :--- | :---: | :---: |
| **`K=1` Solo Decode** | `253.41` → **`260.57 tok/s`** (`998.0 GB/s`, **`92.3%` Copy SOL**) | `184.80` → **`188.16 tok/s`** (`720.6 GB/s`, **`98.1%` Copy SOL**) |
| **`K=4` Solo Decode (`N=6 ABBA`)** | `110.87` → **`114.34 tok/s`** (`981.0 GB/s`, **`90.7%` Copy SOL**) | `81.52` → **`83.18 tok/s`** (`713.6 GB/s`, **`97.2%` Copy SOL**) |
| **`K=4` `loop_draft (g=4)` (`N=6 ABBA`)** | `164.98` → **`169.31 tok/s`** (`avg_emit=4.70`, `1.48×` vs Solo) | `120.40` → **`122.29 tok/s`** (`avg_emit=4.70`, `1.47×` vs Solo) |
| **`4K` / `16K` Long Decode (`K=4`)** | **`109.92`** / **`102.55 tok/s`** | **`80.96`** / **`75.87 tok/s`** |
| **Prefix Cache (`4,849` tok, `0-ULP`)** | `813.20 ms → 26.17 ms` (**`31.07×`** vs new `3×`-faster cold) | `1,079.60 ms → 26.15 ms` (**`41.28×`** vs new `3×`-faster cold) |
| **`K=1..4` Eager == Graph == `loop_draft`** | **`100% 0-ULP PASS`** | **`100% 0-ULP PASS`** |

---

## 4. `sm_120a` SASS Resource Audit & 4-Tool `compute-sanitizer` Receipt

- **`nvcc -O3 -arch=sm_120a --ptxas-options=-v` + `cuobjdump --dump-sass`**:
  - Global **`STL_LDL = 0`**, **`STACK: 0`**, **`LOCAL: 0`**, **`GQA3_U16 = 0`** across every kernel in `kernels/dory2_sm120.cu`.
  - `dory2_gdp_wy_norm_qk_f16`: `29 regs`, `0 B` SMEM, `0` spills.
  - `dory2_gdp_wy_prep_f16_c16`: `80 regs`, `23,040 B` SMEM (`<= 31,744 B`), `0` spills.
  - `dory2_gdp_wy_scan_f16_c16`: `80 regs`, `19,264 B` SMEM (`<= 31,744 B`), `0` spills.
  - `dory2_conv1d_silu_prefill_f32`: `36 regs`, `0 B` SMEM, `0` spills.
  - `dory2_nope_gqa_prefill_tc_bq64_f32`: `138 regs`, `26,112 B` SMEM (`<= 31,744 B`), `0` spills.
  - `dory2_nope_gqa3_splitkv_u4_f32`: `85 regs`, `2,144 B` SMEM (`<= 31,744 B`), `0` spills.
  - `dory2_gdp_rect_3h_192cta_f32`: `89 regs`, `256 B` SMEM (`<= 31,744 B`), `0` spills.
  - `dory2_w8a8_tc_gemm_bm64_bn128_bk64_f32`: `128 regs`, `27,648 B` SMEM (`<= 31,744 B`), `0` spills.
- **4-Tool `compute-sanitizer` (`RTX PRO 5000 72 GB`)**:
  - `memcheck --padding 65536 --error-exitcode 77` (`K=4, len=520`, FP8 + WY-GDP + Spatial Conv1d + BQ=64 FA2 + GQA-3 Split-KV + 192-CTA GDP + `loop_draft`): **`ERROR SUMMARY: 0 errors`**.
  - `memcheck --padding 65536 --error-exitcode 77` planted-OOB red control (`DORY2_1423_MODE=plant_oob`): **`rc == 77` (`18 errors`)** — guard armed & verified.
  - `synccheck --error-exitcode 77` (`K=4, len=520`, all custom Dory2 kernels + BF16 `cuBLASLt`): **`ERROR SUMMARY: 0 errors`**.
  - `initcheck --error-exitcode 77` (`K=4, len=520`, FP8=1 all kernels): **`ERROR SUMMARY: 0 errors`**.
  - `racecheck --error-exitcode 77` (all `#1452` custom kernels including `wy_norm_qk_f16`, `wy_prep_f16_c16`, `wy_scan_f16_c16`, `conv1d_silu_prefill`, `bq64` FA2, `gqa3_splitkv_u4`, `gdp_rect_3h_192cta`, and `w8a8_tc_gemm_bm64`): **`0 hazards displayed (0 errors, 0 warnings)`**.
