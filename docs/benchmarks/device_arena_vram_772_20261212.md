# Contiguous `DeviceArena` / `DeviceArenaPool` VRAM Sub-Allocator & CUDA 13.x Granule Audit (`#772`)

- **Date (UTC)**: `2026-12-12`
- **Issue**: `#772` (Clean-room adaptation inspired by `Niko1221/Strata#9395`, MIT License — zero external code copied)
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
  - `NVIDIA GeForce RTX 5070 Ti` (`16 GB`, `sm_120a`, `70 SMs`, Driver `595.99.02`)
- **Feature Toggle**: `LEANSONIC_VRAM_ARENA` (default enabled; `=0` or `false` disables for pure A/B comparison)

## 1. Empirical CUDA 13.x / Driver `595.99.02` Physical Granule Curve (`cuMemGetInfo_v2`)

Direct `cuMemGetInfo_v2` probes (32 allocations per size) produced identical physical curves on both `RTX PRO 5000 72 GB` and `RTX 5070 Ti 16 GB`:

| Single `cuMemAlloc_v2` Size | Ideal `32×` | Measured `cuMemGetInfo_v2` (`32×`) | Per-Alloc Physical | Waste per Alloc |
| ---: | ---: | ---: | ---: | ---: |
| `256 KiB` (`0.250 MiB`) | `8.0 MiB` | `8.0 MiB` | `0.250 MiB` | `0.0 MiB` |
| `512 KiB` (`0.500 MiB`) | `16.0 MiB` | `16.0 MiB` | `0.500 MiB` | `0.0 MiB` |
| **`1,024 KiB` (`1.000 MiB`)** | **`32.0 MiB`** | **`32.0 MiB`** | **`1.000 MiB`** | **`0.0 MiB`** |
| **`1,028 KiB` (`1.004 MiB`)** | **`32.1 MiB`** | **`64.0 MiB`** | **`2.000 MiB`** | **`+0.996 MiB`** |
| `1,280 KiB` (`1.250 MiB`) | `40.0 MiB` | `64.0 MiB` | `2.000 MiB` | `+0.750 MiB` |
| `2,048 KiB` (`2.000 MiB`) | `64.0 MiB` | `64.0 MiB` | `2.000 MiB` | `0.0 MiB` |
| `2,052 KiB` (`2.004 MiB`) | `64.1 MiB` | `128.0 MiB` | `4.000 MiB` | `+1.996 MiB` |
| `5,280 KiB` (`5.156 MiB`) | `165.0 MiB` | `192.0 MiB` | `6.000 MiB` | `+0.844 MiB` |

**Key Finding for `#768` (Measured vs Theoretical Estimate)**:
- On CUDA 13.x / Driver `595.99.02`, allocations `<= 1.000 MiB` are already packed internally by the driver's small-block allocator with **`0 B` rounding waste**, whereas allocations `> 1.000 MiB` round up to `2 MiB` physical granules (`⌈sz / 2 MiB⌉ × 2 MiB`).
- Consequently, `1.000 MiB` exact tensors (`routers`, `Q8`/`FP8` `shared_expert`, `QSA k_proj`/`v_proj`) had `0 B` physical waste prior to `#772`, and naive fixed-slab pooling of `<= 1 MiB` tensors can regress VRAM if slab tail slack crosses a `2 MiB` boundary.
- `DeviceArenaPlan` therefore enforces a strict `driver_savings_bytes() > 0` auto-guard using `cuda_driver_phys_bytes`, and `DeviceArenaPool` bypasses both `<= 1 MiB` allocations and exact `2 MiB` multiples, guaranteeing strictly non-negative real VRAM savings with zero tail-slack regression.

## 2. Measured `cuMemGetInfo_v2` VRAM Delta & `100% 0-ULP` Parity (`LEANSONIC_VRAM_ARENA=0` vs `1`)

| GPU & Configuration | `Arena=0` Used VRAM | `Arena=1` Used VRAM | Real VRAM Reclaimed | Parity (`Arena=0 == Arena=1`) |
| :--- | ---: | ---: | ---: | :--- |
| `RTX 5070 Ti 16 GB` — `64 × 1.25 MiB` GPU Arena Canary Test | `128.0 MiB` | `80.0 MiB` | **`+48.0 MiB`** (`0.0 MiB` leak) | `256/4096 B` aligned, `0xDEAD_BEEF` canary intact |
| `RTX PRO 5000 72 GB` — `Inkling-2-Mini` (`24/24 VRAM`) | `17.60 GiB` | `17.51 GiB` | **`+92.2 MiB`** | `100% 0-ULP` exact output match |
| `RTX PRO 5000 72 GB` — `Qwen4 FLIST 3.0 bpw` (`40/40 VRAM`, `16K`) | `22,327.25 MiB` | `22,247.25 MiB` | **`+80.0 MiB`** | `100% 0-ULP` (`logits_fnv=0x68560de8543041db`) |
| `16 GB` Budget (`15,384 MiB`) — `Qwen4 FLIST 3.0 bpw` (`36/40 VRAM`, `NVFP4` KV) | `14,319.25 MiB` | `14,257.25 MiB` | **`+62.0 MiB`** (`+80 MiB` at `40/40`) | `100% 0-ULP` (`logits_fnv=0x9f023e4ad391dc7b`) |
| `RTX PRO 5000 72 GB` — `Qwen4 NVFP4 PresetB` + `DFlash 2` (`16K`) | `28,173.25 MiB` base (`43,847 MiB` free post-DF2) | `28,163.25 MiB` base (`43,855 MiB` free post-DF2) | **`+10.0 MiB`** base / **`+8.0 MiB`** net | `100% 0-ULP` (`logits_fnv=0x540e71c7e2a023be`) |
| `RTX PRO 5000 72 GB` — `Qwen4 NVFP4 PresetA` + `DFlash 2` (`16K`) | `28,481.25 MiB` base (`43,539 MiB` free post-DF2) | `28,471.25 MiB` base (`43,547 MiB` free post-DF2) | **`+10.0 MiB`** base / **`+8.0 MiB`** net | `100% 0-ULP` (`logits_fnv=0x540e71c7e2a023be`) |
| `16 GB` Budget (`15,384 MiB`) — `Qwen4 Official NVFP4 PresetA` + `DFlash 2` | `57,623 MiB` free post-DF2 (`692 MiB` DF2) | `57,623 MiB` free post-DF2 (`690 MiB` DF2) | **`+2.0 MiB`** DF2 / **`0.0 MiB`** net (no reg.) | `100% 0-ULP` (`logits_fnv=0x4af57dea2d10e125`) |

## 3. `N = 5` Interleaved ABBA Non-Regression & Sanitizer Gates

| Workload & Hardware | `Arena=0` Median | `Arena=1` Median | Delta | SHA-256 `0-ULP` |
| :--- | ---: | ---: | ---: | :---: |
| `RTX PRO 5000` — `Qwen4 NVFP4` `C=1 Solo` (`512 pf + 128 gen`) | `14,488.8` pf / `276.5` dec | `14,465.0` pf / `276.2` dec | `-0.16%` / `-0.11%` | Exact Match |
| `RTX PRO 5000` — `Qwen4 NVFP4` `C=1 DFlash 2` (`512 pf + 128 gen`) | `14,493.8` pf / `1,001.8` dec | `14,476.2` pf / `1,000.1` dec | `-0.12%` / `-0.17%` | Exact Match |
| `RTX PRO 5000` — `Qwen4 NVFP4` `C=16 Multi-Slot` (`256 pf + 64 gen`) | `77.8 tok/s/slot` | `77.9 tok/s/slot` (`1,246.4` total) | `+0.13%` | `16/16` `0-ULP` |
| `RTX 5070 Ti 16 GB` — `Inkling-2-Mini` `C=1 Solo` (`256 pf + 64 gen`) | `101.1 tok/s` | `101.2 tok/s` | `+0.10%` | Exact Match |

- **Gate 1 (Lean 4)**: `device_arena_bump_aligned_and_disjoint_772`, `device_arena_granule_subadditive_772`, and `device_arena_exact_savings_dual_witnesses_772` (including both `160 × 1 MiB -> 160 MiB` and the `4 × (2 MiB - 256 B) -> 0 B` counterexample to naive count-only lower bounds) verified in `spec/LeanSonic/Proofs/VramAdmission.lean` (`2,925` audited theorems across `42` modules, `0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified`).
- **Gate 5 (`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`)**: **`0 errors`** across:
  1. `device_arena_gpu_alignment_canary_and_lifetime_772` (adjacent-slice `0xDEAD_BEEF` canary guards + `256/4096 B` real GPU pointer alignment + `Arc` owner lifetime check)
  2. Full-model `Qwen4-35B-A3B FLIST 3.0 bpw` (`Arena=1`, `40/40 VRAM`)
  3. Full-model `Qwen4-35B-A3B NVFP4 + DFlash 2` (`Arena=1`, `40/40 VRAM`)
