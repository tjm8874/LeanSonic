# NemoChonk Dual-Bus Resident-First W1/W2 Split (`#1319`)

- **Date**: `2026-12-21`
- **Primary Target (`16 GB` Consumer Tier)**: `NVIDIA GeForce RTX 5070 Ti 16 GB` (`PCIe H2D 24.9 GB/s`) + `Intel Core i5-14400` (`12t/avx2`, `DDR5 45.7 GB/s`), `ctx=4096`, `INT8` KV, `Dual-Bus ON`, `PCIE_MAX=3`, `tau=4.5`.
- **Control GPUs (`32 GB` / `72 GB` Tiers)**:
  - `NVIDIA RTX PRO 4500 32 GB Blackwell` (`dense=bf16`, default offload & forced `96`-slot sanitizer runs)
  - `NVIDIA RTX PRO 5000 72 GB Blackwell` (`53.93 GiB` 100% On-VRAM full-resident)
- **Formal Verification**: `spec/LeanSonic/Proofs/NemoChonk16GbTuning1313.lean` — **`8,577` Lean 4 theorems across `137` project modules** (`0 sorry`, `0` custom axioms, `receipt.v1.json` synced):
  - `nc_dual_split_partition_disjoint_and_exact_1319` (exact `H + D = U`, strict exclusivity, complete coverage)
  - `nc_dual_split_array_bounds_1319` (`4 * H` byte offsets stay strictly inside existing `480 B` `d_uniq_pack`, `0 B` extra GPU/pinned VRAM)
  - `nc_dual_split_non_interference_1319` (`0` extra kernel launches on full-resident / all-hit / all-miss waves)
  - `LowRustIR` codegen: `nc_dual_split_should_split_1319_ir`, `nc_dual_split_promoted_byte_offset_1319_ir`.

---

## 1. Real-Silicon Interleaved ABBA Results (`RTX 5070 Ti 16 GB`, Idle Host)

Interleaved `AC CA AC` (`N=3` clean pairs per workload, `gen=256`, `spec=3`, `ctx=4096`):
- **A (`LEANSONIC_NC_DUAL_SPLIT=0`)**: Baseline (`to_dma` H2D first, compute stream waits on `ev_w1_ready` before launching W1 for all `H + D` GPU experts).
- **B (`LEANSONIC_NC_DUAL_SPLIT=1`)**: Table-first metadata upload only (`~0.0%` delta vs clean idle A; confirmed small metadata queueing is not the bottleneck on idle host).
- **C (`LEANSONIC_NC_DUAL_SPLIT=2`, Default)**: Table-first upload + stable partition `[0..H)` resident / `[H..H+D)` promoted -> execute resident W1 + W2 immediately during PCIe H2D, then wait `ev_w1_ready` -> promoted W1 -> wait `ev_w2_ready` -> promoted W2 -> single unchanged `hybrid_reduce`.

| Workload (`spec=3`, `gen=256`) | Rep | Baseline **A** (`tok/s`, 3 runs) | Resident-First **C** (`tok/s`, 3 runs) | Delta (C vs A) | Pair Wins | 0-ULP Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conversation** | `rep=1` (cold) | `119.40` (`119.7 / 119.2 / 119.3`) | **`120.53`** (`120.7 / 120.2 / 120.7`) | **`+0.95%`** | `3/3` | `EXACT (256/256)` |
| **Conversation** | `rep=2` (warm) | `123.97` (`124.0 / 124.2 / 123.7`) | **`124.93`** (`125.3 / 124.6 / 124.9`) | **`+0.78%`** | `3/3` | `EXACT (256/256)` |
| **Conversation** | `rep=3` (steady) | `122.40` (`122.4 / 122.2 / 122.6`) | **`124.10`** (`124.3 / 124.0 / 124.0`) | **`+1.39%`** | `3/3` | `EXACT (256/256)` |
| **Structured JSON** | `rep=1` (cold) | `132.40` (`132.6 / 132.5 / 132.1`) | **`134.70`** (`134.6 / 135.0 / 134.5`) | **`+1.74%`** | `3/3` | `EXACT (256/256)` |
| **Structured JSON** | `rep=2` (warm) | `144.20` (`143.9 / 144.8 / 143.9`) | **`146.80`** (`146.5 / 146.4 / 147.5`) | **`+1.80%`** | `3/3` | `EXACT (256/256)` |
| **Structured JSON** | `rep=3` (steady) | `141.07` (`140.6 / 141.7 / 140.9`) | **`142.87`** (`143.6 / 143.6 / 141.4`) | **`+1.28%`** | `3/3` | `EXACT (256/256)` |
| **Prose** | `rep=1` (cold) | `118.10` (`118.3 / 118.2 / 117.8`) | **`119.40`** (`118.9 / 119.5 / 119.8`) | **`+1.10%`** | `3/3` | `EXACT (256/256)` |
| **Prose** | `rep=2` (warm) | `127.90` (`127.5 / 128.2 / 128.0`) | **`128.93`** (`128.8 / 128.9 / 129.1`) | **`+0.81%`** | `3/3` | `EXACT (256/256)` |
| **Prose** | `rep=3` (steady) | `125.00` (`124.8 / 125.2 / 125.0`) | **`126.20`** (`126.6 / 126.5 / 125.5`) | **`+0.96%`** | `3/3` | `EXACT (256/256)` |
| **3-Workload Geomean** | **Cold (`rep=1`)** | `123.13 tok/s` | **`124.69 tok/s`** | **`+1.26%`** | **`9/9`** | `EXACT` |
| **3-Workload Geomean** | **Warm (`rep=2,3`)** | `130.49 tok/s` | **`132.01 tok/s`** | **`+1.17%`** | **`18/18`** | `EXACT` |
| **3-Workload Geomean** | **Overall (`rep=1..3`)** | `128.04 tok/s` | **`129.57 tok/s`** | **`+1.20%`** | **`27/27`** | `EXACT` |

Single-row decode (`spec=0`, Conversation, `N=2` interleaved `AC CA`):
- `rep=1`: `121.60 → 122.05 tok/s` (`+0.37%`, `2/2` wins, `EXACT 256/256`)
- `rep=2`: `128.25 → 128.85 tok/s` (`+0.47%`, `2/2` wins, `EXACT 256/256`)

**Engineering Note**: On the `45.7 GB/s` DDR5 consumer host (`i5-14400`), CPU AVX2 cold-MoE execution (`~450–600 µs`) dominates heavily-missed waves, capping the end-to-end gain below the `+3%` upper-bound hypothesis while still delivering a **100% reproducible (`31/31` pairs won) `+1.2%` to `+1.8%` speedup** (highest on Structured JSON `+1.74% / +1.80%` where higher cache hit rates make PCIe H2D + resident GPU W1/W2 the critical path) with **`0 B` VRAM overhead** and **`0.00%` control-GPU regression**.

---

## 2. Control GPUs, Sanitizer & Unit Verification

- **`RTX PRO 4500 32 GB` Default Offload (`dense=bf16`, `gen=128`, `spec=3`)**:
  - Mode A: `89.8 / 97.2 tok/s` vs Mode C: **`90.1 / 97.2 tok/s`** (`0.00%` regression, `128/128` exact token-ID match).
- **`RTX PRO 5000 72 GB` Full-Resident (`53.93 GiB` On-VRAM, `gen=128`, `spec=3`)**:
  - Mode A: `130.2 / 130.8 tok/s` vs Mode C: **`130.2 / 130.8 tok/s`** (`0.00%` regression, `0 B` VRAM delta, `128/128` exact token-ID match).
- **CUDA Sanitizer (`RTX PRO 4500 32 GB`, `LEANSONIC_NC_CACHE_SLOTS=96`, `DUAL_BUS=1`, `PCIE_MAX=3`, `DUAL_SPLIT=2`)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**
  - `compute-sanitizer --tool synccheck --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**
  - Exact identical `out_ids` between default offload, `memcheck`, and `synccheck`.
- **Unit Test**: `dual_split_resident_first_partition_exact_1319` (`2,000` randomized waves across `B=1..4`, `D=0/1/3/>3`, multi-row shared experts, zero double-write): **PASS**.
