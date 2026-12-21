# `#1298` Muse-Glimmer 16 GB BasinKV GPU Stage Reuse for Trailing Offloaded Layer Pinning

- **Date**: `2026-12-20`
- **Issue**: `#1298` (clean-room citations recorded in `CREDITS.md`)
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/MuseGlimmerBasinStageReuse1298.lean`](../../spec/LeanSonic/Proofs/MuseGlimmerBasinStageReuse1298.lean) (`5` `LowRustIR` functions, `5` constants, `7` constructive theorems, `0 sorry`, `0` custom axioms; total repo: `8,406` theorems across `134` modules)
- **Rust Implementation**: [`crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`](../../crates/leansonic-core/src/muse_glimmer_gpu/mod.rs) (`MgBasinStagePool`, `MgBasinStageReuse`, `MgOffloadStager::{prepare_basin_reuse, publish_basin_reuse, deactivate_basin_reuse, pinned_layer_ptr}`, `LEANSONIC_MG_BASIN_STAGE_REUSE=1|0` default ON)
- **Mechanism**: On `C=1`, GPU-staged BasinKV, unified-swizzle offloaded Muse-Glimmer runs (`CUDA Graph` off), allocates the `basin_stage` temporary buffer (`832 MiB` at `64K`, `416 MiB` at `32K`) as ONE contiguous `DeviceBuf` with 26 aligned disjoint K/V slices (`0 B` extra allocation). After final chunk sync and full 13-layer D2H, invalidates K/V views and transfers ownership of the `DeviceBuf` to `MgOffloadStager` to relocate ping-pong slots and pin up to `k = min(3, pool_bytes / slot_stride, 50 - R)` trailing layers (`{51}` at `32K`, `{49, 50, 51}` at `64K`, overlapping layer `49` H2D with the `~520 ms` CPU BasinKV compaction). Publishes only on compaction success and drains + frees cleanly on `reset`, `reset_slot`, `init_slots`, next `prefill_slot`, cancel, error, or `Drop`.

## 1. Gate 3: Parity, `compute-sanitizer`, and `nsys` H2D Proof

- **Exhaustive CPU Schedule Red→Green (`red_green_1298_basin_stage_reuse_ssot_and_1188_exhaust`)**: `1,188` `(R, k, iters)` schedules across `R = 0..=50`, `k = 0..=min(3, 50 - R)`, `1,241,192` offloaded layer references -> **`0` mismatches**.
- **`compute-sanitizer` (`RTX PRO 4500 32 GB`, forced spill `R=37`, `64K`, `pinned_k=3`, `DFlash-2` ON)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors` (`exit 0`)**.
  - `compute-sanitizer --tool synccheck --error-exitcode 77`: **`0 errors` (`exit 0`)**.
- **Nsight Systems Weight H2D Verification (`RTX PRO 4500`, `64K R=37`, `gen=64`, `DFlash-2`, `chunk=512`)**:
  - **Arm A (baseline)**: `2,250` async layer H2D calls (`128 × 15 = 1,920` prefill + `22 × 15 = 330` decode; total `>200 MB` H2D = `613,130,911,744 B`).
  - **Arm B (stage reuse, `k=3`)**: `2,185` async layer H2D calls (`1,920` prefill + **`1`** initial layer-49 pin + `22 × 12 = 264` decode; total `>200 MB` H2D = `595,437,666,304 B`).
  - **Exact Delta**: **`-65` layer transfers = `-17,693,245,440 B` (`-16.48 GiB`)**, exact to the single byte (`65 × 272,203,776 B`), **`0` re-transfers** of pinned layers `49, 50, 51`.
- **Exact Token-ID Parity & Cancel/Reset Lifecycle (`RTX 5070 Ti 16 GB` & `RTX PRO 4500 32 GB`)**:
  - `64K R=37` (`gen=512`, `DFlash-2`), `64K R=38/39/40` (`gen=128/512`, `DFlash-2`), `64K R=37` (`spec=0`), `32K R=41`, `16K R=41`, `65537` boundary, `65535` boundary (fixed verify width `LEANSONIC_MG_SOLO_ADAPTIVE=0` and `spec=0`), short-after-long alternating (`256` after `64K`), and mid-decode cancel + immediate rerun: **`100%` exact ID match (`eq=true`)**, **`0.0 MiB` residual VRAM leak**. *(Note: on random-integer `synth:65535` with timing-adaptive `SoloAdaptiveVerifyController` active, Arm B's `+23.5%` verify speedup shifted the adaptive width bucket at a 1-ULP logit tie; fixed verify width and `spec=0` matched `64/64` bit-exact.)*

## 2. Gate 4: Real-GPU `N = 6` Interleaved ABBA (`Muse-Glimmer-1.5-30B-NVFP4` + `5L DFlash-2`, `BasinKV W=2048`, `chunk=512`)

### A. Primary GPU: `NVIDIA GeForce RTX 5070 Ti 16 GB` (`15,841.8 MiB` driver total)

| Config (`P`, `R`, `gen`) | `k` (Stream Layers) | Decode `A → B` (`tok/s`) | Decode Δ (`Wins`) | TTFT `A → B` (`ms`) | TTFT Δ | E2E `A → B` (`ms`) | E2E Δ (`Wins`) | Peak VRAM (`MiB`, Headroom) | Residual Leak |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64K`, `R=37`, `gen=512` (**Recipe C**) | `3` (`15→12`) | `74.28 → 91.76` | **`+23.53%` (`6/6`)** | `28,736 → 28,723` | `-0.05%` | `35,488 → 34,195` | **`-3.64%` (`6/6`)** | `14,687.9` (`1,153.9` free) | `0.0 MiB` |
| `64K`, `R=40`, `gen=512` (**Arm C → B@R40**) | `3` (`12→9`) | `92.72 → 121.80` | **`+31.36%` (`6/6`)** | `25,439 → 25,456` | `+0.07%` | `30,834 → 29,565` | **`-4.11%` (`6/6`)** | `15,477.9` (`363.9` free) | `0.0 MiB` |
| `32K`, `R=41`, `gen=128` | `1` (`11→10`) | `81.45 → 89.23` | **`+9.55%` (`6/6`)** | `10,909 → 10,904` | `-0.04%` | `12,482 → 12,338` | **`-1.15%` (`6/6`)** | `15,325.9` (`515.9` free) | `0.0 MiB` |
| `16K`, `R=41`, `gen=128` (non-target ctrl) | `0` (`11→11`) | `81.24 → 81.23` | `-0.01%` (`2/3`) | `5,106 → 5,107` | `+0.02%` | `6,679 → 6,681` | `+0.02%` (`2/3`) | `14,909.9` (`931.9` free) | `0.0 MiB` |
| `64K`, `R=41` (Arm C upper-bound proof) | `gpu=false` | `14.69` | — | `800,806` (`28×` slower) | — | `801,896` | — | Host-Mapped spill (`free=931.8 < 1024`) | `0.0 MiB` |

**Arm C Peak-Budget Comparison (`64K`, `gen=512`, `RTX 5070 Ti 16 GB`)**:
- Under the **`R=37` peak budget (`14,687.9 MiB`)**: even `R=38` requires `14,949.9 MiB` (`+262 MiB > +16 MiB`), so `R=37` is the maximum fixed `R`, and Arm B (`R=37`, `reuse=ON`) cuts E2E by **`-3.64%`** (`35,488 → 34,195 ms`, `6/6`) with `+0.0 MiB` peak VRAM.
- Under the **maximum GPU-stage 16 GB budget (`15,477.9 MiB`, `363.9 MiB >= 192 MiB` headroom)**: **`R=40`** is the strict maximum fixed `R` keeping GPU stage (`R=41` spills to `host_mapped=true` with `800.8 s` TTFT). Arm B (`R=40`, `reuse=ON`) stays inside the **exact same `15,477.9 MiB` peak budget** (`+0.0 MiB`) while cutting `gen=512` E2E by **`-4.11%`** vs Arm C (`30,834 → 29,565 ms`, `6/6`) and **`-16.69%`** vs Arm A (`35,488 → 29,565 ms`), reaching **`121.80 tok/s` (`+31.36%` vs Arm C, `+63.97%` vs Arm A)**.

### B. Control GPU: `NVIDIA RTX PRO 4500 32 GB Blackwell`

| Config (`P`, `R`, `gen`) | `k` (Stream Layers) | Decode `A → B` (`tok/s`) | Decode Δ (`Wins`) | TTFT `A → B` (`ms`) | TTFT Δ | E2E `A → B` (`ms`) | E2E Δ (`Wins`) | Residual Leak |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64K`, `R=37`, `gen=128` (forced spill) | `3` (`15→12`) | `20.24 → 24.91` | **`+23.11%` (`6/6`)** | `24,993 → 24,987` | `-0.02%` | `31,319 → 30,125` | **`-3.81%` (`6/6`)** | `0.0 MiB` |
| `64K`, `R=52`, `gen=128` (full resident ctrl) | `0` (`0→0`) | `113.24 → 113.22` | `-0.02%` (`1/3`) | `13,365 → 13,362` | `-0.02%` | `14,495 → 14,492` | `-0.02%` (`1/3`) | `0.0 MiB` |

## 3. Reproduction

```bash
# Unit Red->Green test (Lean 4 SSOT + 1,188 exhaustive schedules / 1,241,192 layer refs)
cargo test -p leansonic-core --lib red_green_1298_basin_stage_reuse_ssot_and_1188_exhaust

# Real-GPU 64K R=37 or R=40 gen=512 N=6 ABBA on 16 GB Blackwell GPU
LEANSONIC_MG_16GB_RECIPE=1 LEANSONIC_MG_BASIN_KV=1 LEANSONIC_MG_BASIN_W=2048 \
LEANSONIC_MG_MAX_CHUNK=512 LEANSONIC_MG_RESIDENT_LAYERS=37 \
MG_1298_MODE=all MG_1298_PROMPT=65536 MG_1298_GEN=512 MG_1298_ROUNDS=6 \
cargo test --release -p leansonic-core --lib mg_1298_gpu_parity_vram_and_abba -- --ignored --nocapture
```
