# Issue `#1628` / `#1638` / `#1639` Receipt: BasinKV Opt-In NVMe Cold Tier + Layer-Ahead `L=1..2` Prefetcher (`2026-12-29`)

## Summary
Implemented an opt-in NVMe Cold Tier (`--basin-kv-tier nvme` / `LEANSONIC_BASIN_KV_TIER=nvme`, default OFF = `HostRam`) for `BasinKV` with 4 KiB-aligned (`O_DIRECT`) block persistence, a strictly bounded `O(1)` Host RAM hot-block cache (`--basin-kv-lookahead 0|1|2`, default `2`), fail-closed post-append Host RAM budget enforcement (`#1638`), SSOT-derived Qwen3.8 2-head geometry (`#1639`), and a persistent multi-worker layer-ahead prefetcher using a disjoint `(L + 1)`-slot staging ring. Any unprefetched or late block falls back synchronously to NVMe `pread`, preserving exact `0-ULP` parity with `HostRam` `BasinKvHostSlot`.

Clean-room concept attribution: layer-ahead sparse KV block prefetching from NVMe SSD was inspired by MiniMax MFlashKV (MIT License, Dec 2026); zero external code was copied (recorded in `CREDITS.md`).

## 1. Formal Verification (Gate 1)
- **Lean 4 Proof Modules**: `spec/LeanSonic/Proofs/BasinKvColdTier1628.lean`, `spec/LeanSonic/Proofs/Qwen38Ssot1117.lean` (`q38_basin_cold_geometry_1639`).
- **Audit**: `12,571` Lean 4 theorems across `218` modules (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` all 4 axes, Aeneas `11/11` PASS, `docs/benchmarks/receipt.v1.json` synced).
- **Proved Theorems**:
  1. `basin_cold_default_tier_inert_1628`: Default tier `0` (`HostRam`) disables cold NVMe offload and leaves the `0-ULP` default path inert.
  2. `basin_cold_ring_disjoint_1628`: For `L ≤ 2` and any two distinct active layers `l1 < l2 ≤ l1 + L`, staging ring slots `l1 % (L + 1) ≠ l2 % (L + 1)` (zero active-slot aliasing).
  3. `basin_cold_prefetch_or_fallback_sound_1628`: Materializing any required block set via a sound prefetch map plus synchronous NVMe fallback returns bit-exact payloads equal to pure synchronous reads (`prefetched ⊇ required ∨ sync_fallback → exact`), with `0` synchronous fallbacks whenever `prefetched ⊇ required`.
  4. `basin_cold_block_alignment_and_disjoint_1628`: 4 KiB-aligned record stride covers `payloadBytes`, is divisible by `4096`, and assigns strictly non-overlapping byte offsets `[b * stride, (b + 1) * stride)` to distinct blocks (block capacity conservation).
  5. `basin_cold_host_ram_bounded_1628`: Resident Host RAM under `NvmeCold` is strictly `O(1)` bounded independent of logical context length `totalBlocks`.
  6. `basin_cold_post_append_budget_sound_1638` (`#1638`): Fail-closed post-append Host RAM check (`SphereIndex + hotCache + partialTail ≤ hostBudgetBytes`) exported as `basin_cold_post_append_fits_1638_ir` and enforced in both `append_f16_rows` and `append_bf16_rows` prior to mutation.
  7. `q38_basin_cold_geometry_1639` (`#1639`): Derived directly from `q38QsaNKv1117` (`2`) and `q38QsaHd1117` (`256`) — INT8 `33,280 B → 36,864 B` stride (`252` blocks / `8 MiB`), WHT-INT4 `16,896 B → 20,480 B` stride (`496` blocks / `8 MiB`).

## 2. Physical NVMe `O_DIRECT` + Blackwell GPU `N=6` ABBA Benchmark — Exact Qwen3.8 2-Head SSOT (`#1639`)
- **Hardware**: `NVIDIA RTX PRO 4500 Blackwell` (`31.37 GiB` VRAM, O(1) 12-layer QSA KV VRAM = **`48.00 MiB`, `+0 B` delta across all arms**), PCIe Gen5 NVMe (`Samsung SSD 9100 PRO`, **`O_DIRECT=true`** verified, `0 B` OS page cache pollution), `4` persistent prefetch I/O worker threads.
- **Workload**: Exact Qwen3.8-Flash-Next 12-QSA-layer SSOT geometry (`Q38_QSA_N_KV_SSOT = 2`, `Q38_QSA_HD_SSOT = 256`, `Q38_QSA_ROPE_DIM_SSOT = 64`, `W=1920 = 128 Sinks + 44×32 Sparse + 384 Local`, `INT8` cold payload = `33,280 B` → `36,864 B` 4 KiB-aligned stride), bounded `8 MiB/layer` hot RAM cache (`252` blocks), cold-region sparse selection (`44` blocks/layer strictly outside RAM cache), true interleaved `A-B-C-D / D-C-B-A` (`N=6`), **`0-ULP` SHA-256 bit-exact across all 12 layers × all 4 arms**.

### 2a. `128K` Context (`131,072` tokens = `4,096` blocks/layer × `12` QSA layers, `n_kv = 2`)
- **Host RAM Footprint**: `1,573.12 MiB` (`HostRam`) → **`109.10 MiB`** (`NvmeCold`, **`-93.06%` Host RAM saved**)
- **NVMe Disk (`O_DIRECT`)**: `1,728.00 MiB` (`0` leftover files after `Drop`)

| Mode | Arm | Mean (ms) | p50 (ms) | p95 (ms) | vs HostRam | vs `L=0` Sync | Prefetch Hits / Fallbacks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Materialize+NVMe+H2D | Arm A `HostRam` (baseline) | `38.44` | `34.37` | `59.00` | `+0.00%` | `-48.32%` | `—` |
| Pure Materialize+NVMe+H2D | Arm B `NvmeCold L=0` (sync) | `74.40` | `71.30` | `97.92` | `+93.51%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Pure Materialize+NVMe+H2D | **Arm C `NvmeCold L=1` (prefetch)** | **`39.54`** | **`35.40`** | **`60.45`** | **`+2.84%`** | **`-46.86%`** | **`3,168 / 0 (100.0%)`** |
| Pure Materialize+NVMe+H2D | **Arm D `NvmeCold L=2` (prefetch)** | **`39.49`** | **`35.41`** | **`60.11`** | **`+2.73%`** | **`-46.92%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm A `HostRam` (baseline) | `60.71` | `60.72` | `60.74` | `+0.00%` | `-37.75%` | `—` |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm B `NvmeCold L=0` (sync) | `97.53` | `98.28` | `103.80` | `+60.64%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm C `NvmeCold L=1` (prefetch)** | **`61.84`** | **`61.97`** | **`62.07`** | **`+1.86%`** | **`-36.59%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm D `NvmeCold L=2` (prefetch)** | **`61.79`** | **`61.85`** | **`62.20`** | **`+1.77%`** | **`-36.65%`** | **`3,168 / 0 (100.0%)`** |

### 2b. `256K` Context (`262,144` tokens = `8,192` blocks/layer × `12` QSA layers, `n_kv = 2`)
- **Host RAM Footprint**: `3,146.25 MiB` (`HostRam`) → **`122.23 MiB`** (`NvmeCold`, **`-96.12%` Host RAM saved**)
- **NVMe Disk (`O_DIRECT`)**: `3,456.00 MiB` (`0` leftover files after `Drop`)

| Mode | Arm | Mean (ms) | p50 (ms) | p95 (ms) | vs HostRam | vs `L=0` Sync | Prefetch Hits / Fallbacks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Materialize+NVMe+H2D | Arm A `HostRam` (baseline) | `39.36` | `34.23` | `65.01` | `+0.00%` | `-47.01%` | `—` |
| Pure Materialize+NVMe+H2D | Arm B `NvmeCold L=0` (sync) | `74.28` | `71.22` | `96.73` | `+88.73%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Pure Materialize+NVMe+H2D | **Arm C `NvmeCold L=1` (prefetch)** | **`39.55`** | **`35.38`** | **`60.45`** | **`+0.49%`** | **`-46.75%`** | **`3,168 / 0 (100.0%)`** |
| Pure Materialize+NVMe+H2D | **Arm D `NvmeCold L=2` (prefetch)** | **`39.51`** | **`35.41`** | **`60.48`** | **`+0.38%`** | **`-46.81%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm A `HostRam` (baseline) | `60.62` | `60.63` | `60.65` | `+0.00%` | `-37.18%` | `—` |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm B `NvmeCold L=0` (sync) | `96.50` | `97.84` | `99.19` | `+59.18%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm C `NvmeCold L=1` (prefetch)** | **`62.72`** | **`61.94`** | **`65.18`** | **`+3.46%`** | **`-35.01%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm D `NvmeCold L=2` (prefetch)** | **`62.35`** | **`61.87`** | **`65.15`** | **`+2.85%`** | **`-35.39%`** | **`3,168 / 0 (100.0%)`** |

> **Historical Note (`#1639` Drift-Audit)**: The initial `#1628` benchmark run accidentally used synthetic `n_kv = 4` (`2×` Qwen3.8's actual `Q38_QSA_N_KV_SSOT = 2`, giving `66,560 B` payload / `69,632 B` stride / `126` cached blocks / `96.00 MiB` VRAM / `3,146→122 MiB` at `128K` & `6,293→148 MiB` at `256K`). Those 4-head figures reflect a `2×`-wider synthetic KV layout and must not be used for Qwen3.8 capacity planning; the authoritative Qwen3.8 2-head SSOT figures are tabulated above.

## 3. Live End-to-End `Qwen3.8-Flash-Next` CLI Verification (`RTX PRO 5000 72 GB`)
- **Command**: `leansonic --basin-kv-tier <ram|nvme> [--basin-kv-lookahead 2] bench --weights /models/canonical/qwen38-z24 --tokens synth:3072 --gen 16` (`LEANSONIC_Q38_MAX_CTX=4096`, `LEANSONIC_SPARSE_KV=1`, `LEANSONIC_BASIN_KV_RAM_CACHE_MIB=1`).
- **`HostRam` vs `NvmeCold L=2` Parity**:
  - `prefill_logits_sha256`: `a7e3113e459013cc42e5346c007360d950a9dac4fb6ff633824c2a3dc0c6c376` (**exact 0-ULP match**)
  - `tokens_sha256`: `799329963181daabdb89cbbe42c42960a860086050712887f0af101b647e4948` (**exact 0-ULP match**)
  - `final_logits_sha256`: `29830cd54e961ebf820665a9543c1157eb8914ce16d3f1138cd85bfe69a60bf9` (**exact 0-ULP match**)
  - Decode TPOT: `5.41 ms/tok` (`185.0 tok/s`) vs **`5.40 ms/tok` (`185.1 tok/s`)** (`+0 B` VRAM, `0` leftover NVMe files after exit).

## 4. Reproduction
```bash
# CPU differential + #1638 host-budget fail-closed + #1639 Q38 SSOT geometry + planted-fault fallback
cargo test -p leansonic-core --test basin_kv_cold_tier_1628

# Physical NVMe O_DIRECT + Blackwell GPU 128K/256K N=6 ABBA benchmark (exact Q38 2-head SSOT)
LEANSONIC_BASIN_KV_NVME_DIR=/tmp/leansonic_1639_bench cargo test -p leansonic-core --release \
  --test basin_kv_cold_tier_1628 bench_1628_basinkv_nvme_cold_tier_128k_256k_abba -- --ignored --nocapture
```
