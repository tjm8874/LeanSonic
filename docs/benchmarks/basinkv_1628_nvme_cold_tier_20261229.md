# Issue `#1628` Receipt: BasinKV Opt-In NVMe Cold Tier + Layer-Ahead `L=1..2` Prefetcher (`2026-12-29`)

## Summary
Implemented an opt-in NVMe Cold Tier (`--basin-kv-tier nvme` / `LEANSONIC_BASIN_KV_TIER=nvme`, default OFF = `HostRam`) for `BasinKV` with 4 KiB-aligned (`O_DIRECT`) block persistence, a strictly bounded `O(1)` Host RAM hot-block cache (`--basin-kv-lookahead 0|1|2`, default `2`), and a persistent multi-worker layer-ahead prefetcher using a disjoint `(L + 1)`-slot staging ring. Any unprefetched or late block falls back synchronously to NVMe `pread`, preserving exact `0-ULP` parity with `HostRam` `BasinKvHostSlot`.

Clean-room concept attribution: layer-ahead sparse KV block prefetching from NVMe SSD was inspired by MiniMax MFlashKV (MIT License, Dec 2026); zero external code was copied (recorded in `CREDITS.md`).

## 1. Formal Verification (Gate 1)
- **Lean 4 Proof Module**: `spec/LeanSonic/Proofs/BasinKvColdTier1628.lean`
- **Audit**: `12,559` Lean 4 theorems across `218` modules (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` all 4 axes, Aeneas `11/11` PASS, `docs/benchmarks/receipt.v1.json` synced).
- **Proved Theorems**:
  1. `basin_cold_default_tier_inert_1628`: Default tier `0` (`HostRam`) disables cold NVMe offload and leaves the `0-ULP` default path inert.
  2. `basin_cold_ring_disjoint_1628`: For `L ≤ 2` and any two distinct active layers `l1 < l2 ≤ l1 + L`, staging ring slots `l1 % (L + 1) ≠ l2 % (L + 1)` (zero active-slot aliasing).
  3. `basin_cold_prefetch_or_fallback_sound_1628`: Materializing any required block set via a sound prefetch map plus synchronous NVMe fallback returns bit-exact payloads equal to pure synchronous reads (`prefetched ⊇ required ∨ sync_fallback → exact`), with `0` synchronous fallbacks whenever `prefetched ⊇ required`.
  4. `basin_cold_block_alignment_and_disjoint_1628`: 4 KiB-aligned record stride covers `payloadBytes`, is divisible by `4096`, and assigns strictly non-overlapping byte offsets `[b * stride, (b + 1) * stride)` to distinct blocks (block capacity conservation).
  5. `basin_cold_host_ram_bounded_1628`: Resident Host RAM under `NvmeCold` is strictly `O(1)` bounded independent of logical context length `totalBlocks`.
  6. `ir_basin_cold_tier_1628_equiv` + `basin_cold_q38_concrete_1628`: Verified `LowRustIR` emission of 8 functions into `crates/leansonic-core/src/generated_low_ir.rs`.

## 2. Physical NVMe `O_DIRECT` + Blackwell GPU `N=6` ABBA Benchmark (`128K` & `256K`)
- **Hardware**: `NVIDIA RTX PRO 4500 Blackwell` (`31.37 GiB` VRAM, O(1) 12-layer QSA KV VRAM = **`96.00 MiB`, `+0 B` delta across all arms**), PCIe Gen5 NVMe (`Samsung SSD 9100 PRO`, **`O_DIRECT=true`** verified, `0 B` OS page cache pollution), `4` persistent prefetch I/O worker threads.
- **Workload**: Qwen3.8-Flash-Next 12-QSA-layer geometry (`D=256`, `n_kv=4`, `rope_dim=64`, `W=1920 = 128 Sinks + 44×32 Sparse + 384 Local`, `INT8` cold payload = `66,560 B` → `69,632 B` 4 KiB-aligned stride), bounded `8 MiB/layer` hot RAM cache, cold-region sparse selection (`44` blocks/layer strictly outside RAM cache), true interleaved `A-B-C-D / D-C-B-A` (`N=6`), **`0-ULP` SHA-256 bit-exact across all 12 layers × all 4 arms**.

### 2a. `128K` Context (`131,072` tokens = `4,096` blocks/layer × `12` QSA layers)
- **Host RAM Footprint**: `3,146.25 MiB` (`HostRam`) → **`122.23 MiB`** (`NvmeCold`, **`-96.12%` Host RAM saved**)
- **NVMe Disk (`O_DIRECT`)**: `3,264.00 MiB` (`0` leftover files after `Drop`)

| Mode | Arm | Mean (ms) | p50 (ms) | p95 (ms) | vs HostRam | vs `L=0` Sync | Prefetch Hits / Fallbacks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Materialize+NVMe+H2D | Arm A `HostRam` (baseline) | `78.41` | `69.15` | `124.85` | `+0.00%` | `-35.18%` | `—` |
| Pure Materialize+NVMe+H2D | Arm B `NvmeCold L=0` (sync) | `120.96` | `118.79` | `159.08` | `+54.27%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Pure Materialize+NVMe+H2D | **Arm C `NvmeCold L=1` (prefetch)** | **`79.29`** | **`71.48`** | **`120.47`** | **`+1.13%`** | **`-34.45%`** | **`3,168 / 0 (100.0%)`** |
| Pure Materialize+NVMe+H2D | **Arm D `NvmeCold L=2` (prefetch)** | **`79.41`** | **`71.10`** | **`121.10`** | **`+1.28%`** | **`-34.35%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm A `HostRam` (baseline) | `95.56` | `95.59` | `95.65` | `+0.00%` | `-31.39%` | `—` |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm B `NvmeCold L=0` (sync) | `139.28` | `136.59` | `145.28` | `+45.75%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm C `NvmeCold L=1` (prefetch)** | **`97.11`** | **`97.01`** | **`97.51`** | **`+1.62%`** | **`-30.28%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm D `NvmeCold L=2` (prefetch)** | **`97.38`** | **`97.44`** | **`97.55`** | **`+1.91%`** | **`-30.08%`** | **`3,168 / 0 (100.0%)`** |

### 2b. `256K` Context (`262,144` tokens = `8,192` blocks/layer × `12` QSA layers)
- **Host RAM Footprint**: `6,292.50 MiB` (`HostRam`) → **`148.48 MiB`** (`NvmeCold`, **`-97.64%` Host RAM saved**)
- **NVMe Disk (`O_DIRECT`)**: `6,528.00 MiB` (`0` leftover files after `Drop`)

| Mode | Arm | Mean (ms) | p50 (ms) | p95 (ms) | vs HostRam | vs `L=0` Sync | Prefetch Hits / Fallbacks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Materialize+NVMe+H2D | Arm A `HostRam` (baseline) | `79.48` | `68.62` | `133.92` | `+0.00%` | `-35.26%` | `—` |
| Pure Materialize+NVMe+H2D | Arm B `NvmeCold L=0` (sync) | `122.77` | `118.91` | `168.83` | `+54.47%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Pure Materialize+NVMe+H2D | **Arm C `NvmeCold L=1` (prefetch)** | **`79.26`** | **`71.22`** | **`120.39`** | **`-0.28%`** | **`-35.44%`** | **`3,168 / 0 (100.0%)`** |
| Pure Materialize+NVMe+H2D | **Arm D `NvmeCold L=2` (prefetch)** | **`79.28`** | **`71.14`** | **`120.43`** | **`-0.25%`** | **`-35.42%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm A `HostRam` (baseline) | `94.89` | `94.89` | `94.95` | `+0.00%` | `-32.66%` | `—` |
| Overlapped (`+2.2 ms`/QSA-stride) | Arm B `NvmeCold L=0` (sync) | `140.92` | `145.13` | `145.68` | `+48.50%` | `+0.00%` | `0 / 3,168 (0.0%)` |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm C `NvmeCold L=1` (prefetch)** | **`97.08`** | **`97.26`** | **`97.51`** | **`+2.30%`** | **`-31.11%`** | **`3,168 / 0 (100.0%)`** |
| Overlapped (`+2.2 ms`/QSA-stride) | **Arm D `NvmeCold L=2` (prefetch)** | **`97.33`** | **`97.44`** | **`97.59`** | **`+2.56%`** | **`-30.94%`** | **`3,168 / 0 (100.0%)`** |

## 3. Live End-to-End `Qwen3.8-Flash-Next` CLI Verification (`RTX PRO 5000 72 GB`)
- **Command**: `leansonic --basin-kv-tier <ram|nvme> [--basin-kv-lookahead 2] bench --weights /models/canonical/qwen38-z24 --tokens synth:3072 --gen 16` (`LEANSONIC_Q38_MAX_CTX=4096`, `LEANSONIC_SPARSE_KV=1`, `LEANSONIC_BASIN_KV_RAM_CACHE_MIB=1`).
- **`HostRam` vs `NvmeCold L=2` Parity**:
  - `prefill_logits_sha256`: `a7e3113e459013cc42e5346c007360d950a9dac4fb6ff633824c2a3dc0c6c376` (**exact 0-ULP match**)
  - `tokens_sha256`: `799329963181daabdb89cbbe42c42960a860086050712887f0af101b647e4948` (**exact 0-ULP match**)
  - `final_logits_sha256`: `29830cd54e961ebf820665a9543c1157eb8914ce16d3f1138cd85bfe69a60bf9` (**exact 0-ULP match**)
  - Decode TPOT: `5.41 ms/tok` (`185.0 tok/s`) vs **`5.40 ms/tok` (`185.1 tok/s`)** (`+0 B` VRAM, `0` leftover NVMe files after exit).

## 4. Reproduction
```bash
# CPU differential + planted-fault fallback parity (INT8 + WHT-INT4 x FP16 + BF16 x L=0/1/2)
cargo test -p leansonic-core --test basin_kv_cold_tier_1628

# Physical NVMe O_DIRECT + Blackwell GPU 128K/256K N=6 ABBA benchmark
LEANSONIC_BASIN_KV_NVME_DIR=/tmp/leansonic_1628_bench cargo test -p leansonic-core --release \
  --test basin_kv_cold_tier_1628 bench_1628_basinkv_nvme_cold_tier_128k_256k_abba -- --ignored --nocapture
```
