# Issue #800 — Window-Parallel Engram SSD Verify Gather for Batched Speculative Decode

- **Date**: 2026-12-13
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs, Driver 595.99.02) + local NVMe Gen4 SSD (`ext4`, `O_DIRECT = true`)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `KV = NVFP4`, `40/40 VRAM`) + `DFlash 2` (`K = 7`, greedy)
- **Engram SSD**: `O_DIRECT = true`, `row_bytes = 128 B` (`F8_E4M3`), `128` shards, default `cache_mib = 256 MiB` (and `16 MiB` secondary frame)
- **Decision**: **KEEP Arm C (`WindowParallel`, `workers = 8`, `threshold = 8`)** — clears every Gate 1–5 bar by `>30×` (`C=16`: `+93.38%` `tok/s`, `-85.39%` `gather p95`, `5/5`; `C=32`: `+115.77%` `tok/s`, `-85.78%` `gather p95`, `5/5`; warm state `+3.10%` to `+6.01%`; `C=1` solo `-0.03%`; RAM `-0.10%`; `+0.00 MiB` VRAM; `+0.1 MiB` RSS; `100% 0-ULP`; `memcheck --padding 65536` `0 errors`; `3,033` Lean 4 theorems)

## Root Cause & Architecture (Arm C)

In `Qwen4GpuEngine::verify_batch_slots` (`C = 2..32`, `M = 2..8`, up to `4,096` logical PLE row lookups per window), Arm A resolved each `--engram-ssd` cache miss serially (`QD = 1`) with a fresh 4 KiB-aligned `AlignedBuf4K` allocation per miss. Under diverse multi-tenant `1K + 512` generation at the default `256 MiB` cache, serial `O_DIRECT` `pread` stalled GPU verify launch for `56.6%` (`C=16`) to `62.4%` (`C=32`) of total decode time.

**Arm C (`EngramSsdStore::gather_verify_window_f32`)**:
1. Computes `(shard_idx, row_idx)` for all `B * 16 <= 4,096` refs in original `(slot, token, head)` order (`0` heap alloc on stack).
2. Resolves CLOCK cache hits immediately into `ple_host` and deduplicates misses by `(shard_idx, row_idx)` with an intrusive linked list of destination `ref_id`s (`0` second cache lookup).
3. Below `threshold = 8` unique misses, reads synchronously with one reusable `8 KiB` `AlignedBuf4K`. At/above `threshold = 8`, sorts an index permutation by `(file_idx, abs_off)` and dispatches to a lazily-spawned persistent `SsdWorkerPool` (`8` workers, each owning one reusable `8 KiB` `AlignedBuf4K` bounce buffer; `0` threads spawned on `C=1`, RAM, or all-hit paths; zero stripe locks held during NVMe I/O).
4. **Fail-closed barrier**: drains all active workers before returning `Err` on any short read or out-of-bounds error, preventing any partial CLOCK mutation, H2D copy, or slot history commit.
5. On full success, commits unique misses to CLOCK in exact original discovery order and decodes each unique miss row once via `fp8_lut` / BF16 shift into every destination (`0-ULP` identical to Arm A).

## 1. Tuning Sweep (`256 MiB` SSD, `diverse`, `1K + 256`, `O_DIRECT = true`)

| Arm / Config | `C=16` `tok/s` | `C=16` `gather p95` | `C=16` gather share | `C=32` `tok/s` | `C=32` `gather p95` | `C=32` gather share | `0-ULP` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Arm A (`Serial`, `QD=1`) | `273.2` | `80.95 ms` | `57.4%` | `310.0` | `148.63 ms` | `62.9%` | `PASS` |
| Arm B (`PrewarmParallel`, `w=4`) | `466.9` | `22.57 ms` | `27.2%` | `573.5` | `39.45 ms` | `31.4%` | `PASS` |
| Arm B (`PrewarmParallel`, `w=8`) | `528.8` | `12.51 ms` | `17.5%` | `667.8` | `21.91 ms` | `20.0%` | `PASS` |
| Arm C (`WindowParallel`, `w=2, t=8`) | `378.4` | `41.46 ms` | `40.9%` | `448.2` | `76.36 ms` | `46.3%` | `PASS` |
| Arm C (`WindowParallel`, `w=4, t=8`) | `469.8` | `21.84 ms` | `26.6%` | `576.7` | `38.86 ms` | `30.9%` | `PASS` |
| Arm C (`WindowParallel`, `w=8, t=4`) | `533.6` | `11.91 ms` | `16.6%` | `673.2` | `21.22 ms` | `19.3%` | `PASS` |
| **Arm C (`WindowParallel`, `w=8, t=8`)** | **`533.3`** | **`11.96 ms`** | **`16.6%`** | **`672.8`** | **`20.95 ms`** | **`19.2%`** | **`PASS`** |
| Arm C (`WindowParallel`, `w=8, t=16`) | `533.0` | `12.22 ms` | `16.6%` | `673.7` | `21.29 ms` | `19.1%` | `PASS` |
| Arm C (`WindowParallel`, `w=8, t=32`) | `533.2` | `11.95 ms` | `16.6%` | `674.2` | `20.78 ms` | `19.1%` | `PASS` |

## 2. Official `N = 5` Interleaved ABBA Matrix (`1K` Input + `512` Gen/Slot, `DFlash 2 K=7`, `NVFP4 KV`)

| Configuration | Cache | Comparison | Output `tok/s` A → Cand (Δ, Wins) | `gather p95` (ms, Δ, Wins) | `win p95` (ms) | `ITL p95` (ms, Δ) | `VRAM` / `RSS` Δ | `0-ULP` |
|---|---:|---|---:|---:|---:|---:|---:|:---:|
| **`C=16` Diverse (Primary)** | `256 MiB` | **A → C (`w=8, t=8`)** | **`459.6 → 888.9` (`+93.38%`, `5/5`)** | **`80.44 → 11.75` (`-85.39%`, `5/5`)** | `127.64 → 59.09` | **`65.06 → 31.23` (`-52.00%`)** | `+0.00 / +0.1 MiB` | `100%` |
| `C=16` Diverse | `256 MiB` | A → B (`prewarm w=8`) | `460.0 → 880.8` (`+91.46%`, `5/5`) | `80.33 → 12.48` (`-84.47%`, `5/5`) | `127.79 → 59.47` | `65.00 → 31.69` (`-51.25%`) | `+0.00 / +0.0 MiB` | `100%` |
| **`C=32` Diverse (Primary)** | `256 MiB` | **A → C (`w=8, t=8`)** | **`521.1 → 1,124.4` (`+115.77%`, `5/5`)** | **`148.47 → 21.12` (`-85.78%`, `5/5`)** | `220.25 → 92.32` | **`96.62 → 41.89` (`-56.65%`)** | `+0.00 / +0.1 MiB` | `100%` |
| `C=32` Diverse | `256 MiB` | A → B (`prewarm w=8`) | `520.8 → 1,111.9` (`+113.50%`, `5/5`) | `148.93 → 21.74` (`-85.40%`, `5/5`) | `220.96 → 93.42` | `96.76 → 42.30` (`-56.29%`) | `+0.00 / +0.0 MiB` | `100%` |
| `C=4` Diverse | `256 MiB` | A → C (`w=8, t=8`) | **`320.1 → 498.9` (`+55.85%`, `5/5`)** | **`27.34 → 3.68` (`-86.56%`, `5/5`)** | `49.22 → 26.32` | **`31.12 → 18.56` (`-40.36%`)** | `+0.00 / +0.1 MiB` | `100%` |
| `C=16` Warm (Identical) | `256 MiB` | A → C (`w=8, t=8`) | **`2,022.4 → 2,144.0` (`+6.01%`, `5/5`)** | **`6.81 → 1.65` (`-75.78%`, `5/5`)** | `36.10 → 32.44` | **`31.98 → 31.18` (`-2.49%`)** | `+0.00 / +0.1 MiB` | `100%` |
| `C=32` Warm (Identical) | `256 MiB` | A → C (`w=8, t=8`) | **`2,534.5 → 2,613.0` (`+3.10%`, `5/5`)** | **`6.94 → 1.75` (`-74.81%`, `5/5`)** | `55.72 → 53.46` | **`51.43 → 51.17` (`-0.51%`)** | `+0.00 / +0.1 MiB` | `100%` |
| `C=16` Diverse (Tight Cache) | `16 MiB` | A → C (`w=8, t=8`) | **`459.9 → 890.9` (`+93.72%`, `5/5`)** | **`80.11 → 11.57` (`-85.56%`, `5/5`)** | `127.59 → 58.82` | **`64.83 → 31.31` (`-51.71%`)** | `+0.00 / +0.1 MiB` | `100%` |
| Control: `C=1` Solo | `256 MiB` | A → C | `299.7 → 299.6` (`-0.03%`, `3/5`) | `0.00 → 0.00` | `12.11 → 12.11` | `10.92 → 10.91` (`-0.03%`) | `+0.00 / +0.0 MiB` | `100%` |
| Control: `C=16` RAM (`SSD=0`) | RAM | A → C | `1,046.4 → 1,045.3` (`-0.10%`, `2/5`) | `0.00 → 0.00` | `49.50 → 49.69` | `25.59 → 25.64` (`+0.21%`) | `+0.00 / +0.0 MiB` | `100%` |

## 3. Formal Proofs, Unit Edge Cases & Sanitizer

- **Lean 4 Proofs** (`spec/LeanSonic/Proofs/EngramPrefetch.lean`, **`3,033` theorems** across `42` modules, `0 sorry`, `0` custom axioms):
  - `engram_verify_window_parallel_bounds_800`: proves `c * m * 16 <= 4096`, window raw scratch `<= 1 MiB`, total raw + `8 * 8 KiB` aligned worker scratch `<= 1,114,112 B < 2 MiB`, and pairwise disjointness of parallel worker output byte slices.
  - `engram_verify_fail_closed_barrier_800`: proves CLOCK insertion / H2D / history commit is blocked unless `okReads = totalMisses` AND `doneWorkers = activeWorkers`.
- **Unit Tests** (`engram_ssd::tests::verify_window_parallel_gather_0ulp_dups_cross4k_evict_and_fail_closed_800`): verifies FP8 (`128 B`) & BF16 (`256 B`) `0-ULP` parity across duplicates, cross-4K-boundary rows (`offset = 4032`), warm all-hit fast path, and fail-closed OOB error (`0` CLOCK inserts, `0` partial scatter writes).
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `C=4, gen=32, 256 MiB O_DIRECT` (`2,592` misses, `0-ULP=PASS`) → **`ERROR SUMMARY: 0 errors`**.
