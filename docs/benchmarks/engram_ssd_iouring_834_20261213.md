# Issue #834 — Bounded Linux `io_uring` Concurrent Engram SSD Verify Gather Receipt

- **Date**: `2026-12-13`
- **Issue**: `#834` (Decoupling host worker threads from NVMe queue depth for `--engram-ssd` batched speculative verify gather; zero external crate dependencies via raw Linux `io_uring` syscalls `425`/`426`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`, Linux `6.8.0`, local NVMe `O_DIRECT`)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `NVFP4 KV`, `DFlash 2 K=7`, greedy, `1K + 512`, `diverse_alt` distinct from `#800` tuning prompts)
- **Decision**: **ADOPTED AS LINUX `O_DIRECT` DEFAULT** (`SsdVerifyGatherMode::IoUring`, `QD=64`, `threshold=8`, opt-out `LEANSONIC_ENGRAM_SSD_IOURING=0`, automatic fail-closed fallback to `WindowParallel 8` on non-Linux / non-`O_DIRECT` / init error).

## 1. Step 1 — Controlled NVMe Replay Benchmark (`179,089` Unique Misses, `721.5 MiB` `O_DIRECT`)

Identical deterministic 64-window miss stream replayed across real `128`-shard `Qwen4` Engram tables (`0-ULP` exact output parity across all 6 arms):

| Arm | Concurrency | Wall / Gather Sum | Gather p50 | Gather p95 | CPU (`user + sys`) | NVMe IOPS | Measured Peak QD | `io_uring` | `0-ULP` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Arm A** (`pread` baseline) | `8` threads | `2,723.3 ms` | `41.99 ms` | `45.82 ms` | `495.1 ms` | `65,741` | `8` | `false` | PASS |
| **Arm B** (`pread` control) | `16` threads | `1,619.9 ms` (`-40.5%`) | `24.90 ms` | `29.40 ms` | `487.6 ms` | `110,512` | `16` | `false` | PASS |
| **Arm C** (`io_uring` QD=8) | `QD=8` (`0` threads) | `2,685.6 ms` (`-1.4%`) | `41.59 ms` | `48.11 ms` | `283.6 ms` (`-42.7%`) | `66,669` | `8` | `true` | PASS |
| **Arm C** (`io_uring` QD=16) | `QD=16` (`0` threads) | `1,601.7 ms` (`-41.2%`) | `24.62 ms` | `27.64 ms` | `269.6 ms` (`-45.5%`) | `111,768` | `16` | `true` | PASS |
| **Arm C** (`io_uring` QD=32) | `QD=32` (`0` threads) | `836.4 ms` (`-69.3%`) | `12.71 ms` | `16.11 ms` | `261.9 ms` (`-47.1%`) | `213,979` | `32` | `true` | PASS |
| **Arm C** (**`io_uring` QD=64**) | **`QD=64` (`0` threads)** | **`753.5 ms` (`-72.3%`, `3.61×`)** | **`11.77 ms`** | **`11.95 ms` (`-73.9%`)** | **`198.5 ms` (`-59.9%`)** | **`237,475`** | **`64`** | **`true`** | **PASS** |

- At equal `QD=16`, `io_uring` matches/beats `16`-thread `pread` with **`-44.7%` less CPU** and `0` worker threads.
- At `QD=64`, `io_uring` beats `16`-thread `pread` by **`2.15×` wall time** and **`-59.3%` CPU time**.

## 2. Step 2 — Real End-to-End `RTX PRO 5000 72 GB` `N=5` Interleaved `ABBA` (`1K + 512`, `DFlash 2 K=7`)

Every round verifies exact `0-ULP` bit equality across generated token IDs, accepted lengths, post-accept PLE history, AND final target logits:

| Condition (`Qwen4-35B-A3B` `NVFP4`, `DFlash 2 K=7`, `1K+512`) | Comparison (`A vs C`) | `tok/s` Median (`A → C`) | Delta (`Wins`) | `gather_sum` (`A → C`) | `gather_p95` (`A → C`) | `itl_p95` (`A → C`) | `VRAM / RSS` Delta | `0-ULP` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`C=32` `diverse_alt` `256 MiB` (Primary)** | `pread w8` vs **`uring QD=64`** | `1,275.7 →` **`1,408.4`** | **`+10.40%` (`5/5`)** | `1,993.7 → 709.5 ms` (**`-64.41%`**) | `17.05 → 5.61 ms` (**`-67.07%`**) | `41.32 → 35.56 ms` (**`-13.94%`**) | `+0.00 / +0.1 MiB` | **PASS** |
| **`C=32` `diverse_alt` `256 MiB` (Arm B vs C)** | `pread w16` vs **`uring QD=64`** | `1,356.7 →` **`1,404.4`** | **`+3.51%` (`5/5`)** | `1,198.8 → 707.7 ms` (**`-40.96%`**) | `10.05 → 5.58 ms` (**`-44.52%`**) | `37.53 → 35.57 ms` (**`-5.24%`**) | `+0.00 / +0.2 MiB` | **PASS** |
| **`C=16` `diverse_alt` `256 MiB`** | `pread w8` vs **`uring QD=64`** | `995.0 →` **`1,085.5`** | **`+9.10%` (`5/5`)** | `1,121.7 → 438.6 ms` (**`-60.90%`**) | `9.80 → 3.48 ms` (**`-64.53%`**) | `25.77 → 23.35 ms` (**`-9.39%`**) | `+0.00 / +0.1 MiB` | **PASS** |
| **`C=32` `warm` shared history `256 MiB`** | `pread w8` vs `uring QD=64` | `2,617.5 →` **`2,619.8`** | **`+0.09%` (`4/5`)** | `116.3 → 92.6 ms` (**`-20.38%`**) | `1.81 → 1.33 ms` (**`-26.91%`**) | `50.99 → 50.87 ms` (**`-0.23%`**) | `+0.00 / +0.1 MiB` | **PASS** |
| **`C=32` `diverse_alt` `16 MiB` cache** | `pread w8` vs **`uring QD=64`** | `1,276.2 →` **`1,405.0`** | **`+10.09%` (`5/5`)** | `1,969.1 → 698.7 ms` (**`-64.52%`**) | `16.79 → 5.50 ms` (**`-67.26%`**) | `41.70 → 35.54 ms` (**`-14.77%`**) | `+0.00 / +0.1 MiB` | **PASS** |
| **`C=4` `diverse_alt` `256 MiB`** | `pread w8` vs **`uring QD=64`** | `643.6 →` **`682.0`** | **`+5.97%` (`5/5`)** | `285.9 → 107.1 ms` (**`-62.52%`**) | `3.52 → 1.17 ms` (**`-66.89%`**) | `13.33 → 12.54 ms` (**`-5.93%`**) | `+0.00 / +0.1 MiB` | **PASS** |
| **`C=1` `diverse_alt` `256 MiB`** | `pread w8` vs `uring QD=64` | `222.2 → 222.3` | `+0.05%` (neutral) | `0.0 ms` (sync `< thresh`) | `0.00 ms` | `8.63 → 8.65 ms` (`+0.15%`) | `+2.00 / +0.0 MiB` | **PASS** |
| **`C=32` RAM Engram Reference** (`ssd=false`) | Reference | `1,477.1` | `SSD = 95.3%` of RAM | `0.0 ms` | `0.00 ms` | `32.91 ms` | `+0.00 / +0.0 MiB` | **PASS** |

## 3. Formal & Sanitizer Gates

- **Gate 1 (Lean 4)**: `3,096` theorems across `42` modules (`0 sorry`, `0` custom axioms), adding `engram_iouring_inflight_bounds_and_disjoint_834` (`qd ≤ 64` -> `≤ 1.5 MiB` data region + disjoint bounce/output slices) and `engram_iouring_slot_reuse_and_drain_barrier_834` (injective `(gen, slot, missIdx)` CQE cookie + exclusive post-reap reuse + fail-closed full-drain commit barrier) in `spec/LeanSonic/Proofs/EngramPrefetch.lean`.
- **Gate 5 (`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`)**: `C=16, gen=32, uring QD=64, 7,535 unique misses, 0-ULP=PASS` -> **`0 errors`**.
