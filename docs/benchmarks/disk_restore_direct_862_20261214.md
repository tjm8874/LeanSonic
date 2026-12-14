# Direct-Split NVMe Disk Restore Eliminating Full-Payload Host Copies Receipt (`#862`)

- **Date**: `2026-12-14`
- **Verdict**: **KEEP** (Default `DiskRestoreStrategy::DirectSplitRead` in `StreamingDiskParkStore`; legacy `restore_session` / `DiskRestoreStrategy::LegacyDoubleCopy` retained for backwards compatibility & ABBA)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `72 GB`) + `AMD Ryzen 9 9900X 12-Core Processor` (`sha_ni`, `sse4_1`, `ssse3`, `avx2`) + local NVMe (`ext4`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN, greedy)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/DiskRestoreSplitEquiv.lean` (4 theorems including list-level byte equality `splitWindow_eq_concatWindow`, `0 sorry`, `0 native_decide`, `0` custom axioms)
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` — **`0 errors`**

## 1. Pure-Restore `LD_PRELOAD` Allocation & Live-Bytes High-Water Trace (`64K FP16`, `1,451,151,576 B × 5` Restores)

| Arm | `>= 500 MiB` Allocs (5 Restores) | Per-Restore Large Allocs | Peak Simultaneous Live (`>= 64 MiB`) | Extra Full-Payload Live Buffer Saved |
|---|---:|---:|---:|---:|
| **A (`LegacyDoubleCopy`)** | `15` | `3` (`fs::read` + `payload.to_vec()` + `kv.to_vec()`) | `2,902,303,240 B` (`2,767.85 MiB`) | baseline |
| **B (`DirectSplitRead`)** | **`5`** | **`1`** (final `kv_bytes` only; `0` full-payload temps) | **`1,384,120,344 B` (`1,320.00 MiB`)** | **`-1,518,182,896 B` (`100%` of extra full-payload buffer, `>= 80%` bar PASS)** |

*(Total snapshot is `kv = 1,384,120,344 B` + `rec = 67,031,232 B = 1,451,151,576 B`; both full-payload temporary `Vec` copies — `2,902,303,152 B` per restore — are eliminated.)*

## 2. Primary `64K FP16` Alternating 2-Conversation `Q4SlotCacheManager` (`256 MiB` RAM, `auto`, `20 × 6 = 120` Restores/Arm)

| Page Cache | Restore CPU Wall Median | Disk-Hit TTFT Median | Disk-Hit TTFT p95 | `minflt` / Round (20 Restores) | Wins | `0-ULP` |
|---|---:|---:|---:|---:|---:|---|
| **Warm** | `1232.20 -> 744.21 ms` (**`-39.60%`**) | `1392.65 -> 862.41 ms` (**`-38.07%`**) | `1401.43 -> 865.90 ms` (**`-38.21%`**) | `21,257,180 -> 7,085,740` (**`-66.7%`**) | **`6/6`** | PASS |
| **Cold (`1,383.9 MiB` NVMe/restore)** | `1408.46 -> 932.40 ms` (**`-33.80%`**) | `1569.76 -> 1050.68 ms` (**`-33.07%`**) | `1578.26 -> 1057.00 ms` (**`-33.03%`**) | `21,257,180 -> 7,085,740` (**`-66.7%`**) | **`6/6`** | PASS |

- **Forced `--prompt-park-mode stream` verification**: confirmed disk hit with `reuse_len = 65,536` (`482` total disk restores, `0` leaks).

## 3. Standalone 2×2 Interaction Matrix (`#861` Legacy SHA vs SHA-NI × `#862` Legacy vs Direct, `N = 6` ABBA)

| SHA Backend | Cache | Restore CPU Wall | Disk-Hit TTFT Median | TTFT p95 | `read` / `sha` / `copy` / `h2d` (ms) | `minflt` | `io_read` (MiB) | `vram_delta` | Wins |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Legacy SHA (`#861` OFF)** | Warm | `4189.54 -> 3660.54 ms` (**`-12.63%`**) | `4311.75 -> 3779.68 ms` (**`-12.34%`**) | `4317.52 -> 3782.08 ms` (`-12.40%`) | `249.0->221.1` / `3439.7->3440.2` / `462.9->0.0` / `72.8->72.8` | `1,415,158 -> 706,586` | `0.0` | `0 B` | `6/6` |
| **Legacy SHA (`#861` OFF)** | Cold | `4400.59 -> 3883.41 ms` (**`-11.75%`**) | `4524.21 -> 4004.25 ms` (**`-11.49%`**) | `4529.27 -> 4004.74 ms` (`-11.58%`) | `457.8->443.4` / `3441.8->3441.2` / `464.6->0.0` / `72.8->72.7` | `1,415,158 -> 706,586` | `1383.9` | `0 B` | `6/6` |
| **SHA-NI (`#861` ON)** | Warm | `1275.85 -> 746.68 ms` (**`-41.48%`**) | `1399.55 -> 865.18 ms` (**`-38.18%`**) | `1404.54 -> 865.98 ms` (`-38.34%`) | `247.5->219.0` / `527.0->527.4` / `462.1->0.0` / `72.7->72.3` | `1,062,859 -> 354,287` | `0.0` | `0 B` | `6/6` |
| **SHA-NI (`#861` ON)** | Cold | `1461.44 -> 943.99 ms` (**`-35.41%`**) | `1585.79 -> 1065.93 ms` (**`-32.78%`**) | `1614.01 -> 1067.49 ms` (`-33.86%`) | `429.7->416.5` / `527.1->528.2` / `464.5->0.0` / `72.8->72.3` | `1,062,859 -> 354,287` | `1383.9` | `0 B` | `6/6` |

- **Combined `#861 + #862` Warm Disk-Hit TTFT**: **`4,311.75 ms -> 865.18 ms` (`-79.93%`, `4.98×`)** (and **`862.41 ms`**, **`5.00×`**, in alternating 2-conversation serving).

## 4. Controls (`N = 6` Interleaved ABBA, `0-ULP` PASS, `vram_delta = 0 B`)

| Control | Cache | CPU Wall Delta | TTFT / FG ITL Delta | `minflt` | Wins | `0-ULP` |
|---|---|---:|---:|---:|---:|---|
| **`131K NVFP4` (`905.9 MiB`)** | Warm | `810.04 -> 474.50 ms` (**`-41.42%`**) | `908.03 -> 568.50 ms` (**`-37.39%`**, p95 `-37.61%`) | `663,499 -> 221,167` (`-66.7%`) | `6/6` | PASS |
| **`131K NVFP4` (`905.9 MiB`)** | Cold (`863.9 MiB` NVMe) | `919.18 -> 598.60 ms` (**`-34.88%`**) | `1017.57 -> 693.54 ms` (**`-31.84%`**, p95 `-32.35%`) | `663,499 -> 221,167` (`-66.7%`) | `6/6` | PASS |
| **`64K FP16 DF2-ON` (`1,461.6 MiB`)** | Warm | `1285.41 -> 750.37 ms` (**`-41.62%`**) | `1408.85 -> 869.25 ms` (**`-38.30%`**, p95 `-38.32%`) | `1,070,539 -> 356,847` (`-66.7%`) | `6/6` | PASS |
| **`64K FP16 DF2-ON` (`1,461.6 MiB`)** | Cold (`1,393.9 MiB` NVMe) | `1466.89 -> 946.72 ms` (**`-35.46%`**) | `1591.04 -> 1067.95 ms` (**`-32.88%`**, p95 `-34.15%`) | `1,070,539 -> 356,847` (`-66.7%`) | `6/6` | PASS |
| **`64K FP16` `C = 4` Foreground ITL p95** | Warm | n/a | `1428.40 -> 886.22 ms` (**`-37.96%`**) | n/a | `6/6` | PASS |

## 5. Correctness & Fail-Closed Negative Verification

- Unit suite (`direct_split_disk_restore_boundaries_corruption_eof_and_zero_leak_862`): verified `kv_len = 0`, `rec_len = 0`, `stride - 1`, `stride`, `stride + 1`, odd unaligned spans, 1-bit KV corruption, 1-bit recurrent corruption, 1-byte truncation, 1-byte trailing garbage, and header total mismatch — **0 false hits**, **0 `open_read_retained_bytes` leaks**, **0 LRU mutations on failure**.
- GPU parity: verified exact SHA-256 of restored `kv_bytes` and `recurrent_bytes` + full-vocab logits **`0-ULP`** and 8 generated token IDs matching `Cold == Disk(Legacy) == Disk(Direct)` across `4K`, `64K FP16` (`DF2 off` / `DF2 on`), and `131K NVFP4`.
