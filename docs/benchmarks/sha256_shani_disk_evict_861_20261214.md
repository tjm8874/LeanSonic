# Borrowed-Slice & Runtime-Detected x86_64 SHA-NI Disk-Eviction Hashing Receipt (`#861`)

- **Date**: `2026-12-14`
- **Verdict**: **KEEP** (Default `Sha256Backend::Auto`: borrowed-slice zero-copy + runtime-detected x86_64 SHA-NI with portable `BorrowedScalar` fallback; legacy allocating scalar oracle retained as `sha256_hex_scalar_alloc_reference`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `72 GB`) + `AMD Ryzen 9 9900X 12-Core Processor` (`5577 MHz`, `sha_ni`, `sse4_1`, `ssse3`, `avx2`) + local NVMe (`ext4`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN, greedy)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/Sha256BorrowedPadding.lean` (6 theorems, `0 sorry`, `0 native_decide`, `0` custom axioms)
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` — **`0 errors`**

## 1. 32 MiB Chunk CPU Microbench (`N = 6` Interleaved ABBA) & `LD_PRELOAD` Allocation Trace

| Comparison | Arm 0 Median (GB/s) | Arm 1 Median (GB/s) | Delta | Speedup | Wins |
|---|---:|---:|---:|---:|---:|
| **A (Legacy Alloc Scalar) -> B (Borrowed Scalar)** | `78.225 ms` (`0.43 GB/s`) | `72.065 ms` (`0.47 GB/s`) | **`-7.88%`** | `1.09×` | `6/6` |
| **B (Borrowed Scalar) -> C (Borrowed x86_64 SHA-NI)** | `72.227 ms` (`0.46 GB/s`) | `12.201 ms` (`2.75 GB/s`) | **`-83.11%`** | `5.92×` | `6/6` |
| **A (Legacy Alloc Scalar) -> C (Borrowed x86_64 SHA-NI)** | `78.398 ms` (`0.43 GB/s`) | `12.212 ms` (`2.75 GB/s`) | **`-84.42%`** | **`6.42×`** | `6/6` |

- **`LD_PRELOAD` heap allocation trace (`32 MiB × 10` calls/arm, threshold `>= 1 MiB` / `>= 32 MiB`)**:
  - **Arm A (`LegacyAllocScalar`)**: `21` allocations (`1` input `Vec` + **`20`** hash-internal `>= 32 MiB` allocations from `data.to_vec()` and `Vec` growth doubling to `64 MiB`).
  - **Arm B (`BorrowedScalar`)**: `1` allocation (input `Vec` only; **`0`** hash-internal allocations `>= 1 MiB`).
  - **Arm C (`Auto / SHA-NI`)**: `1` allocation (input `Vec` only; **`0`** hash-internal allocations `>= 1 MiB`).
  - Digest across all 3 arms: `1cbd22e11bc209926b1e050d644779ba4105d7a023109c3b78bb35edf5c7c292` (100% bit-exact).

## 2. Primary `64K FP16` `C = 4` Streaming Eviction (`1,451,151,576 B`, `DF2 off`, Real NVMe `ext4`)

Three foreground slots (`0, 1, 2`) continuously execute `forward_batch_decode_slots` while slot `3` streams to NVMe (`<= 32 MiB` staging). `fg_max_itl_p95` measures actual end-to-end foreground token emission spacing across the eviction (not callback spacing).

### 2a. Sustained 3-Pair `N = 6 × 10 = 60` Evictions/Arm (`522 GB` Continuous Write Blast)

| Pair (`n = 60`/arm) | SHA Median | SHA Delta (Wins) | Evict Wall Median | Wall Delta (Wins) | `fg_max_itl_p95` | `d2h` / `wr` / `sync` | `rss_delta` / `vram_delta` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A -> B** | `3473.40 -> 3133.91 ms` | **`-9.77%`** (`6/6`) | `3991.40 -> 3658.98 ms` | **`-8.33%`** (`6/6`) | `4315.71 -> 3992.25 ms` (`-7.49%`) | `75.7` / `365.0` / `0.6 ms` | `0.0 -> 0.0 MiB` / `0 B` |
| **B -> C** | `3135.06 -> 529.01 ms` | **`-83.13%`** (`6/6`) | `3689.53 -> 2400.51 ms` | **`-34.94%`** (`6/6`) | `6541.30 -> 5478.88 ms` (`-16.24%`) | `76.1` / `1677.7` / `7.7 ms` | `0.0 -> 0.0 MiB` / `0 B` |
| **A -> C** | `3474.19 -> 528.68 ms` | **`-84.78%`** (`6/6`) | `3979.65 -> 2493.01 ms` | **`-37.36%`** (`6/6`) | `6168.85 -> 5897.27 ms` (`-4.40%`*) | `76.1` / `1761.5` / `23.8 ms` | `0.0 -> 0.0 MiB` / `0 B` |

*\*Note: Running all three `n = 60` pairs back-to-back wrote `~522 GB` continuously to the NVMe drive, saturating its SLC write cache during the second and third pairs (`wr` rose from `365 ms` to `1,762 ms` with TLC GC tail spikes). Under unsaturated NVMe writes (`wr = 367.8 ms`, `n = 12` below), `A -> C` reduced `evict_wall` by **`-73.23%`** (`3,991.43 -> 1,068.51 ms`, `6/6`) and `fg_max_itl_p95` by **`-66.91%`** (`4,080.99 -> 1,350.33 ms`).*

### 2b. Unsaturated NVMe `64K FP16` & Control Matrix (`N = 6` Interleaved ABBA)

| Scenario | Pair | SHA Median | Evict Wall / TTFT Median | `fg_max_itl_p95` | Wins | `0-ULP` |
|---|---|---:|---:|---:|---:|---|
| **`64K FP16` `C = 4` (unsat. NVMe, `n = 12`)** | `A -> C` | `3478.17 -> 538.49 ms` (**`-84.52%`**) | `3991.43 -> 1068.51 ms` (**`-73.23%`**) | `4080.99 -> 1350.33 ms` (**`-66.91%`**) | `6/6` | PASS |
| **`131K NVFP4` `C = 4` (`905.9 MiB`, `n = 18`)** | `A -> B` | `2193.90 -> 1957.13 ms` (`-10.79%`) | `2557.03 -> 2333.54 ms` (`-8.74%`) | `2596.58 -> 2537.93 ms` (`-2.26%`) | `6/6` | PASS |
| **`131K NVFP4` `C = 4` (`905.9 MiB`, `n = 18`)** | `B -> C` | `1956.96 -> 336.79 ms` (`-82.79%`) | `2332.80 -> 715.72 ms` (`-69.32%`) | `2518.14 -> 873.82 ms` (`-65.30%`) | `6/6` | PASS |
| **`131K NVFP4` `C = 4` (`905.9 MiB`, `n = 18`)** | `A -> C` | `2193.37 -> 336.22 ms` (**`-84.67%`**) | `2553.33 -> 716.62 ms` (**`-71.93%`**) | `2572.80 -> 894.57 ms` (**`-65.23%`**) | `6/6` | PASS |
| **`64K FP16` `C = 1` Restore TTFT (`DF2 off`)** | `A -> C` | `3442.21 -> 526.35 ms` (**`-84.71%`**) | `4283.52 -> 1369.62 ms` (**`-68.03%`**) | n/a (`read=245.6ms`, `h2d=72.9ms`) | `6/6` | PASS |
| **`64K FP16` `C = 1` Restore TTFT (`DF2 on`)** | `A -> C` | `3460.71 -> 531.38 ms` (**`-84.65%`**) | `4310.43 -> 1381.21 ms` (**`-67.96%`**) | n/a (`read=249.0ms`, `h2d=73.4ms`) | `6/6` | PASS |
| **`131K NVFP4` `C = 1` Restore TTFT (`DF2 off`)** | `A -> C` | `2149.22 -> 329.47 ms` (**`-84.67%`**) | `2692.58 -> 872.67 ms` (**`-67.59%`**) | n/a (`read=159.4ms`, `h2d=47.5ms`) | `6/6` | PASS |
| **`131K FP16` `C = 1` Restore TTFT (`2.84 GB`)** | `A -> C` | `6728.53 -> 1029.86 ms` (**`-84.69%`**) | `8359.99 -> 2661.58 ms` (**`-68.16%`**) | n/a (`read=481.7ms`, `h2d=139.5ms`) | `6/6` | PASS |
| **`64K FP16` RAM Image Control** | `A -> C` | n/a | `332.66 -> 332.83 ms` (`+0.05%`) | n/a (within `<= 2%`) | neutral | PASS |

## 3. Correctness & Format Compatibility

- **Boundary & Alignment Suite**: `0/1/55/56/63/64/65 B`, `32 MiB - 1`, `32 MiB`, `32 MiB + 1`, unaligned offsets (`+1, +3, +7, +15`), 64 deterministic random slices, and NIST FIPS 180-4 vectors all match `sha256_hex_scalar_alloc_reference` bit-for-bit across A, B, and C.
- **Wire Compatibility**: On-disk `.evict.bin` files written by A, B, and C are 100% byte-identical and cross-readable across every backend pair; 1-bit payload flip and 1-byte truncation fail closed (`Ok(None)`) on all backends.
- **Full-Vocab `0-ULP` Parity**: Verified `Cold == Disk(A) == Disk(B) == Disk(C)` across `4K`, `64K FP16` (`DF2 off` & `DF2 on`), `131K NVFP4`, and `131K FP16` with identical full-vocab logits SHA-256 and generated token IDs.
