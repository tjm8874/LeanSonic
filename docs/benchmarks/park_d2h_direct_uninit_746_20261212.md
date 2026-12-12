# Issue #746 — Direct Synchronous D2H into Uninitialized Reserved `Vec` Capacity (`park_slot_snapshot`)

- **Date**: 2026-12-12
- **Baseline commit**: `b9b3732` (`main`, includes `#736` / `#737` exact `try_reserve_exact` with zero reallocations)
- **Target GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model & Mode**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`), `FP16` KV (with `NVFP4` & `INT8` KV scale-slice parity controls), `4 GiB` `PromptParkPool`, greedy decoding, `DFlash 2` ring enabled/disabled.
- **Change**: Replaced `dst.resize(st + len, 0)` + `cuMemcpyDtoH_v2` in `Qwen4GpuEngine::park_slot_snapshot::append_d2h` (`crates/leansonic-core/src/qwen4_gpu/multiseq.rs`) with `append_uninit_exact_with`, which validates `len == 0` skip, `st.checked_add(len)`, and `dst.spare_capacity_mut().len() >= len`, passes raw `*mut u8` directly to synchronous `cuMemcpyDtoH_v2`, and advances `dst.set_len(new_len)` strictly on `Ok(())`.
- **Decision**: **`KEEP`** (exceeds `>= 5%` 64K capture reduction, `>= 4/5` ABBA wins, improves live HTTP p95 TTFT, zero concurrent ITL regression, `<= 2%` 4K control delta, `100%` byte-for-byte & `0-ULP` restore parity, `0` memcheck errors).

## 1. Split-Timing Capture ABBA (`N = 5` Interleaved ABBA, `100` Captures / Arm)

| Workload (`KV`, `DFlash 2`) | `kv_len` (B) | Arm A Med (ms) | Arm A `resize` (ms) | Arm A `d2h` (ms) | Arm B Med (ms) | Arm B `d2h` (ms) | `minflt/cap` (A / B) | Gain (%) | Round Wins | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`64K` FP16 + DF2** | `1,384,120,344` | `298.88` | `206.50` | `72.25` | **`280.49`** | `260.16` | `356,847 / 356,847` | **`+6.15%` (`-18.39 ms`)** | **`5/5`** | `100%` bytes & `0-ULP` |
| **`64K` FP16 (no DF2)** | `1,384,120,344` | `290.05` | `207.85` | `73.18` | **`272.43`** | `262.61` | `337,921 / 337,921` | **`+6.07%` (`-17.62 ms`)** | **`5/5`** | `100%` bytes & `0-ULP` |
| **`4K` FP16 + DF2 (control)** | `86,507,544` | `37.53` | `12.17` | `5.50` | `37.93` | `17.29` | `40,047 / 40,047` | `-1.07%` (`<= 2%` bar) | `0/5` | `100%` bytes & `0-ULP` |
| **`8K` NVFP4 + DF2 (parity)** | `52,428,824` | `24.88` | `0.99` | `3.82` | `23.78` | `3.81` | `18,927 / 18,928` | `+4.41%` | `1/1` | `100%` bytes & `0-ULP` |
| **`8K` INT8 + DF2 (parity)** | `89,784,344` | `38.45` | `12.71` | `5.86` | `38.54` | `17.98` | `40,848 / 40,848` | `-0.24%` | `0/1` | `100%` bytes & `0-ULP` |

- **First-touch fault analysis**: `minflt/cap` is identical (`356,847` vs `356,847` at `64K + DF2`), confirming that initial page allocation faults shift from `resize` (`206.50 ms`) into `cuMemcpyDtoH_v2` (`72.25 → 260.16 ms`), while eliminating the redundant `1,320 MiB` DRAM zero-fill pass yields a net **`-18.39 ms` (`+6.15%`)** wall-clock capture win.
- **Memory & Capacity**: `kv_bytes.capacity() == kv_bytes.len()` (`0` reallocations), `D2H` byte counts identical, GPU VRAM identical (`23.53 GiB`, `0 B` delta), process `VmRSS = 8,536.6 MiB`, `VmHWM = 24,642.4 MiB`.

## 2. Live HTTP Serving ABBA (Pure Release Binary A vs Pure Release Binary B)

| Workload | Samples / Arm | Metric | Baseline A (ms) | Candidate B (ms) | Improvement | Wins | Parity |
|---|---:|---|---:|---:|---:|---:|---|
| **Alternating `64K` Resume (`SEQS=1`, `4 GiB` pool)** | `50` (`N = 5` ABBA) | Median TTFT | `3,123.00` | **`3,094.08`** | **`+0.93%` (`-28.92 ms`)** | **`4/5`** | `100%` exact |
| **Alternating `64K` Resume (`SEQS=1`, `4 GiB` pool)** | `50` (`N = 5` ABBA) | **p95 TTFT** | `3,144.00` | **`3,116.56`** | **`+0.87%` (`-27.44 ms`)** | **`4/5`** | `100%` exact |
| **Concurrent `C = 4` (3 Streams + `64K` Slot Eviction)** | `N = 3` ABBA | **Concurrent ITL p95** | `17.29` | **`17.23`** | **`+0.38%`** (`<= 2%` bar) | — | `100%` exact |
| **Concurrent `C = 4` (3 Streams + `64K` Slot Eviction)** | `N = 3` ABBA | **Evicting Req Admission TTFT Med** | `313.22` | **`285.47`** | **`+8.86%` (`-27.75 ms`)** | **`3/3`** | `100%` exact |

## 3. Fail-Closed Safety & Sanitizer Verification

- Unit test `qwen4_gpu::multiseq::park_d2h_uninit_tests_746::append_uninit_exact_edge_cases_and_fail_closed_746`: verifies `len == 0` no-op, `checked_add` overflow rejection, insufficient spare capacity rejection without reallocation, simulated partial write + `cuMemcpyDtoH_v2` error preserving prior `len` and prefix bytes without exposing uninitialized memory, and exact-fit success.
- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`** on `gpu_qwen4_park_snapshot_exact_reserve_736`.
