# NVMe Same-Key Verified Full-Byte Skip-Write Reuse (`#1163`)

- **Date**: `2026-12-18`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM) + local `ext4` NVMe
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec, 1 slot, same loop, `Auto`, `RAM = 256 MiB`, `disk = Value`, `dec = None`)
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs after warmup, fresh store per trial, page cache warm & cold separated).
  - `X = x_base` (`65,536`, `s = 1,451,151,576 B`), `Y = y_base` (`65,536`, `s = 1,451,151,576 B`, `.evict.bin` file size = `1,451,151,664 B`), `D = 3 GiB = 3,221,225,472 B` (`2s <= D < 3s`), `T = X + [60100]*128` (`65,664`), `Y_q = Y + [60200]*128`.
  - Initial state: `disk = [X, old_Y]`, `GPU = Y` (`ev_ckpts = []`).
  - `A`: Current `#1151` ON (`#1163` OFF) — unlinks `old_Y` and rewrites `1,451,151,664 B` + `sync_data` + `rename` with `#919` parallel write+SHA.
  - `B`: `A` + Lean 4 SSOT `#1163` (`can_attempt_same_key_verify_skip_1163_ir` + `can_commit_same_key_skip_write_1163_ir`): restricted to seekable offset-based callbacks (`Qwen4GpuEngine::stream_park_slot_to_disk`) with individual `(kv_bytes_len, rec_bytes_len)` match; pins `old_Y` via fd + `(dev, ino)` + `nlink > 0`; reuses existing `<= 32 MiB` staging split across 8 chunk-interleaved compare lanes (`8 × (2 MiB disk + 2 MiB gpu) = 32 MiB`, `0 B` extra allocation, `0 B` extra GPU buffer); verifies header, **100% full-byte payload equality** (never hash-only), chunk-chained SHA-256 at exact original `32 MiB` boundaries against both footer and registered `payload_sha256`, strict EOF, and unchanged inode; skips `1,451,151,664 B` NVMe rewrite on 100% match while preserving `session_id`, inode, and `reuse_count`.
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits across all `32/32` positions & `32/32` greedy token IDs vs cold solo on `T`, `Y+128` revisit, independent prefills, and all GPU fault controls.
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskSameKeyVerifySkip1163.lean` (`6` Lean 4 theorems + 2 `LowRustIR` guards, `0 sorry`, `0` custom axioms, `0` modularity warnings, verified by `leanchecker` & `con-ron --verified`).

## 1. Real `RTX PRO 5000 72 GB` + Local `ext4` NVMe `N = 12` ABBA & Control Results

| Scenario | TTFT Median `A -> B` | TTFT `p95` `A -> B` | Series Total `A -> B` | Delta (Wins) | Evict Phase `A -> B` | Decode `A -> B` (tok/s) | Peak VRAM `A -> B` | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`primary_warm` (`D = 3 GiB`)** | `1,134.28 -> 723.96 ms` | `1,152.14 -> 741.17 ms` | `13,586.4 -> 8,704.7 ms` (`-35.93%`) | **`-36.17%` (`1.57×`, `12/12`)** | `625.0 -> 232.2 ms` (`old_rd=107.4`, `d2h=134.9`, `cmp=11.5`, `sha=78.8`, `w=0.0`, `sync=0.0 ms`; `1,451,151,664 B` avoided) | `186.3 -> 186.3` (`-0.00%`) | **`29,279 -> 29,279 MiB (+0)`** | PASS |
| **`primary_cold` (`D = 3 GiB`, page cache dropped)** | `1,132.64 -> 723.68 ms` | `1,148.00 -> 741.26 ms` | `13,587.5 -> 8,704.1 ms` (`-35.94%`) | **`-36.11%` (`1.57×`, `12/12`)** | `625.0 -> 233.8 ms` (`old_rd=108.2`, `d2h=135.3`, `cmp=11.3`, `sha=80.1`, `w=0.0`, `sync=0.0 ms`; `1,451,151,664 B` avoided) | `186.3 -> 186.3` (`+0.02%`) | **`29,279 -> 29,279 MiB (+0)`** | PASS |
| **`ctrl_d_eq_3s` (`D = 3s`, `#1163` off)** | `1,183.80 -> 1,185.97 ms` | `1,204.89 -> 1,191.90 ms` (`-1.08%`) | — | `+0.18%` med / `-1.08%` p95 | `same_key_verify_attempts_1163 = 0` | `186.3 -> 186.3` (`-0.00%`) | `+0 MiB` | PASS |
| **`ctrl_diff_key` (unrelated `W` on GPU)** | `3,368.87 -> 3,379.91 ms` | `3,388.26 -> 3,384.78 ms` (`-0.10%`) | — | `+0.33%` med / `-0.10%` p95 | `same_key_verify_attempts_1163 = 0` | `185.9 -> 185.9` (`-0.00%`) | `+0 MiB` | PASS |
| **`tail_1b_mismatch` (worst-case final-1B diff, `N = 6`)** | `1,183.81 -> 1,434.04 ms` | — | — | `+21.14%` (`+250.23 ms` two-read penalty) | `old_rd=100.5`, `cmp=10.6`, `d2h=206.1`, `w=507.1 ms`; `stale_adopt=0`, `X` preserved | — | `+0 MiB` | PASS |

## 2. Independent Prefill Match Rate, Break-Even & Architecture Finding

- **Single-lane vs 8-lane chunk-interleaved ablation (same `<= 32 MiB` staging)**:
  - Naive single-lane compare (`16 MiB + 16 MiB`) serialized `old_rd (211.7 ms) + d2h (77.7 ms) + cmp (34.7 ms) + sha (525.6 ms) = 850.2 ms` vs `#919` parallel write+SHA `A_ev = 626.0 ms` (`+19.43%` regression, `0/12` wins).
  - Splitting the exact same `32 MiB` buffer across 8 chunk-interleaved lanes (`8 × (2 MiB disk + 2 MiB gpu) = 32 MiB`, `0 B` extra allocation) parallelizes `pread` + `memcmp` + `Sha256Incremental` (`sha_ni`) across 8 distinct `32 MiB` chunk boundaries while the main thread feeds D2H and yields: `B_ev = 232.2 ms` (`-62.85%` evict time, **`-36.17%` warm / `-36.11%` cold TTFT**, **`12/12` wins**).
- **Independent fresh prefill match rate (`3/3` independent cold prefills of 65,536-token `Y`)**: **`100.0%` (`3/3` hits, `0/3` misses, `kv_eq = true`, `rec_eq = true`, `ev_ms = 231.4–237.7 ms`)**.
- **Worst-case break-even match rate**: `250.23 / (410.32 + 250.23) = 37.9%` (vs `100%` observed on independent prefills and cancel/retry; strictly net positive on both pure and 50/50 mixed traces -> **adopted & enabled by default**).
- **Memory & Disk Accounting**: `+0 B` GPU buffer, `+0 MiB` peak VRAM (`29,279 MiB`), `<= 32 MiB` reused host staging (`0 B` extra allocation, zero full-image host copy), `RSS = 20,321 MiB` (`HWM = 24,649 MiB`, `+0 MiB` delta), `file = 2,902,303,328 B`, `accounted = 2,902,303,152 B`, `pending_unlinks = 0`.
- **Fault Controls (GPU & CPU, all PASS `100% 0-ULP`)**: `Y+128` revisit after skip-write hit, KV-tail 1 B diff, recurrent-tail 1 B diff, same-total-length different `(kv, rec)` boundary, non-seekable `FnMut` guard, corrupt/trailing-byte old file, concurrent inode swap injection, mid-compare cancel (`old_Y` untouched, `0` leaked reservations), and mismatch + unlink failure (`X` preserved without eviction, `pending_unlinks = 1`).

## 3. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 LEANSONIC_QWEN4_PREFILL_MAX_B=18432 \
  Q4_1163_ROUNDS=12 Q4_1163_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_disk_same_key_verify_skip_1163_real_gpu -- --ignored --nocapture
```
