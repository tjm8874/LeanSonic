# Parallel Independent SHA-256 Chunk Verification for Qwen4 Disk Restore Receipt (`#878`)

- **Date**: `2026-12-14`
- **Verdict**: **KEEP (4-thread default, `MAX_EXTRA_SHA256_VERIFY_WORKERS = 3`)**
  - Both `2t` and `4t` pass every `#878` acceptance bar (`6/6` wins on all arms); `4t` further cuts primary 64K FP16 Warm TTFT by **`-21.31%`** (`596.18 -> 469.16 ms`) and Cold TTFT by **`-16.19%`** (`779.13 -> 653.01 ms`) over `2t` (`>= 5%` tiebreaker PASS).
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `72 GB`) + `AMD Ryzen 9 9900X 12-Core Processor` (`sha_ni`, `sse4_1`, `ssse3`, `avx2`) + local NVMe (`ext4`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN, greedy)
- **Lean 4 Proof**: `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean` (`sha256_parallel_chunk_partition_exact_cover_878`: contiguous partition exact cover, disjoint 64-byte slot layout, worker cap `<= 4`, `0 sorry`, `0` custom axioms)
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1` (`LEANSONIC_DISK_SHA256_THREADS=4`) — **`0 errors`**

## 1. Primary `64K FP16` Disk Restore (`1,451,151,576 B`, `44 × 32 MiB` Chunks, `N = 6` Interleaved ABBA)

| Arm vs `A_1t` | Page Cache | SHA Median | Disk-Hit TTFT Median | Disk-Hit TTFT p95 | `read` / `h2d` (ms) | CPU Ticks | `io_read` (MiB) | RSS Delta | VRAM Delta | Wins | `0-ULP` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| **B (`2t`)** | Warm | `527.61 -> 269.63 ms` (**`-48.90%`**) | `853.71 -> 596.18 ms` (**`-30.17%`**) | `854.55 -> 596.85 ms` (`-30.16%`) | `210.4->209.9` / `72.2->72.3` | `86 -> 86` (`+0.0%`) | `0.0` | `0.0 MiB` | `0 B` | `6/6` | PASS |
| **B (`2t`)** | Cold | `527.45 -> 269.64 ms` (**`-48.88%`**) | `1039.73 -> 779.13 ms` (**`-25.06%`**) | `1061.23 -> 782.93 ms` (`-26.22%`) | `395.6->393.3` / `72.4->72.4` | `96 -> 96` (`+0.0%`) | `1383.9` | `0.0 MiB` | `0 B` | `6/6` | PASS |
| **C (`4t`, Default)** | Warm | `527.73 -> 139.93 ms` (**`-73.48%`**, `3.77×`) | `857.04 -> 469.16 ms` (**`-45.26%`**) | `857.45 -> 470.69 ms` (`-45.11%`) | `212.8->212.7` / `72.3->72.3` | `86 -> 87` (`+1.2%`) | `0.0` | `0.0 MiB` | `0 B` | `6/6` | PASS |
| **C (`4t`, Default)** | Cold | `527.49 -> 140.10 ms` (**`-73.44%`**, `3.77×`) | `1040.17 -> 653.01 ms` (**`-37.22%`**) | `1067.31 -> 655.59 ms` (`-38.58%`) | `396.6->393.7` / `72.4->72.2` | `97 -> 97` (`+0.0%`) | `1383.9` | `0.0 MiB` | `0 B` | `6/6` | PASS |

- **Acceptance Gate Check (Primary `4t`)**:
  - Warm SHA `-73.48%` (`<= -35%` PASS), Warm TTFT `-45.26%` (`<= -15%`, `6/6 >= 5/6` PASS), Cold TTFT `-37.22%` (`<= -10%`, `6/6` PASS), CPU ticks `+1.2%` (`<= +15%` PASS), RSS `+0.0 MiB` (`<= +16 MiB` PASS), VRAM `+0 B` (`0 B` extra alloc PASS).

## 2. Controls (`N = 6` Interleaved ABBA, `A_1t` vs `C_4t`, `0-ULP` PASS, `vram_delta = 0 B`)

| Control | Cache | SHA Median | TTFT / FG ITL Delta | `io_read` (MiB) | CPU Ticks | Wins | `0-ULP` |
|---|---|---:|---|---:|---:|---:|---|
| **`131K NVFP4 + DF2` (`916.4 MB`)** | Warm | `334.37 -> 90.48 ms` (**`-72.94%`**) | `567.04 -> 322.80 ms` (**`-43.07%`**, p95 `-43.16%`) | `0.0` | `57 -> 57` | `6/6` | PASS |
| **`131K NVFP4 + DF2` (`916.4 MB`)** | Cold | `334.07 -> 90.41 ms` (**`-72.94%`**) | `708.04 -> 461.54 ms` (**`-34.81%`**, p95 `-36.10%`) | `873.9` | `65 -> 65` | `6/6` | PASS |
| **`131K FP16 + DF2` (`2.85 GB`)** | Warm | `1033.00 -> 272.79 ms` (**`-73.59%`**) | `1662.90 -> 904.69 ms` (**`-45.60%`**, p95 `-45.43%`) | `0.0` | `167 -> 169` | `6/6` | PASS |
| **`131K FP16 + DF2` (`2.85 GB`)** | Cold | `1032.53 -> 272.53 ms` (**`-73.61%`**) | `2020.27 -> 1256.63 ms` (**`-37.80%`**, p95 `-38.50%`) | `2713.9` | `185 -> 187` | `6/6` | PASS |
| **`4K FP16` (`153.5 MB`, 5 chunks)** | Warm | `57.55 -> 38.40 ms` (**`-33.28%`**) | `113.33 -> 93.98 ms` (**`-17.07%`**, p95 `-16.99%`) | `0.0` | `11 -> 12` | `6/6` | PASS |
| **`4K FP16` (`153.5 MB`, 5 chunks)** | Cold | `57.73 -> 38.59 ms` (**`-33.15%`**) | `138.65 -> 119.10 ms` (**`-14.10%`**, p95 `-14.04%`) | `146.4` | `13 -> 13` | `6/6` | PASS |
| **`C = 4` Foreground ITL p95 (`16K FP16`)** | Warm | n/a | `259.95 -> 158.69 ms` (**`-38.95%`**) | `0.0` | n/a | `6/6` | PASS |

## 3. Correctness & Fail-Closed Guarantees

- **Unit Suite (`parallel_sha256_disk_restore_byte_identical_and_fail_closed_878`)**: Verified partition exact cover for `1..=64` chunks × `1..=4` workers, boundary `±1 B` straddling chunks, short tails, empty KV/recurrent edge cases, byte-identical cross-thread restore (`1t == 2t == 4t`), and 1-bit corruption fail-closed `Ok(None)` across all thread counts.
- **Process-Wide Concurrency Cap**: RAII `Sha256WorkerPermit` bounds process-wide extra SHA-256 workers to `<= 3` (`MAX_EXTRA_SHA256_VERIFY_WORKERS = 3`), transparently falling back to fewer workers or serial execution when saturated, and returning `Err(...)` (never misclassified as file corruption) on OS thread spawn/join failure.
