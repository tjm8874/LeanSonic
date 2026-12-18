# Issue `#1173` — Opt-In Parallel `pread` + Immediate Per-Chunk SHA-256 NVMe Disk Restore (`RTX PRO 5000 72 GB`, `2026-12-18`)

- **Date (UTC)**: `2026-12-18`
- **Issue**: `#1173` (Astra Lean survey — multi-threaded positional `pread` on a single committed `.evict.bin` restore)
- **Verdict**: **KEEP AS OPT-IN** (`PipelinedRead1Sha3` remains default; enable via `LEANSONIC_DISK_RESTORE_PIPELINE=parallel_pread_contig` or `parallel_pread_interleaved`).
  - Why not default? Under the `#1173` adoption gate (`warm >= 10%` **and** `cold >= 5%` on `64K FP16` `6x20` ABBA, plus `CPU ticks <= +10%`), `cold` strongly passed (`-17.72%` / `-18.14%`, `6/6` wins), **but `warm` (`64K FP16` with both sessions resident in OS page cache) reached `-8.32%` (Arm B) / `-7.20%` (Arm C)** — below the `10%` default threshold. Two minor controls (`8K cold C` `+10.26%`, `NVFP4 64K cold B` `+12.24%`) also nudged slightly above `+10%` CPU ticks.
- **Hardware & Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`), local `ext4` NVMe, `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`), `GDN ExactFp32`, `RAM 256 MiB` (`32 MiB` for `8K` / `NVFP4 KV` controls), `disk 16 GiB` (`2 GiB` for `#1097` control), `PromptParkMode::Auto`, `SHA-NI`, greedy 32 tokens, no speculation.
- **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskRestoreParallelPread1173.lean` (`7,305` Lean 4 theorems across `114` modules, `0 sorry`, `0` custom axioms, Critical Domain `100.0%` all 4 axes).
- **JSON Receipt**: [`disk_restore_parallel_pread_1173_20261218.json`](./disk_restore_parallel_pread_1173_20261218.json)

---

## 1. Main `64K FP16` ABBA Results (`6` rounds × `20` restores/arm)

| Comparison | Cache | `A` TTFT med → Cand | Δ TTFT med (`wins`) | `A` → Cand TTFT p95 | `restore_wall` Δ | `read_ms` | `sha_ms` | `h2d_ms` | CPU ticks Δ | `ssd_mib` (`A→Cand`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A vs B_Contig` (`4T`) | `warm` | `374.81 → 343.63 ms` | `-8.32%` (`6/6`) | `379.33 → 348.63 ms` (`-8.09%`) | `-13.78%` (`252.44→217.64`) | `240.56→79.93` | `11.79→136.56` | `97.43→101.38` | `+3.90%` | `0.0→0.0` |
| `A vs B_Contig` (`4T`) | `cold` | `566.30 → 465.94 ms` | **`-17.72%`** (`6/6`) | `604.32 → 481.41 ms` (`-20.34%`) | **`-23.33%`** (`440.17→337.46`) | `428.83→189.06` | `11.33→139.10` | `101.87→104.20` | `+4.99%` | `166071.6→166071.6` |
| `A vs C_Interleaved` (`4T`, `main`) | `warm`* | `412.30 → 359.99 ms` | `-12.69%` (`6/6`) | `424.47 → 365.82 ms` (`-13.82%`) | `-20.64%` (`283.11→224.68`) | `270.79→86.67` | `12.14→136.78` | `104.85→111.08` | `+3.62%` | `1383.9→0.0` |
| `A vs C_Interleaved` (`4T`, `c_only` clean) | `warm` | `368.88 → 342.30 ms` | `-7.20%` (`6/6`) | `377.94 → 348.06 ms` (`-7.91%`) | `-12.50%` (`248.23→217.21`) | `236.20→79.17` | `11.80→136.69` | `96.21→100.90` | `+4.34%` | `0.0→0.0` |
| `A vs C_Interleaved` (`4T`) | `cold` | `574.41 → 462.55 ms` | **`-19.47%`** (`6/6`) | `600.14 → 478.13 ms` (`-20.33%`) | **`-25.48%`** (`447.63→333.56`) | `436.58→185.87` | `11.40→139.32` | `102.70→104.44` | `+4.27%` | `166071.6→166071.6` |
| `A vs C_Interleaved` (`4T`, `c_only` clean) | `cold` | `569.57 → 466.27 ms` | **`-18.14%`** (`6/6`) | `637.57 → 484.25 ms` (`-24.05%`) | **`-23.89%`** (`441.19→335.81`) | `429.72→187.39` | `11.29→140.24` | `104.59→105.76` | `+3.88%` | `166071.6→166071.6` |

*\*`main` `A vs C` warm had `1383.9 MiB` residual cold read on Arm A; `c_only` pre-warmed both sessions (`ssd_mib: 0.0 -> 0.0`) and is used for the adoption verdict.*

## 2. Control Matrix (`3` rounds × `10` restores/arm)

| Control | Cache | `A` → Cand TTFT med | Δ TTFT med (`wins`) | `restore_wall` Δ | CPU ticks Δ | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `2t` (`A4 vs B2`, `64K FP16`) | `warm` / `cold` | `404.62→554.92` / `608.33→657.22` | `+37.15%` (`0/3`) / `+8.04%` (`0/3`) | `+53.86%` / `+10.40%` | `-0.42%` / `-2.61%` | 2 threads starve SHA-256 (`sha_ms` `11.6→271.5 ms`) |
| `copy` (`B_Inc vs B_Copy`, `64K FP16`) | `warm` / `cold` | `364.35→364.10` / `489.55→492.42` | `-0.07%` (`2/3`) / `+0.59%` (`1/3`) | `-0.16%` / `+1.08%` | `+0.62%` / `+0.79%` | Single boundary-chunk copy negligible |
| `8K FP16` (`A vs B_Contig`) | `warm` / `cold` | `102.42→90.89` / `134.46→110.66` | `-11.26%` (`3/3`) / `-17.70%` (`3/3`) | `-21.32%` / `-26.90%` | `+5.43%` / `+7.39%` | `0-ULP` PASS |
| `8K FP16` (`A vs C_Interleaved`) | `warm` / `cold` | `100.81→88.64` / `134.56→109.51` | `-12.07%` (`3/3`) / `-18.62%` (`3/3`) | `-24.56%` / `-28.19%` | `+7.29%` / `+10.26%` | Slight CPU `+10.26%` on cold `8K` |
| `64K NVFP4 KV` (`A vs B_Contig`) | `warm` / `cold` | `154.65→150.67` / `229.73→195.53` | `-2.58%` (`3/3`) / `-14.89%` (`3/3`) | `-8.38%` / `-22.84%` | `+8.90%` / `+12.24%` | Slight CPU `+12.24%` on cold `NVFP4` |
| `64K NVFP4 KV` (`A vs C_Interleaved`) | `warm` / `cold` | `178.87→153.48` / `238.26→188.94` | `-14.19%` (`3/3`) / `-20.70%` (`3/3`) | `-23.60%` / `-29.44%` | `+8.21%` / `+8.54%` | Strong cold/warm win |
| `disk2g` (`#1097`, `A vs B_Contig`) | `warm` / `cold` | `1256.02→1152.69` / `1255.86→1148.88` | `-8.23%` (`3/3`) / `-8.52%` (`3/3`) | `-24.79%` / `-23.29%` | `+2.93%` / `+2.37%` | `#1097` pop-before-park preserved |
| `disk2g` (`#1097`, `A vs C_Interleaved`) | `warm` / `cold` | `1255.05→1147.07` / `1253.18→1144.71` | `-8.60%` (`3/3`) / `-8.66%` (`3/3`) | `-24.85%` / `-25.16%` | `+2.55%` / `+3.18%` | `#1097` pop-before-park preserved |

## 3. Concurrency, Multi-Store, Memory & Verification

- **Concurrent foreground decode ITL (`slot 1` active while `slot 0` restores `64K FP16`)**:
  - `A_PipelinedRead1Sha3`: `ttft_med = 388.89 ms`, `fg_itl_p95 = 4.309 ms`, `fg_decode_tok_s = 232.23`
  - `B_ParallelPreadContig4T`: `ttft_med = 356.91 ms`, `fg_itl_p95 = 4.311 ms` (`+0.05%`), `fg_decode_tok_s = 232.48` (`+0.11%`)
  - `C_ParallelPreadInterleaved4T`: `ttft_med = 358.21 ms`, `fg_itl_p95 = 4.310 ms` (`+0.02%`), `fg_decode_tok_s = 232.48` (`+0.11%`)
- **Multi-store contention (`2` independent `StreamingDiskEvictor` instances sharing the global `Sha256WorkerPermit` pool)**:
  - `A_PipelinedRead1Sha3`: `pair_wall_med = 881.44 ms` (`exact_parity=PASS`)
  - `B_ParallelPreadContig4T`: **`521.02 ms`** (`-40.89%`, `exact_parity=PASS`)
  - `C_ParallelPreadInterleaved4T`: **`519.00 ms`** (`-41.12%`, `exact_parity=PASS`)
- **Memory**: `+0 B` GPU buffer, `vram_mib = 29,279.2 -> 29,279.2` (`+0.0 MiB`, `28,399.2` on `NVFP4 KV`, `28,103.2` on `8K`), `VmHWM = 25,241,316 KiB` identical across all modes (`<= 32 MiB` existing staging only).
- **Correctness**: `32tok_0ULP=PASS` across all 4 modes on every suite (`64K FP16`, `8K FP16`, `64K NVFP4 KV`, `disk2g`). CPU unit test `red_green_1173_parallel_pread_restore_exact_parity_boundaries_and_faults` PASS (`strides 64/256/4096 B`, `2..=4T`, boundary `±1`, empty KV/rec, 1-bit flips, `-1 B` truncation, `+1 B` trailing, permit exhaustion fallback). `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1`: **PASS (`ERROR SUMMARY: 0 errors`)**.
