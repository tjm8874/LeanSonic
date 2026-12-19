# Issue `#1183` — Opt-In Linux `MADV_HUGEPAGE` (2 MiB THP) on `DirectSplitRead` NVMe Restore Buffers

- **Date**: `2026-12-18`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`), Linux host THP policy: `enabled = always [madvise] never`, **`defrag = always defer defer+madvise [madvise] never`**
- **Model**: `Qwen4-35B-A3B NVFP4` (`dense_hc=PresetB-Q6Q8`, `kv=FP16`, `max_ctx=66048`, `len=65536`, `40/40 VRAM`)
- **Feature Flag**: **`LEANSONIC_DISK_RESTORE_THP=1|true|on|hugepage`** (default **OFF** because host `defrag=[madvise]` permits synchronous kernel compaction)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskRestoreThp1183.lean` (`nvme_thp_inner_start_1183_ir`, `nvme_thp_inner_len_1183_ir` — 2 MiB inward alignment preventing boundary bleed and `satMul` overflow)
- **Standalone 1.45 GB `AnonHugePages` Probe**: `advise=false -> 0 kB`, `advise=true -> 1,349,632 kB`

## Live `0-ULP` Verification (`len=65536`, `kv=fp16`)

| Mode | `thp` | `32tok_0ULP` | `dec_tok_s` | `vram` (MiB) | `rss_hwm` (KiB) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `PipelinedRead1Sha3` | `false` | **PASS** | `180.28` | `29279.2` | `25240060` |
| `PipelinedRead1Sha3` | `true` | **PASS** | `180.27` | `29279.2` | `25240060` |
| `ParallelPreadContig4T` | `false` | **PASS** | `180.22` | `29279.2` | `25240060` |
| `ParallelPreadContig4T` | `true` | **PASS** | `180.29` | `29279.2` | `25240060` |

(Reference baselines: `ParallelPreadInterleaved4T thp=false` `180.28 tok/s` PASS, `ParallelPreadContig4TStagingCopy thp=false` `180.31 tok/s` PASS; `suffix_ref=25.33 ms`.)

## Interleaved ABBA Benchmark (`Q4_1173_SUITE=thp`, `rounds=6x20`)

| Comparison | Cache | `ttft_med` (ms) | `ttft_p95` (ms) | `restore_wall` (ms) | `read_ms` | `sha_ms` | `h2d_ms` | `cpu_ticks` | `minflt` | `ssd_mib` | Wins |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `A_vs_B_THP` (`PipelinedRead1Sha3`) | `warm` | `360.01 -> 280.22` (**`-22.16%`**) | `364.66 -> 282.42` (`-22.55%`) | `240.97 -> 181.74` (`-24.58%`) | `228.75 -> 156.69` | `12.13 -> 24.80` | `94.51 -> 74.02` | `10948 -> 9292` (`-15.13%`) | `40550520 -> 140640` | `0.0 -> 0.0` | **`6/6`** |
| `A_vs_B_THP` (`PipelinedRead1Sha3`) | `cold` | `544.74 -> 464.18` (**`-14.79%`**) | `550.66 -> 472.27` (`-14.24%`) | `424.29 -> 365.54` (`-13.85%`) | `413.17 -> 354.38` | `11.21 -> 11.23` | `95.27 -> 74.19` | `12942 -> 11379` (`-12.08%`) | `40550520 -> 140640` | `166071.6 -> 166071.6` | **`6/6`** |
| `C_vs_D_THP` (`ParallelPreadContig4T`) | `warm` | `339.61 -> 292.29` (**`-13.93%`**) | `344.44 -> 298.81` (`-13.25%`) | `217.52 -> 193.24` (`-11.16%`) | `79.08 -> 55.26` | `137.22 -> 137.82` | `97.35 -> 74.37` | `11489 -> 9996` (`-13.00%`) | `40550520 -> 140640` | `0.0 -> 0.0` | **`6/6`** |
| `C_vs_D_THP` (`ParallelPreadContig4T`) | `cold` | `476.82 -> 450.10` (**`-5.60%`**) | `496.20 -> 469.03` (`-5.48%`) | `356.04 -> 350.75` (`-1.48%`) | `215.60 -> 209.37` | `138.68 -> 138.83` | `96.26 -> 74.56` | `13428 -> 11596` (`-13.64%`) | `40550520 -> 140640` | `166071.6 -> 166071.6` | **`6/6`** |

(`majflt: 0 -> 0`, `vram_mib: 29279.2 -> 29279.2`, `hwm_kb: 25240060` across all 4 rows.)

## Takeaways & Default Policy
- **Minor page faults collapsed `-99.65%`** (`40,550,520 -> 140,640`) across every configuration.
- **DMA `h2d_ms` also dropped `~21 ms` (`-22%`)** (`94.5–97.4 -> 74.0–74.6 ms`) on both warm and cold restores, independent of NVMe read strategy.
- **Default stays OFF (`LEANSONIC_DISK_RESTORE_THP=0`)** per `#1183` safety criterion: the tested Linux host configures `thp/defrag=[madvise]` (not `never`/`defer`), so opt-in keeps latency-sensitive deployments safe from synchronous compaction stalls on fragmented hosts while letting users with `defrag=defer`/`never` (or ample contiguous memory) enable `LEANSONIC_DISK_RESTORE_THP=1`.
- **Single-threaded pipelined SHA overlap** (`PipelinedRead1Sha3 + THP`: warm `280.22 ms`) outperformed `ParallelPreadContig4T + THP` (warm `292.29 ms`), whereas cold page-cache misses still favor `ParallelPreadContig4T + THP` (`450.10 ms` vs `464.18 ms`).
