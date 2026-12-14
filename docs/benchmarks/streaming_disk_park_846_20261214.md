# Issue #846 — `StreamingDiskEvictor` Direct Serving Wiring & `--prompt-park-mode auto|stream|image`

- **Date**: 2026-12-14
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`, greedy)
- **Decision**: **KEEP** — passes all 5 Machine Gates (`3,246` Lean 4 theorems `0 sorry` / `0` custom axioms, `100% 0-ULP` 3-way `Cold == RAM == StreamingDiskEvictor` at `131K` NVFP4 & `64K` FP16, `6/6` ABBA wins on `C=4` tail-stall & peak Host-RAM spike elimination, Linux `tmpfs`/`ramfs` fail-closed E2E, `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**)

## Mechanism (Clean-Room Adaptation of `jesdga95/basalt` PR `#2580`, MIT License)

1. **Typed Fit Separation (`crates/leansonic-core/src/sticky_slot.rs`)**: Separated `PromptParkPool::holds_total_budget(entry_bytes)` from `has_free_capacity(entry_bytes)` via `PromptParkFit::{FitsNow, FitsAfterEviction, ExceedsTotalBudget}` and pure router `decide_prompt_park_route(PromptParkMode, PromptParkFit, has_disk)`.
2. **Bounded-RAM GPU-to-NVMe Streaming (`multiseq_verify.rs::stream_park_slot_to_disk`, `nvme_prefix_cache.rs::StreamingDiskParkStore`)**: Streams `Q4KVPK01 || Q4RECP01` directly from GPU device buffers into `StreamingDiskEvictor`'s single `<= 32 MiB` staging buffer (`POSIX_FADV_DONTNEED`, per-chunk chained SHA-256 integrity footer, `100 ms` cooperative yield, atomic `.tmp -> .evict.bin` commit) under `#683` Linux `statfs` `TMPFS_MAGIC`/`RAMFS_MAGIC` fail-closed protection and `#830` `AsyncDiskBudgetState` accounting (`total_disk_bytes + queued_write_bytes + open_read_retained_bytes <= disk_budget_bytes`).
3. **Serving & CLI Wiring (`serve_qwen4.rs`, `main.rs`, `ConfigSchema.lean`)**: Added `--prompt-park-mode auto|stream|image`, `--prompt-park-disk-dir <path>`, and `--prompt-park-disk-gib <N>`. In `auto` mode, sessions exceeding the Host-RAM `PromptParkPool` total budget are rescued via `StreamingDiskEvictor` instead of being silently dropped (`park_pre_rejected = 0`).

## 1. Gate 3 — `131K` & `64K` 3-Way `0-ULP` Differential Parity (`RTX PRO 5000 72GB`)

| Workload | Snapshot Size | Tight RAM Pool | Pre-Rejected | Disk Evict / Restore | Streaming Chunks (Yields) | Evict `VmRSS` Δ | 3-Way Parity (`Cold == RAM == StreamingDisk`) |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`131K` (`131,072`) NVFP4 + `ExactFp32`** | `905,892,056 B` (`863.9 MiB`) | `256 MiB` (`Auto`) | **`0`** (rescued) | `1 / 1` | `26` (`<= 32 MiB`) | **`0 KiB`** | **`100% 0-ULP`** (248K logits SHA-256 + 8 tok) |
| **`64K` (`65,536`) FP16 + `ExactFp32`** | `1,451,151,576 B` (`1.35 GiB`) | `256 MiB` (`Auto`) | **`0`** (rescued) | `1 / 1` | `43` (`<= 32 MiB`) | **`128 KiB`** | **`100% 0-ULP`** (248K logits SHA-256 + 8 tok) |

## 2. Gate 4 — `C = 4` Multi-Slot Eviction Tail-Stall & Peak Host-RAM `N = 6` Interleaved ABBA

Evicting a `64K` session from slot 3 while slots `0..2` remain active (`6` interleaved ABBA rounds, `100% 0-ULP` foreground decode parity):

| KV Format (`64K` Evicted Slot) | Snapshot Size | Max Stall `A (RAM Monolith) → B (StreamingDisk)` | Stall Δ (Wins) | Peak Evict `VmRSS` Δ (`A → B`) | `RSS` Wins | Chunks / Yields |
|---|---:|---:|---:|---:|---:|---:|
| **`64K` FP16 + `ExactFp32`** | `1,451,151,576 B` (`1.35 GiB`) | `286.21 → 117.04 ms` | **`-59.11%` (`6/6`)** | **`1,383.9 → 0.0 MiB`** | **`6/6`** | `43` |
| **`64K` NVFP4 + `ExactFp32`** | `486,461,656 B` (`463.9 MiB`) | `109.18 → 96.00 ms` | **`-12.07%` (`6/6`)** | **`463.9 → 0.0 MiB`** | **`6/6`** | `14` |

## 3. Gates 1, 2, 5 — Formal Proofs, Sanitizer & Red-Team Black-Box E2E

- **Lean 4 Gate 1**: `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean::streaming_disk_park_routing_and_staging_cap_846` (`3,246` audited theorems across `44` modules, `0 sorry`, `0` custom axioms, accepted by `leanchecker` & `con-ron --verified`).
- **Gate 5 Red-Team & Black-Box E2E** (compiled `leansonic` binary on Linux):
  - `leansonic serve --prompt-park-mode bogus` → rejected fail-closed (`invalid --prompt-park-mode`).
  - `leansonic serve --prompt-park-disk-dir ""` → rejected fail-closed (`path must be non-empty`).
  - `leansonic serve --prompt-park-mode auto --prompt-park-disk-dir /dev/shm/...` → rejected fail-closed (`tmpfs, f_type=0x1021994`), **0 directories created** on `/dev/shm`.
  - Unit red-team (`streaming_disk_park_store_routing_budget_abort_corruption_and_tmpfs_846`): disk budget exhaustion, mid-eviction client disconnect abort (`.tmp` cleaned, `queued_write_bytes == 0`), and 1-bit disk corruption (`Ok(None)` fail-closed + purge) all verified.
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `bench_streaming_disk_park_131k_and_c4_abba_846` (`4K` tight RAM → `StreamingDiskEvictor` + `C=4`) → **`ERROR SUMMARY: 0 errors`**.
