# Issue #883 Verification Receipt: Full-Replace Shared-Prefix Detach Order (Zero Cascading Owner Promotions)

- **Date**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32 GDN`, greedy)
- **Change**: In `prefill_slots_shared_prefix` (`crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs`), whenever all attached participants of the previous shared prefix are being replaced (`(attached_mask & !seen) == 0`), issue one `sync_compute()`, detach all non-owner slots first, and detach `old_owner` last. Partial-survival detach and single-slot materialization are untouched.

## 1. Gate 1 (Formal — Lean 4)
- Added `sharedPrefixDetachStep`, `sharedPrefixDetachSeq`, and theorem `q4_shared_prefix_full_replace_zero_promotions_883` in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` proving that for ANY `owner`, `attached`, and `resetSlots` covering `attached`, detaching non-owners before `owner` produces **`0` owner promotions** and **empty remaining attached set (`[]`)**.
- Zero `sorry`, zero custom axioms, `leanchecker` + `con-ron --verified` PASS.

## 2. Gate 3 (`0-ULP` Parity & Unit Tests)
- Unit tests (`prefix_state_tests`): `2/2 PASS` (`C=4/16/32`, `owner=0/mid/last` yield `0` promotions and `attached_mask == 0`; partial-survival replacement still promotes survivors cleanly).
- Real Blackwell GPU `MULTISEQ CHECK PASS` (`0-ULP` exact tokens + logits SHA-256 across `--cycles 3` full replacements):
  - `C=8 INT8 1K` `--same-prompt --prefix-cache-slots --cycles 3`: **`MULTISEQ CHECK PASS`** (`vram_leak_bytes=0 B`)
  - `C=8 NVFP4 1K` `--same-prompt --prefix-cache-slots --cycles 3`: **`MULTISEQ CHECK PASS`** (`vram_leak_bytes=0 B`)
  - `C=4 INT8 1K` distinct suffix lengths `--prefix-cache-slots --cycles 3`: **`A == B` `100% 0-ULP` identical SHA-256 on all 4 sequences**

## 3. Gate 4 (Interleaved ABBA & Zero-Copy VMM VRAM Preservation)

Baseline `A` (`main @ 6a97645`) detached slots in ascending `0..C` order, triggering `C - 1` cascading QSA KV owner promotions + `C - 1` `sync_compute()` stalls (`31` promotions / `1,550` D2D copies at `C=32`). Under CUDA VMM CoW (`#808`), those unnecessary promotions also permanently materialized **`1,240.0 MiB`** (`C=32 INT8`) / **`600.0 MiB`** (`C=16 INT8`) of private QSA KV pages across non-owner slots, causing baseline `A` to fail `multiseq`'s VRAM leak check on every multi-cycle run. Candidate `B` (`#883`) eliminates all cascading promotions and restores **`0 B`** VRAM materialization (`12/12` ABBA wins):

| Workload (`4K` shared prefix, `gen=64`, `--cycles 4`) | Arm A Prefill (`cyc=4`) | Arm B Prefill (`cyc=4`) | Delta (ABBA Wins) | E2E Delta | VRAM Materialized (`c1 → c4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C=32 INT8` (`spec=0`, Primary, `N=6` ABBA)** | `158.90 ms` | **`156.05 ms`** | **`-1.79%` (`-2.85 ms`, `6/6`)** | **`+0.29%`** (`1,763.6 → 1,768.8`) | **`1,240.0 MiB` (FAIL) → `0 B` (PASS)** |
| **`C=32 NVFP4` (`spec=0`, `N=3` ABBA)** | `154.10 ms` | **`151.40 ms`** | **`-1.75%` (`-2.70 ms`, `3/3`)** | **`+0.17%`** (`1,830.9 → 1,834.0`) | `0 B → 0 B` |
| **`C=16 INT8` (`DF2 spec=7`, `N=3` ABBA)** | `169.75 ms` | **`168.55 ms`** | **`-0.71%` (`-1.20 ms`, `3/3`)** | **`+0.13%`** (`821.2 → 822.3`) | **`600.0 MiB` (FAIL) → `0 B` (PASS)** |

## 4. Gate 5 (`compute-sanitizer --tool memcheck`)
- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `C=4 INT8 512 --same-prompt --prefix-cache-slots --cycles 2`: **`0 errors`**, `vram_leak_bytes=0 B`, `rss_delta_bytes=0 B`.
