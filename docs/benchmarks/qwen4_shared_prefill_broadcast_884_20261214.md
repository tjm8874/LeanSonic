# Fused Shared-Prefill Recurrent State Broadcast for Qwen4 Multi-Slot Receipt (`#884`)

- **Date**: `2026-12-14`
- **Verdict**: **KEEP Arm C (`C_full`, default `LEANSONIC_Q4_BCAST_MODE=2`)**
  - Both Arm B (`small-only`) and Arm C (`full 72-region incl. SSM`) pass every `#884` acceptance bar (`6/6` wins across all cells); Arm C cuts primary `C=32` `INT8 KV` broadcast wall by **`-50.30%`** (`5.038 -> 2.504 ms`, `2.01×`) and uninstrumented prefill by **`-8.54%`** (`29.759 -> 27.219 ms`, **`-3.19%`** beyond Arm B's `28.117 ms`, crushing the `>= 1%` Arm C vs Arm B tiebreaker).
  - Eliminates all **`2,232`** per-batch `cuMemcpyDtoDAsync_v2` calls at `C=32` (`1,080` at `C=16`) in favor of **1** `18,432 B` H2D pointer table (reusing existing `ms_decode_scratch.d_slot_ptrs`, **`0 B` extra VRAM**) + **2** fused `uint4` broadcast kernels (`q4_ms_bcast_small_regions_884` + `q4_ms_bcast_ssm_regions_884`, 1 read -> up to 4 destination writes).
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `72 GB`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN, `DFlash 2` `spec=7`, greedy)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`q4_bcast_tile_u4_pos`, `q4_shared_prefill_bcast_unique_cover_and_owner_readonly_884`: `18,432 <= 30,976 B` scratch fit, unique destination cover, strict `owner` column-0 non-write, exact 72-region `uint4` tile cover, `0 sorry`, `0` custom axioms)
- **SASS Static Audit (`ci/audit_sass.py --cubin`)**:
  - `sm_120a`: **PASS** — `q4_ms_bcast_ssm_regions_884` (`26` regs, `0 B` stack/spills, `0` barriers, `0 B` SMEM), `q4_ms_bcast_small_regions_884` (`48` regs, `0 B` stack/spills, `0` barriers, `0 B` SMEM).
  - `sm_121a`: **PASS** — identical (`26` / `48` regs, `0 B` stack/spills, `0` barriers, `0 B` SMEM).
- **Compute Sanitizer (`C_full`)**:
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
  - `compute-sanitizer --tool racecheck`: **`0 hazards`**

## 1. Primary & Control Matrix (`N = 6` Interleaved ABBA, Warmup + `10` Reps/Arm/Round [`5` for `4K`], `0-ULP` PASS, `vram_d = 0 B`)

| Cell | Arm vs `A_d2d` | Broadcast Wall Median | Broadcast p95 | Uninstrumented Prefill Median | Uninstrumented Prefill p95 | Wins | VRAM Delta | `0-ULP` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`C=32 INT8` (`pfx=128`, `DF2`) [Primary]** | `B_small` | `5.038 -> 3.393 ms` (`-32.65%`) | `5.046 -> 3.400 ms` | `29.757 -> 28.117 ms` (`-5.51%`) | `29.802 -> 28.144 ms` | `6/6` | `0 B` | PASS |
| **`C=32 INT8` (`pfx=128`, `DF2`) [Primary]** | **`C_full` (Default)** | **`5.038 -> 2.504 ms` (`-50.30%`)** | **`5.046 -> 2.524 ms`** | **`29.759 -> 27.219 ms` (`-8.54%`)** | **`29.789 -> 27.261 ms`** | **`6/6`** | **`0 B`** | **PASS** |
| **`C=32 NVFP4` (`pfx=128`, `DF2`)** | `B_small` | `5.085 -> 3.409 ms` (`-32.96%`) | `5.093 -> 3.414 ms` | `30.135 -> 28.465 ms` (`-5.54%`) | `30.169 -> 28.490 ms` | `6/6` | `0 B` | PASS |
| **`C=32 NVFP4` (`pfx=128`, `DF2`)** | **`C_full`** | **`5.084 -> 2.501 ms` (`-50.81%`)** | **`5.095 -> 2.520 ms`** | **`30.154 -> 27.562 ms` (`-8.60%`)** | **`30.175 -> 27.603 ms`** | **`6/6`** | **`0 B`** | **PASS** |
| **`C=16 INT8` (`pfx=128`, `DF2`)** | `B_small` | `2.443 -> 1.637 ms` (`-32.99%`) | `2.452 -> 1.645 ms` | `27.073 -> 26.264 ms` (`-2.99%`) | `27.098 -> 26.286 ms` | `6/6` | `0 B` | PASS |
| **`C=16 INT8` (`pfx=128`, `DF2`)** | **`C_full`** | **`2.441 -> 1.204 ms` (`-50.68%`)** | **`2.451 -> 1.214 ms`** | **`27.074 -> 25.833 ms` (`-4.58%`)** | **`27.093 -> 25.860 ms`** | **`6/6`** | **`0 B`** | **PASS** |
| **`C=32 INT8` (`4K` + ragged `1..16` sfx, `DF2`)** | **`C_full`** | **`5.061 -> 2.512 ms` (`-50.37%`)** | **`5.077 -> 2.530 ms`** | **`491.749 -> 489.141 ms` (`-0.53%`)** | **`493.625 -> 491.302 ms`** | **`6/6`** | **`0 B`** | **PASS** |
| **`C=4 INT8` (`pfx=128`, `DF2`)** | **`C_full`** | **`0.488 -> 0.226 ms` (`-53.69%`)** | **`0.495 -> 0.229 ms`** | **`25.087 -> 24.825 ms` (`-1.04%`)** | **`25.107 -> 24.842 ms`** | **`6/6`** | **`0 B`** | **PASS** |
| **`C=2 INT8` (`pfx=128`, `DF2`)** | **`C_full`** | **`0.159 -> 0.092 ms` (`-42.14%`)** | **`0.164 -> 0.095 ms`** | **`24.718 -> 24.650 ms` (`-0.28%`)** | **`24.733 -> 24.671 ms`** | **`6/6`** | **`0 B`** | **PASS** |

## 2. End-to-End `leansonic multiseq` (`C=32`, `INT8 KV`, `pc=6`, `gen=256`, `DF2 spec=7`, `6` Cycles)

| Arm | `cyc=1` Prefill / E2E / Decode | `cyc=6` Prefill / E2E / Decode | Accepted / Drafted | Free VRAM (`c1 == c6`) | Leaks |
|---|---|---|---:|---:|---|
| **A (`mode=0`, Legacy D2D)** | `246.2 ms` / `2,927.3` / `3,210.9 tok/s` | `214.3 ms` / `3,046.5` / `3,311.4 tok/s` | `6,512 / 9,666` (`67.4%`) | `41,782,607,872 B` | `0 B` VRAM / `0 B` RSS |
| **C (`mode=2`, Fused Default)** | **`235.2 ms`** / **`2,981.3`** / **`3,261.5 tok/s`** | **`211.6 ms`** / `3,032.9` / `3,291.7 tok/s` | **`6,512 / 9,666` (`67.4%`)** | **`41,782,607,872 B` (`0 B` diff)** | `0 B` VRAM / `0 B` RSS |

## 3. Correctness & Memory Safety Guarantees

- **Byte-Exact 72-Region Parity**: Verified every destination slot's 72 recurrent regions (`d_hc`, `ple_conv_hist4`, 30 `gdn_conv`, 30 `gdn_ssm`, 10 `qsa_idx_ring`) are bit-for-bit identical to `owner` across `C = 2, 4, 16, 32` (`INT8` & `NVFP4`).
- **Edge-Case & Isolation Parity**: Verified non-zero owner (`slots = [5, 0, 7, 2, 4, 1]`), physical `dst == 0`, non-contiguous slot IDs, partial-tail destination groups, untouched non-participating slot (`slot 3` byte-identical before/after), ragged suffixes, consecutive reuse, and solo transition — **`100% 0-ULP` full-vocab logits & 4-step decode parity vs `C=1`**.
- **Zero-Race Scratch Reuse**: The `18,432 B` pointer table is staged on stack (pageable memory copied synchronously into the CUDA driver staging buffer by `cuMemcpyHtoDAsync_v2`, preventing any host race with `ms_decode_scratch.h_slot_ptrs`) and uploaded to `ms_decode_scratch.d_slot_ptrs` strictly serialized on `compute_stream`.
