# Issue #843 — Direct D2H into `Q4RECP01` Eliminating 60 MiB Temporary Host SSM Copy

- **Date**: 2026-12-14
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`, greedy) ± `DFlash 2` 5-layer block-diffusion drafter
- **Decision**: **KEEP (`DirectUninit`)** — passes every correctness, memory, and performance bar in `#843`:
  - Unit capture primary (`64K` NVFP4 + DF2 + `ExactFp32`): `42.50 → 39.32 ms` (**`-7.47%`**, `5/5` ABBA wins; bar `>= -5%`, `>= 4/5`)
  - Alternating conversation primary (`62,464 + 128 × 20 turns × 5 rounds`, `SEQS=1`, `4 GiB` pool, `#812` KV reuse ON): TTFT p50 `101.35 → 98.35 ms` (**`-2.96%`**, `5/5` ABBA wins; bar `>= -2%`, `>= 4/5`), TTFT p95 `102.71 → 99.77 ms` (**`-2.86%`**)
  - Zero regression across all 4 control arms (`4K`, `FP16 KV`, `DF2 OFF`, `INT8 GDN`, `0 GiB` pool off)
  - `100% 0-ULP` full-vocab (`248,320`) logits SHA-256 + greedy token parity across `slot 0` and non-zero `slot 1`, `ring` empty/non-empty/wrapped, cross-restore (`Legacy <-> DirectZeroed <-> DirectUninit`)
  - `+0 B` device VRAM allocation, `0` extra pool evictions, `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**

## Mechanism

Previously, `park_slot_snapshot_with_buf` in `ExactFp32` mode called `park_gdn_states_resting(ExactFp32)` which allocated a separate zero-initialized `62,914,560 B` (`60 MiB`) temporary `Vec<u8>` (`30` GDN layers × `32 × 128 × 128 × 4 B`), ran 30 synchronous `cuMemcpyDtoH_v2` transfers into it, allocated the final `Q4RECP01` `Vec<u8>`, and executed `rec.extend_from_slice(&ssm_blob)` to copy all `60 MiB` a second time before dropping `ssm_blob`.

Issue `#843` adds `capture_q4recp01_active_slot` / `assemble_q4recp01_direct_with` (`crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs`) for `ExactFp32` only:
1. Preserves exact slot swap, canonical SSM parity, `sync_pending_gdn_commit()`, and `sync_compute()` order.
2. Captures `conv_f32`, `extra`, and optional `df2_ring_blob` first, computes the exact checked byte size via `qwen4_park_rec_exact_bytes` (`32 B` no-ring / `40 B` with-ring framing), and reserves `rec` in a single exact allocation (`rec.capacity() == rec.len()`).
3. Streams all 30 GDN `ssm_state` buffers directly via synchronous `cuMemcpyDtoH_v2` into `rec[16 + i * layer_bytes .. 16 + (i + 1) * layer_bytes]` using `append_uninit_exact_with` (fail-closed: `set_len` executes only after all 30 layers return `CUDA_SUCCESS`; any mid-transfer error drops partial data and restores the active slot).
4. Leaves `restore_slot_snapshot`, standalone `GdnPromptEndStore`, `RestingInt8ValueAxis`, and `PromptParkPool` budget/eviction policies completely unchanged.

## 1. Isolated Capture `N = 5` Interleaved ABBA (`bench_park_direct_d2h_843`, `50` Captures/Arm)

All arms enable `#812` `spare_kv_buf` reuse and compare `A (LegacyTempCopy)` vs `Bz (DirectZeroed)` vs `Bu (DirectUninit)` in the same binary (`100%` KV + `Q4RECP01` SHA-256 identical, `+0 B` device VRAM delta):

| Workload | `rec_bytes` | `A` Legacy (ms) | `Bz` Zeroed (ms, Δ, Wins) | `Bu` Uninit (ms, Δ, Wins) | Breakdown `alloc / d2h / pack` (ms, `A → Bz → Bu`) | `minflt` (`A / Bz / Bu`) |
|---|---:|---:|---:|---:|---|---:|
| **Primary: `64K` NVFP4 + DF2 + `ExactFp32`** | `77,517,032 B` | `42.50` | `39.90` (`-6.12%`, `5/5`) | **`39.32` (`-7.47%`, `5/5`)** | `0.01/5.70/12.99` → `8.92/4.17/2.62` → `0.01/12.24/2.75` | `18,926 / 18,926 / 18,926` |
| Control: `4K` NVFP4 + DF2 + `ExactFp32` | `77,517,032 B` | `21.97` | `19.42` (`-11.60%`, `5/5`) | **`18.94` (`-13.79%`, `5/5`)** | `0.01/5.66/13.10` → `9.07/4.18/2.50` → `0.01/12.55/2.66` | `18,926 / 18,926 / 18,926` |
| Control: `64K` FP16 + DF2 + `ExactFp32` | `77,517,032 B` | `90.19` | `87.68` (`-2.78%`, `5/5`) | **`86.98` (`-3.55%`, `5/5`)** | `0.01/5.66/12.70` → `8.89/4.15/2.55` → `0.01/12.00/2.63` | `18,926 / 18,926 / 18,926` |
| Control: `64K` NVFP4 + DF2 OFF + `ExactFp32` | `67,031,232 B` | `39.36` | `36.93` (`-6.18%`, `5/5`) | **`35.99` (`-8.56%`, `5/5`)** | `0.01/5.44/11.39` → `9.12/3.98/0.97` → `0.00/12.02/0.98` | `16,366 / 16,366 / 16,366` |
| Control: `64K` NVFP4 + DF2 + `INT8 GDN` | `30,822,632 B` | `27.24` | `27.23` (`-0.04%`, `3/5`) | `27.27` (`+0.10%`, `0/5`) | `0.00/1.94/1.42` → `0.00/1.94/1.42` → `0.00/1.94/1.44` | `0 / 0 / 0` |

> **Why `minflt` is `18,926` across `A / Bz / Bu`**: On Linux x86_64 glibc, the `77.5 MiB` (`18,926 × 4 KiB`) final `Q4RECP01` buffer exceeds glibc's `mmap` threshold and demand-faults on every fresh park, while the `60 MiB` (`62,914,560 B`) temporary `ssm_blob` in `A` stays inside glibc's retained heap arena after warmup. Direct D2H eliminates the `~10.2 ms` `60 MiB` host-to-host copy (`pack: 12.99 → 2.75 ms`), and `DirectUninit` (`Bu`) avoids the redundant `8.9 ms` CPU `memset` paid by `DirectZeroed` (`Bz`), winning cleanly on every `ExactFp32` condition (`5/5`).

## 2. Alternating `Q4SlotCacheManager` `N = 5` Interleaved ABBA (`bench_alternating_park_direct_d2h_843`)

Two disjoint conversations (`A`, `B`) alternating on `SEQS = 1`, growing `+128` tokens/turn (`20` turns/round × `5` ABBA rounds = `100` alternating turns/arm, `#812` KV reuse ON for both arms, `100%` full-vocab `0-ULP` logits SHA-256 parity):

| Configuration | Pool | Arm B | `acq` A → B (ms) | `acq` Δ (Wins) | TTFT p50 A → B (ms) | TTFT p50 Δ (Wins) | TTFT p95 A → B (ms) | TTFT p95 Δ | Restores / Evict | Peak Pool / `VmHWM` | `0-ULP` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Primary: `64K` (`62,464`) NVFP4 + DF2 + `ExactFp32`** | `4 GiB` | **`DirectUninit`** | `69.64 → 66.72` | **`-4.19%` (`5/5`)** | `101.35 → 98.35` | **`-2.96%` (`5/5`)** | `102.71 → 99.77` | **`-2.86%`** | `20 / 0` | `851.3 MiB / 24.07 GiB` | `100%` |
| Primary (safe zeroed): `64K` NVFP4 + DF2 + `ExactFp32` | `4 GiB` | `DirectZeroed` | `69.66 → 67.48` | `-3.12%` (`5/5`) | `101.35 → 99.18` | `-2.14%` (`5/5`) | `102.75 → 100.59` | `-2.10%` | `20 / 0` | `851.3 MiB / 24.07 GiB` | `100%` |
| Control: `4K` NVFP4 + DF2 + `ExactFp32` | `4 GiB` | `DirectUninit` | `33.23 → 30.21` | **`-9.09%` (`5/5`)** | `64.03 → 61.00` | **`-4.73%` (`5/5`)** | `64.55 → 61.67` | **`-4.47%`** | `20 / 0` | `138.8 MiB / 24.07 GiB` | `100%` |
| Control: `64K` FP16 + DF2 + `ExactFp32` | `4 GiB` | `DirectUninit` | `160.54 → 157.27` | `-2.04%` (`5/5`) | `186.54 → 183.21` | `-1.78%` (`5/5`) | `188.03 → 184.71` | `-1.76%` | `20 / 0` | `2.58 GiB / 24.07 GiB` | `100%` |
| Control: `64K` NVFP4 + DF2 OFF + `ExactFp32` | `4 GiB` | `DirectUninit` | `66.27 → 63.14` | **`-4.72%` (`5/5`)** | `97.30 → 94.19` | **`-3.19%` (`5/5`)** | `98.67 → 95.71` | **`-2.99%`** | `20 / 0` | `841.3 MiB / 24.07 GiB` | `100%` |
| Control: `64K` NVFP4 + DF2 + `INT8 GDN` | `4 GiB` | `DirectUninit` | `50.88 → 50.85` | `-0.05%` (`3/5`) | `82.56 → 82.58` | `+0.02%` (`2/5`) | `83.98 → 84.07` | `+0.10%` | `20 / 0` | `806.7 MiB / 24.07 GiB` | `100%` |
| Control: `4K` NVFP4 + DF2 + `ExactFp32` (`0 GiB`) | `0 GiB` | `DirectUninit` | `0.19 → 0.19` | `-0.12%` (`4/5`) | `191.77 → 192.47` | `+0.37%` (`2/5`) | `214.07 → 214.75` | `+0.32%` | `0 / 0` | `0 B / 24.07 GiB` | `100%` |

## 3. Formal Proof, Sanitizer & Allocation Trace

- **Lean 4 Gate 1**: `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean::q4recp01_direct_d2h_zero_temp_and_exact_layout_843` proves layer slice bounds `[16 + i * layerBytes, 16 + (i + 1) * layerBytes) ⊆ [16, 16 + ssmBytes) ⊆ [0, recReserved)`, strict pairwise disjointness, exact `62,914,560 B` Qwen4 FP32 footprint, and zero temporary SSM allocation (`0 sorry`, `0` custom axioms).
- **Fail-Closed & Red-Team Unit Tests**: `q4recp01_direct_d2h_bit_exact_and_fail_closed_843` verifies bit-exact equality vs legacy framing (`ring` empty & non-empty), `capacity() == len()`, overflow guards, and injected mid-transfer D2H failures at layers `0`, `15`, and `29`.
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `bench_park_direct_d2h_843` (`4K` NVFP4 + DF2 + `ExactFp32`) → **`ERROR SUMMARY: 0 errors`**.
- **60 MiB Temporary Allocation Disappearance**: Verified via `LD_PRELOAD` `malloc`/`calloc` tracer on `bench_alternating_park_direct_d2h_843` (`pairs=5, rounds=1`, `20` Arm-A `LegacyTempCopy` parks + `22` Arm-B `DirectUninit` parks): **`exact_62914560B_allocs = 20`** (100% from Arm A's 20 legacy parks, **`0`** from Arm B's 22 direct parks; `rec_77MB_allocs = 46`).
