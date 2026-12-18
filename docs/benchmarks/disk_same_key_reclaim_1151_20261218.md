# NVMe Same-Key Same-Size Overwrite Pre-Eviction Reclaim (`#1151`)

- **Date**: `2026-12-18`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM) + local `ext4` NVMe
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec, 1 slot, same loop, `Auto`, `RAM = 256 MiB`, `disk = Value`, `dec = None`)
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs after warmup, fresh store per trial, page cache warm & cold separated).
  - `X = x_base` (`65,536`, `s = 1,451,151,576 B`), `Y = y_base` (`65,536`, `s = 1,451,151,576 B`), `D = 3 GiB = 3,221,225,472 B` (`2s = 2,902,303,152 B <= D < 3s = 4,353,454,728 B`), `T = X + [60100]*128` (`65,664`), `Y_q = Y + [60200]*128`.
  - Initial state: `disk = [X, old_Y]` (`X` older, both `reuse_count = 0`), `GPU = fresh Y` (`ev_ckpts = []`).
  - `A`: Current order (`evict_lru_for_write` runs first, evicting older unrelated `X`, then removes `old_Y`, leaving only `new_Y`).
  - `B`: Lean 4 SSOT `#1151` pre-eviction same-key same-size reclaim (`can_reclaim_same_key_overwrite_1151_ir`): verifies idle (`open_read = queued_write = pending_unlinks = 0`), identical `(model, quant, adapter, loop, key, tokens, total_bytes)` and pure-prefill provenance, preserves `old_Y.reuse_count`, physically removes `old_Y` via `#1119` classified unlink, re-checks `#1022` capacity before proceeding (aborting without evicting `X` on unlink failure), writes & SHA-256-verifies `new_Y` cleanly, leaving `X` intact on NVMe.
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits across all `32/32` positions & `32/32` greedy token IDs vs cold solo across primary warm/cold, `Y+128` revisit, and all GPU controls.
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskSameKeyReclaim1151.lean` (`6` Lean 4 theorems + `can_reclaim_same_key_overwrite_1151_ir`, `0 sorry`, `0` custom axioms, `0` modularity warnings, verified by `leanchecker` & `con-ron --verified`).

## 1. Real `RTX PRO 5000 72 GB` + Local `ext4` NVMe `N = 12` ABBA & Control Results

| Scenario | Reuse `A -> B` | Prefill Rows | TTFT Median `A -> B` | TTFT `p95` `A -> B` | Delta (Wins) | Decode `A -> B` (tok/s) | Peak VRAM `A -> B` | Phases (B) / Accounting | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`primary_warm` (`D = 3 GiB`)** | `0 -> 65,536` | `65,664 -> 128` | `4,969.41 -> 2,348.19 ms` | `5,667.67 -> 3,842.43 ms` | **`-52.75%` (`2.12×`, `12/12`)** | `185.8 -> 186.1` (`+0.15%`) | **`29,279 -> 29,279 MiB (+0)`** | `w=1,842.6`, `r=375.3`, `sha=12.1`, `h2d=101.5`, `pf=21.3 ms` (A `pf=2,714.9 ms`); `pool+spare=0 B`, `RSS=20,322 MiB` (`HWM 24,650`), `file=2,902,303,328 B`, `acct=2,902,303,152 B`, `pend=0` | PASS |
| **`primary_cold` (`D = 3 GiB`, page cache dropped)** | `0 -> 65,536` | `65,664 -> 128` | `5,023.41 -> 2,740.36 ms` | `8,680.28 -> 3,897.98 ms` | **`-45.45%` (`1.83×`, `11/12`)** | `185.8 -> 186.0` (`+0.10%`) | **`29,279 -> 29,279 MiB (+0)`** | `w=2,242.6`, `r=371.1`, `sha=11.2`, `h2d=94.7`, `pf=21.4 ms` (A `pf=2,722.0 ms`); `pend=0` | PASS |
| **`ctrl_d_eq_3s` (`D = 3s`, `#1151` off)** | `65,536 -> 65,536` | `128 -> 128` | `2,804.38 -> 2,785.46 ms` | `4,132.63 -> 3,533.28 ms` | **`-0.67%` med / `-14.50%` p95** | `186.5 -> 186.5` (`+0.00%`) | **`+0 MiB`** | `same_key_reclaims_1151 = 0`, zero overhead when 3 snapshots fit | PASS |

## 2. Boundary & Fault-Injection Controls (All PASS, `100% 0-ULP`)

- **`Y + 128` revisit (separate trial)**: Restores `new_Y` (`65,536` reused, `128` prefill rows, `100% 0-ULP`) proving `new_Y` was fully written and SHA-256-verified.
- **Exact boundaries `D = 2s`, `D = 3s - 1`, `DiskEvictionMode::Lru`**: All trigger `#1151` cleanly with `0` evictions of `X` and `100% 0-ULP`.
- **Unlink-failure fault control (GPU & CPU)**: Physical unlink failure aborts write (`same_key_unlink_aborts_1151 = 1`) WITHOUT evicting `X` (`evictions = 0`), queues `1` `#1106` tombstone with zero phantom free space, preserves `X` for `T` (`100% 0-ULP`), and reclaims `s` strictly once upon retry (`0` double-reclaim).
- **CPU unit controls (`red_green_1151_same_key_reclaim_and_all_controls`)**: Same-key/different-tokens, different `loop_passes`, `Y.reuse_count = 3` inheritance, `ENOSPC`/short-write abort publishing `0` unverified `new_Y` while keeping `X` intact, and both `Value` & `LRU` eviction modes.

## 3. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 LEANSONIC_QWEN4_PREFILL_MAX_B=18432 \
  Q4_1151_ROUNDS=12 Q4_1151_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_disk_same_key_reclaim_1151_abba -- --ignored --nocapture
```
