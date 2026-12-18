# NVMe Oversized Incoming Snapshot Parent Protection (`#1150`)

- **Date**: `2026-12-18`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM) + local `ext4` NVMe
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec, 1 slot, same loop, `Auto`, `RAM = 256 MiB`, `disk = Value`, `dec = None`)
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs after warmup, fresh store per trial, page cache warm & cold separated).
  - `X = x_base` (`65,536` pure-prefill tokens, `exact_stream_park_bytes(X) = 1,451,151,576 B`), `Y = X + [60000]*64` (`65,600` pure-prefill tokens, `exact_stream_park_bytes(Y) = 1,452,503,256 B`, `Δ = 1,351,680 B`), `T = X + [60100]*128` (`65,664` tokens), `D = 1,451,151,576 B` (`x <= D < y`).
  - `A`: Pre-`#1150` order (`#966` `drop_superseded` runs before checking `y <= D`, deleting `X` then rejecting `Y`).
  - `B`: Lean 4 SSOT `#1150` pre-`#966` total-budget guard (`can_proceed_disk_park_superseded_1150_ir`) preserving `X` on both RAM and disk with `0` D2H / `0` NVMe write / `0` unlink when `y > D` or exact size cannot be computed, while passing `y = D` and free-space shortages (`0 < y <= D`) unchanged.
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits across all `32/32` positions & `32/32` greedy token IDs vs cold solo across primary, `1 GiB`, and all 5 GPU controls.
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskOversizedParentGuard1150.lean` (`6` Lean 4 theorems + `can_proceed_disk_park_superseded_1150_ir`, `0 sorry`, `0` custom axioms, `0` modularity warnings, verified by `leanchecker` & `con-ron --verified`).

## 1. Real `RTX PRO 5000 72 GB` + Local `ext4` NVMe `N = 12` ABBA & Control Results

| Scenario | Reuse `A -> B` | Prefill Rows | TTFT Median `A -> B` | TTFT `p95` `A -> B` | Delta (Wins) | Decode `A -> B` (tok/s) | Peak VRAM `A -> B` | Phases (B) / Accounting | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`primary_warm` (`D = x = 1,451,151,576 B`)** | `0 -> 65,536` | `65,664 -> 128` | `2,729.65 -> 549.25 ms` | `2,750.64 -> 568.12 ms` | **`-79.88%` (`4.97×`, `12/12`)** | `186.2 -> 186.4` (`+0.11%`) | **`29,279 -> 29,279 MiB (+0)`** | `w=0.0`, `r=423.1`, `sha=12.0`, `h2d=92.7`, `pf=21.3 ms` (A `pf=2,716.5 ms`); `pool+spare=0 B`, `RSS=8,251 MiB` (`HWM 24,650`), `file=1,451,151,664 B`, `acct=1,451,151,576 B`, `pend=0` | PASS |
| **`primary_cold` (`D = x`, page cache dropped)** | `0 -> 65,536` | `65,664 -> 128` | `2,759.81 -> 567.91 ms` | `2,775.23 -> 591.05 ms` | **`-79.42%` (`4.86×`, `12/12`)** | `186.0 -> 186.2` (`+0.15%`) | **`29,279 -> 29,279 MiB (+0)`** | `w=0.0`, `r=441.8`, `sha=11.0`, `h2d=93.8`, `pf=21.4 ms` (A `pf=2,758.4 ms`); `pend=0` | PASS |
| **`1 GiB` Fixed (`X=32K 759.1 MB <= 1 GiB < Y=64K 1.45 GB`)** | `0 -> 32,768` | `32,896 -> 128` | `1,361.83 -> 300.04 ms` | — | **`-77.97%` (`4.54×`, `12/12`)** | — | **`+0 MiB`** | `X32k=759,091,416 B <= 1 GiB < Y64k=1,451,151,576 B` | PASS |
| **`ctrl_y_eq_d` (`D = y = 1,452,503,256 B`)** | `65,600 -> 65,600` | `128 -> 128` | — | `21.62 -> 21.59 ms` | **`-0.11%`** (p95) | `186.3 -> 186.3` (`+0.01%`) | **`+0 MiB`** | `disk_park_oversized_skipped_1150 = 0`, `Y` admitted & reused cleanly | PASS |

## 2. Boundary & Fault-Injection Controls (All PASS, `100% 0-ULP`)

- **`y - 1` / `y` / `y + 1` bytes**: `D = y - 1` rejects `Y` before `#966` and preserves `X`; `D = y` and `D = y + 1` pass `#1150` and admit `Y`.
- **Unrelated `Y` (`65,600` tok)**: `D = x < y` skips before `#966` (`disk_park_oversized_skipped_1150 = 1`), preserving `X` verbatim (`session_id`, SHA-256, file length, LRU, `reuse_count`, accounting).
- **`#1113` decoded `Y` control**: Caught by `#1113` (`park_skipped_decoded_1113 = 1`, `disk_park_oversized_skipped_1150 = 0`), zero interference.
- **Tail rewrite w/ and w/o shared checkpoint (`#966`)** & **unknown/zero size**: Verified in CPU unit tests (`red_green_1150_disk_oversized_parent_protection_and_boundaries`) — `y > D` preserves `X`, `y = D` preserves `#966` superseded drop.
- **Corrupted `X` file control**: Arm B preserves `X` on oversized `Y`, then bit-rot on `X` fails closed to cold prefill with `100% 0-ULP` parity.

## 3. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 LEANSONIC_QWEN4_PREFILL_MAX_B=18432 \
  Q4_1150_ROUNDS=12 Q4_1150_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_disk_oversized_parent_guard_1150_abba -- --ignored --nocapture
```
