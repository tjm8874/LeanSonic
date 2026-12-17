# Tight-Budget NVMe Disk-Tier Pop-Before-Park Swap (`#1097`)

- **Date**: `2026-12-17`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM) + local `ext4` NVMe SSD
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec)
- **Exact Snapshot Footprint**: `X = Y = 1,451,151,576 B` (`~1.351 GiB`, verified byte-for-byte identical to `exact_stream_park_bytes` with `0 B` extra VRAM & `0` D2H), `X + Y = 2,902,303,152 B` > `2 GiB = 2,147,483,648 B` by `754,819,504 B`.
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs, warmup excluded, setup excluded from TTFT timing), `A = legacy evict-Y-first` (`disk_pop_before_park_1097_enabled = false`), `B = Lean 4 SSOT tight-budget Pop-Before-Park` (`should_disk_pop_before_park_1097_ir`, `host_ram_admits_disk_preread_1097_ir`).
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits & `32/32` greedy tokens vs cold solo across all `X`, `Y`, `X+16`, and `Z` prompts in every scenario and boundary test.
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536` on `primary_2gib_warm`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskPopBeforePark1097.lean` (`5` Lean 4 theorems + `should_disk_pop_before_park_1097_ir` & `host_ram_admits_disk_preread_1097_ir`, `0 sorry`, `0` custom axioms).

## 1. Real `RTX PRO 5000 72 GB` + Local `ext4` NVMe `N = 12` ABBA Results

| Scenario | Budget | Reuse `A -> B` | Prefill Rows | `X` TTFT `A -> B` (ms) | Delta (Wins) | 2-Turn `X+128 -> Y+128` (ms) | Phase Breakdown (ms) | Peak VRAM `A -> B` | Peak RSS HWM | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`primary_2gib_warm`** | `2 GiB` | `0 -> 65,536` | `65,664 -> 128` | `3,476.02 -> 1,371.24` | **`-60.6%` (`12/12`)** | `4,072.27 -> 1,962.28` (**`-51.8%`**) | `read=441.6 / sha=11.3 / evictY=750.2 / h2d=72.7` | **`29,379 -> 29,379 MiB (+0)`** | `25,931 MiB` (`-1 MiB` vs `16 GiB`) | PASS |
| **`primary_2gib_cold`** (page cache dropped) | `2 GiB` | `0 -> 65,536` | `65,664 -> 128` | `5,190.58 -> 2,849.74` | **`-45.1%` (`12/12`)** | — | `read=380.7 / sha=10.8 / evictY=2,284.2 / h2d=72.5` | **`29,379 -> 29,379 MiB (+0)`** | `<= +64 MiB` | PASS |
| **`ctrl_16gib_warm`** (generous budget) | `16 GiB` | `65,536 -> 65,536` | `128 -> 128` | `1,298.63 -> 1,305.49` | `+0.5%` (`<= +2%`) | — | `hits: 0 -> 0` (bypassed) | **`+0 MiB`** | `25,932 MiB` | PASS |
| **`concurrent`** (`slot 1` decode ITL p95) | `2 GiB` | — | — | `5.13 -> 5.12 ms` | **`-0.1%` (`<= +2%`)** | — | FG decode unaffected | **`+0 MiB`** | — | PASS |

## 2. Real-GPU Boundary & Fault-Injection Matrix (`7/7` PASS, `100% 0-ULP`)

| Case | Condition | Expected Behavior | Observed Result |
| :--- | :--- | :--- | :--- |
| `boundary_exact_fit` | `D == x + y` (`2,902,303,152 B`) | Bypass tight-swap (`0` hits), legacy keeps `X` | PASS (`0` hits, `0-ULP`) |
| `boundary_1b_short` | `D == x + y - 1` (`2,902,303,151 B`) | Trigger tight-swap (`1` hit, `65,536` reuse, `0` evictions) | PASS (`1` hit, `65,536` reuse, `0-ULP`) |
| `boundary_y_oversized` | `y > D` (`D = x`) | Bypass tight-swap (`0` hits), `X` preserved | PASS (`0` hits, `X` intact, `0-ULP`) |
| `boundary_ineligible_1032` | `X + 16` (`#1032` ineligible) | Reject pre-read (`0` forbidden reads) | PASS (`0` forbidden reads, `0-ULP`) |
| `fault_corrupt_x` | 1-bit flip in parked `X` | `CorruptPurged`, `0` corrupt restores, `0` leaked reservations | PASS (`0` leaks, `0-ULP`) |
| `fault_unlink_refused` | Injected unlink `EACCES` | Stop `Y` write (`0` `Y` writes), `open_read = 0`, `total_disk = x <= D` | PASS (`0` `Y` writes, `0` leaks, `0-ULP`) |
| `boundary_mismatch_z` | Unrelated prompt `Z` | Reject pre-read (`0` forbidden reads) | PASS (`0` forbidden reads, `0-ULP`) |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 \
  Q4_1097_ROUNDS=12 Q4_1097_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_disk_pop_before_park_1097_abba -- --ignored --nocapture
```
