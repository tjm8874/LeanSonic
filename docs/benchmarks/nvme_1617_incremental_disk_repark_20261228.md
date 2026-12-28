# Issue `#1617` — Incremental Immutable-Prefix Block Skip (Zero-D2H / Zero-SHA-256) on Streamed Disk Re-Park

- **Date:** `2026-12-28`
- **Hardware:** `NVIDIA RTX PRO 5000 72 GB Blackwell` (`sm_120a`) + local NVMe storage
- **Lean 4 Formal Verification:** `spec/LeanSonic/Proofs/IncrementalDiskRepark1617.lean` (`12,359` theorems / `214` project modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Aeneas `11/11`, Critical Domain `100.0%` across all 4 axes)
- **Attribution:** Clean-room work-denominator insight inspired by `jesdga95/basalt#5183` (MIT License); zero external code copied.

## 1. Formal & Architectural Summary

1. **Lean 4 SSOT Policy (`spec/LeanSonic/Proofs/IncrementalDiskRepark1617.lean`)**:
   - Proves **Conservative Floor** (`inc_repark_conservative_floor_kv_1617`, `inc_repark_conservative_floor_qsa_1617`: `imm <= baseParked ∧ imm <= dirtyPrefix ∧ imm <= currentTokens ∧ imm % B = 0` so partial trailing blocks `P % B != 0` are never skipped), **Zero-Stale-Tail** (`inc_repark_zero_stale_tail_1617`: mutable `GDN`/`Conv`/`MTP`/ring tail is unconditionally re-transferred), **Fail-Closed Fallback** (`inc_repark_fallback_full_park_1617`: missing/corrupt base, cross-salt, dirty slot, KV mode mismatch, truncation `< B`, or `deltaDepth >= maxDeltaDepth (2)` forces `imm = 0`), and **Monotonic Work-Reduction Bound** (`inc_repark_work_reduction_1617`).
   - Emits `plan_incremental_repark_eligible_1617_ir`, `plan_incremental_repark_imm_kv_1617_ir`, `plan_incremental_repark_imm_qsa_1617_ir`, `plan_incremental_repark_rec_retransfer_1617_ir`, plus `INC_REPARK_QSA_BLOCK_TOKENS_1617_SSOT = 4`, `INC_REPARK_MAX_DELTA_DEPTH_1617_SSOT = 2`, and `INC_REPARK_DELTA_HEADER_BYTES_1617_SSOT = 48`.
2. **Shared Runtime (`sticky_slot.rs`, `nvme_prefix_cache.rs`, `blocks/gdn_qsa_moe/multiseq_park.rs`)**:
   - `ParkedSnapshotProvenance` tracks verified base snapshots per slot and invalidates on reset/truncation/eviction.
   - `stream_park_slot_to_disk_incremental_1617` skips GPU->Host `cuMemcpyDtoH_v2` DMA, CPU SHA-256 hashing, and NVMe writes over `[0..imm_kv)` (`Q4KVDT01` delta format + full mutable `Q4RECP01` tail), pins referenced bases against premature eviction/superseding, and stitches `0-ULP` byte-exact `Q4KVPK01` buffers on restore with fail-closed corruption rejection.

## 2. Physical `RTX PRO 5000 72 GB` `N = 6` Interleaved ABBA Results

Workload: exact `Qwen4-35B-A3B` 10-layer QSA `NVFP4` KV + scales + `idx_block_k` device buffers + unconditional `60 MiB` (`30` layers) `ExactFp32` GDN + `1 MiB` Conv/extra mutable recurrent tail streamed via real `cuMemcpyDtoH_v2` + SHA-256 + NVMe `StreamingDiskParkStore`:

| Scenario | Full Park Med (`ms`) | Incremental Park Med (`ms`) | Speedup / Delta | ABBA Wins | KV D2H DMA (`MiB`) | Total D2H + SHA-256 + Write (`MiB`) | `0-ULP` Restore Parity |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`64K → 66K` Partial Block (`65,539 → 67,584`, `B=16`, `imm=65,536`)** | `224.75 ms` | **`37.95 ms`** | **`5.92×` (`-83.1%`)** | **`6/6`** | `412.50 → 12.50` (**`-97.0%`**) | `473.50 → 73.50` (**`-84.5%`**) | **`0-ULP` Exact (`432,537,624 B` KV + `63,963,152 B` REC)** |
| **`256K → 260K` (`262,144 → 266,240`, `B=16`, `imm=262,144`)** | `774.96 ms` | **`44.23 ms`** | **`17.52×` (`-94.3%`)** | **`6/6`** | `1,625.00 → 25.00` (**`-98.5%`**) | `1,686.00 → 86.00` (**`-94.9%`**) | Verified (`Q4KVDT01` + full `Q4RECP01`) |

- **Raw `N = 6` interleaved timings (`ms`)**:
  - `64K → 66K` full: `[226.36, 226.30, 223.36, 225.14, 221.75, 224.36]` vs incremental: `[38.19, 37.67, 37.70, 38.42, 38.54, 36.81]`
  - `256K → 260K` full: `[776.81, 785.95, 771.58, 765.00, 780.88, 773.11]` vs incremental: `[44.25, 43.70, 42.11, 45.22, 44.70, 44.22]`
- **Memory & Safety**:
  - `+0 B` extra GPU VRAM.
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.
  - Fail-closed differential tests (`crates/leansonic-core/tests/incremental_disk_repark_1617.rs`): partial-block `P=131 -> 160` (`B=16`, `imm=128`) `0-ULP` exact, cross-salt rejection, truncation fallback, dirty-slot fallback, KV-mode mismatch fallback, `delta_depth >= 2` compaction fallback, and corrupted/deleted base fail-closed (`Ok(None)`).

## 3. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  cargo test --release -p leansonic-core --test incremental_disk_repark_1617 \
  gpu_abba_1617_real_d2h_64k_and_256k -- --ignored --nocapture
```
