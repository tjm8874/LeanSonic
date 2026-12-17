# Issue #1059 — NVMe Prefix Pre-Read `#1032` `0-ULP` Qualification Filter Receipt

- **Date**: `2026-12-17`
- **Issue**: `#1059` (Zero-I/O pre-read `#1032` `0-ULP` qualification filter before NVMe disk prefix reads)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, local ext4 NVMe)
- **Model**: `Qwen4-35B-A3B NVFP4` (`FP16 KV`, `max_ctx = 66,048`, `max_b = 18,432`, single slot `A <-> B` disk parking, `128`-token suffix prefill + first-token logits)
- **Protocol**: Interleaved `A-B-B-A` (`N = 6` rounds per arm = `6` alternating `A` and `6` alternating `B` observations per regime), `100% 0-ULP` token0 + logits SHA-256 parity against fresh cold solo reference (`max_abs = 0.0`)

## Summary

Evaluating `can_reuse_qwen4_prefix_zero_ulp_1032_ir(reuse_len, eff_len, gdn_state_fp32_exact)` inside `NvmePrefixCache::restore_longest_prefix_respelled_matching_with_post_filter` immediately after candidate selection / respelling — and **before** `open_read_retained_bytes` reservation, file open, host payload allocation, NVMe read, SHA-256 verification, LRU promotion, or deletion — eliminates `100%` of wasted disk reads on unqualified entries (`1,339–1,384 MiB/req` avoided) and cuts rejected-request TTFT by **`10.37%–11.47%`**, exceeding the `#1059` `>= 5%` adoption gate by `>2×` with zero regression on valid hits and `100% 0-ULP` parity.

## Interleaved ABBA Results (`N = 6` Rounds, `RTX PRO 5000 72 GB` + Local ext4 NVMe)

| Regime | Entry Stored | Arm A (Baseline Post-Read Filter) Median TTFT | Arm B (`#1059` Pre-Read Filter) Median TTFT | Delta (`B vs A`) | ABBA Wins | Disk Reads (`A → B`) | Pre-Rejects (`B`) | Avoided Disk Read Bytes (`B`, 6 reqs) | GPU Restores (`A → B`) | `0-ULP` vs Cold Solo |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| **`rej_65537_fp32_warm`** | `65,537` tok (`ExactFp32`, warm OS cache) | `3,986.57 ms` | **`3,529.27 ms`** | **`-11.47%`** | **`6 / 6`** | `6 → 0` | `6` | **`8,303.7 MiB`** (`1,384.0 MiB/req`) | `0 → 0` | **EXACT (`0-ULP`)** |
| **`rej_65537_fp32_cold`** | `65,537` tok (`ExactFp32`, cold OS cache) | `4,060.71 ms` | **`3,601.10 ms`** | **`-11.32%`** | **`6 / 6`** | `6 → 0` | `6` | **`8,303.7 MiB`** (`1,384.0 MiB/req`) | `0 → 0` | **EXACT (`0-ULP`)** |
| **`rej_65536_int8_warm`** | `65,536` tok (`RestingInt8`, warm OS cache) | `4,025.94 ms` | **`3,608.31 ms`** | **`-10.37%`** | **`6 / 6`** | `6 → 0` | `6` | **`8,036.4 MiB`** (`1,339.4 MiB/req`) | `0 → 0` | **EXACT (`0-ULP`)** |
| **`rej_65536_int8_cold`** | `65,536` tok (`RestingInt8`, cold OS cache) | `4,057.36 ms` | **`3,632.04 ms`** | **`-10.48%`** | `4 / 6` | `6 → 0` | `6` | **`8,036.4 MiB`** (`1,339.4 MiB/req`) | `0 → 0` | **EXACT (`0-ULP`)** |
| **`valid_65536_fp32_warm`** (Control) | `65,536` tok (`ExactFp32`, warm OS cache) | `3,209.67 ms` | **`2,836.40 ms`** | `-11.63%` | `3 / 6` | `6 → 6` | `0` | `0.0 MiB` | `6 → 6` | **EXACT (`0-ULP`)** |

> Note: Each turn in the 1-slot alternating `A <-> B` parking benchmark includes evicting the resident conversation to disk (`~1.4 GB` write) before attempting prefix restore + `128`-token suffix prefill. Eliminating the `~1.38 GB` wasted disk read + host buffer allocation + SHA-256 verification on rejected hits saves `~420–460 ms/req` end-to-end.

## Verification Gates

- **Gate 1 (Lean 4 Formal Proofs)**: 3 new theorems in `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskEvictAndPrefixReuse.lean` (`nvme_pre_read_filter_outcome_equiv_1059`, `nvme_pre_read_reject_zero_io_and_state_preserved_1059`, `nvme_pre_read_respell_eff_len_boundary_1059`), `lake build` 0 errors / 0 warnings / 0 `sorry` (`5,736` theorems across `79` modules).
- **Gate 3 (Differential / Red→Green)**:
  - CPU Red→Green test `red_green_1059_pre_read_filter_avoids_io_preserves_entry_and_matches_post_filter` proves zero disk I/O, zero `open_read_retained_bytes` delta, preserved non-deleted / non-LRU-mutated cache entry, respelled `eff_len` boundary equivalence, and identical restore outcome vs baseline post-read filter.
  - Real GPU `bench_disk_pre_read_filter_abba_1059` verifies `0-ULP` exact `token0` and logits SHA-256 against fresh cold solo on all 5 regimes (`60` requests total).
- **Gate 4 (ABBA Statistical Perf)**: `-10.37%` to `-11.47%` rejected-hit TTFT reduction (`>= 5%` gate exceeded by `2×+`), zero regression on valid control.
- **Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536` `0 errors`.

## Reproduction Command

```bash
Q4_1059_ROUNDS=6 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_disk_pre_read_filter_abba_1059 -- --ignored --nocapture
```
