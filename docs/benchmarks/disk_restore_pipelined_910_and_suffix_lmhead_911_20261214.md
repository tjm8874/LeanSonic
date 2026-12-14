# Verification Receipt: Pipelined Disk-Restore SHA-256 (`#910`) & Shared-Prefix Deferred Suffix LM Head (`#911`)

- **Date (UTC)**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`, local `ext4` NVMe)
- **Model & Drafter**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN) + `DFlash 2`
- **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1` -> **`ERROR SUMMARY: 0 errors`** on BOTH `#910` and `#911`

---

## 1. Issue `#910` — Pipelined 32 MiB Read + 3-Worker SHA-256 Disk Restore (`DirectSplitRead`)

### Summary of Changes
- Added `DiskRestorePipelineMode` (`PostRead4T` [Arm A], `ChunkedPostRead4T` [Arm C], `PipelinedRead1Sha3` [Arm B, **ADOPTED as default**]) in `crates/leansonic-core/src/nvme_prefix_cache.rs`.
- In `PipelinedRead1Sha3`, the reader thread sequentially `split_at_mut`s `kv_bytes` / `rec_bytes` into `32 MiB` (`staging_bytes`) slices, reads each chunk via `read_exact` (zero extra buffer copies, zero `unsafe`), and hands immutable slices + exclusive `64 B` footer slots through a bounded (`<= 6`) queue to `3` scoped SHA-NI workers sharing the existing `Sha256WorkerPermit` (plus a 4-way tail drain by the reader thread after footer/EOF verification).
- Proved `pipelined_disk_restore_unique_coverage_and_order_910` in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`.
- CPU unit test `pipelined_disk_restore_910_boundaries_corruption_short_read_and_zero_permit_leak` verified `boundary ±1 B`, empty KV/rec, short terminal chunk, 1-bit corruption, trailing byte, truncated read, and `0` permit leaks.

### Real Blackwell + Local `ext4` NVMe Interleaved `ABBA` (`6` rounds x `20` restores = `120` restores/arm)
- Setup: `Qwen4-35B-A3B NVFP4` `64K` (`65,536`) `FP16 KV`, `1.45 GB` (`44` chunks), alternating 2 conversations `+128` suffix, `256 MiB` RAM pool, `auto`, `SHA-NI`, `0-ULP` token parity verified on every turn.

| Comparison | OS Page Cache | TTFT Median (Base -> B) | TTFT p95 | CPU Wall (Base -> B) | Read -> SHA Tail | Queue Wait | CPU Ticks | ABBA Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (`PostRead4T`) vs B (`Pipelined`)** | Warm | **`466.06 -> 344.81 ms` (`-26.01%`)** | `-25.87%` | `350.60 -> 229.94 ms` (`-34.41%`) | `217.7 / 12.3 ms` (vs `139.3 ms`) | `0.00 ms` | `+3.23%` | **`6/6`** |
| **A (`PostRead4T`) vs B (`Pipelined`)** | Cold | **`651.57 -> 534.28 ms` (`-18.00%`)** | `-17.69%` | `536.65 -> 418.86 ms` (`-21.95%`) | `407.5 / 11.1 ms` (vs `139.5 ms`) | `0.00 ms` | `+3.61%` | **`6/6`** |
| **C (`Chunked4T`) vs B (`Pipelined`)** | Warm | **`468.53 -> 349.24 ms` (`-25.46%`)** | `-25.60%` | `352.76 -> 233.23 ms` (`-33.88%`) | `221.0 / 12.3 ms` (vs `139.5 ms`) | `0.00 ms` | `+3.33%` | **`6/6`** |
| **C (`Chunked4T`) vs B (`Pipelined`)** | Cold | **`652.54 -> 535.31 ms` (`-17.96%`)** | `-17.56%` | `537.30 -> 419.81 ms` (`-21.87%`) | `408.5 / 11.1 ms` (vs `139.5 ms`) | `0.00 ms` | `+3.45%` | **`6/6`** |

- **Verdict**: **ADOPTED** — clears every criterion by a wide margin (`warm -26.01% >= 10%`, `cold -18.00% >= 5%`, `B vs C -17.96%..-25.46% >= 3%`, `6/6` wins on all 4 arms, CPU ticks `+3.23%..+3.61% <= 10%`, `0 B` VRAM, `0-ULP`).

---

## 2. Issue `#911` — Deferred Batched Final-Row LM Head on Qwen4 Shared-Prefix Variable-Length Suffixes

### Summary of Changes
- Added lazy `256 KiB` (`32 * 2048 * 4 B`) `suffix_tail_buf_911` and `SuffixLmHeadAction` (`FullAll` [Arm A], `PerStepFinishing` [Arm B], `DeferredCollect` [Arm C, **ADOPTED as default**]) across `slot_masks_897.rs`, `multiseq.rs`, and `multiseq_verify.rs`.
- For greedy, unmasked, BF16-head shared-prefix suffix batches (`max_suffix > 1`, `>= 2` slots on every step), skips all `240` intermediate LM Head rows and `15` intermediate argmax D2H readbacks, saving each slot's final FP32 hidden row into `suffix_tail_buf_911` and projecting all `<= 32` non-empty tail rows in ONE batched `CertHead` (`<= 16`-row chunks) + ONE D2H readback.
- Proved `shared_suffix_final_row_unique_and_order_preserved_911` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`.

### Real Blackwell Interleaved `ABBA` (`6` rounds x `10` reps = `60` prefills/arm)
- Setup: `C=32`, `PFX_LEN=4096`, `RAGGED_SFX=16` (`len[s] = 1 + s % 16`), `INT8 KV`, `DFlash 2`, `C_full` broadcast fixed, uninstrumented full `prefill_slots_shared_prefix` with sync.
- Parity: `owner=3 / dst=0 / skipped slot` + full `C=32` `A == B == C == independent C=1 Solo` **`0-ULP`** + `16` follow-up decode steps **`0-ULP`**.

| Comparison | Prefill Median (X -> Y) | Delta | Prefill p95 | VRAM Delta | ABBA Wins |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline `272` rows) vs B (Per-step finishing)** | `469.923 -> 402.120 ms` | **`-14.43%`** | `-15.22%` | `0 B` | **`6/6`** |
| **A (Baseline `272` rows) vs C (Deferred `32` rows)** | **`483.766 -> 401.170 ms`** | **`-17.07%`** | **`-17.27%`** | **`0 B`** (`<= 256 KiB` lazy buf) | **`6/6`** |
| **B (Per-step) vs C (Deferred single batch)** | `414.584 -> 406.317 ms` | **`-1.99%`** | `-1.96%` | `0 B` | **`6/6`** |

- **Verdict**: **ADOPTED (Arm C)** — clears every criterion (`C vs A -17.07% >= 2%`, `C vs B -1.99% >= 1%`, `6/6` wins on all 3 pairs, p95 `-17.27%`, `<= 256 KiB` lazy buffer / `0 B` steady-state VRAM delta, `0-ULP`).
