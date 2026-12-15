# Verification Receipt: Concurrent Evict Write + SHA-256 (`#919`) & Uniform `forbid_thinking` Batched `CertHead` (`#920`)

- **Date (UTC)**: `2026-12-15`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`, local `ext4` NVMe)
- **Model & Drafter**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`, `ExactFp32` GDN) + `DFlash 2`
- **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1` -> **`ERROR SUMMARY: 0 errors`** on BOTH `#919` and `#920`

---

## 1. Issue `#919` — Concurrent NVMe Write + 1-Worker SHA-256 on Shared `32 MiB` Staging Buffer

### Summary of Changes
- Added `DiskEvictOverlapMode` (`SerialInline` [Arm A], `OverlapWriteSha` [Arm B, **ADOPTED as default**], `SerialWorkerSha` [Arm C control]) in `crates/leansonic-core/src/nvme_prefix_cache.rs`.
- Wraps `self.staging` in an `Arc<Vec<u8>>` during `evict_stream_bytes` (zero extra copies, zero `unsafe`) and spawns 1 persistent scoped SHA-256 worker ONLY when `ACTIVE_SHA256_VERIFY_WORKERS == 0` (restore priority via `Sha256WorkerPermit::try_acquire_if_idle`) and `total_chunks >= 2`.
- Worker drops its `Arc` clone BEFORE signalling completion; caller enforces `Arc::get_mut` (`strong_count == 1`) before every `read_chunk`.
- Proved `evict_overlap_exclusive_staging_and_order_919` in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`.
- CPU unit test `evict_overlap_write_sha_919_parity_boundaries_restore_priority_and_faults` verified `boundary ±1 B`, short terminal, `#910` cross-restore parity, restore-priority fallback, cancel `.tmp` cleanup, and zero permit leaks.

### Real Blackwell + Local `ext4` NVMe Interleaved `ABBA` (`C=4`, slots `0..2` real foreground + slot `3` evicting)

| Comparison | Condition | Eviction Wall Median (Base -> B) | Real Foreground ITL p95 | Write / SHA / Join Wait | CPU Ticks | RSS / VRAM | ABBA Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (`SerialInline`) vs B (`Overlap`)** | `64K` Unsaturated (`6x2=12`) | **`1,246.35 -> 732.25 ms` (`-41.25%`)** | **`1,365.22 -> 779.76 ms` (`-42.88%`)** | `629.1 / 544.4 / 14.3 ms` | `+2.91%` | `0.0 MiB` / `0 B` | **`6/6`** |
| **C (`SerialWorker`) vs B (`Overlap`)** | `64K` Continuous SLC-Sat (`6x2=12`) | **`2,333.27 -> 2,263.01 ms` (`-3.01%`)** | **`2,919.97 -> 2,886.92 ms` (`-1.13%`)** | `2,139.3 / 544.4 / 40.3 ms` | `-0.91%` | `0.0 MiB` / `0 B` | **`6/6`** |
| **A vs B / C vs B** | `16K` Unsaturated (under `memcheck`) | **`-35.98%` / `-34.66%`** | **`-22.68%` / `-20.18%`** | `join_wait 0.9–4.2 ms` | `+0.0% / +3.2%` | `0.0 MiB` / `0 B` | `1/1` (`0 errors`) |

- Parity: `0-ULP` foreground tokens + bit-exact footer & `#910` `PipelinedRead1Sha3` cross-restore match.
- **Verdict**: **ADOPTED (`OverlapWriteSha` default)** — clears every threshold (`-41.25% >= 15%`, foreground ITL p95 `-42.88% >= 10%`, `6/6` wins, CPU ticks `+2.91% <= 10%`, `0 B` VRAM, `0.0 MiB` RSS, `0` errors).

---

## 2. Issue `#920` — Uniform `forbid_thinking` Batched `CertHead` & Keyed Verify Graph

### Summary of Changes
- Added `BatchSlotMaskClass920::{UniformUnmasked, UniformForbidThink, HeterogeneousOrBitset}` in `crates/leansonic-core/src/qwen4_gpu/slot_masks_897.rs` and extended `Q4MsVerifySnap::verify_graphs` key to `(c, m_per, any_sparse, pfx_owner, pfx_len, graph_forbid_id)` with isolated `forbid_graph_failed` in `mod.rs` / `multiseq_verify.rs`.
- Proved `uniform_forbid_think_key_separation_and_exact_920` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` and added exhaustive `4^C` (`C=2..=6`) CPU classifier verification (`classify_batch_slot_masks_920_exhaustive_and_key_separation`).

### Real Blackwell Isolated 4-Arm (`A`, `B`, `C`, `D`) `ABBA` (`INT8 KV`, `DFlash 2 spec=7`, `512`-tok prompts, `256` gen, `6` rounds)
- Parity: Alternating `Unmasked -> AllForbid -> Mixed -> AllForbid -> Unmasked` + `A == B == C == D == independent C=1 Solo` **`0-ULP` PASS**; `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.

| Concurrency | Arm A (Baseline) | **Arm B (`B_head`, `0` graphs, `0 B` VRAM)** | Arm C (`C_graph`, `4` graphs) | Arm D (`D_both`, `4` graphs) |
| :---: | :---: | :---: | :---: | :---: |
| **`C = 4`** | `479.11 tok/s` (`19.74 ms` p95) | **`496.19 tok/s` (`+3.57%`, `6/6`, ITL `-3.67%`, `0 B`)** | `480.39 tok/s` (`+0.37%`, `6/6`) | `497.25 tok/s` (`+3.91%`, `6/6`, ITL `-4.20%`) |
| **`C = 16`** | `665.85 tok/s` (`42.77 ms` p95) | **`718.76 tok/s` (`+7.95%`, `6/6`, ITL `-7.44%`, `0 B`)** | `665.98 tok/s` (`+0.19%`, `6/6`) | `717.88 tok/s` (`+8.01%`, `6/6`, ITL `-7.55%`) |

- **Verdict**: **ADOPTED Arm B (`uniform_think_mode_920 = 1`, Batched `CertHead` only)** — per `#920`'s selection rule (*"prefer the winning single arm unless D beats it by >= 1%"*): `D` beats `B` by only `+0.34%` at `C=4` and `+0.06%` at `C=16` (`< 1%`), whereas **Arm B** delivers `95%–100%` of the gain (`+3.57%` `C=4` / `+7.95%` `C=16`, `6/6` wins on both, ITL p95 `-3.67%` / `-7.44%`) at **`0 B` extra VRAM**, **`0` extra CUDA Graph slots**, and **`0 ms` cold-capture latency**. Keyed graph support (`mode = 2/3`) remains cleanly verified and toggleable.
