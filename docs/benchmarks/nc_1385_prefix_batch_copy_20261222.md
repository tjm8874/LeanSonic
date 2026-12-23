# Issue `#1385` Dual-GPU A/B/C Benchmark Receipt: NemoChonk Prefix-Snapshot Pinned Batch Copy (`cuMemcpyBatchAsync_v2`)

- **Date**: `2026-12-22`
- **Issue**: `#1385` (`NemoChonk` branch-resume GDP prefix snapshot Restore / Re-Save: 66× sync copies → 1× reusable pinned-host slot + 1× `cuMemcpyBatchAsync(_v2)`)
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, full On-VRAM resident, `48.48 GiB` weights)
  - `NVIDIA RTX PRO 4500 Blackwell` (`32 GB`, `sm_120`, Clock-LFU offload `291/512` slots/layer + `ExactRouterLookahead` + `cpu_cold=12t/avx512`)
  - CUDA Driver `595.112.07` (exposes both `cuMemcpyBatchAsync_v2` and `cuMemcpyBatchAsync`)
- **Model & Runtime Config**:
  - `NemoChonk-Nano-95B-A7B-Preview` (`LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, `max_ctx=8192`)
  - 66 prefix-state GPU regions (`32 × 786,432 B` GDP recurrent state + `32 × 202,752 B` GDP conv state + `12,288 B` `last_h_raw_f32` + `6,144 B` `last_h_norm_bf16` = **`31,672,320 B` = `30.205 MiB`**, `+0 B` VRAM)
- **Protocol**: Interleaved `A-B-B-A` (`N=6` pairs per comparison: `A_vs_B`, `B_vs_C`, `A_vs_C`), separate profiling pass (`record_gpu_events=true`, zero `cuEventCreate`/`cuEventDestroy_v2` on hot path during ABBA timing).

## 1. Three-Arm Architecture & Selection Result

| Arm | Env (`LEANSONIC_NC_PREFIX_COPY_MODE`) | Host Buffer | Per-Direction CUDA Submissions | Default Decision |
|---|---|---|---|---|
| **Arm A (`LegacySync`)** | `legacy` / `a` | 66× fresh pageable `Vec<u8>` (`30.2 MiB` malloc/free per save) | 66× sync D2H / 66× fenced H2D | Baseline (also fail-closed fallback if pin fails) |
| **Arm B (`PinnedAsync`)** | `pinned` / `b` | 1× reusable `PinnedHostBuf` (`31,672,320 B`, `+0 B` VRAM) | 66× `cuMemcpy*Async_v2` + 1× `sync_compute` | Automatic runtime fallback on CUDA Driver `< 12.8` |
| **Arm C (`PinnedBatch`)** | `auto` / `batch` / `c` | 1× reusable `PinnedHostBuf` (`31,672,320 B`, `+0 B` VRAM) | **1× `cuMemcpyBatchAsync_v2`** (or `_v1`) + 1× `sync_compute` | **Adopted Default (`48/48` wins over Arm B across both GPUs)** |

- **First-pin one-time allocation latency**: `5.740 ms` (`RTX PRO 5000`), `5.381 ms` (`RTX PRO 4500`); **`+0 B` VRAM** (`0 B` delta after `1,000` consecutive roundtrips).

## 2. RTX PRO 5000 72 GB Blackwell (Full On-VRAM Resident, `N=6` ABBA)

| Scenario | Comparison | Restore+Re-Save IO (ms) | IO Delta (Wins) | Restore (ms) | Delta Prefill (ms) | Re-Save (ms) | TTFT (ms) | TTFT Delta (Wins) | Decode `tok/s` | `p95` ITL (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`main_4096+64_mtp_on`** | A → B | `6.11 → 2.30` | **`-62.4%` (`6/6`)** | `2.73 → 1.16` | `36.20 → 36.16` | `3.36 → 1.13` | `42.31 → 38.45` | **`-9.12%` (`6/6`)** | `188.8 → 188.9` | `9.95 → 9.95` |
| **`main_4096+64_mtp_on`** | B → C | `2.30 → 2.25` | **`-1.9%` (`6/6`)** | `1.16 → 1.12` | `36.17 → 36.16` | `1.13 → 1.13` | `38.47 → 38.41` | `-0.16%` (`6/6`) | `188.8 → 188.8` | `9.95 → 9.96` |
| **`main_4096+64_mtp_on`** | **A → C** | **`6.16 → 2.25`** | **`-63.4%` (`6/6`)** | **`2.75 → 1.12`** | `36.16 → 36.18` | **`3.41 → 1.13`** | **`42.32 → 38.44`** | **`-9.18%` (`6/6`)** | `188.8 → 188.8` | `9.96 → 9.95` |
| **`ctrl_4096+64_mtp_off`** | A → B | `6.11 → 2.30` | **`-62.3%` (`6/6`)** | `2.73 → 1.17` | `35.96 → 35.96` | `3.37 → 1.13` | `42.07 → 38.26` | **`-9.04%` (`6/6`)** | `238.0 → 238.0` | `4.50 → 4.50` |
| **`ctrl_4096+64_mtp_off`** | B → C | `2.30 → 2.25` | **`-2.1%` (`6/6`)** | `1.17 → 1.12` | `35.95 → 35.94` | `1.13 → 1.13` | `38.26 → 38.19` | `-0.16%` (`5/6`) | `238.0 → 237.9` | `4.50 → 4.50` |
| **`ctrl_4096+64_mtp_off`** | **A → C** | **`6.11 → 2.25`** | **`-63.1%` (`6/6`)** | **`2.71 → 1.12`** | `35.93 → 35.95` | **`3.40 → 1.13`** | **`42.05 → 38.20`** | **`-9.14%` (`6/6`)** | `238.0 → 238.0` | `4.50 → 4.50` |
| **`branch_4096+16_mtp_on`** | **A → C** | **`6.12 → 2.25`** | **`-63.2%` (`6/6`)** | **`2.72 → 1.12`** | `29.21 → 29.22` | **`3.39 → 1.13`** | **`35.33 → 31.47`** | **`-10.92%` (`6/6`)** | `208.5 → 208.7` | `9.92 → 9.93` |
| **`branch_4096+16_mtp_on`** | B → C | `2.30 → 2.26` | **`-1.9%` (`6/6`)** | `1.17 → 1.12` | `29.24 → 29.24` | `1.13 → 1.13` | `31.54 → 31.49` | `-0.15%` (`4/6`) | `222.7 → 241.8` | `9.92 → 9.91` |
| **`branch_4096+1_mtp_on`** | **A → C** | **`6.12 → 2.25`** | **`-63.2%` (`6/6`)** | **`2.71 → 1.12`** | `10.54 → 10.54` | **`3.40 → 1.13`** | **`16.66 → 12.80`** | **`-23.20%` (`6/6`)** | `302.8 → 302.9` | `9.89 → 9.85` |
| **`branch_4096+1_mtp_on`** | B → C | `2.30 → 2.25` | **`-2.0%` (`6/6`)** | `1.17 → 1.12` | `10.53 → 10.55` | `1.13 → 1.13` | `12.83 → 12.80` | `-0.24%` (`4/6`) | `302.7 → 302.6` | `9.89 → 9.90` |

## 3. RTX PRO 4500 32 GB Blackwell (Clock-LFU Offload, `N=6` ABBA)

| Scenario | Comparison | Restore+Re-Save IO (ms) | IO Delta (Wins) | Restore (ms) | Delta Prefill (ms) | Re-Save (ms) | TTFT (ms) | TTFT Delta (Wins) | Decode `tok/s` | `p95` ITL (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`main_4096+64_mtp_on`** | A → B | `6.10 → 2.30` | **`-62.4%` (`6/6`)** | `2.75 → 1.17` | `205.88 → 205.85` | `3.34 → 1.13` | `211.95 → 208.14` | `-1.80%` (`6/6`, `-3.81 ms`) | `215.9 → 215.8` | `11.56 → 11.55` |
| **`main_4096+64_mtp_on`** | B → C | `2.30 → 2.27` | **`-1.2%` (`6/6`)** | `1.17 → 1.13` | `205.90 → 205.93` | `1.13 → 1.14` | `208.19 → 208.20` | `0.00%` (`3/6`) | `215.8 → 215.8` | `11.57 → 11.56` |
| **`main_4096+64_mtp_on`** | **A → C** | **`6.07 → 2.27`** | **`-62.7%` (`6/6`)** | **`2.75 → 1.13`** | `205.89 → 205.90` | **`3.33 → 1.14`** | **`211.99 → 208.17`** | **`-1.80%` (`5/6`, `-3.82 ms`)** | `215.8 → 215.8` | `11.57 → 11.56` |
| **`ctrl_4096+64_mtp_off`** | **A → C** | **`6.09 → 2.27`** | **`-62.8%` (`6/6`)** | **`2.76 → 1.13`** | `202.25 → 202.39` | **`3.33 → 1.14`** | **`208.34 → 204.66`** | `-1.77%` (`6/6`, `-3.68 ms`) | `175.2 → 175.1` | `6.12 → 6.11` |
| **`ctrl_4096+64_mtp_off`** | B → C | `2.30 → 2.27` | **`-1.2%` (`6/6`)** | `1.17 → 1.13` | `202.50 → 202.33` | `1.13 → 1.14` | `204.79 → 204.60` | `-0.10%` (`4/6`) | `175.2 → 175.3` | `6.11 → 6.11` |
| **`branch_4096+16_mtp_on`** | **A → C** | **`6.11 → 2.27`** | **`-62.8%` (`6/6`)** | **`2.77 → 1.13`** | `62.95 → 63.30` | **`3.34 → 1.14`** | **`69.06 → 65.57`** | **`-5.05%` (`6/6`, `-3.49 ms`)** | `235.9 → 226.2` | `17.76 → 17.82` |
| **`branch_4096+16_mtp_on`** | B → C | `2.30 → 2.27` | **`-1.2%` (`6/6`)** | `1.17 → 1.13` | `63.73 → 63.22` | `1.13 → 1.14` | `66.02 → 65.49` | `-0.80%` (`2/6`) | `211.8 → 213.5` | `17.76 → 17.79` |
| **`branch_4096+1_mtp_on`** | **A → C** | **`6.04 → 2.26`** | **`-62.7%` (`6/6`)** | **`2.70 → 1.13`** | `11.47 → 11.47` | **`3.34 → 1.13`** | **`17.50 → 13.73`** | **`-21.57%` (`6/6`, `-3.77 ms`)** | `267.0 → 266.8` | `11.63 → 11.65` |
| **`branch_4096+1_mtp_on`** | B → C | `2.29 → 2.25` | **`-1.7%` (`6/6`)** | `1.17 → 1.13` | `11.45 → 11.46` | `1.13 → 1.13` | `13.74 → 13.71` | `-0.23%` (`5/6`) | `266.9 → 267.0` | `11.64 → 11.64` |

> **Offload TTFT note**: On `RTX PRO 4500 32 GB`, Arm C achieves the exact same absolute `-3.80 ms` IO reduction (`6.07 → 2.27 ms`, `-62.7%`) as on `RTX PRO 5000`; because 64-token offloaded delta prefill streams cold MoE experts (`~205.9 ms` vs `36.2 ms` resident), the relative TTFT improvement is `-1.80%` (`5/6`) at `4096+64`, rising to **`-5.05%` (`6/6`)** at `4096+16` and **`-21.57%` (`6/6`)** at `4096+1`.

## 4. Stage Telemetry Breakdown (Separate Profiled Pass)

| GPU | Arm | Restore CPU Issue | Restore Stream Wait | Restore GPU Event DMA | Re-Save CPU Issue | Re-Save Stream Wait | Re-Save GPU Event DMA | Effective PCIe BW |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **PRO 5000** | Arm B (`PinnedAsync`) | `75.5 µs` | `1,082.9 µs` | `1,157.5 µs` | `73.4 µs` | `1,061.0 µs` | `1,127.8 µs` | `~27.7 GB/s` |
| **PRO 5000** | **Arm C (`PinnedBatch`)** | **`18.5 µs` (`4.1×` faster)** | `1,105.9 µs` | `1,122.1 µs` | **`18.0 µs` (`4.1×` faster)** | `1,122.3 µs` | `1,132.1 µs` | **`~28.1 GB/s`** |
| **PRO 4500** | Arm B (`PinnedAsync`) | `74.0 µs` | `1,084.1 µs` | `1,158.2 µs` | `70.1 µs` | `1,057.9 µs` | `1,120.9 µs` | `~27.8 GB/s` |
| **PRO 4500** | **Arm C (`PinnedBatch`)** | **`20.0 µs` (`3.7×` faster)** | `1,105.9 µs` | `1,123.9 µs` | **`18.9 µs` (`3.7×` faster)** | `1,122.0 µs` | `1,132.4 µs` | **`~28.1 GB/s`** |

## 5. Correctness, Formal Proof & 3-Tool `compute-sanitizer` Evidence

- **Lean 4 Formal SSOT (`ServingHardening1275_1276.lean` + `Emit.lean`)**:
  - 66-region layout constants (`NC_PREFIX_REGION_COUNT_1385_SSOT = 66`, `NC_PREFIX_TOTAL_BYTES_1385_SSOT = 31,672,320`), 3 `LowRustIR` functions (`nc_prefix_region_offset_1385_ir`, `nc_prefix_region_len_1385_ir`, `nc_prefix_batch_eligible_1385_ir`), and 8 new Lean 4 theorems proving exact total size, contiguity, pairwise disjointness, in-bounds/non-emptiness, 64-byte alignment, and IR faithfulness (`9,689` total Lean 4 theorems across `143` modules, `0 sorry`, `0` custom axioms).
- **66-Region & `0-ULP` Parity**:
  - `test_1385_prefix_pinned_and_batch_copy_gpu_exact`: `1,000` consecutive Arm C batch roundtrips (`63.3 GB` moved in `2.56 s`), **`7,918,080` u32 words 100% BIT-EXACT**, **`VRAM delta = 0 B`**.
  - All 4 scenarios on both GPUs: **66-region live GPU readback 100% BIT-EXACT (`0` bytes diff)** after restore; **100% `0-ULP` logits parity** on `RTX PRO 5000` resident `forward_token` (all 4 scenarios) and `4096+64` macro prefill (`MTP on/off`); identical argmax token on `RTX PRO 4500` Clock-LFU offload.
- **3-Tool `compute-sanitizer` (`test_1385_prefix_pinned_and_batch_copy_gpu_exact`)**:
  - `memcheck --padding 65536`: **`ERROR SUMMARY: 0 errors`**
  - `racecheck`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**
  - `synccheck`: **`ERROR SUMMARY: 0 errors`**
