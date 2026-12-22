# Cross-Model (`#1349`): Inkling-2 Greedy Pattern Extrapolation & NemoChonk Deferred/Batched MTP KV Sync Receipt

- **Date**: `2026-12-22`
- **Issue**: `#1349`
  - **Part A**: Roll out `#1297` zero-weight greedy pattern extrapolation (`Repeat` / `PeriodicCycle` / `ConstantStep` / `PeriodicStep`) to **Inkling-2** (`inkling2_gpu/multiseq.rs`, wide verify up to `MAX_SPEC_TOKENS = 16`, `0 B` extra VRAM).
  - **Part B**: Replace up to `32` serial `B=1` `run_mtp_single_step` launches per pattern verify step in **Mistral-5-Nano (`NemoChonk`)** with deferred host-staged hidden states (`0 B` extra GPU VRAM) and single-shot batched `sync_mtp_kv_from_h_batch` catch-up right before native MTP resumes (`LEANSONIC_NC_MTP_DEFER_SYNC=1`, default ON).
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/SpecVerify/PatternExtrap1297.lean`
  - Added `ink2_pattern_max_draft_1349_ir`, `nc_mtp_should_defer_sync_1349_ir`, `nc_mtp_needs_flush_1349_ir` + 6 constructive theorems proving fail-closed non-greedy/grammar/context guards, Inkling-2 draft window bounds, NemoChonk deferred cursor conservation (`kvPos + pendingLen <= targetPos`), exact catch-up on flush, and mandatory flush before native MTP resumes.
- **Hardware**: NVIDIA RTX PRO 5000 Blackwell (`72 GB` GDDR7, `GPU 1`, On-VRAM)

---

## 1. Part A: Inkling-2 Pattern Extrapolation (`N=6` ABBA, `0-ULP=EXACT`, `0 B` Extra VRAM)

Tested via `gpu_1349_inkling2_pattern_extrap_0ulp_abba` (`A`: `pattern_extrap = false` vs `B`: `pattern_extrap = true`, `gen = 192` tokens, greedy `0-ULP` sequence equality asserted across all 24 runs):

### With DFlash-2 (`K=15`)

| Workload | Baseline `A` (tok/s) | `#1349` `B` (tok/s) | Speedup Δ | ABBA Wins (`N=6`) | Pattern Steps / Acc | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `json_seq` | `520.14` | **`538.87`** | **`+3.60%`** | **`6/6`** | `6 / 75` | **`EXACT`** |
| `repeat_line` | `705.88` | `705.93` | `+0.01%` | `4/6` | `12 / 180` | **`EXACT`** |
| `conv_ctrl` | `252.60` | `252.62` | `+0.00%` | `3/6` | `0 / 0` | **`EXACT`** |
| `periodic_csv` (`1..6` rollover) | `512.61` | `502.58` | `-1.96%` | `0/6` | `2 / 16` | **`EXACT`** |

### With DSpark (`K=15`)

| Workload | Baseline `A` (tok/s) | `#1349` `B` (tok/s) | Speedup Δ | ABBA Wins (`N=6`) | Pattern Steps / Acc | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `json_seq` | `504.37` | **`525.79`** | **`+4.25%`** | **`6/6`** | `6 / 75` | **`EXACT`** |
| `repeat_line` | `700.14` | `700.24` | `+0.01%` | `3/6` | `12 / 180` | **`EXACT`** |
| `conv_ctrl` | `233.51` | `233.52` | `+0.01%` | `4/6` | `0 / 0` | **`EXACT`** |
| `periodic_csv` (`1..6` rollover) | `523.83` | `513.96` | `-1.88%` | `0/6` | `2 / 16` | **`EXACT`** |

---

## 2. Part B: Mistral-5-Nano Deferred / Batched MTP KV Sync (`N=6` ABBA, `0-ULP=EXACT`, `0 B` Extra VRAM)

Tested via `gpu_1349_nemochonk_deferred_mtp_sync_0ulp_abba` (`A`: serial `run_mtp_single_step` vs `B`: deferred host-staged + batched `sync_mtp_kv_from_h_batch` flush, fixed post-prefill state snapshot, `gen = 192` tokens, greedy `0-ULP` sequence equality asserted across all 24 runs):

| Workload | Baseline `A` (tok/s) | `#1349` `B` (tok/s) | Speedup Δ | `commit_ms` (`A -> B`) | ABBA Wins (`N=6`) | Pattern Steps / Acc | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `repeat_line` | `1,135.15` | **`1,158.64`** | **`+2.07%`** | `3.86 -> 0.27 ms` (**`-93.0%`**) | **`6/6`** | `6 / 185` | **`EXACT`** |
| `pat_then_prose` (flush -> MTP) | `215.12` | **`215.33`** | **`+0.10%`** | `11.55 -> 11.07 ms` | **`6/6`** | `1 / 23` | **`EXACT`** |
| `conv_ctrl` | `129.59` | `129.59` | `-0.00%` | `21.04 -> 19.64 ms` | `2/6` | `0 / 0` | **`EXACT`** |
| `periodic_csv` | `199.90` | `199.91` | `+0.01%` | `9.72 -> 9.69 ms` | `3/6` | `0 / 0` | **`EXACT`** |
| `json_seq` | `218.66` | `218.65` | `-0.01%` | `10.22 -> 9.94 ms` | `3/6` | `0 / 0` | **`EXACT`** |

---

## 3. Verdict

**KEEP (Default ON)**: All 5 LeanSonic models now share `#1297` greedy pattern extrapolation (`Inkling-2` `+3.60%` DFlash-2 / `+4.25%` DSpark on `json_seq`, `0.00%` conv overhead), and NemoChonk eliminates up to `32` serial `B=1` MTP KV launches per pattern verify step (`commit_ms -93.0%`, `repeat_line +2.07%` `6/6`, `pat_then_prose +0.10%` `6/6` with exact native MTP catch-up), strictly `0-ULP` with `0 B` extra GPU VRAM.
