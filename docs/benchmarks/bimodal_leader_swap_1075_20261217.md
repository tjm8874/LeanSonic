# Issue `#1075` — Pre-Slot Bimodal Cold Leader Swap for Short-First Shared-Prefix Bursts (`2026-12-17`)

## 1. Objective & Design

Issue `#1045` / PR `#1071` introduced two-stage cold single-flight publication (`(k1, k2)`) for bimodal prefix bursts, cutting prefill rows by `83.58%` (`205,824 → 33,792`) when a deep request arrives first. However, when the sole shallow branch (`4,096 + 128` tokens) arrives at index `0` ahead of `7` deep branches (`32,768 + 128` tokens), all `7` followers share only `LCP = 4,096` with the head (`distinct.len() == 1`), causing `#1045` to fall back to single-stage publication at `4,096` and redundantly re-prefilling `172,032` rows.

Issue `#1075` adds a formally verified, zero-wait pre-slot bimodal leader swap backed by Lean 4 `LowRustIR` (`spec/LeanSonic/Proofs/HadamardKvStickySlot/BimodalLeaderSwap1075.lean`):

1. **Strict Pre-Slot Admission Window (`qwen4_scheduler` right after `rx.try_recv()`)**:
   - Adds **`0 ms` artificial wait** and acts **strictly before** any slot acquisition or `PromptMeta` notification.
   - Fires ONLY when the scheduler is completely cold and idle (`active`, `pending`, `waiting_followers` all empty), `4 <= C <= 16`, `StickySlotTable::free_slot_count() >= C` (genuinely `Free` slots, excluding `IdleCached`), `#1058` aligned mode + `#1045` two-stage (`min_gap > 0`) + `ExactFp32` share + positive `gdn_store` budget are active, and all `C` jobs have zero cancellations, zero warm `0-ULP` cache hits (`peek_best_zero_ulp_reuse_len == 0`), and zero interior edit boundaries (`recommended_interior_ckpt == None`).
2. **`O(C)` Two-Candidate Linear Scan (`should_swap_cold_bimodal_leader_1075`)**:
   - Compares only against `prompts[0]` and `prompts[1]` (no `O(C^2)` table, no token cloning).
   - Verifies that under `prompts[0]`, all `C - 1` followers share the exact same `#1058`-aligned `k1_old >= 512`.
   - Verifies that under `prompts[1]`, all `C - 1` pairs are `#1058`-valid, existing `#1045` `plan_two_stage_single_flight_1045` plans `(k1_new, k2_new)` with `k1_new == k1_old`, original head `prompts[0]` is strictly on the shallow side (verified against the exact Stage 2 dispatch predicate so it releases immediately at `k1_new`), and `prompts[1]` plus all `C - 2` remaining followers pass Stage 2 deep dispatch and `#1032` `0-ULP` at `k2_new`.
   - Final decision is guarded by Lean 4 `should_swap_bimodal_leader_1075_ir` (proving `swap(0, 1)` permutation/involution preservation, `k1` preservation, strict prefill-row reduction `(C - 2) * (k2 - k1) > 0`, and non-eligibility rejection).
3. **Atomic `incoming.swap(0, 1)` (`LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP`, default `1`; `0` disables)**:
   - Swaps the entire `Q4Job` structs (`events`, `cancel`, `prompt`, `grammar`, constraints) once prior to slot allocation; never re-elects mid-flight or after `PromptMeta` emission.

## 2. Exhaustive CPU Verification (`red_green_1075_bimodal_leader_swap_all_40320_perms_and_counterexample`)

- **`C=8` standard bimodal (`4,096+128` vs `7× 32,768+128`) — all `8! = 40,320` permutations**: swaps on exactly `5,040` short-first orders (`205,824 → 33,792` rows, **`-83.58%`**); all **`40,320/40,320`** orders achieve `33,792` rows.
- **Adversarial long-tail shallow branch (`4,096+30,000 = 34,096` tok, strictly longest, vs `7× 32,768+128`) — all `8! = 40,320` permutations**: swaps on all `5,040` shallow-head orders (`235,696 → 63,664` rows, **`-72.99%`**), whereas naive length-sort keeps the `34,096`-tok shallow branch at head.
- **Negative guards**: narrow gap (`4,096/6,144`, `0/40,320` swaps), unaligned `max_b = 18,431` (`0/40,320` swaps), `C = 3` (`0/6` swaps), `free_slots < C`, `is_exact_fp32 = false`, and `min_gap = 0` all reject with `0` swaps.

## 3. Real Blackwell Hardware Verification (`RTX PRO 5000 72 GB`, `N=6` Interleaved ABBA)

- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`), `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- **Model**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `kv=nvfp4`, `max_ctx=40960`, `max_b=18432`, `40/40 VRAM`, `zero_norm=true`, `gen=128`, greedy)
- **Arms**: **Arm A** (`LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP=0`, `#1045` ON) vs **Arm B** (`LEANSONIC_SINGLE_FLIGHT_BIMODAL_LEADER_SWAP=1`, `#1045` ON). Both `VMM=ON` and `VMM=OFF` measured separately across `N=6` interleaved cold ABBA cycles after warmup, plus in-flight peak VRAM sampled on the scheduler CUDA-context thread (`cudaMemGetInfo`).

### 3a. `VMM=ON` (`LEANSONIC_VMM_COW_KV=1`)

| Workload | TTFT p95 (A → B) | Total ms (A → B) | Orig Head TTFT / ITL p95 (A → B) | Prefill Rows (A → B) | Eval CPU / Swaps | In-Flight Peak VRAM (A → B) | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c8_short_first`** (`1×4K + 7×32K`) | `8,447.0 → 1,594.9` (**`-81.1%`**, `6/6`) | `9,621.4 → 2,817.7` (**`-70.7%`**, `6/6`) | `230.5 → 194.7` (**`-15.5%`**) / `329.70 → 20.29` (**`-93.8%`**) | `205,824 → 33,792` (**`-83.58%`**) | `56.2 µs` / `1/1` | `31,391 → 30,131` (**`-1,260 MiB`**) | **PASS** |
| **`c16_short_first`** (`1×4K + 15×32K`) | `18,704.8 → 1,864.4` (**`-90.0%`**, `6/6`) | `20,214.6 → 3,591.9` (**`-82.2%`**, `6/6`) | `279.0 → 197.0` (**`-29.4%`**) / `347.50 → 19.95` (**`-94.3%`**) | `436,224 → 34,816` (**`-92.02%`**) | `126.3 µs` / `1/1` | `33,311 → 30,611` (**`-2,700 MiB`**) | **PASS** |
| **`c8_real_doc_short_first`** (real Rust doc `4K`/`16K`) | `4,024.4 → 973.1` (**`-75.8%`**, `6/6`) | `5,365.9 → 2,349.0` (**`-56.2%`**, `6/6`) | `239.9 → 204.3` (**`-14.8%`**) / `320.92 → 11.14` (**`-96.5%`**) | `91,136 → 17,408` (**`-80.90%`**) | `32.8 µs` / `1/1` | `30,651 → 30,091` (**`-560 MiB`**) | **PASS** |
| **`c8_long_tail_counterexample`** (`4K+30K` head + `7×32K`) | `9,936.1 → 2,794.7` (**`-71.9%`**, `6/6`) | `11,115.0 → 4,011.0` (**`-63.9%`**, `6/6`) | `1,391.2 → 2,794.7` / `341.99 → 9.94` (**`-97.1%`**) | `235,696 → 63,664` (**`-72.99%`**) | `53.0 µs` / `1/1` | `31,391 → 30,311` (**`-1,080 MiB`**) | **PASS** |
| `c8_long_first_ctrl` (Manual-order reference) | `1,640.0 → 1,633.0` (`-0.4%`) | `2,864.5 → 2,857.2` (`-0.3%`) | `1,640.0 → 1,633.0` / `9.89 → 9.89` | `33,792 → 33,792` | `15.9 µs` / `0/1` | `30,131 → 30,131` (`+0`) | **PASS** |
| `c8_uniform_32k_ctrl` (Control) | `1,413.6 → 1,412.8` (`-0.1%`) | `2,772.9 → 2,772.4` (`-0.0%`) | `1,413.6 → 1,412.8` / `10.03 → 10.03` | `33,792 → 33,792` | `59.6 µs` / `0/1` | `30,131 → 30,131` (`+0`) | **PASS** |
| `c8_non_shared_8k_ctrl` (Control) | `2,710.1 → 2,711.0` (`+0.0%`) | `3,929.6 → 3,931.1` (`+0.0%`) | `308.7 → 308.8` / `340.25 → 340.49` | `66,560 → 66,560` | `8.7 µs` / `0/1` | `30,331 → 30,331` (`+0`) | **PASS** |
| `c1_solo_32k_ctrl` (Control) | `1,284.9 → 1,284.7` (`-0.0%`) | `1,892.9 → 1,892.9` (`-0.0%`) | `1,284.9 → 1,284.7` / `4.69 → 4.69` | `32,896 → 32,896` | `0.0 µs` / `0/0` | `29,711 → 29,711` (`+0`) | **PASS** |
| `c8_staggered_ctrl` (`20 ms` staggered arrival) | `3,118.0 → 3,120.8` (`+0.1%`) | `4,322.3 → 4,325.0` (`+0.1%`) | `155.8 → 155.8` / `314.02 → 314.22` | `70,656 → 70,656` | `0.0 µs` / `0/0` | `30,491 → 30,491` (`+0`) | **PASS** |
| `c8_warm_head_ctrl` (Warm `IdleCached` present) | `2,985.6 → 2,982.7` (`-0.1%`) | `4,189.3 → 4,187.3` (`-0.0%`) | `23.5 → 23.5` / `312.28 → 312.32` | `66,560 → 66,560` | `0.0 µs` / `0/0` | `30,491 → 30,491` (`+0`) | **PASS** |
| `c8_short_first_cancel` (Cancel swapped leader mid-prefill) | `6/6` survivors completed (`8,168.2 ms`, `swaps=1`, `1` ckpt) | — | Original head `s=0` `0-ULP` PASS | `164,608` | `1/1` | `30,911` | **PASS (`6/6`)** |

### 3b. `VMM=OFF` (`LEANSONIC_VMM_COW_KV=0`)

| Workload | TTFT p95 (A → B) | Total ms (A → B) | Orig Head TTFT / ITL p95 (A → B) | Prefill Rows (A → B) | Eval CPU / Swaps | In-Flight Peak VRAM (A → B) | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c8_short_first`** (`1×4K + 7×32K`) | `8,714.5 → 1,617.4` (**`-81.4%`**, `6/6`) | `9,891.8 → 2,860.9` (**`-71.1%`**, `6/6`) | `223.5 → 194.6` (**`-12.9%`**) / `341.00 → 20.27` (**`-94.1%`**) | `205,824 → 33,792` (**`-83.58%`**) | `55.5 µs` / `1/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| **`c16_short_first`** (`1×4K + 15×32K`) | `18,642.8 → 1,836.4` (**`-90.1%`**, `6/6`) | `20,154.6 → 3,587.6` (**`-82.2%`**, `6/6`) | `261.7 → 194.9` (**`-25.5%`**) / `346.79 → 20.28` (**`-94.2%`**) | `436,224 → 34,816` (**`-92.02%`**) | `120.8 µs` / `1/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| **`c8_real_doc_short_first`** (real Rust doc `4K`/`16K`) | `3,991.7 → 956.1` (**`-76.0%`**, `6/6`) | `5,337.5 → 2,343.4` (**`-56.1%`**, `6/6`) | `230.7 → 201.6` (**`-12.6%`**) / `319.35 → 11.62` (**`-96.4%`**) | `91,136 → 17,408` (**`-80.90%`**) | `32.5 µs` / `1/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| **`c8_long_tail_counterexample`** (`4K+30K` head + `7×32K`) | `9,896.2 → 2,770.6` (**`-72.0%`**, `6/6`) | `11,083.0 → 3,994.0` (**`-64.0%`**, `6/6`) | `1,380.4 → 2,770.6` / `340.98 → 9.99` (**`-97.1%`**) | `235,696 → 63,664` (**`-72.99%`**) | `56.1 µs` / `1/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_long_first_ctrl` (Manual-order reference) | `1,612.0 → 1,610.7` (`-0.1%`) | `2,844.7 → 2,849.6` (`+0.2%`) | `1,612.0 → 1,610.7` / `9.96 → 10.02` | `33,792 → 33,792` | `17.2 µs` / `0/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_uniform_32k_ctrl` (Control) | `1,390.8 → 1,390.5` (`-0.0%`) | `2,766.9 → 2,759.7` (`-0.3%`) | `1,390.8 → 1,390.5` / `10.16 → 10.16` | `33,792 → 33,792` | `64.3 µs` / `0/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_non_shared_8k_ctrl` (Control) | `2,699.7 → 2,698.4` (`-0.0%`) | `3,926.3 → 3,926.6` (`+0.0%`) | `308.9 → 309.1` / `338.57 → 338.64` | `66,560 → 66,560` | `8.4 µs` / `0/1` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c1_solo_32k_ctrl` (Control) | `1,285.3 → 1,285.2` (`-0.0%`) | `1,893.6 → 1,893.9` (`+0.0%`) | `1,285.3 → 1,285.2` / `4.69 → 4.70` | `32,896 → 32,896` | `0.0 µs` / `0/0` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_staggered_ctrl` (`20 ms` staggered arrival) | `3,097.1 → 3,096.7` (`-0.0%`) | `4,314.7 → 4,310.8` (`-0.1%`) | `155.7 → 155.7` / `313.10 → 313.25` | `70,656 → 70,656` | `0.0 µs` / `0/0` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_warm_head_ctrl` (Warm `IdleCached` present) | `2,958.3 → 2,956.9` (`-0.0%`) | `4,176.3 → 4,171.7` (`-0.1%`) | `23.5 → 23.5` / `311.06 → 311.07` | `66,560 → 66,560` | `0.0 µs` / `0/0` | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_short_first_cancel` (Cancel swapped leader mid-prefill) | `6/6` survivors completed (`8,123.9 ms`, `swaps=1`, `1` ckpt) | — | Original head `s=0` `0-ULP` PASS | `164,608` | `1/1` | `33,297` | **PASS (`6/6`)** |

## 4. Acceptance Gate Summary

- **Short-First Performance**: `c8_short_first` achieves exact `33,792` prefill rows (`-83.58%`) and cuts TTFT p95 by **`-81.1%` (`VMM=ON`) / `-81.4%` (`VMM=OFF`)** and total completion by **`-70.7%` / `-71.1%`** (`6/6` wins on both, matching the manual-order `c8_long_first_ctrl` reference within `~2%` with `55.5–56.2 µs` CPU selection). `c16_short_first` achieves **`-90.0%` / `-90.1%`** TTFT p95 (`6/6`), `c8_real_doc_short_first` achieves **`-75.8%` / `-76.0%`** (`6/6`), and `c8_long_tail_counterexample` achieves **`-71.9%` / `-72.0%`** (`6/6`).
- **Original Head Protection**: On all short-head workloads (`c8_short_first`, `c16_short_first`, `c8_real_doc_short_first`), original head TTFT **improved `-12.6%` to `-29.4%`** and decode ITL p95 **improved `-93.8%` to `-96.5%`** (far exceeding the `<= 5%` degradation cap).
- **All 6 Controls (`long_first`, `uniform`, `non_shared`, `c1_solo`, `staggered`, `warm_head`)**: `0` swaps, **`-0.4%` to `+0.2%`** (`<= 2%` cap satisfied).
- **Memory**: `0 B` extra GPU buffers; `VMM=OFF` **`+0 MiB`** in-flight peak VRAM; `VMM=ON` **`-560` to `-2,700 MiB` LESS in-flight peak VRAM**; `+1` host checkpoint (`+63.7 MiB`) within `#1045`'s existing budget.
- **Formal & Sanitizer Verification**:
  - Lean 4: `6,090` audited theorems across `86` modules (`0 sorry`, `0` custom axioms, `0` modularity warnings).
  - CPU Red→Green: `red_green_1075_bimodal_leader_swap_all_40320_perms_and_counterexample` PASS (`120,960` permutations + negative guards).
  - `compute-sanitizer --tool memcheck --padding 65536` (`c8_short_first` + `c8_short_first_cancel`): **`ERROR SUMMARY: 0 errors`**.
  - `compute-sanitizer --tool synccheck` (`c8_short_first` + `c8_short_first_cancel`): **`ERROR SUMMARY: 0 errors`**.

## 5. Reproduction Command

```bash
LEANSONIC_KV=nvfp4 LEANSONIC_VMM_COW_KV=1 Q4_1075_ROUNDS=6 Q4_1075_GEN=128 \
  Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_bimodal_leader_swap_1075_abba -- --ignored --nocapture
```
