# Issue `#1045` — Two-Stage Cold Single-Flight Publication for Bimodal LCP Groups (`2026-12-17`)

## 1. Objective & Design

When a cold admission burst contains a bimodal prefix group — e.g., `7` long requests sharing `P[0..32,768) + 128` unique tokens and `1` short request sharing `P[0..4,096) + 128` unique tokens — single-stage cold single-flight (`#829`/`#1058`) shrinks the leader's single publication boundary to the minimum (`k1 = 4,096`). That wakes all `7` followers at `4,096`, forcing the `6` long followers to redundantly re-prefill `6 × 28,800 = 172,800` tokens (`205,824` total prefill rows instead of `33,792`).

Issue `#1045` introduces a formally verified, bounded two-stage publication state machine backed by Lean 4 `LowRustIR` (`spec/LeanSonic/Proofs/HadamardKvStickySlot/TwoStageSingleFlight1045.lean`):

1. **Strict Bimodal Admission (`can_enable_two_stage_single_flight_1045_ir`)**:
   - Arms at most **1** extra `ExactFp32` publication point (`k2`) on a cold leader (`cursor == 0`) ONLY when same-round cold followers have **exactly 2** distinct `#1058`-aligned depths `512 <= k1 < k2 < leader_len`, at least `2` deep followers, gap `k2 - k1 >= 4,096` (`LEANSONIC_SINGLE_FLIGHT_TWO_STAGE_MIN_GAP`, default `4096`, `0` disables), and both `k1` (validated across all followers for safe fallback) and `k2` (validated across deep followers) pass `#1032` `0-ULP`.
2. **Immediate Stage 1 Release for Short Followers**:
   - When the leader reaches `k1`, it saves an `ExactFp32` checkpoint and publishes `[0..k1)` via `register_active_immutable_prefix`, immediately waking short followers with zero extra stall.
3. **Generation-Guarded Stage 2 Pre-Slot Wait (`should_keep_waiting_stage2_1045_ir`)**:
   - Deep followers hold **`0` reserved GPU slots** while waiting for Stage 2, keyed by monotonic `leader_gen` (immune to slot-ID reuse), armed `share_ckpt_pos_stage2 == Some(k2)`, exact token-ID match on `[0..k2)`, `!leader_cancelled`, `!stage2_done`, and `leader_cursor < k2 < lens`.
   - At `k2`, the leader saves `ExactFp32`, extends `active_immutable_prefix` to `[0..k2)`, and **unconditionally disarms Stage 2** (even on save failure) so deep followers wake immediately and never re-wait.
4. **Zero Extra GPU Buffers & Bounded Host Checkpoints**:
   - Adds `0 B` GPU buffers, at most `+1` host checkpoint per bimodal leader (`+63.7 MiB` within existing `gdn_store` budget), and **reduces peak VRAM by `480–2,520 MiB` under VMM CoW** by sharing the full `32K` KV pages across deep followers!

## 2. Real Blackwell Hardware Verification (`RTX PRO 5000 72 GB`, `N=6` Interleaved ABBA)

- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`), `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- **Model**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `kv=nvfp4`, `max_ctx=40960`, `max_b=18432`, `40/40 VRAM`, `zero_norm=true`, `gen=128`, greedy)
- **Arms**: **Arm A** (`min_gap=0`, single-stage `#829`+`#1058` baseline) vs **Arm B** (`min_gap=4096`, two-stage `#1045` default). Both `VMM=ON` and `VMM=OFF` measured separately across `N=6` interleaved cold ABBA cycles.

### 2a. `VMM=ON` (`LEANSONIC_VMM_COW_KV=1`)

| Workload | TTFT p95 (A → B) | Total ms (A → B) | Short TTFT / ITL p95 (A → B) | Prefill Rows (A → B) | VRAM MiB (A → B) | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c8_bimodal_long_first`** (`7×32K + 1×4K`) | `8,651.4 → 1,624.3` (**`-81.2%`**, `6/6`) | `9,827.0 → 2,848.0` (**`-71.0%`**, `6/6`) | `230.6 → 195.8` / `338.09 → 20.35` (**`-94.0%`**) | `205,824 → 33,792` (**`-83.58%`**) | `31,211 → 30,131` (**`-1,080`**) | **PASS** |
| **`c16_bimodal_long_first`** (`15×32K + 1×4K`) | `18,761.6 → 1,878.3` (**`-90.0%`**, `6/6`) | `20,271.8 → 3,605.5` (**`-82.2%`**, `6/6`) | `278.6 → 197.6` / `348.62 → 20.30` (**`-94.2%`**) | `436,224 → 34,816` (**`-92.02%`**) | `33,131 → 30,611` (**`-2,520`**) | **PASS** |
| **`c8_real_doc_bimodal`** (real Rust doc `4K`/`16K`) | `3,882.7 → 939.9` (**`-75.8%`**, `6/6`) | `5,164.5 → 2,246.9` (**`-56.5%`**, `6/6`) | `230.5 → 195.3` / `307.95 → 11.16` (**`-96.4%`**) | `91,136 → 17,408` (**`-80.90%`**) | `30,611 → 30,131` (**`-480`**) | **PASS** |
| `c8_bimodal_short_first` (Control) | `8,781.5 → 8,776.8` (`-0.1%`) | `9,957.7 → 9,952.8` (`-0.0%`) | `231.6 → 231.3` / `342.79 → 342.65` | `205,824 → 205,824` | `31,391 → 31,391` | **PASS** |
| `c8_uniform_32k` (Control) | `1,413.4 → 1,414.7` (`+0.1%`) | `2,770.4 → 2,771.6` (`+0.0%`) | — | `33,792 → 33,792` | `30,131 → 30,131` | **PASS** |
| `c8_non_shared_8k` (Control) | `2,712.3 → 2,709.0` (`-0.1%`) | `3,931.6 → 3,927.9` (`-0.1%`) | — | `66,560 → 66,560` | `30,331 → 30,331` | **PASS** |
| `c1_solo_32k` (Control) | `1,285.3 → 1,285.7` (`+0.0%`) | `1,892.5 → 1,892.7` (`+0.0%`) | — | `32,896 → 32,896` | `29,711 → 29,711` | **PASS** |
| `c8_bimodal_cancel` (Cancel safety) | `6/6` survivors completed (`8,167.7 ms`, `1` ckpt) | — | — | `164,608` | — | **PASS (`6/6`)** |

### 2b. `VMM=OFF` (`LEANSONIC_VMM_COW_KV=0`)

| Workload | TTFT p95 (A → B) | Total ms (A → B) | Short TTFT / ITL p95 (A → B) | Prefill Rows (A → B) | VRAM MiB (A → B) | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`c8_bimodal_long_first`** (`7×32K + 1×4K`) | `8,708.2 → 1,612.7` (**`-81.5%`**, `6/6`) | `9,884.7 → 2,843.9` (**`-71.2%`**, `6/6`) | `223.8 → 194.6` / `340.31 → 19.71` (**`-94.2%`**) | `205,824 → 33,792` (**`-83.58%`**) | `33,297 → 33,297` (`+0`) | **PASS** |
| **`c16_bimodal_long_first`** (`15×32K + 1×4K`) | `18,678.1 → 1,835.2` (**`-90.2%`**, `6/6`) | `20,187.6 → 3,580.1` (**`-82.3%`**, `6/6`) | `262.1 → 195.4` / `347.56 → 20.42` (**`-94.1%`**) | `436,224 → 34,816` (**`-92.02%`**) | `33,297 → 33,297` (`+0`) | **PASS** |
| **`c8_real_doc_bimodal`** (real Rust doc `4K`/`16K`) | `3,862.5 → 921.2` (**`-76.1%`**, `6/6`) | `5,143.5 → 2,231.9` (**`-56.6%`**, `6/6`) | `222.4 → 193.2` / `307.21 → 11.16` (**`-96.4%`**) | `91,136 → 17,408` (**`-80.90%`**) | `33,297 → 33,297` (`+0`) | **PASS** |
| `c8_bimodal_short_first` (Control) | `8,736.8 → 8,733.4` (`-0.0%`) | `9,912.7 → 9,909.7` (`-0.0%`) | `223.7 → 224.5` / `341.18 → 341.14` | `205,824 → 205,824` | `33,297 → 33,297` | **PASS** |
| `c8_uniform_32k` (Control) | `1,392.4 → 1,392.2` (`-0.0%`) | `2,760.1 → 2,759.5` (`-0.0%`) | — | `33,792 → 33,792` | `33,297 → 33,297` | **PASS** |
| `c8_non_shared_8k` (Control) | `2,697.2 → 2,701.3` (`+0.2%`) | `3,916.4 → 3,920.7` (`+0.1%`) | — | `66,560 → 66,560` | `33,297 → 33,297` | **PASS** |
| `c1_solo_32k` (Control) | `1,284.7 → 1,284.8` (`+0.0%`) | `1,892.3 → 1,892.4` (`+0.0%`) | — | `32,896 → 32,896` | `33,297 → 33,297` | **PASS** |
| `c8_bimodal_cancel` (Cancel safety) | `6/6` survivors completed (`8,135.3 ms`, `1` ckpt) | — | — | `164,608` | — | **PASS (`6/6`)** |

## 3. Acceptance Gate Summary

- **Bimodal Long-First Performance**: **`-75.8%` to `-90.2%`** TTFT p95 and **`-56.5%` to `-82.3%`** total completion (`6/6` wins on all 6 cells across `VMM=ON` & `VMM=OFF`, exact `33,792` prefill rows on `C=8`) — massively exceeds the `>= 15%` (`>= 5/6`) bar.
- **Short Request TTFT & Decode ITL**: Short TTFT **improved `-13.0%` to `-29.1%`** and short decode ITL p95 **improved `-94.0%` to `-96.4%`** (far exceeding the `<= 5%` degradation cap).
- **All Controls (`short_first`, `uniform`, `non_shared`, `c1_solo`)**: **`-0.1%` to `+0.2%`** (`<= 2%` bar satisfied).
- **Memory**: `0 B` new GPU buffers; `VMM=OFF` `+0 MiB` peak VRAM; `VMM=ON` **`-480` to `-2,520 MiB` LESS peak VRAM**; `+1` host checkpoint (`+63.7 MiB`) per bimodal leader within existing budget.
- **Formal & Sanitizer Verification**:
  - Lean 4: `5,943` audited theorems across `82` modules (`0 sorry`, `0` custom axioms, `0` modularity warnings).
  - CPU Red→Green: `red_green_1045_two_stage_bimodal_plan_and_wait_guard` PASS.
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.
  - `compute-sanitizer --tool synccheck`: **`0 errors`**.

## 4. Reproduction Command

```bash
LEANSONIC_KV=nvfp4 LEANSONIC_VMM_COW_KV=1 Q4_1045_ROUNDS=6 Q4_1045_GEN=128 \
  Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_two_stage_single_flight_1045_abba -- --ignored --nocapture
```
