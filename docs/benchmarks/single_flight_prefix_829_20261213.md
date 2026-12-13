# Issue #829 Receipt: Concurrent Cold-Prefix Single-Flight Leader Election & Active-Slot Immutable Prefix Sharing

- **Date**: `2026-12-13`
- **Issue**: `#829` — Concurrent cold-prefix single-flight coalescing (`waiting_followers`, zero pre-slot GPU reservation) & live `Active`-slot immutable prefix sharing (`cuMemcpyDtoDAsync_v2` QSA KV clone + `GdnPromptEndCheckpoint` restore)
- **Clean-Room Inspiration**: `jesdga95/basalt` PR `#2553` (MIT License — zero external code copied; recorded in `CREDITS.md`)
- **Target Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
  - `NVIDIA GeForce RTX 5070 Ti` (`16 GB`, `sm_120a`, `70 SMs`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8` & `BF16`-dense `0-ULP` oracle, `--kv nvfp4`)

## Executive Summary

When `C >= 2` cold requests sharing a common prefix `L >= 512` tokens arrive simultaneously, LeanSonic now elects **1 in-flight Leader** and parks `C - 1` followers in a cancel-safe pre-slot `waiting_followers` queue consuming **0 GPU slots**. When the Leader crosses the shared prefix boundary `L` (or enters `Active` decode after `save_prompt_end`), it publishes an immutable prefix checkpoint `[0..L)` so all live followers clone `[0..L)` QSA KV directly on-GPU via `cuMemcpyDtoDAsync_v2`, restore the `GdnPromptEndCheckpoint`, and fold their residual suffixes together via `#801` ragged prefill:

- **`C = 8` Cold Burst (`32K + 128`, `RTX PRO 5000 72 GB`, `N = 5` Interleaved `ABBA`)**:
  - `TTFT p50`: `6,362.54 ms → 1,389.08 ms` (**`4.58×` faster**, `-78.2%`, `5/5` wins)
  - `TTFT p95`: `10,268.89 ms → 1,389.08 ms` (**`7.39×` faster**, `-86.5%`, `5/5` wins)
  - `Total`: `10,373.22 ms → 1,657.23 ms` (**`6.26×` faster**, `-84.0%`, `5/5` wins)
  - Bit-identical output SHA-256 across all 5 `OFF`/`ON` pairs (`68feced6...`)
- **`C = 16` Cold Burst (`32K + 128`, `RTX PRO 5000 72 GB`, `N = 5` Interleaved `ABBA`)**:
  - `TTFT p50`: `11,642.05 ms → 1,573.07 ms` (**`7.40×` faster**, `-86.5%`, `5/5` wins)
  - `TTFT p95`: `20,865.34 ms → 1,573.12 ms` (**`13.26×` faster**, `-92.5%`, `5/5` wins)
  - `Total`: `20,967.30 ms → 2,011.01 ms` (**`10.43×` faster**, `-90.4%`, `5/5` wins)
  - Bit-identical output SHA-256 across all 5 `OFF`/`ON` pairs (`b026470c...`)
- **Live `Active`-Slot Immutable Prefix Cloning (`16K`, `C = 8`, `gen = 32`, `--stagger-active --check`)**:
  - Followers arriving while Slot 0 is actively decoding clone `[0..16,384)` directly from live Slot 0 -> follower **`TTFT p50 = 169.71 ms`, `p95 = 169.72 ms`** with **`100% 0-ULP` parity**.
- **Zero Non-Regression (`RTX PRO 5000 72 GB`, `N = 3` interleaved)**:
  - `C = 1` Solo (`32K + 128`): `1,185.17 ms → 1,183.99 ms` (`-0.10%`, `0.0%` regression, identical SHA-256 `4793996b...`)
  - `C = 4` Non-Shared (`pc = 0`, `4K + 128`): `528.27 ms → 527.55 ms` (`-0.05%`, `0.0%` regression, identical SHA-256 `75397972...`)
- **Physical `RTX 5070 Ti 16 GB` (`0 OOM`, `--engram-ssd`, `26/40 VRAM + 14/40 HostPinned`)**:
  - `C = 4` `16K + 128`: **`2,747.23 ms` TTFT p50 / `3,103.31 ms` total** (`0 OOM`, single Bevy cache `401.6 MiB`)
  - `C = 8` `16K + 128`: **`18,561.68 ms` TTFT p50 / `19,410.42 ms` total** (`0 OOM`)
  - `C = 4` `32K + 128`: **`36,729.15 ms` TTFT p50 / `37,278.43 ms` total** (`0 OOM`)

## 1. Gate 4: `N = 5` Interleaved `ABBA` Tables (`RTX PRO 5000 72 GB`, `PresetB-Q6Q8`, `NVFP4` KV)

### 1A. `C = 8` Cold Burst (`32,768` Shared Prefix + `128` Suffix, `gen = 16`)

| Round | Order | `OFF` TTFT p50 (ms) | `ON` TTFT p50 (ms) | `OFF` TTFT p95 (ms) | `ON` TTFT p95 (ms) | `OFF` Total (ms) | `ON` Total (ms) | SHA-256 Match |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `OFF → ON` | `6,378.86` | `1,388.79` | `10,290.73` | `1,388.81` | `10,421.55` | `1,653.26` | `EXACT` |
| 2 | `ON → OFF` | `6,339.78` | `1,389.08` | `10,231.29` | `1,389.08` | `10,336.22` | `1,657.23` | `EXACT` |
| 3 | `OFF → ON` | `6,362.54` | `1,394.37` | `10,268.89` | `1,394.39` | `10,373.22` | `1,662.75` | `EXACT` |
| 4 | `ON → OFF` | `6,338.14` | `1,387.39` | `10,230.40` | `1,387.40` | `10,334.81` | `1,652.08` | `EXACT` |
| 5 | `OFF → ON` | `6,365.00` | `1,393.24` | `10,272.30` | `1,393.26` | `10,377.17` | `1,659.55` | `EXACT` |
| **Median** | **`5/5` ON** | **`6,362.54`** | **`1,389.08` (`4.58×`)** | **`10,268.89`** | **`1,389.08` (`7.39×`)** | **`10,373.22`** | **`1,657.23` (`6.26×`)** | **`5/5` EXACT** |

### 1B. `C = 16` Cold Burst (`32,768` Shared Prefix + `128` Suffix, `gen = 16`)

| Round | Order | `OFF` TTFT p50 (ms) | `ON` TTFT p50 (ms) | `OFF` TTFT p95 (ms) | `ON` TTFT p95 (ms) | `OFF` Total (ms) | `ON` Total (ms) | SHA-256 Match |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | `OFF → ON` | `11,754.28` | `1,573.07` | `21,627.03` | `1,573.12` | `21,732.04` | `2,011.01` | `EXACT` |
| 2 | `ON → OFF` | `11,546.20` | `1,566.62` | `20,705.49` | `1,566.66` | `20,807.66` | `2,007.85` | `EXACT` |
| 3 | `OFF → ON` | `11,642.05` | `1,577.27` | `20,865.34` | `1,577.31` | `20,967.30` | `2,017.03` | `EXACT` |
| 4 | `ON → OFF` | `11,559.23` | `1,568.21` | `20,726.64` | `1,568.25` | `20,828.74` | `2,009.23` | `EXACT` |
| 5 | `OFF → ON` | `11,658.04` | `1,577.70` | `20,894.85` | `1,577.75` | `20,996.50` | `2,015.28` | `EXACT` |
| **Median** | **`5/5` ON** | **`11,642.05`** | **`1,573.07` (`7.40×`)** | **`20,865.34`** | **`1,573.12` (`13.26×`)** | **`20,967.30`** | **`2,011.01` (`10.43×`)** | **`5/5` EXACT** |

## 2. Verification Gates (All 5 Passed)

- **Gate 1 (Lean 4 Formal Verification)**: `3,080` theorems across `42` modules (`0 sorry`, `0` custom axioms); `leanchecker` + `leanexport` + `con-ron --verified` PASS. Added `single_flight_cold_prefix_threshold_no_overhead_829`, `single_flight_follower_liveness_no_deadlock_829`, and `active_slot_immutable_prefix_disjoint_829` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean`.
- **Gate 2 (Sanitizer & Hygiene)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`**
  - `compute-sanitizer --tool synccheck --error-exitcode 77`: **`0 errors`**
  - `clippy -D warnings`, `config_docs_coverage`, `check_hygiene.py`: **PASS**
- **Gate 3 (`100% 0-ULP` Parity Matrix vs `C = 1` Solo, `NVFP4` KV)**:
  - `16K` `C = 4`: **`parity_0ulp=true`** (`mismatch=None`)
  - `32K` `C = 8`: **`parity_0ulp=true`** (`mismatch=None`)
  - `64K` `C = 4`: **`parity_0ulp=true`** (`mismatch=None`)
  - `16K` `C = 8` `--stagger-active` (live `Active`-slot clone during decode): **`parity_0ulp=true`** (`TTFT p50 = 169.71 ms`)
  - `16K` `C = 8` `--test-cancel` (Follower 1 immediate cancel + Leader 0 mid-flight cancel -> live promotion): **`parity_0ulp=true`** (`mismatch=None`)
- **Gate 5 (`./tools/check_all_gates.sh`)**: All gates PASS.
