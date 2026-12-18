# Issue `#1112` Receipt — RAM Prefix Bypass of Shorter Cold Single-Flight Wait (`2026-12-17` UTC)

- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model & Config**: `Qwen4-35B-A3B` Official `NVFP4` `PresetB-Q6Q8`, `FP16 KV`, `GDN ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no speculation (`P(65,536)` resident size = `1,451,151,576 B` / `1,383.93 MiB`, `4 GiB` RAM pool, `2` Free slots)
- **Lean 4 SSOT**: [`RamBypassSingleFlight1112.lean`](../../spec/LeanSonic/Proofs/HadamardKvStickySlot/RamBypassSingleFlight1112.lean) (`8` constructive theorems, `6,648` audited Lean 4 theorems across `98` modules, `0 sorry`, `0` custom axioms) emitting `should_bypass_single_flight_for_ram_1112_ir` and `should_keep_deferring_ram_bypass_1112_ir`
- **JSON Receipt**: [`ram_bypass_single_flight_1112_20261217.json`](./ram_bypass_single_flight_1112_20261217.json)

---

## 1. VMM-Specific Default Policy & Immediate vs 1-Tick Leader-Protected Bypass

- **Why 1-Tick Deferral (`Arm B2`, default) beats Immediate Bypass (`Arm B1`)**:
  - In `Arm B1` (`defer = false`), `F`'s `1.38 GiB` H2D restore + `128`-row short fold runs before `L` prefills `4,224` tokens, regressing `L_TTFT p95` by **`+39.9%`** (`199.25 -> 278.71 ms`, violating `<= +5%`).
  - In `Arm B2` (`defer = true`, default), `F` defers strictly while `L.cursor == 0` (without arming `L.share_ckpt_pos = Some(4096)`), letting `L` complete its monolithic `4,224`-row prefill & emit its first token immediately (**`L_TTFT p95 -17.31%` FASTER** than Arm A!), then immediately restoring `65,536` from RAM on the next tick!
- **VMM Policy (Strict `<= +16 MiB` Default-On Peak VRAM Gate, matching `#1085`)**:
  - **`VMM=OFF` -> DEFAULT ON (`PASS` ALL GATES)**: `F_TTFT -90.67%` (`12/12`), `Total -85.06%` (`12/12`), `L_TTFT p95 -17.31%`, `Decode +49.1%`, **`Peak VRAM +0.0 MiB`** (`33,629.2 -> 33,629.2 MiB`), all `10/10` controls PASS `100% 0-ULP`.
  - **`VMM=ON` -> DEFAULT OFF (Opt-In via `LEANSONIC_RAM_BYPASS_ALLOW_VMM=1`)**: Opt-in achieves `F_TTFT -89.97%` (`12/12`), `Total -84.41%` (`12/12`), `L_TTFT p95 -17.70%`, `Decode +45.4%`, all `10/10` controls PASS `100% 0-ULP`, **however** skipping `[0..4096)` VMM CoW prefix dedup adds exactly **`+80.0 MiB`** (`30,807.2 -> 30,887.2 MiB` = `4,096 tok × 10 QSA × 2 K/V × 2 heads × 256 × 2 B`), exceeding `<= +16 MiB`. Enforced formally by Lean 4 `vmm_policy_ok`.

---

## 2. Primary `L -> F` (`N = 12` Interleaved `ABBA`, Rebuilt Every Trial)

Scenario: `P = 65,536` pure prefill `ExactFp32` parked in `4 GiB` RAM, `2` Free slots, same-round `L = P[:4096] + 128` followed by `F = P + 128`.

### `VMM=OFF` (Default-ON)

| Arm (`N = 12`) | `L` TTFT med / p95 | `F` TTFT med / p95 | Total med | Decode tok/s | Peak VRAM | Verdict vs Arm A |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Arm A (`Δ = 0`, legacy)** | `198.27 / 199.25 ms` | `2,981.30 / 3,006.24 ms` | `3,170.36 ms` | `87.3` | `33,629.2 MiB` | Baseline (`F cached=4,096`, `61,568` rows) |
| Arm B1 (`Δ = 4,096`, immediate) | `278.02 / 278.71 ms` | `97.18 / 97.53 ms` | `473.43 ms` | `121.1` | `33,629.2 MiB` | `L p95 +39.88%` (rejected as default) |
| **Arm B2 (`Δ = 4,096`, 1-tick defer ★)** | **`163.09 / 164.76 ms`** | **`278.28 / 286.20 ms`** | **`473.60 ms`** | **`130.2`** | **`33,629.2 MiB`** | **`F -90.67%` (`12/12`), `Tot -85.06%` (`12/12`), `L p95 -17.31%`, `+0.0 MiB`** |
| Arm B2-8K (`Δ = 8,192`, 1-tick defer) | `163.20 / 164.41 ms` | `278.17 / 279.40 ms` | `473.80 ms` | `130.2` | `33,629.2 MiB` | Identical to `Δ = 4,096` on primary |

### `VMM=ON` (Opt-In via `LEANSONIC_RAM_BYPASS_ALLOW_VMM=1`)

| Arm (`N = 12`) | `L` TTFT med / p95 | `F` TTFT med / p95 | Total med | Decode tok/s | Peak VRAM | Verdict vs Arm A |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Arm A (`Δ = 0`, legacy)** | `200.75 / 201.25 ms` | `2,989.61 / 3,014.92 ms` | `3,178.32 ms` | `87.4` | `30,807.2 MiB` | Baseline (4K VMM CoW shared) |
| Arm B1 (`Δ = 4,096`, immediate) | `299.71 / 304.87 ms` | `118.57 / 124.99 ms` | `494.84 ms` | `121.2` | `30,887.2 MiB` | `L p95 +51.49%`, `+80.0 MiB` |
| **Arm B2 (`Δ = 4,096`, opt-in defer)** | **`163.77 / 165.63 ms`** | **`299.86 / 331.52 ms`** | **`495.39 ms`** | **`127.1`** | `30,887.2 MiB` | **`F -89.97%` (`12/12`), `Tot -84.41%` (`12/12`), `L p95 -17.70%`, `+80.0 MiB`** |
| Arm B2-8K (`Δ = 8,192`, opt-in defer) | `162.98 / 164.13 ms` | `298.44 / 299.63 ms` | `493.62 ms` | `127.1` | `30,887.2 MiB` | Identical to `Δ = 4,096` on primary |

---

## 3. Controls (`C1..C10`), Parity & Sanitizers (`100% 0-ULP`)

- **All-32-ID & All-32-Position Logits `0-ULP`**: Bit-exact SHA-256 match vs cold solo for both `L` and `F` (`F cached_tokens = 65,536`, `128` rows, `park_restores = 1`, `active_prefix_clones = 0`).
- **10 Controls (`VMM=OFF` / `VMM=ON` opt-in, all PASS `100% 0-ULP`)**:
  - `C1 (F -> L reverse)`: `473.66 -> 476.78 ms` (`VMM=OFF`) / `475.28 -> 492.55 ms` (`VMM=ON`).
  - `C2 (RAM absent)`: `3,199.41 -> 3,207.34 ms` (`VMM=OFF`) / `3,210.98 -> 3,222.19 ms` (`VMM=ON`), `active_clones = 1`.
  - `C3 (Short-advantage RAM R=16,384 vs SF K=16,320, R-K=64 < Δ=4,096)`: `927.07 -> 925.78 ms` (`VMM=OFF`) / `933.61 -> 936.88 ms` (`VMM=ON`), `active_clones = 1`, `park_restores = 0`, `ram_bypass_hits = 0`, `P_16k` preserved.
  - `C4 (Short suffix F = P + 16)`: `#1098` peek returns `0`, `park_restores = 0`, `P` intact in RAM (`len = 1`), `active_clones = 1`.
  - `C5 (BPE respell boundary on real Qwen4 tokenizer)`: `cached = 8,192`, `park_restores = 1`, `410.15 ms` (`VMM=OFF`) / `412.74 ms` (`VMM=ON`).
  - `C6 (Slot shortage n_slots = 1)`: `ram_bypass_hits = 0`, zero deadlock, `0-ULP`.
  - `C7 (Multi-consumer L + F1 + F2, n_slots = 3)`: `cached = [0, 65536, 4096]`, `park_restores = 1` (zero double-take), `active_clones = 1`.
  - `C8 (Staggered arrival +120ms)`: `cached = [0, 65536]`, `park_restores = 1`.
  - `C9 (Cancel L & Cancel F)`: Cancelled `L` immediately wakes `F` (`cached = 65,536`, `park_restores = 1`); cancelled `F` preserves `P` (`park_restores = 0`, `park_len = 1`).
  - `C10 (Cold 2-stage `#1045` + `#1075` C=4 RAM-warm non-swap)`: Cold `C=4` achieves `active_clones = 3`; RAM-warm `C=4` records `bimodal_leader_swaps_1075 = 0`, `park_restores = 1`.
- **Sanitizers (`RTX PRO 5000 72 GB`)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` (`VMM=OFF`): **`0 errors`** (`119.35s`)
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` (`VMM=ON`): **`0 errors`** (`119.59s`)
  - `compute-sanitizer --tool synccheck --error-exitcode 77`: **`0 errors`** (`38.89s`)
