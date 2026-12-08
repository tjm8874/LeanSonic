# Issue #596 — Conditional 8192-Row Chunked Prefill Yielding (`RTX PRO 5000 72 GB`)

- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `300 W`)
- **Model**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`, `INT8` KV + `NVFP4` KV Gate 5 QA)
- **Workload**: `C = 4` active decode slots (`64` decode steps) running concurrently while a `32K` (`32,768` tok) or `64K` (`65,536` tok) prompt arrives on slot `4`.
- **Policy (`PrefillYieldConfig`)**:
  - Solo (`active_decode_slots == 0`) or short prompt (`<= 2 * chunk_rows`, default `<= 16,384` tokens): executes unchunked (`0%` Cold Prefill overhead).
  - Concurrent long prompt (`active_decode_slots > 0 && prompt_len > 16,384`): executes in `chunk_rows = 8192` slices via `Qwen4GpuEngine::prefill_slot_chunk`, releasing shared `pf_scratch` at each yield boundary so active decode slots run without Head-of-Line (HoL) blocking.

## Real Blackwell `N = 3` ABBA Results

| Concurrent Scenario | Monolithic (`chunk=0`) `p99 ITL` | Yielded (`chunk=8192`) `p99 ITL` | `p99 ITL` Reduction | Prefill Throughput (`chunk=8192`) | Parity (`0-ULP`) |
|---|---:|---:|---:|---:|---|
| `C=4` Decode + `32K` Prefill | `1,398.31 ms` | **`373.76 ms`** | **`-73.3%` (`3.74×`)** | `23,231.7 tok/s` | `100% 0-ULP` (SHA-256 exact) |
| `C=4` Decode + `64K` Prefill | `2,934.06 ms` | **`402.34 ms`** | **`-86.3%` (`7.29×`)** | `21,980.2 tok/s` | `100% 0-ULP` (SHA-256 exact) |

## Verification Gates
- **Gate 1 (Formal)**: 4 Lean 4 theorems added in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` (`prefill_yield_progress_and_bounds`, `prefill_yield_solo_zero_overhead`, `prefill_yield_short_prompt_unchunked`, `prefill_yield_scratch_return_conservation`).
- **Gate 2 (Static & Hygiene)**: `./tools/check_all_gates.sh` PASS, `CREDITS.md` clean-room attribution (`jesdga95/basalt`, MIT).
- **Gate 3 (Differential & Memcheck)**:
  - `32K` SHA-256: `9497e8fd5f1ca730963c909fd60758d822617a46f89a215d966585f0922be0c4` (`0-ULP` exact vs solo monolithic `forward_prefill`).
  - `64K` SHA-256: `f6e81967ad37d192f01522a6a09561934ebdf2aa15b19bb3fc2d8db6ec4e5150` (`0-ULP` exact vs solo monolithic `forward_prefill`).
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`**.
