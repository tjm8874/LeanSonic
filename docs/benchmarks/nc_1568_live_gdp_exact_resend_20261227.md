# NemoChonk `max_tokens=1` Exact-Resend Live GPU GDP Reuse (`#1568`)

- **Date**: `2026-12-27`
- **Hardware**: `NVIDIA RTX PRO 5000 72 GB Blackwell` (`sm_120a`), `Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B-Preview`, dense `NVFP4`, `INT8` KV, `ctx=8192`, `48.48 GiB` resident, `C=1`, greedy, `PinnedBatch`)
- **Issue**: `#1568`

## 1. Gate 1 — Formal Verification (Lean 4)

- **Module**: `spec/LeanSonic/Proofs/NemoChonkLiveGdpReuse1568.lean` (`11,867` Lean 4 theorems across `197` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations across `2,850` theorems, Aeneas `#1499` `11/11` PASS).
- **Proven Properties**:
  - `init_satisfies_inv_1568`, `step_preserves_inv_1568`, `trace_preserves_inv_1568`: `GenSoundInv1568` is an inductive invariant across all 6 transitions (`coldSaveMax1`, `restoreMax1`, `liveSkipMax1`, `decodeAdvance`, `corruptResetPos`, `cancelOrEvict`).
  - `skip_eligible_implies_exact_match_1568`: whenever `nc_exact_resend_live_gdp_skip_eligible_1568_ir` returns `true`, all 66 GPU GDP regions (`31,672,320 B`) and `pos` are guaranteed identical to the pinned slot.
  - `position_only_check_unsound_counterexample_1568`: constructive proof that checking `pos == slot_pos` without `gpu_gen == slot_gen` fails under `corruptResetPos`.
  - `red_green_1568_live_gdp_gen_invariant_and_corrupt_rejection`: exhaustive `6^7 = 279,936`-trace Rust verification (`0` leaks).

## 2. Gate 3 & 4 — Real Blackwell `RTX PRO 5000 72 GB` Verification & `N=6` ABBA

- **66-Region (`31,672,320 B`) Byte-Exact & `0-ULP` Parity**: Verified across `P ∈ {28, 64, 127}` (MTP ON & OFF) for `1→64`, `1→1→64`, and `16→1→64` (`0` byte diffs across all 66 GPU regions prior to skip; `100% 0-ULP` token parity vs Arm A `#1390` restore and Cold prefill).
- **Negative Controls (`0` live skips)**: prev `max_new=2`, prev `max_new=16`, injected `gpu_state_gen` mutation with `pos` intact, MTP ON↔OFF toggle, `P=128` macro boundary.
- **Memory & Transfers**: **`0 B` H2D** (eliminates `31,672,320 B` 66-region restore), **`0 B` D2H re-save**, **`+0 B` extra resident VRAM**, **`+0 B` pinned payload**.

| Condition (`RTX PRO 5000 72 GB`, `P=127`, `N=6` ABBA) | Arm A (`#1390` H2D) | Arm B (`#1568` Live Skip) | TTFT Delta | Wins | `p95 ITL` (A → B) |
| :--- | ---: | ---: | ---: | :---: | ---: |
| **MTP ON `1 → 64`** | `1.1268 ms` | **`0.0009 ms`** | **`-99.92%` (`1,252×`)** | **`6/6`** | `9.17 → 9.17 ms` (`-0.03%`) |
| **MTP ON `1 → 1 → 64`** | `1.1224 ms` | **`0.0002 ms`** | **`-99.98%` (`5,612×`)** | **`6/6`** | `9.18 → 9.17 ms` (`-0.05%`) |
| **MTP ON `16 → 1 → 64`** | `1.1220 ms` | **`0.0007 ms`** | **`-99.94%` (`1,603×`)** | **`6/6`** | `9.17 → 9.18 ms` (`+0.06%`) |
| **MTP OFF `1 → 64`** | `1.1436 ms` | **`0.0173 ms`** | **`-98.49%` (`66.1×`)** | **`6/6`** | `4.08 → 4.08 ms` (`+0.01%`) |
| **MTP OFF `1 → 1 → 64`** | `1.1400 ms` | **`0.0167 ms`** | **`-98.54%` (`68.3×`)** | **`6/6`** | `4.08 → 4.09 ms` (`+0.03%`) |
| **MTP OFF `16 → 1 → 64`** | `1.1391 ms` | **`0.0170 ms`** | **`-98.51%` (`67.0×`)** | **`6/6`** | `4.08 → 4.08 ms` (`-0.00%`) |

- **Gate 5 Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.
