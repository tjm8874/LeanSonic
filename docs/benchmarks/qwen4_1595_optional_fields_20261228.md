# Issue `#1595`: Qwen4 JSON Optional `ObjectFields` Direct First-Byte (Arm B) & Single-Step Bucket Scan (Arm C)

- **Date**: 2026-12-28
- **Hardware**: 1× NVIDIA RTX PRO 5000 72 GB Blackwell (`sm_120a`), Linux `x86_64`
- **Model**: Qwen4-35B-A3B Official NVFP4 (`PresetB-Q6Q8`, 40/40 VRAM, FP16 KV, `ctx=4096`, `C=1`, greedy, thinking off, `spec=0` and 5-layer `DFlash-2` `cap=7`)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/GrammarOptionalFields1595.lean` (`0 sorry`, `0` custom axioms, `0` faithfulness violations)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`allowed_bytes_with_opt_fields_1595` Arm B + `visit_opt_fields_direct_allowed_1595` Arm C)
- **Verdict**: **KEEP BOTH Arm B & Arm C** (both independently win `10/10` ABBA pairs with `CI95_lo > 0`, `0-ULP` parity, and `+0 B` VRAM)

---

## 1. Real 248,320-ID Qwen4 Vocab Oracle & Fixed-Replay Timings

- **Exhaustive Oracle**: `41,717,760` `(state, vocab_id)` pairs verified across all `248,320` Qwen4 token IDs (`8`, `32`, `64` all-optional and `64` last-required positions) -> **`0` bitset diffs, `0` unique-token diffs** (`A == B == C`).

| Schema | Cold Mask A | Cold Mask B (vs A) | Cold Mask C (vs A / vs B) | Unique A | Unique B | Unique C (vs A) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8f all_opt` | `2.085 ms` | `1.657 ms` (`-20.5%`) | **`0.013 ms`** (`-99.4%` / `-99.2%`) | `1.832 ms` | `1.397 ms` | **`0.009 ms`** (`-99.5%`) |
| `32f all_opt` | `39.371 ms` | `33.643 ms` (`-14.5%`) | **`0.103 ms`** (`-99.7%` / `-99.7%`) | `33.707 ms` | `27.880 ms` | **`0.084 ms`** (`-99.8%`) |
| `64f all_opt` | `160.601 ms` | `129.075 ms` (`-19.6%`) | **`0.340 ms`** (`-99.8%` / `-99.7%`, **472×**) | `138.662 ms` | `107.438 ms` | **`0.286 ms`** (`-99.8%`, **485×**) |
| `64f last_req` | `136.067 ms` | `105.343 ms` (`-22.6%`) | **`0.217 ms`** (`-99.8%` / `-99.8%`, **627×**) | `135.826 ms` | `105.458 ms` | **`0.169 ms`** (`-99.9%`, **804×**) |

---

## 2. Real Blackwell GPU E2E Interleaved ABBA (`N = 10` Pairs)

All cases verified `0-ULP` identical output token IDs and final step FP32 logits across Arm A, Arm B, and Arm C.

### A. `spec = 0` (Greedy Dense Guided Decode)

| Workload | Pair | Tokens | Median tok/s (Before → After) | Delta | `CI95_lo` | Wins | p95 ITL (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `64f_all_opt_full` | `A→B` | 642 | `276.87 → 282.89` | `+2.17%` | `+2.07%` | `10/10` | `4.48 → 4.11` |
| `64f_all_opt_full` | `B→C` | 642 | `282.68 → 282.88` | `+0.07%` | `+0.00%` | `9/10` | `4.12 → 4.13` |
| **`64f_all_opt_full`** | **`A→C`** | **642** | **`276.46 → 282.76`** | **`+2.28%`** | **`+2.23%`** | **`10/10`** | **`4.49 → 4.12`** |
| `64f_last_req_full` | `A→B` | 642 | `276.43 → 282.54` | `+2.21%` | `+2.05%` | `10/10` | `4.45 → 4.12` |
| **`64f_last_req_full`** | **`A→C`** | **642** | **`276.56 → 282.74`** | **`+2.23%`** | **`+2.18%`** | **`10/10`** | **`4.44 → 4.13`** |
| `32f_all_opt_full` | `A→B` | 322 | `285.77 → 289.55` | `+1.33%` | `+1.22%` | `10/10` | `3.99 → 3.74` |
| `32f_all_opt_full` | `B→C` | 322 | `289.55 → 289.97` | `+0.14%` | `+0.03%` | `9/10` | `3.74 → 3.75` |
| `32f_all_opt_full` | `A→C` | 322 | `285.72 → 290.08` | `+1.52%` | `+1.28%` | `10/10` | `3.98 → 3.75` |
| `8f_all_opt_full` | `A→C` | 82 | `281.30 → 283.70` | `+0.85%` | `+0.67%` | `10/10` | `3.68 → 3.67` |
| `ctrl_64f_early_close` | `A→C` | 21 | `224.42 → 228.68` | `+1.90%` | `+0.65%` | `9/10` | `4.43 → 4.04` |
| `ctrl_32f_all_req` | `A→C` | 322 | `290.76 → 290.94` | `+0.06%` | `-0.10%` | `6/10` | `3.75 → 3.75` |
| `ctrl_16f_addl_true` | `A→C` | 162 | `285.20 → 285.28` | `+0.03%` | `-0.05%` | `7/10` | `3.36 → 3.36` |
| `ctrl_array` | `A→C` | 2 | `74.59 → 74.59` | `+0.01%` | `-0.93%` | `7/10` | `3.07 → 3.07` |
| `ctrl_anyof` | `A→C` | 15 | `208.73 → 209.48` | `+0.36%` | `-0.46%` | `6/10` | `6.99 → 6.69` |
| `ctrl_free_text` | `A→C` | 116 | `288.84 → 288.85` | `+0.00%` | `-0.42%` | `5/10` | `3.31 → 3.31` |

### B. `DFlash-2 spec = 7` (Speculative Guided Decode)

| Workload | Pair | Tokens | Median tok/s (Before → After) | Delta | `CI95_lo` | Wins | p95 ITL (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `64f_all_opt_full` | `A→B` | 642 | `891.54 → 892.06` | `+0.06%` | `-0.05%` | `7/10` | `1.06 → 1.06` |
| **`64f_all_opt_full`** | **`B→C`** | **642** | **`891.47 → 898.63`** | **`+0.80%`** | **`+0.71%`** | **`10/10`** | **`1.06 → 1.06`** |
| **`64f_all_opt_full`** | **`A→C`** | **642** | **`891.06 → 898.04`** | **`+0.78%`** | **`+0.72%`** | **`10/10`** | **`1.06 → 1.06`** |
| `64f_last_req_full` | `B→C` | 642 | `892.04 → 898.53` | `+0.73%` | `+0.64%` | `10/10` | `1.06 → 1.06` |
| `64f_last_req_full` | `A→C` | 642 | `892.01 → 898.61` | `+0.74%` | `+0.70%` | `10/10` | `1.06 → 1.06` |
| `32f_all_opt_full` | `B→C` | 322 | `871.37 → 879.40` | `+0.92%` | `+0.87%` | `10/10` | `1.03 → 1.03` |
| `32f_all_opt_full` | `A→C` | 322 | `869.65 → 878.96` | `+1.07%` | `+1.01%` | `10/10` | `1.03 → 1.03` |
| `8f_all_opt_full` | `A→C` | 82 | `757.12 → 763.70` | `+0.87%` | `+0.82%` | `10/10` | `0.98 → 0.99` |
| `ctrl_64f_early_close` | `A→C` | 21 | `433.42 → 433.38` | `-0.01%` | `-1.31%` | `7/10` | `1.27 → 1.27` |
| `ctrl_32f_all_req` | `A→C` | 322 | `878.87 → 879.01` | `+0.02%` | `-0.03%` | `6/10` | `1.03 → 1.03` |
| `ctrl_16f_addl_true` | `A→C` | 162 | `800.76 → 801.03` | `+0.03%` | `-0.08%` | `7/10` | `1.34 → 1.34` |
| `ctrl_array` | `A→C` | 2 | `72.94 → 72.96` | `+0.03%` | `-0.39%` | `6/10` | `3.67 → 3.67` |
| `ctrl_anyof` | `A→C` | 15 | `345.02 → 344.72` | `-0.09%` | `-1.07%` | `3/10` | `2.28 → 2.28` |
| `ctrl_free_text` | `A→C` | 116 | `366.52 → 366.53` | `+0.00%` | `-0.04%` | `4/10` | `4.75 → 4.76` |

## 3. Memory & Control Verification

- **Additional Resident VRAM**: `+0 B` (zero extra CUDA graphs, zero persistent host tables, simultaneous 1 `GrammarState` in Arm C).
- **Controls**: Worst-case delta across all 6 controls (`early_close`, `all_req`, `addl_true`, `array`, `anyof`, `free_text`) is `-0.09%`, well within the `<= 1.0%` non-regression bar.
- **Why Both Arm B and Arm C Matter**: On `spec=0`, `StringBody` closure invokes `parent.allowed_bytes()`, where Arm B eliminates `256×` stack cloning per optional field (`+2.17%`, `10/10`). On `DFlash-2 spec=7` and cold-mask/unique lookups, Arm C eliminates per-candidate `ObjectFields` cloning (`-99.8%` cold mask, `472×–627×`, and `+0.73%..+0.92%` `10/10` `B→C` E2E gain).
