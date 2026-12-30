# Qwen4-35B-A3B Linear `5L DFlash-2` `--spec auto` Policy, Ultra-High-EMA Suffix Hijack Guard & Opt-In Zero-Sync Linear `dMTP` (`#1663`, `2026-12-30`)

## 1. Summary & Ceilings-First Diagnosis

Issue `#1663` investigated why `Qwen4-35B-A3B NVFP4` (`--kv nvfp4`) under `leansonic bench --spec auto` regressed on long structured JSON (`1,098 -> 891.5–911.5 tok/s` across `7,230` tokens) and carried extra `step_ms` / VRAM overhead relative to pure linear `5L DFlash-2` drafting (inspired by MIT-licensed `jesdga95/basalt` `v0.12.0`).

Hardware profiling and `N = 6` interleaved `ABBA` experiments on physical **`NVIDIA RTX PRO 5000 72GB Blackwell`** (`sm_120a`, Driver `595.112.07`, CUDA `13.2`) isolated three exact root causes:

1. **`bench --spec auto` Inconsistency with `run` / `serve` (`+1.60 GiB` VRAM & `OnlineSpec` + `commit_mtp_kv_batch` Drag)**:
   - While `leansonic run` and `leansonic serve` already left `tree_spec_enabled = false` and skipped `load_mtp()` whenever `5L DFlash-2` loaded, `leansonic bench` (`crates/leansonic-cli/src/main.rs`) unconditionally auto-loaded `1L NVFP4 MTP` (`+1.60 GiB` VRAM, `+1.06 s` load) and enabled `OnlineSpec` + `WeaverTree` (`cuEventSynchronize` per window + `commit_mtp_kv_batch` 256-expert MoE/QSA prefill across every accepted token).
   - In addition, `bench` expanded `spec_k.max(15)` unconditionally whenever `DFlash-2` was loaded, silently overriding explicit `--spec 1..7`.
2. **Ultra-High-EMA (`>= 5.00`) Distant `SuffixDrafter` Hijacks on Long Structured JSON (`7,230` Tokens)**:
   - `dflash2_decline_suffix_ir` only suppressed unconfirmed short (`match_len < 32`) `SuffixDrafter` bursts when `distance <= 256`.
   - Once `pos > 290` on a `200`-object JSON array (`7,230` tokens), `distance` exceeded `256`, allowing `SuffixDrafter` to hijack **`195 / 1,014` windows (`19.2%`)** with ungraphed `B = 9..16` verbatim copies from earlier JSON objects whose unique `"id"` / `"value"` fields differed. That dropped acceptance from `96.5% -> 80.7%`, lowered `tok/win` from `7.50 -> 7.13`, and bloated `step_ms` from `7.05 -> 8.00 ms` (`891.50 tok/s`).
3. **Keep-or-Revert Evaluation of Coupled `1L NVFP4 MTP -> 5L DFlash-2` Linear `dMTP` (`M1` / `M2` / `M3`)**:
   - We implemented a zero-allocation (`+0 B` VRAM/RAM), zero-sync device-to-device handoff in `pinned_out[1152..1168)` (`step_meta[272..276)`, `q4_df2_block_init` + `df2_select_impl<true>`) and evaluated three linear coupling modes (`M1`: `x[1] = embed[t1]`; `M2`: pin `ids[0] = t1` when `p1 >= 0.20`; `M3`: arbitrate `max(p1, df2_p0)`).
   - **Acceptance Gain Confirmed**: `Linear_dMTP_M3_ArbMax` raised `tok/win` above **both** `Pure DFlash-2` and `MTP+DFlash2-Tree` (`conv_256`: `2.12 -> 2.36 -> 2.45 tok/win` [`+15.6%`]; `prose_256`: `1.93 -> 2.16 -> 2.36 tok/win` [`+22.3%`]), whereas `M1` (`x[1] = embed[t1]`) was out-of-distribution for `DFlash-2`'s mask-trained block positions (`2.16 < 2.36 tok/win`).
   - **Keep-or-Revert Decision**: Keeping `1L MTP` loaded still requires `0.28 ms` `MTP` draft replay plus `commit_mtp_kv_batch` across every accepted token (`step_ms`: `4.89 -> 5.95 ms` on `conv_256`, `412.32` vs `434.77 tok/s`), so `--spec auto` defaults to **`linear_dmtp_mode_1663 = 0` (`0` `1L MTP` auto-load)** while preserving the verified zero-sync `Linear dMTP` kernel path (`1..=3`) as an opt-in research mode.

---

## 2. Formal Verification, SASS & Exact-Size Sanitizer Receipts (Gates 1–3)

- **Lean 4 SSOT (`spec/LeanSonic/Proofs/Qwen4LinearDmtp1663.lean`)**:
  - **`12,971` Lean 4 theorems across `232` project modules** (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Aeneas `11/11` refinement theorems PASS).
  - Proves disjointness & bounds of `pinned_out[1152..1168)` (`q4_df2_dmtp_meta_disjoint_and_in_bounds_1663`), high-EMA `>= 4.50` bypass (`ir_q4_linear_dmtp_admit_sound_and_high_ema_bypass_1663`), linear draft cap `1 <= d_cap <= 7` (`ir_q4_linear_dmtp_draft_cap_bounds_1663`), vocabulary safety (`ir_q4_linear_dmtp_pin_t1_vocab_safe_1663`), `--spec auto` no-tree / explicit `--tree-spec` preservation (`ir_q4_bench_want_mtp_tree_no_auto_drag_1663`), explicit `--spec K` preservation (`ir_q4_bench_spec_burst_max_preserves_explicit_k_1663`), and ultra-high-EMA (`>= 5.00`) structured suffix hijack guard preserving verbatim copy-paste (`match_len >= 32` or `copy_streak >= 2`) (`ir_q4_df2_ultra_high_ema_decline_suffix_sound_1663`).
- **`sm_120a` & `sm_121a` SASS Resource Audit (`--std=c++17 --use_fast_math`)**:
  - `q4_df2_block_init`: `REG:22 STACK:0 SHARED:0` (`0` `STL/LDL`, `0` `CALL.REL.NOINC`, `0` `LDG.E.[US]8`)
  - `q4_df2_select`: `REG:60 STACK:0` (`0` `STL/LDL`, `0` `CALL.REL.NOINC`, `0` `LDG.E.[US]8`)
  - `q4_df2_select_batch`: `REG:64 STACK:0` (`0` `STL/LDL`, `0` `CALL.REL.NOINC`, `0` `LDG.E.[US]8`)
- **Exact-Size `compute-sanitizer` (`--tool memcheck --padding 65536 --error-exitcode 77`)**:
  - Green (`PLANT_FAULT_1663` unset): **`0 errors`** (`modes 0..=3` verified).
  - Red Control (`PLANT_FAULT_1663=1`, `6`-row `d_x` under-allocation): caught deterministic OOB write with **`RED_CONTROL_RC=77`**.

---

## 3. Physical `RTX PRO 5000 72 GB` `N = 6` Interleaved `ABBA` & `100% 0-ULP` Parity (Gate 4)

- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`), `--kv nvfp4`, `max_ctx = 12288`, exclusive GPU `flock`.
- **Weights**: `/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207` + `/models/canonical/qwen4-35b-a3b-dflash2`.
- **Parity**: **`100% 0-ULP` exact token & trajectory match** against `--spec 0` Solo decode across every single warmup and `ABBA` trial (`168+` runs, including opt-in `Linear dMTP` modes `1..=3`).
- **Resident VRAM Savings**: **`-1.60 GiB` VRAM** (`0` `1L NVFP4 MTP` auto-loaded on `--spec auto` when `5L DFlash-2` is present) and **`-1.06 s`** model startup time.

| Workload (`Qwen4-35B-A3B NVFP4`, `KV=NVFP4`) | Emitted Tokens | Arm A: `v3.14.1` `MTP+DFlash2-Tree` (`tok/s`, `step_ms`, `tok/win`, `suf`) | Arm B: `#1663` Linear `DFlash-2` (`tok/s`, `step_ms`, `tok/win`, `suf`) | Delta (`B vs A`) | Paired `ABBA` Wins | `0-ULP` Parity |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`struct_full`** (`200`-obj JSON, EOS) | `7,230` | `891.50 tok/s` (`8.00 ms`, `7.13`, `suf=195`) | **`970.37 tok/s`** (`7.66 ms`, **`7.44`**, `suf=1`) | **`+8.85%`** | **`6 / 6`** | `0-ULP` |
| **`code_edit_256`** (verbatim Rust refactor) | `250` | `871.16 tok/s` (`7.94 ms`, `6.92`, `suf=11`) | **`899.71 tok/s`** (`7.69 ms`, `6.92`, `suf=7`) | **`+3.28%`** | **`6 / 6`** | `0-ULP` |
| **`prose_full`** (long creative story, EOS) | `995` | `384.36 tok/s` (`5.53 ms`, `2.12`, `suf=0`) | **`390.36 tok/s`** (**`4.93 ms`**, `1.92`, `suf=0`) | **`+1.56%`** | **`6 / 6`** | `0-ULP` |
| **`conv_full`** (multi-section explanation, EOS) | `876` | `428.02 tok/s` (`5.57 ms`, `2.38`, `suf=0`) | **`432.09 tok/s`** (**`5.02 ms`**, `2.17`, `suf=0`) | **`+0.95%`** | **`6 / 6`** | `0-ULP` |
| **`struct_256`** (short JSON prefix) | `256` | `1,062.88 tok/s` (`7.06 ms`, `7.50`, `suf=0`) | **`1,063.80 tok/s`** (`7.05 ms`, `7.50`, `suf=0`) | **`+0.09%`** | **`6 / 6`** | `0-ULP` |
| **`conv_256`** (short `<think>` prefix) | `256` | `434.93 tok/s` (`5.43 ms`, `2.36`, `suf=0`) | `434.77 tok/s` (**`4.89 ms`**, `2.12`, `suf=0`) | `-0.04%` | `1 / 6` *(tie)* | `0-ULP` |
| **`prose_256`** (short `<think>` prefix) | `256` | `399.28 tok/s` (`5.46 ms`, `2.18`, `suf=0`) | `397.30 tok/s` (**`4.86 ms`**, `1.93`, `suf=0`) | `-0.50%` | `0 / 6` *(neutral)* | `0-ULP` |

### Logged Preceding-Gate Decomposition of Opt-In Coupled `1L MTP + 5L DFlash-2` (`MTP` Loaded on All Arms)

| Mode (`256`-tok prefix, `1L MTP` loaded) | `conv_256` (`tok/s`, `step_ms`, `tok/win`) | `prose_256` (`tok/s`, `step_ms`, `tok/win`) | `struct_256` (`tok/s`, `step_ms`, `tok/win`) | Outcome |
| :--- | ---: | ---: | ---: | :--- |
| `Pure_DFlash2` *(with `MTP` KV commit active)* | `434.32` (`4.89 ms`, `2.12`) | `398.73` (`4.84 ms`, `1.93`) | `1,064.2` (`7.05 ms`, `7.50`) | Control |
| `MTP_DF2_Tree` (`WeaverTree`) | `434.93` (`5.43 ms`, `2.36`) | `399.28` (`5.46 ms`, `2.18`) | `1,062.9` (`7.06 ms`, `7.50`) | Control |
| `Linear_dMTP_M1_CausalX1` (`x[1] = embed[t1]`) | `363.2` (`5.95 ms`, `2.16`) | `337.9` (`5.98 ms`, `2.02`) | `1,063.5` (`7.05 ms`, `7.50`) | OOD for mask-trained pos 1 |
| `Linear_dMTP_M2_PinT1` (`p1 >= 0.20`) | `409.8` (`5.95 ms`, `2.44`) | `391.4` (`5.98 ms`, `2.34`) | `1,063.9` (`7.05 ms`, `7.50`) | Opt-in (`mode = 2`) |
| `Linear_dMTP_M3_ArbMax` (`max(p1, df2_p0)`) | `412.32` (`5.95 ms`, **`2.45`**) | `394.72` (`5.98 ms`, **`2.36`**) | `1,064.1` (`7.05 ms`, `7.50`) | Highest `tok/win`, kept opt-in (`mode = 3`) |

---

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_KV=nvfp4 \
  Q4_1663_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4-mtp1207 \
  Q4_1663_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
  cargo test --release -p leansonic-core --test gpu_1663_qwen4_linear_dmtp -- --ignored --nocapture
```
