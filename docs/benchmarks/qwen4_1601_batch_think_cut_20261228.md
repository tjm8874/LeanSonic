# Qwen4 Continuous-Batch Pre-JSON Thinking `DFlash-2` with Verified `</think>` Commit Cut (`#1601`)

- **Date**: `2026-12-28`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `40/40` MoE VRAM resident, `PresetB-Q6Q8`, `KV=NVFP4`, `ctx=8192`, greedy, `5`-layer `DFlash-2`, `spec=7`)
- **Model**: `Qwen4-35B-A3B` Official NVFP4 + `Qwen4-35B-A3B DFlash-2`
- **Opt-In Flag**: `LEANSONIC_Q4_BATCH_THINK_SPEC=1` (strictly **default OFF**; single-sequence `C=1` and unguided batch paths are unchanged)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/Qwen4BatchThinkCut1601.lean` (`12,131` theorems across `209` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, Aeneas `11/11`, Critical Domain `100.0%`)
- **Runtime**: `crates/leansonic-core/src/blocks/gdn_qsa_moe/multiseq_verify.rs` (`scan_batch_verify_prefix_1601`, `verify_batch_slots_with_think_cut`, `spec_decode_batch_slots_with_histories_and_think_cut`), `crates/leansonic-cli/src/serve_qwen4.rs`
- **Memory**: **`+0 B`** steady-state VRAM delta across equal-shape `C=2`/`C=4` runs; fail-closed `512 MiB` free-VRAM headroom guard before lazy `ms_verify_snap` workspace allocation; `0` new CUDA Graph keys.

## 1. Exactness & Zero-Leakage Verification

- **Lean 4 formal proof (`scan_think_cut_eq_min_1601`, `cut_keep_bounds_and_zero_leak_1601`)**: proves sequential `break`-on-verified-boundary (`</think> = 248069` or `<|im_end|> = 248046`, continuing on `<|endoftext|> = 248044`) equals `min(k_orig, first_boundary + 1)` across arbitrary window lengths `M >= 1`, applied **before** GDN, PLE, position, HC, and DFlash-2 tap commits.
- **Exhaustive CPU differential check (`qwen4_batch_think_cut_1601`)**: `555,550` cases (`M = 2..=6`, 5 token classes × all `2^(M-1)` draft-match masks) + explicit `M = 8` boundary, bonus-row, and rejected-draft cases → **`0` diffs**.
- **Real GPU `0-ULP` parity (`RTX PRO 5000`, `5/5` scenarios)**:
  - `c2_all_json_nat`, `c2_slot_swap_[3,1]`, `c2_budget_256`, `c4_all_json_nat`, `c4_mixed_1json` all match sequential `spec=0` (`forward_batch_decode_slots`) **`100%` token-for-token (`0-ULP`)** and **`100%` exact final `slot_pos`**, with **`0` unconstrained post-`</think>` leakage** and **`100%` strict JSON schema acceptance**.

## 2. Ceilings-First & `N=6` Interleaved ABBA on `RTX PRO 5000 72 GB`

### A. Single-Pass Parity & Eligible-Interval Breakdown (`max_new=1024`, `reasoning_effort=high`)

| Scenario | Eligible Time Share | Arm A (`spec=0` when `any_guided`) | Arm B (`#1601` Pre-JSON `DFlash-2` + Cut) | Δ tok/s | TTFJ (A → B) | Accepted / Drafted | Cuts |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `c2_all_json_nat` (`[0,1]`) | `27.6%` (`190/770`) | `292.5 tok/s` | `335.4 tok/s` | **`+14.65%`** | `1,879.1 → 1,315.7 ms` | `282 / 410` (`68.8%`) | `1` |
| `c2_slot_swap_3_1` (`[3,1]`) | `27.8%` (`190/770`) | `294.7 tok/s` | `337.6 tok/s` | **`+14.55%`** | `1,870.6 → 1,309.7 ms` | `282 / 410` (`68.8%`) | `1` |
| `c2_budget_256` (`budget=256`) | `42.8%` (`190/459`) | `327.6 tok/s` | `406.9 tok/s` | **`+24.20%`** | `1,249.8 → 719.7 ms` | `282 / 410` (`68.8%`) | `1` |
| `c4_all_json_nat` (`[0..3]`) | `29.1%` (`190/770`) | `414.0 tok/s` | `475.5 tok/s` | **`+14.85%`** | `2,074.4 → 1,330.9 ms` | `582 / 828` (`70.3%`) | `1` |
| `c4_mixed_1json` (`1 JSON + 3 free`) | `24.9%` (`190/770`) | `485.5 tok/s` | `549.3 tok/s` | **`+13.14%`** | `3,947.4 → 3,363.7 ms` | `582 / 828` (`70.3%`) | `1` |

### B. `N=6` Interleaved ABBA Summary (`0-ULP` Asserted on Every Pair)

| Workload | Arm A Median | Arm B Median | Paired Median Δ | `CI95_lo` | Wins | Median TTFJ (A → B) | Gate |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `c2_all_json` | `293.13 tok/s` | **`335.45 tok/s`** | **`+14.43%`** | **`+14.40%`** | **`6/6`** | **`1,875.2 → 1,314.9 ms` (`-29.9%`)** | **PASS** |
| `c4_all_json` | `414.88 tok/s` | **`476.72 tok/s`** | **`+14.90%`** | **`+14.88%`** | **`6/6`** | **`2,067.8 → 1,326.4 ms` (`-35.9%`)** | **PASS** |
| `c4_mixed_1json` | `486.43 tok/s` | **`549.34 tok/s`** | **`+12.93%`** | **`+12.92%`** | **`6/6`** | **`3,939.0 → 3,363.1 ms` (`-14.6%`)** | **PASS** |
| `ctrl_no_think` (`thinking=off`) | `399.02 tok/s` | `399.14 tok/s` | `+0.04%` | `-0.33%` | `3/6` | `4.7 → 4.7 ms` | **PASS** |

## 3. Reproduction

```bash
cargo test -p leansonic-core --test qwen4_batch_think_cut_1601
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_KV=nvfp4 \
  cargo test --release -p leansonic-core --test gpu_1601_qwen4_batch_think_cut -- --ignored --nocapture
```
