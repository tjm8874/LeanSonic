# Issue `#1658` Receipt — Qwen3.8 `top-p` 30-Bucket Exact `u128` Exponent Histogram & Prefix-Only Partition Sort

- **Date**: `2026-12-30`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` ×1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) + `AMD Ryzen 9 9900X` (AVX2 + POPCNT, standard IEEE-754 MXCSR), Rust `1.96.1` `--release`
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32 4-bit affine`, `48/48` layers VRAM resident, `27.6 GiB` HostPinned THP Engram, built-in 1-layer MTP drafter, `LEANSONIC_Q38_COMPACT=0`, `C = 1`, `ctx = 8192`, `k_max = 3`)
- **Workloads**: 6 canonical prompts (`conv/code/json × 512/4096`), `128` generated tokens, seeds `1560..=1565`
- **Lean 4 Proofs**: [`spec/LeanSonic/Proofs/Qwen38TopPExpHist1658.lean`](../../spec/LeanSonic/Proofs/Qwen38TopPExpHist1658.lean) (`12,875` theorems / `228` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Critical Domain `100.0%` all 4 axes / `0` magic, Aeneas `11/11` PASS)

---

## 1. Keep-or-Revert Verdict (Strict `#1658` Gate)

| Arm | Mechanism | Main `T=1.0, k=0, p=0.95` Geomean (`36` Paired ABBA Blocks) | Paired `95% CI` | Flat `T=2.5, p=0.95` (`18` Pairs) | Hurdle | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | Baseline `Auto` (`#1653 Arm B`: AVX2 prefilter + full candidate comparison sort) | `1.0000` | — | `1.0000` | — | Baseline |
| **Arm B (Uncapped `n`)** | 30-bucket exact `u128` (`2^81`-unit) exponent histogram + prefix partition (`4,096 <= n`) | `0.9270` (`-7.30%` E2E) | `[0.9185, 0.9356]` | `1.0212` (`+2.12%` > `+2.0%` flat gate) | Main `<= 0.98`, Flat `<= 1.02` | Refined |
| **Arm B (Capped `4,096 <= n <= 131,072`)** | Arm B + `O(1)` ultra-flat high-entropy bypass (`n <= 131,072` in `sampling_topp_exp_hist_eligible_1658_ir`) | **`0.9527` (`-4.73%` E2E, `+4.96%` tok/s, `6/6` wins)** | **`[0.9469, 0.9585]`** | **`1.0003` (`+0.03%`, `CI95=[0.9994, 1.0012]`)** | Main `<= 0.98` & `CI95_hi < 1`, Flat/Aux/Ctrl `<= 1.02` | **KEEP (`Auto` default)** |

*Engineering finding*: Uncapped `n >= 4,096` achieved `0.9270` (`-7.30%`) on Main `T=1.0, p=0.95`, but on an ultra-flat `T=2.5, p=0.95` runtime distribution (`-20 * T = -50.0`, where nearly all `248,320` tokens pass Pass-1), scanning `~248,320` items to build the histogram before aborting at `m > n / 2` added `+2.12%` E2E (`> 2.0%` flat ceiling). Adding the Lean-verified `cands_len <= 131,072` (`TOPP_EXP_HIST_MAX_CANDS`) upper bound in `sampling_topp_exp_hist_eligible_1658_ir` eliminates the flat-distribution scan cost in `O(1)` (`1.0212 → 1.0003`, `+0.03%`) while cleanly passing the Main gate (`0.9527 <= 0.98`, `CI95=[0.9469, 0.9585]`, `6/6` workloads & all `6/6` `p95 ITL` improved).

---

## 2. Ceilings-First Preceding Gate (Real `Qwen3.8-Flash-Next Z24` Logit Rows)

Captured across all 6 canonical prompts (`128` generated tokens, seeds `1560..=1565`, `4,382` real logit rows total):

| Condition | Row Kind | Rows | Avg `n` | Certified (`n >= 4,096`) | Avg `m` (Sorted) | Avg `r` (Kept) | Fallback Breakdown (`n<4k / range / earlyPU / m>n/2 / uncert`) | Arm A Sort (ms) | Arm B Hist+Sort (ms) | Non-Overlapped Savings (`% E2E`) | Parity Mismatches |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **`T=1.0, k=0, p=0.95`** (Main, sum E2E `5,237.1 ms`) | `q_draft` | `688` | `22,363.2` | **`296 / 313` (`94.6%`)** | `14.0` | `11.2` | `375 / 0 / 1 / 0 / 16` | `277.68` | `44.92` | **`232.76 ms` (`4.44%`)** | **`0`** |
| **`T=1.0, k=0, p=0.95`** (Main) | `p_target` | `766` | `11,104.1` | **`301 / 304` (`99.0%`)** | `81.6` | `72.9` | `462 / 0 / 0 / 0 / 3` | `147.91` | `20.14` | **`127.76 ms` (`2.44%`)** | **`0`** |
| **`T=1.0, k=0, p=0.95`** (Combined) | `q + p` | `1,454` | — | **`597 / 617` (`96.8%`)** | — | — | — | `425.59` | `65.06` | **`360.52 ms` (`6.88% >> 2.0%`)** | **`0`** |
| **`T=0.8, k=0, p=0.90`** (Aux, sum E2E `4,775.9 ms`) | `q + p` | `1,467` | `3,344 / 1,250` | `165` rows | — | — | — | — | — | `42.04 ms` (`0.88%`) | **`0`** |
| **`T=0.8, k=0, p=0.99`** (Aux, sum E2E `5,286.6 ms`) | `q + p` | `1,461` | `3,078 / 1,175` | `69` rows (`earlyPU=25`) | — | — | — | — | — | `7.81 ms` (`0.15%`) | **`0`** |

---

## 3. Physical Blackwell Interleaved ABBA Results

### A. Main Condition (`T = 1.0, k = 0, p = 0.95`, `6` ABBA Pairs/Workload = `36` Paired Blocks)

| Workload | Arm A Median E2E (ms) | Arm B Median E2E (ms) | `B / A` Ratio | Arm A `p95 ITL` (ms) | Arm B `p95 ITL` (ms) | `p95` Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv_512` (seed `1560`) | `953.32` | `895.09` | **`0.9389`** (`-6.11%`) | `16.102` | `15.546` | `0.9654` |
| `code_512` (seed `1561`) | `837.43` | `808.97` | **`0.9660`** (`-3.40%`) | `13.240` | `13.116` | `0.9906` |
| `json_512` (seed `1562`) | `852.84` | `826.47` | **`0.9691`** (`-3.09%`) | `16.332` | `16.283` | `0.9970` |
| `conv_4096` (seed `1563`) | `982.91` | `908.36` | **`0.9242`** (`-7.58%`) | `19.021` | `16.986` | `0.8930` |
| `code_4096` (seed `1564`) | `763.34` | `724.83` | **`0.9496`** (`-5.04%`) | `10.929` | `10.280` | `0.9406` |
| `json_4096` (seed `1565`) | `778.22` | `751.98` | **`0.9663`** (`-3.37%`) | `15.617` | `14.985` | `0.9595` |
| **Geomean (`36` pairs)** | — | — | **`0.9527`** (`-4.73%`, `CI95=[0.9469, 0.9585]`) | — | — | **All `6/6` improved** |

### B. Auxiliary, Flat High-Entropy & Control Conditions

| Suite / Check | Pairs | Arm A Median (ms) | Arm B Median (ms) | Geomean / Ratio `B / A` | Paired `95% CI` | Status (`<= 1.02`) |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **Aux `T = 0.8, k = 0, p = 0.90`** (`6` prompts) | `18` | — | — | **`0.9891`** (`-1.09%`) | `[0.9852, 0.9931]` | PASS |
| **Aux `T = 0.8, k = 0, p = 0.99`** (`6` prompts) | `18` | — | — | **`0.9991`** (`-0.09%`) | `[0.9983, 0.9999]` | PASS |
| **Flat `T = 2.5, k = 0, p = 0.95`** (`6` prompts) | `18` | — | — | **`1.0003`** (`+0.03%`) | `[0.9994, 1.0012]` | PASS |
| `ctrl_greedy` (`T = 0`) | `3` | `899.98` | `899.66` | `0.9996` (`-0.04%`) | — | PASS |
| `ctrl_k32_p95` (`T = 0.8, k = 32, p = 0.95`) | `3` | `822.09` | `822.06` | `1.0000` (`0.00%`) | — | PASS |
| `ctrl_k64_p95` (`T = 0.8, k = 64, p = 0.95`) | `3` | `822.24` | `822.15` | `0.9999` (`-0.01%`) | — | PASS |
| `ctrl_k0_p1` (`T = 1.0, k = 0, p = 1.0`, `#1637/#1646`) | `3` | `1,517.67` | `1,517.85` | `1.0001` (`+0.01%`) | — | PASS |
| `ctrl_short16` (`16` gen, `T = 1.0, k = 0, p = 0.95`) | `3` | `163.71` | `149.48` | **`0.9131`** (`-8.69%`) | — | PASS |
| **Extra Resident VRAM / Extra CUDA Graphs / Vocab Arrays** | — | `76,115,345,408 B` | `76,115,345,408 B` | **`+0 B` / `0` / `0`** (`600 B` stack) | — | PASS |
| **1,000-Iter Host RSS Delta (Cert + Fallback Alternating)** | — | `62,494,368 KiB` | `62,494,368 KiB` | **`0 KiB`** | — | PASS |

---

## 4. `0-ULP` Correctness & Reproducibility

- **GPU Replay Parity (`A == B` across all 6 canonical prompts + fixed `k = 3` + recorded widths)**:
  - `conv_512` (`sha=c76d36055a22c694`), `code_512` (`sha=cb62fde773e8267b`), `json_512` (`sha=5ef544d58bd89db2`), `conv_4096` (`sha=5dc6f0c950297e49`), `code_4096` (`sha=aee61fd4a58343bb`), `json_4096` (`sha=8459daf63779166d`) — exact bit-for-bit match on `out_tokens`, `accept_counts`, `rollback_rows`, `widths`, `mtp_pos_end`, `mtp_last_conf_bits`, and `final_logits_sha`.
- **CPU Oracle, Counterexamples & 20,000-Row Stress (`crates/leansonic-core/tests/qwen38_1658_topp_exp_hist.rs`)**:
  - `3/3` PASS covering `#1013` / `#1020` / `#1030` (`34 -> 33`), all 30 exponent bucket boundaries (`2^-29..1.0`), adjacent `f32` cutoff values, multi-way ties, `NaN`/`-Inf`, `max = -0.0`, underflow (`-999`), post-swap fallback permutation recovery, and `4,000` rows × `p ∈ {0.5, 0.9, 0.95, 0.99, 1 - 2^-24}` = `20,000` randomized rows (`0` mismatches).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_Q38_COMPACT=0 \
  BENCH_1658_MODEL=/models/canonical/qwen38-z24 \
  cargo test --release -p leansonic-core --test gpu_1658_qwen38_topp_exp_hist -- --ignored --nocapture
```
