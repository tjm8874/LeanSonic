# Issue `#806` Verification Receipt — AllowBitset-Aware Certified NVFP4 Proxy Greedy LM Head

- **Date (UTC)**: `2026-12-13`
- **Issue**: `#806` (`Astra Lean調査：Qwen4 の日本語フィルター有効時も許可語彙だけで CertHead の閾値を決め、毎トークンの全語彙 BF16 計算を省く`)
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, Driver `595.99.02`) · `Qwen4-35B-A3B Official NVFP4` (`BF16 lm_head`, resident `CertHead`, `--kv nvfp4`, `--spec 0`, `C=1`, greedy `temp=0`, non-spill `40/40 VRAM`)
- **JSON Receipt**: [`certhead_allow_bitset_806_20261213.json`](./certhead_allow_bitset_806_20261213.json)

---

## 1. Root Cause & Clean-Room Blackwell Design

Previously, enabling `--script-filter ja` (`allow_bitset_active`) bypassed `Q4CertHeadGpu` on every greedy decode step and fell back to full-vocabulary dense BF16 `q4_bf16_gemv` (`[248,320 × 2,048]`, `508 MB` DRAM read/token) + `q4_mask_logits_allow_bitset` + `q4_argmax_vocab` (`852.7 us/step` on `RTX PRO 5000 72GB`).

Issue `#806` leaves all 4 filter-off `q4_cert_head_*` kernels byte-for-byte untouched and introduces 4 dedicated masked kernels in [`kernels/include/qwen4/05_spec_verify_and_mask.cuh`](../../kernels/include/qwen4/05_spec_verify_and_mask.cuh):

1. `q4_cert_head_proxy_scan_mxf4_masked` (`REG:48`, `STACK:0`, `SHARED:11,328 B`, `5 CTAs/SM`): propagates `eligible(v) = allow[v] && v != forbid_id`, adds CTA-uniform (`128`-row) and warp-uniform (`16`-row) empty-tile skips over disallowed vocabulary blocks, and only promotes eligible rows with `score > -inf` into `proxy_best_u64`.
2. `q4_cert_head_seed_cutoff_masked` (`REG:64`, `STACK:0`, `SHARED:9,280 B`): removes unconditional fixed fallback rows `0`/`1`, evaluates only eligible rows in `[seed_base, seed_base + 8)`, and falls back safely to `seed_base = -8`, `tau = -inf` when `proxy_best_u64 == 0` (empty eligible set or non-finite proxy scores).
3. `q4_cert_head_prune_ballot_masked` (`REG:28`, `STACK:0`, `SHARED:1,024 B`, `6 CTAs/SM`): warp-uniform bitset word check (`word != 0`), preserves `U == tau` ties and `NaN`, and excludes only `[seed_base, seed_base + 8)` (never fixed ID `0`/`1`).
4. `q4_cert_head_exact_verify_masked` (`REG:68`, `STACK:0`, `SHARED:9,280 B`): filters both normal suspects (`cnt <= 16,384`) and Graph-safe overflow full-vocab fallback (`cnt > 16,384`) by `eligible(v)`, matching `q4_argmax_vocab` (`0` on empty/all-`-inf` set).
5. **Graph-safe lazy `read_logits()` mask snapshot**: adds persistent `d_logits_dirty_allow_bitset` (`31,040 B` = `30.31 KiB <= 64 KiB` budget) copied asynchronously inside `record_forward_token_range` (captured in CUDA Graphs, `0.96 us` median) so `read_logits()` restores the exact generation-time mask even after subsequent `set_allow_bitset` / `clear_allow_bitset`, code-fence transitions, or sequential requests.

---

## 2. Kernel-Level Head Breakdown (`nsys --cuda-graph-trace=node`, `511` Decode Steps, JA Prose `499 → 512`)

| Head Stage (`511` decode steps, `100%` mask-active) | Arm A (Dense BF16 `lm_head`) | Arm B (Masked `CertHead #806`) | Delta |
| :--- | ---: | ---: | ---: |
| `q4_bf16_gemv` (`lm_head` only) | `421.628 ms` (`825.10 us/step`) | `0.000 ms` | **`-100%`** |
| `q4_mask_logits_allow_bitset` + `q4_argmax_vocab` | `14.123 ms` (`27.64 us/step`) | `0.000 ms` | **`-100%`** |
| `q4_cert_head_prep_act_nvfp4` | `0.000 ms` | `1.484 ms` (`2.90 us/step`) | — |
| `q4_cert_head_proxy_scan_mxf4_masked` | `0.000 ms` | `125.328 ms` (`245.26 us/step`) | — |
| `q4_cert_head_seed_cutoff_masked` | `0.000 ms` | `1.800 ms` (`3.52 us/step`) | — |
| `q4_cert_head_prune_ballot_masked` | `0.000 ms` | `2.784 ms` (`5.45 us/step`) | — |
| `q4_cert_head_exact_verify_masked` | `0.000 ms` | `12.593 ms` (`24.64 us/step`, med `3.81 us`) | — |
| `DtoD` snapshot (`last_logits_x` + `30.3 KiB` bitset) | `0.000 ms` | `0.925 ms` (`1.81 us/step`) | — |
| **Total Decode Head (`511` steps, mean / median)** | **`435.751 ms` (`852.74 us/step`)** | **`144.914 ms` (`283.59 us/step`, med `262.8 us`)** | **`-66.74%` mean / `-69.18%` med (`3.01×–3.24×`)** |

---

## 3. End-to-End `N = 5` Interleaved `ABBA` Results (`RTX PRO 5000 72GB`, `KV NVFP4`, `--spec 0`, `C=1`)

| Workload (`Qwen4-35B-A3B Official NVFP4`) | Filter / Effort | Prompt → Gen | Arm A Median | **Arm B Median** | Delta | Wins | `0-ULP` SHA-256 |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| **JA Prose `512`** (`#585` prompts, `100%` mask-active) | `ja` / `none` | `499 → 512` | `244.65 tok/s` | **`284.72 tok/s`** | **`+16.38%`** | **`5/5`** | `ff9cb01fce669a30` (`PASS`) |
| **JA Prose `4K`** (`#585` prompts, `100%` mask-active) | `ja` / `none` | `4,902 → 512` | `225.70 tok/s` | **`258.07 tok/s`** | **`+14.34%`** | **`5/5`** | `5110227af164e5e6` (`PASS`) |
| **Filter OFF Regression Check** | `off` / `none` | `499 → 512` | `284.42 tok/s` | **`284.16 tok/s`** | **`-0.09%`** | `2/5` | `ff9cb01fce669a30` (`PASS`) |
| **Rust Quicksort Code Gen** (adaptive fence unlock) | `ja` / `none` | `66 → 512` | `290.11 tok/s` | **`292.64 tok/s`** | **`+0.87%`** | **`5/5`** | `d57a199a68620936` (`PASS`) |
| **Mixed JA/EN + Inline Code + Thinking ON** | `ja` / `low` | `74 → 512` | `255.83 tok/s` | **`288.26 tok/s`** | **`+12.68%`** | **`3/3`** | `8f6027cc4626f00a` (`PASS`) |

- **VRAM Delta**: Arm A `22.21 / 71.12 GiB` (`MoE: 40/40 VRAM + 0/40 HostPinned`) vs Arm B `22.21 / 71.12 GiB` (`+31,040 B` / `+0.03 MiB <= +2 MiB`, `<= 64 KiB` extra buffer, `0` spill, `0 OOM`).

---

## 4. Formal Proofs, Edge Cases & Sanitizers

- **Lean 4 (`spec/LeanSonic/Proofs/CertifiedHead.lean`)**: `masked_cert_head_preserves_eligible_argmax_806`, `masked_cert_head_fixed_seed_zero_unsound_806`, `masked_cert_head_snapshot_vram_budget_806` (`0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified` PASS).
- **Edge-Case GPU Unit Test (`q4_cert_head_masked_0ulp_edge_cases_806`)**: `PASS` (`0-ULP` exact vs dense BF16 + `mask_logits_allow_bitset` + `forbid_id` + `argmax_vocab` across ID `0`/`1` disallowed with dominant weights, disallowed global max, exact ties `12345`/`67890`, single eligible token `123457`, empty eligible set & `forbid_id`-only set, `forbid_id` exclusion, and suspect-buffer overflow `cnt > 16,384` full-vocab fallback).
- **Real-Weights Lazy `read_logits()` & CUDA Graph Replay Test (`q4_cert_head_masked_lazy_read_logits_and_graph_806`)**: `PASS` (`0` ULP mismatches across all `248,320` logits after mask overwrite, `clear_allow_bitset`, code-fence toggle off/on, Graph capture/replay, and sequential `reset()`).
- **Sanitizers (`RTX PRO 5000 72GB`)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `q4_cert_head_masked_0ulp_edge_cases_806`: **`0 errors`**.
  - `compute-sanitizer --tool synccheck --error-exitcode 77` on `q4_cert_head_masked_0ulp_edge_cases_806`: **`0 errors`**.
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on full CLI `-p ... --kv nvfp4 --spec 0 --script-filter ja --effort none --max-tokens 32`: **`0 errors`**.
- **Target Architecture Cubins**: `nvcc -arch=sm_120a -cubin` and `nvcc -arch=sm_121a -cubin` clean (`0` errors, `STACK:0`, `LOCAL:0`).
