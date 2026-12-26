# Issues `#1518` & `#1519` — Dory2.0-4B Width-7 Suffix WY-Workspace History & `P > 16,384` Short-Generation 2-Slice Reverse Suffix Scan

- **Date**: 2026-12-26
- **Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf` (`SoA W8A8`, `BF16` prefill/KV, `PerLoop`, `K=4`, `d=1`, `gamma=4` fixed, Suffix ON, `C=1` greedy, `ctx=24,576`, `chunk=4,096`)
- **Extra Resident GPU VRAM**: **`+0 B`** (`0` new device buffers, `0` new CUDA kernels)

## 1. Formal Verification (Gate 1) & Coverage (Gate 2)

- **Module**: `spec/LeanSonic/Proofs/Dory2WyHistAndShortSuffix1518_1519.lean` (`11,203` Lean 4 theorems / `181` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings)
- **Proven Theorems**:
  - **`#1518` (`wy_gdp_ws` Width-7 Suffix History)**:
    - `dory2_wy_hist_layout_fits_4096_1518`: `73 × 7 × (786,432 B GDP + 135,168 B Conv) = 470,937,600 B <= 530,055,168 B` (`chunk_cap = 4,096`), 256-byte aligned.
    - `dory2_wy_hist_gdp_in_bounds_and_aligned_1518`, `dory2_wy_hist_conv_in_bounds_and_aligned_1518`, `dory2_wy_hist_gdp_pairwise_disjoint_1518`, `dory2_wy_hist_conv_pairwise_disjoint_1518`, `dory2_wy_hist_gdp_conv_disjoint_1518`: all `73 × 7 × 2 = 1,022` regions are pairwise disjoint and strictly inside `[0, 470,937,600)`.
    - `dory2_wy_hist_rollback_step_in_bounds_1518`: every rejection `1 <= emitCount < 8` restores `emitCount - 1 < 7` strictly in bounds, leaving `verify_gdp_hist`/`verify_conv_hist` Row 6 & Row 7 untouched.
    - Exports `dory2_wy_hist_eligible_1518_ir`, `dory2_wy_hist_gdp_off_1518_ir`, `dory2_wy_hist_conv_off_1518_ir`.
  - **`#1519` (`P > 16,384`, `max_tokens 4..8` 2-Slice Reverse Top-16 Suffix Scan)**:
    - `dory2_fifo_evict_cap16_eq_reverse_take16_1519`: proves `(fifoBuild1519 16 all).reverse = all.reverse.take 16`, guaranteeing bit-exact candidate sequence equivalence with `Dory2SuffixDrafter` (including current & previous positions in the 16-entry FIFO count).
    - `dory2_two_slice_get_left_1519` & `dory2_two_slice_get_right_1519`: virtual 2-slice `(prompt, generated)` indexing parity.
    - Exports `dory2_short_suffix_scan_eligible_1519_ir` & `dory2_short_suffix_need_query_1519_ir`.
- **Aeneas Pilot (`#1499`)**: `11/11` PASS; unit tests (`red_green_1518_wy_hist_layout_disjoint_and_aligned`, `red_green_1519_two_slice_reverse_scan_matches_hashmap_drafter_exact`) PASS.

## 2. Physical Dual-Blackwell Results (`100% 0-ULP`, `N=12` Interleaved ABBA, `144/144` Wins)

### `#1518`: Colliding `19,600`-Token `rep_doc` Fork (`C = 16,384`, `128`-Tok Decode, `12` `g=7` Suffix Rounds)

| Physical GPU (Blackwell `sm_120a`) | `0-ULP` (Graph ON & OFF) | Row 6 & Row 7 Survival | Fork TTFT (Arm A → Arm B) | TTFT Delta / Wins | 128-Tok E2E (Arm A → Arm B) | E2E Delta / Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 5000 72 GB Blackwell** | **`100% 0-ULP`** | `Row6=16,384`, `Row7=OK` | `4,034.96 → 743.98 ms` | **`-81.56%` (`5.42×`, `12/12`)** | `4,837.36 → 1,546.52 ms` | **`-68.03%` (`3.13×`, `12/12`)** |
| **RTX PRO 4500 32 GB Blackwell** | **`100% 0-ULP`** | `Row6=16,384`, `Row7=OK` | `5,600.72 → 1,005.49 ms` | **`-82.05%` (`5.57×`, `12/12`)** | `6,772.79 → 2,177.01 ms` | **`-67.86%` (`3.11×`, `12/12`)** |

*(Negative control verified on both GPUs: disabling `#1518` invalidates Row 6 to `0` on the same `g=7` workload while preserving Row 7.)*

### `#1519`: Row-7 Exact Resend (`P = 19,600`, `max_new ∈ {4, 8}`, `0` `O(P)` Host Allocations)

| Physical GPU | Workload | `max_new` | Suffix CPU (Arm A → Arm B) | Suffix CPU Delta / Wins | Resend E2E (Arm A → Arm B) | E2E Delta / Wins |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 5000 72 GB** | `prose_19600` | `4` | `1.271 → 0.005 ms` | **`-99.57%` (`12/12`)** | `40.06 → 38.69 ms` | **`-3.43%` (`12/12`)** |
| **RTX PRO 5000 72 GB** | `prose_19600` | `8` | `1.299 → 0.011 ms` | **`-99.17%` (`12/12`)** | `81.74 → 80.32 ms` | **`-1.73%` (`12/12`)** |
| **RTX PRO 5000 72 GB** | `rep_19600` | `4` | `0.349 → 0.000 ms` | **`-99.97%` (`12/12`)** | `16.01 → 15.68 ms` | **`-2.10%` (`12/12`)** |
| **RTX PRO 5000 72 GB** | `rep_19600` | `8` | `0.348 → 0.000 ms` | **`-99.97%` (`12/12`)** | `21.82 → 21.47 ms` | **`-1.61%` (`12/12`)** |
| **RTX PRO 4500 32 GB** | `prose_19600` | `4` | `1.299 → 0.004 ms` | **`-99.66%` (`12/12`)** | `47.72 → 46.28 ms` | **`-3.02%` (`12/12`)** |
| **RTX PRO 4500 32 GB** | `prose_19600` | `8` | `1.302 → 0.011 ms` | **`-99.17%` (`12/12`)** | `113.45 → 112.16 ms` | **`-1.14%` (`12/12`)** |
| **RTX PRO 4500 32 GB** | `rep_19600` | `4` | `0.348 → 0.000 ms` | **`-99.97%` (`12/12`)** | `22.05 → 21.70 ms` | **`-1.60%` (`12/12`)** |
| **RTX PRO 4500 32 GB** | `rep_19600` | `8` | `0.347 → 0.000 ms` | **`-99.97%` (`12/12`)** | `31.36 → 31.00 ms` | **`-1.14%` (`12/12`)** |

## 3. Compute Sanitizer (Gate 5)

- `compute-sanitizer` 4-tool sweep (`memcheck --padding 65536`, `synccheck`, `initcheck`, `racecheck`) on physical Blackwell GPUs (`DORY2_1518_1519_MODE=sanitizer`, covering WY-hist `g=7` Graph ON & OFF + rollback + Row-6 fork restore + `#1519` Row-7 resend): **`0 errors` across all 4 tools**.

## 4. Reproduction

```bash
# Unit + differential regression tests (Gate 3/5)
cargo test -p leansonic-core --lib dory2_gpu::suffix_spec::tests

# Physical Blackwell 0-ULP + N=12 ABBA
DORY2_TEST_GGUF=./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf \
  DORY2_1518_1519_N=12 cargo test --release -p leansonic-core --lib \
  dory2_gpu::sol_bench::tests::gpu_1518_1519_wy_hist_and_short_suffix_dual_blackwell \
  -- --ignored --exact --nocapture
```
