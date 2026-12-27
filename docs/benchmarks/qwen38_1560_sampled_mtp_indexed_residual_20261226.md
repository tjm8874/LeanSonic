# Issue `#1560` — Qwen3.8 Sampled MTP Indexed `O(V + |p| + |q|)` Residual Lookup Receipt (`2026-12-26`)

## 1. Summary & Formal Verification (`Gate 1`)

- **Problem**: In `spec_decode_tokens_sampled` (`crates/leansonic-core/src/qwen38_mtp.rs`), running `SamplingConfig { temperature: 1.0, top_k: 0, top_p: 1.0 }` produces full-vocabulary sparse distributions (`|p| = |q| = 248,320`). On rejection, `leviathan_verify_step` performed linear `sparse_prob` lookup for every token in `p`, executing `V(V+1)/2 = 30,831,535,360` ID comparisons (~`5.82 s` per single rejection).
- **Lean 4 SSOT (`spec/LeanSonic/Proofs/SpecSamplingIndexedResidual1560.lean`)**:
  - `11,657` audited Lean 4 theorems across `191` project modules (`0 sorry`, `0` custom axioms, `0` faithfulness violations, Aeneas `11/11` GREEN).
  - Proves `indexed_lookup_eq_linear_first_1560`, `indexed_residual_preserves_order_and_mass_1560`, and `indexed_residual_small_dist_fail_closed_1560`, and emits `LowRustIR` guards (`spec_indexed_residual_eligible_1560_ir`, `spec_indexed_residual_id_in_bounds_1560_ir`, `spec_indexed_residual_need_alloc_1560_ir`) keeping `spec_sampling.rs` Critical Domain at **`100.0%`** verified across all 4 axes (`0` magic literals).
- **Runtime Design**:
  - Public `leviathan_verify_step` is completely unchanged (preserving duplicate-ID first-match semantics for arbitrary callers).
  - Internal `leviathan_verify_step_bounded_unique_1560` checks acceptance first (`0` overhead on accept), bypasses table allocation whenever `|p| * |q| < 1 << 20`, and on eligible rejections scatters unique in-bounds `draft_q` IDs into a single reusable `scratch_q: Vec<f64>` (`1,986,560 B` for `V = 248,320`), runs the exact same residual accumulation/normalization/CDF loop, and zeroes only touched `draft_q` indices in `O(|q|)`.

## 2. Physical Blackwell Verification (`RTX PRO 5000 72 GB Blackwell`, `Qwen3.8-Flash-Next Z24`)

- **Configuration**: `C = 1`, `ctx = 8192`, `k_max = 3`, built-in 1L MTP (`compact` disabled), `taskset -c 0-3`, `0-ULP` bit-exact comparison.

### Stage 1 — Live Production Support Sizes & Rejection Rates (`T = 1.0, top_k = 0, top_p = 1.0`, `max_new = 128`)

| Prompt | `|p|` Range | `|q|` Range | Verify Checks | Rejections | Rejection Rate | Indexed Residual Total | Total Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conv_512` | `[248320..248320]` | `[248320..248320]` | 105 | 18 | 17.1% | 17.69 ms | 2,290.2 ms |
| `code_512` | `[248320..248320]` | `[248320..248320]` | 112 | 33 | 29.5% | 26.99 ms | 2,615.4 ms |
| `json_512` | `[248320..248320]` | `[248320..248320]` | 107 | 22 | 20.6% | 21.74 ms | 2,395.3 ms |
| `conv_4096` | `[248320..248320]` | `[248320..248320]` | 111 | 34 | 30.6% | 32.65 ms | 2,705.2 ms |
| `code_4096` | `[248320..248320]` | `[248320..248320]` | 112 | 39 | 34.8% | 35.11 ms | 2,870.2 ms |
| `json_4096` | `[248320..248320]` | `[248320..248320]` | 107 | 25 | 23.4% | 20.33 ms | 2,505.9 ms |

### Stage 2 & Stage 3 — `N = 6` Interleaved ABBA Results (`A = linear`, `B = indexed #1560`)

| Benchmark | Parity | Arm A Median (Linear) | Arm B Median (Indexed `#1560`) | Reduction / Speedup | ABBA Wins | Gate Verdict |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **Real `4096 × 4096` Residual** | **`0-ULP` EXACT** | `2.661 ms` | **`0.011 ms`** | **`-99.58%` (`237.5×`)** | **`6/6`** | **PASS (`>= 90%`)** |
| **Real Full-Vocab `248,320 × 248,320` Residual** | **`0-ULP` EXACT** | `5,815.78 ms` | **`1.228 ms`** | **`-99.9789%` (`4,735.7×`)** | **`6/6`** | **PASS (`>= 90%`)** |
| **Live GPU E2E Fixed-Width Replay (`T=1, k=0, p=1`, matched `max_new=16`)** | **`0-ULP` EXACT** | `26,314.1 ms` | **`330.3 ms`** | **`-98.74%` (`79.67×`)** | **`6/6`** | **PASS (`>= 10%, >= 5/6`)** |
| **Control `(T=0.8, k=0, p=0.95)` (`max_new=128`, `p95 ITL`)** | **`0-ULP` EXACT** | `18.57 ms` | **`18.56 ms`** | **`-0.06%`** | — | **PASS (`<= +2%`)** |
| **Control `(T=0.8, k=32, p=1.0)` (`max_new=128`, `p95 ITL`)** | **`0-ULP` EXACT** | `23.93 ms` | **`23.95 ms`** | **`+0.08%`** | — | **PASS (`<= +2%`)** |
| **Greedy Control (`max_new=128`)** | **`0-ULP` EXACT** | — | `757.8 ms` (`168.9 tok/s`) | — | — | **PASS** |
| **Natural Production `spec_decode_tokens_sampled` (`T=1, k=0, p=1`, `max_new=128`)** | **Verified** | — | **`2,172.7 ms` (`58.91 tok/s`)** | `74` cycles, `54/78` acc | — | **PASS** |

- **Note on matched `max_new = 16` in Stage 3**: Single full-vocab linear Arm A rejection measured `5,816.22 ms` (~`5.82 s`), so both Arm A and Arm B in the `N = 6` E2E ABBA used matched `max_new = 16` (`1..9` real rejections per trial; `A` `6.02–52.39 s` vs `B` `0.257–0.468 s`; `p95 ITL` `2,901.8–5,826.6 ms → 20.8–41.2 ms`).

### Stage 5 — Memory, VRAM & CPU Correctness Gates

- **CPU Exhaustive `0-ULP` Suite (`leviathan_indexed_residual_1560_zero_ulp_and_boundaries`)**: `1,024` randomized `(p, q)` pairs (including `64` `p == q` empty-residual cases), threshold `±1` (`1024×1024` vs `1024×1023`), acceptance fast-path (`0` alloc), consecutive `scratch_q` zero-leak reuse, and public duplicate-ID first-match preservation — **PASS (`0` mismatches)**.
- **`#1546` Proposal-Only Width & Chi-Squared Invariance (`hardening_1545_1546`)**: **PASS (3/3)**.
- **GPU Resident VRAM Delta**: **`+0 B`** (pure CPU `Vec<f64>` scratch; zero GPU allocations).
- **CPU Additional Buffer**: **`1,986,560 B`** (`248,320 × 8 B <= 2 MiB`), single reusable allocation.
- **`VmRSS` Stability (100 consecutive full-vocab rejections)**: `62,613,336 KiB → 62,613,336 KiB` (**`+0 KiB`**).

## 3. Reproduction

```bash
# CPU 0-ULP & Lean coverage gates
python3 ci/measure_lean_coverage.py --ratchet
cargo test -p leansonic-core --lib leviathan_indexed_residual_1560 -- --nocapture
cargo test -p leansonic-core --test hardening_1545_1546

# Physical RTX PRO 5000 72 GB live ABBA & 0-ULP verification
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_Q38_MODEL=./weights/qwen38-z24 \
  cargo test -p leansonic-core --release --test gpu_1560_qwen38_sampled_mtp_indexed_residual \
  -- --ignored --nocapture
```
