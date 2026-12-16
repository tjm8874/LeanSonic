# Issue #969 — Guided Few-Allowed Direct Sparse BF16 LM-Head (`q4_cert_head_few_allowed_bf16`, `0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, BF16 LM-Head, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` enabled)
- **CUDA Kernel**: `q4_cert_head_few_allowed_bf16` (`kernels/include/qwen4/05_spec_verify_and_mask.cuh`)
  - Parameter pack `Q4FewAllowedPlan969` (`2,076 B`, `align 4`, passed by value — `0 B` extra VRAM, `0` per-window H2D memcpy, `0` new CUDA Graph captures).
  - Resource usage (`sm_120a` & `sm_121a`): `REG: 66`, `STACK: 0`, `LOCAL: 0`, `STL/LDL: 0`, `SHARED: 9,280 B` (`8,256 B` user + `1,024 B` driver, well inside Blackwell `64 KiB` carveout), `CONSTANT[0]: 2,996 B`, `audit_ptx_lean.py: PASS`.
- **Rust Extraction & Dispatch**: `build_guided_few_allowed_plan_969` & `record_verify_forward_range_with_head` (`crates/leansonic-core/src/qwen4_mtp.rs`), returning `finish_aux(true)` to preserve `#953` `read_logits()` `0-ULP` reconstruction.
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.few_allowed_extract_mem_iff_969` & `few_allowed_sparse_argmax_equiv_969` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`).

---

## 1. Pre-Implementation Audit & Head-Only Speedup (`RTX PRO 5000`)

- **32-Field Enum `["ok","err","hold"]` Strict JSON**: `37/37` (`100%`) speculative verify windows have `non_forced >= 5` (bypassing `CertHead`'s `non_forced <= 3` cap and hitting full `248,320`-row dense BF16 `lm_head_launch`) while every non-forced row has `2 <= allowed_count <= 9` (`<= T = 64`).
- **3-City × 6-Field Control**: `6/27` (`22%`) windows have `non_forced >= 4` and `max_allowed <= 11`.
- **Head-Only GPU Kernel Latency (`b = 8, T = 9`, `RTX PRO 5000`)**:
  - Dense `q4_bf16_gemv_b8` + `q4_argmax_vocab`: **`867.8 µs`**
  - Sparse `q4_cert_head_few_allowed_bf16`: **`2.6 µs`** (**`335.4×` faster, `-99.70%`**)

---

## 2. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#957` + `#958` ON)

| Workload | Pairs (`N`) | Arm A (tok/s) | Arm B (`#969`, tok/s) | Median Δ | Paired Mean Δ (`95% CI`) | Wins | `p95 ITL` (ms) | `TTFT` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary: `enum32` (`#968` OFF)** | 10 | 656.07 | **716.23** | **+9.17%** | **`+9.13%` `[+9.09%, +9.17%]`** | **10/10** | 1.70 → 1.69 | 23.52 → 23.52 |
| **Primary: `enum32` (`#968` ON)** | 10 | 656.04 | **715.78** | **+9.11%** | **`+9.09%` `[+9.04%, +9.14%]`** | **10/10** | 1.70 → 1.70 | 23.53 → 23.53 |
| Control: 3-City (`#968` OFF) | 6 | 455.12 | **463.58** | **+1.86%** | `+2.03%` `[+1.34%, +2.72%]` | **6/6** | 5.77 → **5.26** | 24.45 → 24.45 |
| Control: 3-City (`#968` ON) | 6 | 452.92 | **458.85** | **+1.31%** | `+1.31%` `[+0.98%, +1.64%]` | **6/6** | 5.81 → **5.29** | 24.47 → 24.47 |
| Control: Unconstrained | 6 | 273.90 | 273.88 | -0.01% | `-0.00%` `[-0.01%, +0.01%]` | 2/6 | 6.17 → 6.17 | 23.43 → 23.43 |

---

## 3. Gate 3 Numerical Parity (`0-ULP`) & 3-Tool Compute Sanitizer

- **End-to-End Reference Parity**: `enum32` `Arm A == Arm B == spec=0` across all `258` emitted token IDs and all `248,320` final `read_logits()` elements (`0-ULP` bit-exact).
- **Standalone Edge-Case Parity vs Dense `q4_bf16_gemv_b8` + `q4_mask_logits_allow_bitset` + `q4_argmax_vocab`**:
  - Row 0 (`±0.0f` tie: `-0.0f @ 10` vs `+0.0f @ 20`): `10 == 10` (`PASS`)
  - Row 1 (Exact finite tie: `2.0f @ 50` vs `2.0f @ 100`): `50 == 50` (`PASS`)
  - Row 2 (`NaN @ 200` vs `-5.0f @ 201`, `-2.0f @ 202`): `202 == 202` (`PASS`)
  - Row 3 (All `-inf` / `NaN`): `0 == 0` (`PASS`)
  - Rows 4..7 (Non-uniform BF16 weights, `T = 64` full 8-warp strided reduction): `4/4` bit-exact (`PASS`)
- **Compute Sanitizer (All 3 Tools)**:
  - `compute-sanitizer --tool memcheck --padding 65536` (both full `Qwen4` E2E & standalone edge harness): **`0 errors`**
  - `compute-sanitizer --tool racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
- **Memory**: `0 B` extra VRAM (`22.18 GiB` unchanged), `0` per-window pinned allocations, `0` new CUDA Graph captures.
