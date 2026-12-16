# Issue #1019 — Guided Speculative Verify Identical-Window Multi-Row Masked `CertHead` (`2 <= b <= 8`, `0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `BF16 lm_head`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` + `#986` + `#987` + `#988` + `#1002` enabled)
- **Implementation**:
  - `crates/leansonic-core/src/qwen4_mtp.rs` (`match_guided_identical_window_mask_1019` + dispatch in `record_verify_forward_range_with_head`, checked strictly AFTER `#969`, returning `finish_aux(true)` to preserve `#953` committed-row `read_logits()` reconstruction).
  - `crates/leansonic-core/src/qwen4_gpu/slot_masks_897.rs` (`guided_identical_window_mode_1019`, default `3` = Arm D `2..=8`).
  - `crates/leansonic-core/src/qwen4_gpu/tests.rs` (`q4_cert_head_masked_0ulp_edge_cases_806` extended to multi-row `m = 2..=8` GPU edge-case parity).
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.identical_window_masked_argmax_per_row_equiv_1019`, `identical_window_one_bit_or_forced_rejects_1019` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Pre-Implementation Diagnostics, Window Hit Rate & Per-Width GPU Head Speedup (`RTX PRO 5000`)

When a resident greedy BF16-head guided verify window (`2 <= b <= 8`, `certified_rounding = false`) has ALL `b` rows (including the bonus row) non-forced (`Some(bs)`), vocabulary length `Q4_VOCAB`, bit-identical `as_u32_slice()` across all `7,760` `u32` words, and strictly `> 1` eligible token after `forbid_id`, Arm D uploads `row_masks[0]` ONCE (`31,040 B`) to the existing `d_allow_bitset` and invokes the existing multi-row `Q4CertHeadGpu::enqueue_greedy_masked(..., m_rows = b, ...)` (`0 B` extra VRAM, `0 B` extra pinned memory, `0` new CUDA Graph captures):

- **Natural Identical-Mask Window Hit Rate** (`PRIMARY_LONG_DESC`, strict JSON `address` + `description`, `384` tokens): **`246 / 248` (`99.2%`)** (`b = 8`: `243 / 245` = `99.2%`, `b = 2, 3, 4`: `1/1` each).
- **CPU Exact 8×31 KiB Bitset Comparison Latency**: **`1.96 µs`** median.
- **Per-Width Head-Only & Full Verify-Step GPU Speedup (`RTX PRO 5000 72 GB`, `0` suspects, `0` overflows)**:

| Width (`b`) | Isolated Head Arm A (`µs`) | Isolated Head Arm D (`µs`) | Head Δ (`%`) | Full 40-Layer Verify Step Arm A → D (`µs`) | Step Δ (`µs` / `%`) | Suspects (`m = 0..b-1`) |
|---:|---:|---:|---:|---:|---:|---|
| `b = 2` | 517.5 | **260.7** | **-49.6%** | 5,381.8 → **5,122.2** | -259.6 (`-4.82%`) | `[0, 0]` |
| `b = 3` | 774.9 | **262.1** | **-66.2%** | 6,242.3 → **5,725.9** | -516.5 (`-8.27%`) | `[0, 0, 0]` |
| `b = 4` | 963.4 | **265.5** | **-72.4%** | 6,913.5 → **6,215.2** | -698.3 (`-10.10%`) | `[0, 0, 0, 0]` |
| `b = 5` | 996.5 | **266.5** | **-73.3%** | 7,339.0 → **6,613.6** | -725.5 (`-9.88%`) | `[0, 0, 0, 0, 0]` |
| `b = 6` | 1,033.4 | **267.3** | **-74.1%** | 8,015.7 → **7,242.9** | -772.8 (`-9.64%`) | `[0, 0, 0, 0, 0, 0]` |
| `b = 7` | 1,065.9 | **269.3** | **-74.7%** | 8,393.5 → **7,586.9** | -806.6 (`-9.61%`) | `[0, 0, 0, 0, 0, 0, 0]` |
| `b = 8` | 1,105.3 | **269.7** | **-75.6%** | 8,776.2 → **7,930.4** | -845.9 (`-9.64%`) | `[0, 0, 0, 0, 0, 0, 0, 0]` |

---

## 2. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#1002` Baseline)

Arm A = baseline, Arm B = `2 <= b <= 3` only, Arm C = `4 <= b <= 8` only, Arm D = `2 <= b <= 8` (adopted default):

| Workload (`RTX PRO 5000 72 GB`) | Arm Comparison | Pairs (`N`) | Arm A (tok/s) | Candidate (tok/s) | Median Δ | Paired `95% CI` | Wins | `p95 ITL` A → Cand (ms) | `TTFT` A → Cand (ms) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Primary: Long Free-Text Strict JSON (`384` tok)** | A vs B (`2..=3`) | 10 | 261.36 | 267.56 | **+2.38%** | `[+2.37%, +2.38%]` | **10/10** | 6.22 → **5.96** | 25.40 → 25.40 |
| **Primary: Long Free-Text Strict JSON (`384` tok)** | A vs C (`4..=8`) | 10 | 261.14 | 264.39 | **+1.25%** | `[+1.24%, +1.25%]` | **10/10** | 6.23 → 6.22 | 25.44 → 25.44 |
| **Primary: Long Free-Text Strict JSON (`384` tok)** | **A vs D (`2..=8`)** | 10 | 261.12 | **270.73** | **+3.68%** | **`[+3.67%, +3.69%]`** | **10/10** | **6.22 → 5.97 (`-4.0%`)** | 25.45 → 25.44 |
| Control: `forbid_thinking = false` (`384` tok) | A vs D | 6 | 261.11 | **270.66** | **+3.66%** | `[+3.65%, +3.67%]` | **6/6** | 6.22 → **5.97** | 25.44 → 25.45 |
| Control: `#988` 2-Branch Shipping `anyOf` | A vs D | 6 | 278.60 | **282.99** | **+1.58%** | `[+0.26%, +2.55%]` | **6/6** | 17.33 → 17.28 | 24.69 → 24.69 |
| Control: `#987` Depth-8 `json_object` Invoice (`384` tok) | A vs D | 6 | 417.22 | **422.69** | **+1.31%** | `[+1.30%, +1.32%]` | **6/6** | 5.18 → 5.18 | 24.33 → 24.33 |
| Control: Strict 3-City JSON | A vs D | 6 | 461.75 | **466.96** | **+1.13%** | `[+0.79%, +1.73%]` | **6/6** | 5.27 → 5.26 | 24.53 → 24.53 |
| Control: `enum32` (`#969` priority verified) | A vs D | 6 | 764.65 | 764.57 | -0.01% | `[-0.04%, +0.01%]` | 1/6 | 1.46 → 1.46 | 24.12 → 24.12 |
| Control: Unconstrained | A vs D | 6 | 270.27 | 270.28 | +0.01% | `[+0.00%, +0.01%]` | 5/6 | 6.02 → 6.02 | 25.43 → 25.44 |

---

## 3. Gate 3 `0-ULP` Parity, 3-Tool Compute Sanitizer & Resource Summary
- **5-Way End-to-End `0-ULP` Parity (`len = 384`, `steps = 246`)**: `spec = 0 == Arm A == Arm B == Arm C == Arm D` across all `384/384` generated tokens AND all `248,320/248,320` final `read_logits()` floats (`0-ULP` exact).
- **Mid-Window Rejection & Full-Acceptance `read_logits()` Parity**: Verified `Arm A == Arm D` on `b = 2, 3, 4, 8` across both full-accept and mid-window-reject paths (`248,320/248,320` exact).
- **Multi-Row `2..=8` GPU Edge-Case Parity (`q4_cert_head_masked_multirow_0ulp_1019`)**: Verified distinct per-row inputs, exact ties (`12345 == 67890`), `forbid_id`, `+0.0` / `-0.0` suspect overflow (`> 16,384`), `NaN`, empty/all-`-∞`, and 1-bit mask flip against dense BF16 reference across every width `m = 2..=8`.
- **Compute Sanitizer (All 3 Tools)**:
  - `compute-sanitizer --tool memcheck --padding 65536` (both full `Qwen4` E2E & `q4_cert_head_masked_multirow_0ulp_1019`): **`0 errors`**
  - `compute-sanitizer --tool racecheck` (`q4_cert_head_masked_multirow_0ulp_1019`): **`0 hazards displayed (0 errors, 0 warnings)`**
  - `compute-sanitizer --tool synccheck` (`q4_cert_head_masked_multirow_0ulp_1019`): **`0 errors`**
- **Memory & Graph Budget**: Extra GPU VRAM **`0 B`** (`22.18 GiB` unchanged), extra pinned host memory **`0 B`**, extra CUDA Graph captures **`0`**.
- **All Issue `#1019` Adoption Criteria Satisfied**: Head latency `-49.6%..-75.6%` (`>= 10%`), Primary E2E tok/s `+3.68%` (`>= 1%`, 95% CI `[+3.67%, +3.69%] > 0`, `10/10` wins), all 6 controls positive or within `0.01%` (`<= 1%`), `p95 ITL` improved/flat, `TTFT` flat.
