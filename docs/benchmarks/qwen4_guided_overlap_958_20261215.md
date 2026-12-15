# Issue #958 Receipt — Qwen4 Guided Speculative Verify 40-Layer CUDA Graph + Same-Window Mask Overlap

- **Date:** 2026-12-15
- **Hardware:** NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs, 72 GB GDDR7, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model & Config:** `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, 40/40 VRAM, `0/40` HostPinned, `22.18 GiB` VRAM, FP16 KV, `max_ctx=4096`, `forbid_thinking=true`, `temp=0.0`) + 5-layer `DFlash 2` (`C=1`, `cap=7`, strict 3-city × 6 required fields JSON Schema, `188` output tokens across `42` speculative windows)
- **Test Harness:** `crates/leansonic-core/tests/guided_spec_gpu_942.rs::gpu_qwen4_guided_verify_graph_mask_overlap_958`

## 1. Pre-Implementation Bottleneck Measurement (Post-`#957` Baseline)

Before implementing overlap, per-window CPU mask-construction time `H` (`build_guided_row_masks_958`), 40-layer body GPU time `G`, Graph launch overhead, and `min(H, G_rem)` were measured across all 42 warm Arm B windows:

| Metric (Warm 42-Step Guided Window) | Measured Value |
|---|---:|
| Verify Body CUDA Graph Hit Rate | **`42 / 42` (`100.0%`)** |
| `∑H` (CPU row-mask + `hUnique` + clone) | **`142.642 ms`** (`avg 3.396 ms`, `max 12.386 ms`) |
| `∑G` (40-layer target body GPU time) | **`316.309 ms`** (`avg 7.531 ms`) |
| `∑cuGraphLaunch` (CPU launch overhead) | **`0.233 ms`** (`5.5 µs / step`) |
| `∑min(H, G_rem)` (overlap ceiling) | **`116.021 ms`** (`22.9%` of total decode wall, `+29.7%` ceiling) |

## 2. Main `N=10` Interleaved ABBA & 2×2 Matrix (`#957` × `#958`)

Every paired ABBA iteration interleaves `A → Cand → Cand → A` after full Graph warmup (`N=10` pairs for main & separation, `N=6` for short-window & unguided controls, `N=4` for Graph-disabled fallback). All `10/10` pairs produce `0-ULP` identical `188` tokens.

### 2×2 Synergy Matrix (`#957` Literal 2nd-Byte Index × `#958` Graph/Mask Overlap)

| `#957` | `#958` Overlap | Median `tok/s` (`N=10`) | `p95 ITL` | `TTFT` | Speedup vs Pre-`#957` | Marginal `#958` Delta (`95% CI`, Wins) |
|---|---|---:|---:|---:|---:|---|
| OFF | OFF (Arm A) | `86.04 tok/s` | `34.57 ms` | `24.45 ms` | `1.00×` | — |
| OFF | ON (Arm C) | `92.01 tok/s` | `33.27 ms` | `24.46 ms` | `1.07×` (`+6.94%`) | **`+6.94%`** (`mean +7.10%`, `[+6.56%, +7.65%]`, **`10/10`**) |
| ON | OFF (Arm A) | `366.08 tok/s` | `6.24 ms` | `24.41 ms` | `4.25×` (`+325.5%`) | — |
| **ON** | **ON (Arm C)** | **`449.33 tok/s`** | **`5.77 ms`** | **`24.40 ms`** | **`5.22×` (`+422.2%`)** | **`+22.74%`** (`mean +22.81%`, `[+22.61%, +23.02%]`, **`10/10`**) |

### Arm A vs Arm B Separation & Control Arms (Post-`#957`, `N=10` / `N=6` / `N=4`)

| Condition | Base (Arm A) | Cand (Arm B / C) | Median Delta | Mean Delta (`95% CI`) | Wins | `p95 ITL` | `TTFT` | Gate |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Separation (`A vs B`, `N=10`) | `367.36 tok/s` | `367.84 tok/s` | `+0.13%` | `+0.05%` (`[-0.64%, +0.73%]`) | `5/10` | `6.15 → 6.09 ms` | `24.44 → 24.40 ms` | **PASS** (zero overhead) |
| **Main (`A vs C`, `N=10`)** | **`366.08 tok/s`** | **`449.33 tok/s`** | **`+22.74%`** | **`+22.81%` (`[+22.61%, +23.02%]`)** | **`10/10`** | **`6.24 → 5.77 ms`** | **`24.41 → 24.40 ms`** | **PASS (`>= +3%`, CI > 0)** |
| Control: Short Window (`cap=1`, `N=6`) | `257.95 tok/s` | `295.31 tok/s` | `+14.48%` | `+14.78%` (`[+14.14%, +15.42%]`) | `6/6` | `6.49 → 5.98 ms` | `24.42 → 24.41 ms` | **PASS (`<= 1%` reg)** |
| Control: Unguided `DFlash 2` (`N=6`) | `588.42 tok/s` | `588.47 tok/s` | `+0.01%` | `+0.01%` (`[-0.00%, +0.02%]`) | `5/6` | `5.01 → 5.01 ms` | `24.40 → 25.15 ms` | **PASS (`<= 1%` reg)** |
| Control: Graph Disabled (`N=4`) | `356.94 tok/s` | `354.51 tok/s` | `-0.68%` | `-0.67%` (`[-0.92%, -0.41%]`) | `0/4` | `6.26 → 6.26 ms` | `24.46 → 24.45 ms` | **PASS (`<= 1%` reg)** |

## 3. Correctness, VRAM, Graph Re-Capture, Sanitizers & Formal Verification

- **Token `0-ULP` Parity:** Pure grammar-masked `--spec 0` == Arm A == Arm B == Arm C (**`188/188` tokens**, `42` steps, `nf_acc=141`, `forced_acc=4`, `final_grammar_accepting=true`).
- **Full-Vocab `read_logits()` `0-ULP` Parity (Arm C overlap, `mode=2`):** All **6/6** cases (`non_forced ∈ {2, 3, 4}` × `{full_accept, mid_reject}`) matched Solo FP32 masked `forward_token` with **`0 / 248,320` mask mismatches** and **`0 / 248,320` FP32 bit diffs**.
- **VRAM & Graph Re-Captures:** `0 B` additional device allocation (`22.18 GiB` unchanged); `verify_prefix_graph_capture_count()` **`before = 13, after = 13` (`delta = 0`)**.
- **Compute Sanitizer (`Q4_SAN_ONLY=1`, Arm C overlap + `read_logits()` + Graph-disabled fallback):**
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
- **Lean 4 Formal Verification (`spec/LeanSonic/Proofs/GrammarBitset.lean` Section 9):**
  - Proved `guided_row_masks_independent_of_body_958`, `guided_overlap_head_equivalence_958`, `guided_overlap_gate_safety_958`, and `guided_overlap_host_buffer_sync_before_drop_958` (**`4,623` total Lean 4 theorems**, `0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified`, `50/50` faithfulness mutations killed).
