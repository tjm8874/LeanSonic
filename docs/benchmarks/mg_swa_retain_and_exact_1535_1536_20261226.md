# Issues `#1535` & `#1536` Verification Receipt — Muse-Glimmer-1.5 SWA Checkpoint Shared-Root Retention & Exact-Match First-Token Reuse

- **Date**: `2026-12-26`
- **Issues**: `#1535`, `#1536`
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` (`52L`, BF16 KV, `ctx=32,768`, 5L DFlash-2 ON/OFF, ExpPack ON/OFF)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (GPU 1) & `NVIDIA RTX PRO 4500 32GB Blackwell` (GPU 0)
- **Verdict**: **KEEP Default ON** (whenever opt-in `LEANSONIC_MG_SWA_CHECKPOINTS >= 1/2` is enabled; `+0 B` GPU VRAM, `<= 2` host slots, zero full-vocab logits stored).

## 1. Formal Verification (Gate 1)
- Module: `spec/LeanSonic/Proofs/MuseGlimmerSwaRetainAndExact1535_1536.lean` (`11,400` total theorems across `185` modules, `0 sorry`, `0` custom axioms, `0` spec-faithfulness violations, modularity warnings `11`, Aeneas `#1499` `11/11` green).
- Exported `LowRustIR` guards:
  - `mg_swa_ckpt_retain_shared_after_save_1535_ir` (`#1535`): retains `ckpt_shared` (`R`) after saving new `latest` (`RXY`) when `RXY` covers exact rewind to `RX` within target (`<= 128`) & DFlash-2 (`<= 64`) slack bounds while `R` lies outside `RXY`'s rewind window.
  - `mg_swa_ckpt_exact_match_plan_1536_ir` (`#1536`): separate fail-closed exact-match planner (`snap_pos == N == lcp`, `N <= global_valid_prefix`, verified cold `first_tok`, plain greedy `max_new > 1`, exact SWA/DF2 ring metadata). Strict-prefix `mg_swa_ckpt_match_plan_ir` (`#1522`) remains untouched.

## 2. Dual-Blackwell `0-ULP` & `N=6` Interleaved ABBA Results

### Part A — `#1535`: Retain Shared `R` Across Short Append (`R=16,384`, `X=256`, `Y=32`, `Z=64`, `gen=16`)

| GPU | Config | Turn-4 Prefill Rows | Turn-4 TTFT (A → B) | Turn-4 Speedup (Wins) | 4-Turn Total (A → B) | Deep-Branch Ctrl (`RX[:-64]+Z'`) | 50/50 Mix Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RTX PRO 5000 72 GB` | DF2=ON, ExpPack=ON | `16,448 → 64` | `1,713.24 → 121.76 ms` | **`14.07×` (`-92.89%`, `6/6`)** | `4,411.18 → 2,821.22 ms` (`-36.04%`, `6/6`) | `+0.49%` (`<= 2%`) | **`-21.50%`** |
| `RTX PRO 5000 72 GB` | DF2=OFF, ExpPack=OFF | `16,448 → 64` | `1,700.70 → 51.57 ms` | **`32.98×` (`-96.97%`, `6/6`)** | `4,413.93 → 2,763.84 ms` (`-37.38%`, `6/6`) | `-0.01%` (`<= 2%`) | **`-23.01%`** |
| `RTX PRO 4500 32 GB` | DF2=ON, ExpPack=ON | `16,448 → 64` | `2,284.47 → 123.25 ms` | **`18.53×` (`-94.60%`, `6/6`)** | `5,898.77 → 3,742.04 ms` (`-36.56%`, `6/6`) | `+0.48%` (`<= 2%`) | **`-22.03%`** |

### Part B — `#1536`: Exact-Match Same-Prompt Reuse (`N=16,384` after `4,160`-tok SWA Wrap, `0` Prefill Rows, `0 B` Redundant D2H, `0` Recompress)

| GPU | Config | Arm A (`#1522` Current) | Control (No Re-Save) | Arm B (`#1536` Exact Reuse) | B vs A (Wins) | B vs Control (Wins) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `RTX PRO 5000 72 GB` | DF2=ON, ExpPack=ON | `114.44 ms` | `45.60 ms` | **`30.77 ms`** | **`3.72×` (`-73.12%`, `6/6`)** | **`1.48×` (`-32.54%`, `6/6`)** |
| `RTX PRO 5000 72 GB` | DF2=OFF, ExpPack=OFF | `42.55 ms` | `22.08 ms` | **`6.85 ms`** | **`6.21×` (`-83.89%`, `6/6`)** | **`3.22×` (`-68.96%`, `6/6`)** |
| `RTX PRO 4500 32 GB` | DF2=ON, ExpPack=ON | `117.07 ms` | `48.57 ms` | **`27.91 ms`** | **`4.19×` (`-76.16%`, `6/6`)** | **`1.74×` (`-42.54%`, `6/6`)** |

## 3. Correctness, Negative Controls & Sanitizer (Gates 3 & 5)
- **`0-ULP` Parity**: `100%` raw-bit FP32 `0-ULP` match across all `202,048` logits and subsequent generated tokens (Solo & 5L DFlash-2) for `#1535` Turn 4 and `#1536` across all lengths `N ∈ {2048, 2049, 4096, 16384}` after `4,160`-token SWA ring wrap.
- **Negative Controls (All Fail-Closed)**:
  - `#1535`: DF2 `64` (retain) vs `65` (promote), target-only `128` (retain) vs `129` (promote), save failure non-exposure, `0/1` slot, BasinKV ON.
  - `#1536`: unactivated/cancelled checkpoint, 1-token tail diff, Global KV `N - 1`, `max_new == 1`, tools/budget/grammar/non-plain-greedy, DF2 config change, BasinKV ON.
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536` → **`ERROR SUMMARY: 0 errors`**.

## 4. Reproduction
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  MG_TEST_MODEL_DIR=./weights/muse-glimmer-1.5-30b-nvfp4 \
  cargo test --release -p leansonic-core --lib \
  muse_glimmer_gpu::tests::gpu_1535_1536_mg_swa_retain_and_exact_0ulp_and_abba -- --ignored --exact --nocapture
```
