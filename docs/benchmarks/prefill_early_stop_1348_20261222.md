# Cross-Model (`#1348`): Non-Final Prefill Chunk Final-Layer Early-Stop (`0-ULP`) Receipt

- **Date**: `2026-12-22`
- **Issue**: `#1348` (Cross-model rollout of Muse-Glimmer `#1262` non-final prefill chunk final-layer MLP/Dense early-stop to Qwen4 L39, Qwen3.8 L47, and Mistral-5-Nano Block 39)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/MuseGlimmerSsotV370.lean`
  - Added `q4_prefill_skip_final_mlp_1348_ir`, `q38_prefill_skip_final_mlp_1348_ir`, `nc_prefill_skip_final_dense_1348_ir` plus 6 formal non-interference theorems proving that skipping final-layer MLP/Dense on non-final prefill chunks (`!compute_last_logits`, `!sync_mtp_kv`, `!need_hidden_tap`) leaves all KV caches, GDN/GDP recurrent states, and final-chunk logits bit-identical (`0-ULP`).
- **Hardware**: NVIDIA RTX PRO 5000 Blackwell (`72 GB` GDDR7, `GPU 1`, On-VRAM)
- **Runtime Toggle**: `LEANSONIC_PREFILL_EARLY_STOP=1` (default ON; `0` disables for ABBA verification)

---

## Physical Blackwell `N=6` Interleaved ABBA & `0-ULP` Parity

Executed via `gpu_1348_{qwen4,qwen38,nemochonk}_prefill_early_stop_0ulp_abba` (`A`: `prefill_early_stop = false` vs `B`: `prefill_early_stop = true`, `N = 6` interleaved pairs, greedy `0-ULP` next-token equality asserted across every arm):

| Model | Workload | Baseline `A` (tok/s) | `#1348` `B` (tok/s) | Speedup Δ | ABBA Wins (`N=6`) | `0-ULP` Parity | Extra VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen4-35B-A3B NVFP4** | `16K` prefill (skip L39 MoE on non-final chunks) | `25,431.7` | **`25,470.1`** | **`+0.15%`** | `3/6` (non-regressing) | **`EXACT`** | `0 B` |
| **Qwen3.8-3.5bpw (FList+Z24)** | `16K` prefill (skip L47 MoE on non-final chunks) | `7,356.8` | **`7,411.0`** | **`+0.74%`** | **`6/6`** | **`EXACT`** | `0 B` |
| **Mistral-5-Nano (NVFP4+INT8 KV)** | `32K` prefill (skip Block 39 Dense on non-final macro chunk when `!sync_mtp_kv`) | `9,087.1` | **`9,140.1`** | **`+0.58%`** | **`6/6`** | **`EXACT`** | `0 B` |

---

## Verdict

**KEEP (Default ON)**: All 3 models achieve strict `0-ULP` parity with `0 B` extra VRAM, `6/6` ABBA wins on Qwen3.8 (`+0.74%`) and Mistral-5 (`+0.58%`), and `+0.15%` (zero regression) on Qwen4 `16K`.
