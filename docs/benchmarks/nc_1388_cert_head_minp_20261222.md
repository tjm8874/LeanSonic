# Issue #1388 Receipt: NemoChonk 262K `0-ULP` Cauchy-Schwarz Certified Proxy LM Head & `min_p` Analytical Cutoff (`2026-12-22`)

## Summary

Implemented the clean-room Blackwell (`sm_120a`) `mxf4nvf4` 4-stage Cauchy-Schwarz Certified Proxy LM Head (`kernels/include/nemochonk_cert_head_sm120.cuh`, `crates/leansonic-core/src/nemochonk_gpu/cert_head.rs`) for `NemoChonk-Nano-95B-A7B-Preview` (`V = 262,144`, `D = 3,072`), supporting:

- **Both BF16 (`1.61 GB -> 453.1 MiB`, `3.53×` less DRAM)** and **MXFP8 (`830 MB -> 453.1 MiB`, `1.82×` less DRAM)** `output_weight`, automatically skipping redundant proxy allocation when `output_weight` is already NVFP4 (`nc_cert_head_eligible_1388_ir`).
- **CUDA-Graph-safe `0-ULP` Greedy (`M = 1..=16`)** across Solo Decode (`record_single_token_on_stream`), MTP Draft (`run_mtp_single_step` when `mtp_adaptive_tau <= 0.0`), and MTP Verify (`verify_tokens_batch`).
- **`0-ULP` Top-K (`1..=64`)** and **Analytical `min_p >= 0.001` Cutoff** (`tau_min_p = y_max + T * ln(min_p)`) with formal Lean 4 outward-rounding soundness proofs (`min_p_pruned_row_cannot_survive`, `min_p_outward_cutoff_sound`, `min_p_survival_set_exact`) and graph-safe overflow fallback (`suspect_count > 16,384`).
- **Model Optimization Synthesis Matrix (`#1374`)**: Marked `.cauchySchwarzCertHead` implemented for `.nemoChonk`, clearing **`knownBacklogMask .nemoChonk = 0`**.

## Gate 1: Lean 4 Proofs & SSOT

- **`9,715` theorems / `143` modules**, `0 sorry`, `0` custom axioms.
- Added 3 `min_p` exactness theorems in `spec/LeanSonic/Proofs/CertifiedHead.lean`, 8 SSOT constants + 2 `LowRustIR` guards (`nc_cert_head_eligible_1388_ir`, `nc_cert_head_minp_eligible_1388_ir`) + 4 theorems in `spec/LeanSonic/Proofs/ServingHardening1275_1276.lean`, and cleared `knownBacklogMask .nemoChonk = 0` in `spec/LeanSonic/Proofs/ModelOptSynthesis.lean`.

## Gate 2: SASS Resource & Spill Audit (`nvcc -arch=sm_120a -cubin`)

All 8 kernels compiled cleanly with **`STACK: 0`**, **`SASS STL/LDL = 0`**, **`odd-UR LDGSTS = 0`**, and `SMEM <= 11,328 B` (`<= 64 KiB` carveout):

| Kernel | Regs | SMEM (B) | Stack (B) | SASS `STL`/`LDL` |
| --- | ---: | ---: | ---: | ---: |
| `nc_cert_head_calibrate_nvfp4` | 72 | 0 | **0** | **0** |
| `nc_cert_head_prep_act_nvfp4` | 40 | 11,328 | **0** | **0** |
| `nc_cert_head_proxy_scan_mxf4` | 64 | 2,048 | **0** | **0** |
| `nc_cert_head_seed_cutoff` | 40 | 1,024 | **0** | **0** |
| `nc_cert_head_topk_seed_cutoff` | 40 | 2,048 | **0** | **0** |
| `nc_cert_head_prune_ballot` | 36 | 256 | **0** | **0** |
| `nc_cert_head_exact_verify_greedy` | 48 | 1,024 | **0** | **0** |
| `nc_cert_head_exact_verify_shortlist` | 40 | 1,024 | **0** | **0** |

## Gate 3 / 5: 3-Tool `compute-sanitizer` & Planted-Fault Red Control

Executed on `NVIDIA RTX PRO 5000 72GB Blackwell` (`test_1388_nc_cert_head_gpu_0ulp_and_sanitizer`):

- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`** (`greedy(M=4)=42` tie-exact, `top16_sus=108`, `minp_sus=5`, `minp_survivors=5`, `0-ULP` exact).
- **Planted-fault red control (`NC_1388_FAULT_MODE=6`)**: **`exit code = 77`** (exact OOB detection).
- `compute-sanitizer --tool racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`**.
- `compute-sanitizer --tool synccheck`: **`0 errors`**.

## Gate 4: Real-Weights Blackwell `0-ULP` & Interleaved ABBA (`NVIDIA RTX PRO 5000 72GB Blackwell`)

Model: `NemoChonk-Nano-95B-A7B-Preview` (On-VRAM, `max_ctx=4096`, `128` generated tokens per arm, interleaved `A-B-B-A`).

### Default BF16 Head (`1.61 GB -> 453.1 MiB` proxy, `N = 6` ABBA pairs)

| Benchmark | Baseline (`A`, Full BF16 Head) | CertHead (`B`, NVFP4 Proxy + Exact Verify) | Gain | Wins | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| Solo Decode (`M=1` Graph, 128 tok) | `115.75 tok/s` | **`129.21 tok/s`** | **`+11.63%`** | **`6/6`** | **`0-ULP` EXACT** |
| MTP Verify + Draft (`DualSlotReplay`, 128 tok) | `122.52 tok/s` | **`153.38 tok/s`** | **`+25.18%`** | **`6/6`** | **`0-ULP` EXACT** |
| `min_p = 0.005` (`T = 1.0`, 16 steps) | Full 262,144 rows | **`16/16` pruned (`avg_sus = 34.6`, `99.987%` pruned, `avg_survivors = 1.8`)** | — | — | **`0-ULP` EXACT** |
| `Top-64` (16 steps, w/ overflow fallback) | Full 262,144 rows | `3/16` pruned, `13/16` exact fallback | — | — | **`0-ULP` EXACT** |

### MXFP8 Lossless Head (`LEANSONIC_NC_DENSE_QUANT=mxfp8`, `830 MB -> 453.1 MiB` proxy, `N = 3` ABBA pairs)

| Benchmark | Baseline (`A`, Full MXFP8 Head) | CertHead (`B`, NVFP4 Proxy + Exact Verify) | Gain | Wins | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| Solo Decode (`M=1` Graph, 128 tok) | `130.40 tok/s` | **`147.73 tok/s`** | **`+13.29%`** | **`3/3`** | **`0-ULP` EXACT** |
| MTP Verify + Draft (`DualSlotReplay`, 128 tok) | `131.26 tok/s` | **`167.40 tok/s`** | **`+27.54%`** | **`3/3`** | **`0-ULP` EXACT** |
| `min_p = 0.005` (`T = 1.0`, 16 steps) | Full 262,144 rows | **`16/16` pruned (`avg_sus = 33.2`, `99.987%` pruned, `avg_survivors = 1.8`)** | — | — | **`0-ULP` EXACT** |
| `Top-64` (16 steps, w/ overflow fallback) | Full 262,144 rows | `1/16` pruned, `15/16` exact fallback | — | — | **`0-ULP` EXACT** |
