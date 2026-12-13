# Issue #816 — Lossless 0-ULP Top-K (`1 <= K <= 64`) Cauchy-Schwarz Certified Proxy LM Head

- **Date**: 2026-12-13
- **Target Model**: `Qwen4-35B-A3B` NVFP4 (`V = 248,320`, `D = 2,048`, BF16 `lm_head`, `PresetB-Q6Q8`, `DFlash 2` 5-layer drafter)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs)
- **Activation**: Opt-in `--cert-head-topk` / `LEANSONIC_CERT_HEAD_TOPK=1` (`LEANSONIC_TOP_K` clamped to `1..=64`, default OFF)
- **Attribution**: Clean-room inspiration from `Niko1221/Strata#9624` (MIT, `@chenwainuo`), recorded in `CREDITS.md`.
- **Verdict**: **KEEP** (`5/5` ABBA wins across all 8 standalone + E2E configurations, `100% 0-ULP` exact parity, `0 MiB` extra weight VRAM, `128 KiB` / `512 KiB` scratch).

## 1. Architecture & Formal Guarantees (Gate 1 & Gate 2)

- **Lean 4 Proofs (`spec/LeanSonic/Proofs/CertifiedHead.lean`, `3,057` total theorems, `0 sorry`, `0` custom axioms)**:
  - `pigeonhole_topk_threshold_sound_816`: Evaluating `M_seed >= K` mutually distinct (`Nodup`) seeds with exact BF16 dot products and setting `tau` to the `K`-th highest exact score guarantees every true Top-`K` vocabulary token satisfies `upperBound v >= tau` and survives Stage 2 pruning.
  - `topk_lex_tiebreak_preserved_by_non_strict_cutoff_816`: Non-strict pruning `!(U < tau)` preserves all exact score ties and lowest-token-ID lexicographic tie-breaking.
  - `topk_cert_head_scratch_budget_816`: `0 B` extra weight VRAM; scratch delta is exactly `131,072 B` (`128 KiB`) at `M = 16` and `524,288 B` (`512 KiB`) at `M = 64` (single shared `d_topk_cta [maxM, 16, 64] uint64_t` buffer).
- **Zero-Stack Blackwell Kernels (`sm_120a` & `sm_121a` SASS Audit PASS)**:
  - `q4_cert_head_topk_seed_cutoff`: `REG:64 STACK:0 SHARED:13328 LOCAL:0`, `LDL/STL=0`, `CALL.REL.NOINC=0`, `odd-UR-LDGSTS=0`
  - `q4_cert_head_prune_ballot_topk`: `REG:24 STACK:0 SHARED:1024 LOCAL:0`, `LDL/STL=0`, `CALL.REL.NOINC=0`, `odd-UR-LDGSTS=0`
  - `q4_cert_head_exact_verify_topk`: `REG:74 STACK:0 SHARED:13328 LOCAL:0`, `LDL/STL=0`, `CALL.REL.NOINC=0`, `odd-UR-LDGSTS=0`
- **Key Systems Innovations**:
  1. **Fused Register-Only Top-3 Proxy Seed Cutoff**: Scans full `hat_d [M, 248320]` across `16` CTAs/row with zero chunk-2-cap distortion (eliminating the `-3.0..-4.7` `tau` drop on ASCII/code BPE tokens clustered in `0..3,879`), reducing `code K=20` suspects by `5×` (`38,000 -> 7,667`).
  2. **Adaptive `16..128`-CTA Exact Verify + Zero-VRAM Overflow Streaming Prune**: Scales `verify_ctas` up to `128` at low `M` within the existing `max_m * 16` CTA staging budget, and when `suspect_count > 16,384` (overflow), streams 32-lane coalesced ballot checks `!(U < tau)` directly inside Stage 3 instead of scanning all `248,320` BF16 rows (`0 B` extra VRAM, `10.5×` less DRAM on `M=16` tail rows).

## 2. Gate 3 & Gate 5 Correctness and Memory Safety

- Matrix `M in {1, 2, 4, 8, 16}` × `K in {1, 20, 40, 64}` × `forbid_id in {-1, <think>}`: **100% `0-ULP` exact** (IDs + FP32 logit bit patterns + optional draft `extra_id` slot `64`).
- Flat-distribution overflow fallback (`x = 0`, `cnt = 248,319 > 16,384`): **100% `0-ULP` exact**.
- 48-way exact tie-break boundary (`K in {1, 20, 40, 64}`): **100% `0-ULP` exact** (lowest-ID deterministic tie-break).
- Dynamic `(M, K)` CUDA Graph capture & replay + Peaked <-> Overflow transitions on the same captured Graph: **100% `0-ULP` exact**.
- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`** on full suite; red-control fault injections (`fault_mode in {7, 8, 9}`) all exited **`rc == 77`**.

## 3. Gate 4 Interleaved `N = 5` ABBA Performance (`RTX PRO 5000 72 GB`)

### 3.1 Standalone LM Head Top-K (`K = 20`, Python Code Hidden States)

| Batch `M` | Dense BF16 (`us`) | CertHead Top-K (`us`) | Delta | Speedup | ABBA Wins | Mean Suspects (`%` of `248,320`) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 836.7 | 382.2 | **-54.32%** | **2.19×** | 5/5 | 5,921.0 (`2.38%`) |
| 4 | 838.7 | 452.3 | **-46.07%** | **1.85×** | 5/5 | 6,893.8 (`2.78%`) |
| 8 | 845.7 | 518.5 | **-38.69%** | **1.63×** | 5/5 | 5,817.8 (`2.34%`) |
| 16 | 1,670.5 | 758.6 | **-54.59%** | **2.20×** | 5/5 | 7,667.5 (`3.09%`) |

### 3.2 End-to-End Sampling Decode (`temp = 1.0, top_p = 0.95, top_k = 20`, `gen = 128`)

| Mode / Prompt | Dense BF16 (`tok/s`) | CertHead Top-K (`tok/s`) | Delta | Speedup | ABBA Wins | `0-ULP` vs Full-Vocab Exact Top-K |
|---|---:|---:|---:|---:|---:|---|
| Solo `C=1` (Python code) | 249.7 | 278.1 | **+11.39%** | **1.11×** | 5/5 | 100% PASS (128/128) |
| `DFlash 2 K=7` `C=1` (Python code) | 441.6 | 475.1 | **+7.58%** | **1.08×** | 5/5 | 100% PASS (128/128) |
| Solo `C=1` (English prose) | 249.6 | 281.3 | **+12.70%** | **1.13×** | 5/5 | 100% PASS (128/128) |
| `DFlash 2 K=7` `C=1` (English prose) | 386.6 | 414.2 | **+7.14%** | **1.07×** | 5/5 | 100% PASS (128/128) |

### 3.3 Domain Suspect Rate Profile (`M = 16`, Exact `tau == kth`)

| Prompt Domain | `K = 1` | `K = 5` | `K = 10` | `K = 20` | `K = 40` | `K = 64` |
|---|---:|---:|---:|---:|---:|---:|
| Python code | 0.006% | 0.560% | 1.233% | 3.088% | 7.251% | 14.003% |
| English prose | 0.042% | 0.214% | 0.533% | 5.209% | 10.478% | 17.366% |
| Japanese prose | 0.586% | 11.220% | 26.923% | 45.234% | 63.234% | 77.260% |

> Note: Japanese prompts have wider activation norms (`nu = 147.4` vs `115.9..119.7`) and flatter multilingual token tails, yielding higher suspect rates (`45.2%` at `K=20`) under the 4-bit NVFP4 weight proxy; keeping `--cert-head-topk` opt-in (default OFF) preserves zero regression on flat/high-entropy regimes while delivering `1.07×–1.13×` E2E (`1.63×–2.20×` LM Head) lossless sampling speedups on code and prose workloads.
