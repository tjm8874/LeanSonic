# Issue #870 — Direct-Decode NVFP4 Tensor-Core QSA (`HMMA.16816`, 4 CTAs/SM) & Template-Specialized Split-KV Reduce

- **Date (UTC)**: `2026-12-14`
- **Model**: `Qwen4-35B-A3B` (`NVFP4` weights, `PresetB-Q6Q8` dense, `--kv nvfp4`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`110` SMs, `sm_120a`) + `NVIDIA GeForce RTX 5070 Ti` (`70` SMs, `sm_120a`, GeForce `0.5x` FP16->FP32 HMMA rate check)
- **Attribution**: Clean-room Blackwell redesign inspired by `jesdga95/basalt#2606` (MIT, recorded in `CREDITS.md`).

## 1. Architecture & Resource Audit (`sm_120a` / `sm_121a`)

| Kernel | Block | Regs | Stack | Local | Static SMEM | Occupancy (`64 KiB` carveout) |
|---|---:|---:|---:|---:|---:|---|
| `q4_qsa_attn_decode_nvfp4_tc` | 128 | 128 | 0 B | 0 B | 16,224 B (`15,200 B` user) | `4 CTAs/SM` (`64,896 B <= 65,536 B`) |
| `q4_ms_qsa_attn_decode_nvfp4_tc` | 128 | 127 | 0 B | 0 B | 16,224 B (`15,200 B` user) | `4 CTAs/SM` (`64,896 B <= 65,536 B`) |
| `q4_ms_qsa_attn_decode_m_nvfp4_tc` | 128 | 127 | 0 B | 0 B | 16,224 B (`15,200 B` user) | `4 CTAs/SM` (`64,896 B <= 65,536 B`) |
| `q4_qsa_attn_reduce_s32_f32` | 256 | 50 | 0 B | 0 B | 1,024 B | `4 CTAs/SM` |
| `q4_qsa_attn_reduce_s32_i8` | 256 | 56 | 0 B | 0 B | 2,048 B | `4 CTAs/SM` |

- **Sparse-Gated Short-Context Safety**: Direct-Decode TC activates only on sparse long-context rows (`use_sparse = sel_blocks != nullptr && n_blocks > 512`, `eff_len >= 2048 -> chunk >= 64`, 100% warp fill). Short/dense rows execute the exact FP32 SIMT fallback so short-context latency has zero regression.
- **Cooperative `s_q[8][129]` SMEM Staging**: Frees 32 persistent registers/lane vs register-pinned `Q`, keeping registers `<= 128` (`0` spills) for `4 CTAs/SM` occupancy within the `64 KiB` SMEM carveout (`64 KiB` L1 intact).

## 2. End-to-End `N = 6` Interleaved ABBA (`RTX PRO 5000 72 GB`)

| Workload (`--kv nvfp4`) | Baseline (`TC=0, REDUCE=0`) | Candidate (`TC=1, REDUCE=1`) | Delta | ABBA Wins |
|---|---:|---:|---:|---:|
| `16K Solo` (`synth:16384`, `spec=0`) | `258.10 tok/s` | **`269.20 tok/s`** | **`+4.30%`** | **`6/6`** |
| `16K DFlash 2` (`synth:16384`, `spec=7`) | `663.77 tok/s` | **`686.20 tok/s`** | **`+3.38%`** | **`6/6`** |
| `C=4 16K Solo` (`slots=4`, `spec=0`) | `578.87 tok/s` | **`611.13 tok/s`** | **`+5.57%`** | **`6/6`** |
| `Short Solo` (`synth:256`, `spec=0`) | `297.50 tok/s` | **`297.90 tok/s`** | **`+0.13%`** | **`4/6`** |

## 3. Direct Kernel Microbenchmark (`PRO 5000` & GeForce `RTX 5070 Ti 16 GB`)

| GPU | Batch `b` | QSA Decode SIMT | QSA Decode NVFP4 TC | Speedup | Reduce Legacy | Reduce `s32_i8` | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RTX PRO 5000 72 GB` (`110` SMs) | `1` | `25.93 µs` | **`15.46 µs`** | **`1.68×`** | `4.10 µs` | **`3.60 µs`** | **`1.14×`** |
| `RTX PRO 5000 72 GB` (`110` SMs) | `8` | `56.70 µs` | **`29.15 µs`** | **`1.95×`** | `4.30 µs` | **`4.06 µs`** | **`1.06×`** |
| `GeForce RTX 5070 Ti 16 GB` (`70` SMs) | `1` | `22.46 µs` | **`13.22 µs`** | **`1.70×`** | `3.53 µs` | **`3.11 µs`** | **`1.13×`** |
| `GeForce RTX 5070 Ti 16 GB` (`70` SMs) | `8` | `62.84 µs` | **`29.94 µs`** | **`2.10×`** | `3.77 µs` | **`3.60 µs`** | **`1.05×`** |

## 4. Verification & Accuracy Gates

- **Gate 1 (Lean 4)**: `q4_nvfp4_tc_decode_smem_and_partition_870` & `q4_nvfp4_tc_decode_row_independent_0ulp_870` in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean` (`3,394` audited theorems, `0 sorry`, `0` custom axioms).
- **Gate 2 (Static & Sanitizer)**: `ci/audit_sass.py` PASS (`STACK: 0`, `LOCAL: 0`, `REG <= 128` on `sm_120a`/`sm_121a`); `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` -> **`0 errors`** (planted-fault red control exit `77`).
- **Gate 3 (Parity & Teacher-Forced Long-Context KLD vs True `FP16-KV` Ground Truth, `ctx=4224`, `2,111` sparse decode rows)**:
  - `Solo == Graph == No-Graph == C=4` (`100% 0-ULP` SHA-256 parity).
  - Single-layer QSA output max error vs FP32 SIMT across all 10 QSA layers on real text: `0.03%` (`max_y / mag = 0.0003`, 1-ULP FP16 precision).
  - vs `FP16-KV` ground truth (`ref_ppl = 5.1367`): `NVFP4 SIMT` `mean_kld = 0.01790`, `median_kld = 0.00508`, `max_kld = 1.711`; `NVFP4 TC` **`mean_kld = 0.01771`** (lower), **`median_kld = 0.00487`** (lower), **`max_kld = 1.464`** (lower), `ppl = 5.1582`.
