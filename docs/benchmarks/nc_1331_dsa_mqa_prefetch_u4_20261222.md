# NemoChonk Split-KV DSA MQA 4-Step KV Prefetch Unrolling (`#1331`)

- **Date**: `2026-12-22`
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72 GB Blackwell` (`110 SMs`, `100%` On-VRAM resident, `dense=bf16` & `dense=nvfp4`)
  - `NVIDIA RTX PRO 4500 32 GB Blackwell` (`82 SMs`, Clock-LFU offload, `dense=bf16` & `dense=nvfp4`)
- **Formal Verification**: `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean` — **`8,988` Lean 4 theorems across `139` project modules** (`0 sorry`, `0` custom axioms, `receipt.v1.json` synced):
  - `nc_dsa_mqa_unroll4_exact_trace_eq_1331`: proves for all `(idx, t_end)` that the ordered index list visited by the 4-step prefetch main loop (`idx + 24 < t_end`, stride `32`, sequential `0, 1, 2, 3`) plus 1-step tail is **identically equal** to the 1-step baseline loop (`idx += 8`), structurally guaranteeing `0-ULP` bit-exact online-softmax reduction order.
  - `nc_dsa_mqa_unroll4_bounds_1331`, `nc_dsa_mqa_unroll4_split_partition_1331`, `nc_dsa_mqa_unroll4_stride_eq_1331`, `nc_dsa_mqa_unroll4_mlp_witness_1331`.
  - `LowRustIR` planner: `nc_dsa_mqa_use_prefetch_u4_1331_ir` (`nc_dsa_mqa_use_prefetch_u4_sound_1331`).

---

## 1. Blackwell (`sm_120a`) SASS & Register Audit (`-Xptxas -v`)

| Kernel | Registers | Stack Frame | Spill Stores / Loads | Static SMEM |
| :--- | :---: | :---: | :---: | :---: |
| `nc_dsa_mqa_decode_split_int8` (1-step baseline) | `40` | `0 B` | `0 / 0 B` | `8,256 B` |
| **`nc_dsa_mqa_decode_split_int8_u4` (4-step prefetch)** | **`64`** | **`0 B`** | **`0 / 0 B`** | **`8,256 B`** |
| `nc_dsa_mqa_decode_split` (BF16 1-step baseline) | `40` | `0 B` | `0 / 0 B` | `8,256 B` |
| **`nc_dsa_mqa_decode_split_u4` (BF16 4-step prefetch)** | **`63`** | **`0 B`** | **`0 / 0 B`** | **`8,256 B`** |

---

## 2. Kernel Microbenchmarks (CUDA Events, Interleaved ABBA `N=6`, `0-ULP`)

All 18 edge/tail & scattered Top-2048 cases (`n_attend ∈ {1, 7, 8, 9, 24, 25, 31, 32, 33, 65, 255, 256, 512, 2047, 2048}`, `n_splits ∈ {1, 8}`, dense & scattered `topk_idx`) passed **`0-ULP` bit-exact parity (`0` bit diffs)** on both INT8 and BF16 KV caches.

| GPU & KV Mode | Kernel Shape | `u1` (1-step) | `u4` (4-step) | Delta | Speedup | 0-ULP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX PRO 5000 (INT8 KV)** | `dense_2048_sp8` | `17.71 µs` | **`11.84 µs`** | **`-33.13%`** | **`1.50×`** | `0 diffs` |
| **RTX PRO 5000 (INT8 KV)** | `scatter32k_topk2048_sp8` | `21.43 µs` | **`13.64 µs`** | **`-36.37%`** | **`1.57×`** | `0 diffs` |
| **RTX PRO 5000 (INT8 KV)** | `scatter32k_topk2048_sp1` | `144.90 µs` | **`58.25 µs`** | **`-59.80%`** | **`2.49×`** | `0 diffs` |
| **RTX PRO 5000 (INT8 KV)** | `dense_512_sp8` | `6.97 µs` | **`5.58 µs`** | **`-19.91%`** | **`1.25×`** | `0 diffs` |
| **RTX PRO 5000 (BF16 KV)** | `dense_2048_sp8` | `12.87 µs` | **`12.01 µs`** | **`-6.70%`** | **`1.07×`** | `0 diffs` |
| **RTX PRO 5000 (BF16 KV)** | `scatter32k_topk2048_sp8` | `18.22 µs` | **`13.42 µs`** | **`-26.34%`** | **`1.36×`** | `0 diffs` |
| **RTX PRO 5000 (BF16 KV)** | `scatter32k_topk2048_sp1` | `109.39 µs` | **`56.36 µs`** | **`-48.48%`** | **`1.94×`** | `0 diffs` |
| **RTX PRO 4500 (INT8 KV)** | `dense_2048_sp8` | `15.83 µs` | **`10.81 µs`** | **`-31.72%`** | **`1.46×`** | `0 diffs` |
| **RTX PRO 4500 (INT8 KV)** | `scatter32k_topk2048_sp8` | `19.44 µs` | **`12.56 µs`** | **`-35.39%`** | **`1.55×`** | `0 diffs` |
| **RTX PRO 4500 (INT8 KV)** | `scatter32k_topk2048_sp1` | `130.37 µs` | **`52.69 µs`** | **`-59.58%`** | **`2.47×`** | `0 diffs` |
| **RTX PRO 4500 (INT8 KV)** | `dense_512_sp8` | `6.25 µs` | **`5.02 µs`** | **`-19.75%`** | **`1.25×`** | `0 diffs` |

---

## 3. End-to-End 32K Long-Context Interleaved ABBA (`INT8 KV`)

| GPU & Dense Mode | Workload (`ctx=32,772`) | `u1` (`tok/s`) | `u4` (`tok/s`) | Delta | ABBA Wins |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **RTX PRO 5000 72 GB** (`dense=bf16`) | 32K Solo Decode (`64 tok`) | `107.61` | **`109.34`** | **`+1.61%`** | **`6/6`** |
| **RTX PRO 5000 72 GB** (`dense=bf16`) | 32K MTP Decode (`96 tok`) | `64.13` | **`65.93`** | **`+2.81%`** | **`6/6`** |
| **RTX PRO 5000 72 GB** (`dense=nvfp4`) | 32K Solo Decode (`64 tok`) | `212.36` | **`219.31`** | **`+3.27%`** | **`6/6`** |
| **RTX PRO 5000 72 GB** (`dense=nvfp4`) | 32K MTP Decode (`96 tok`) | `109.04` | **`113.20`** | **`+3.81%`** | `4/6` |
| **RTX PRO 4500 32 GB** (`dense=bf16`) | 32K Solo Decode (`64 tok`) | `74.86` | **`75.53`** | **`+0.90%`** | **`5/5`** |
| **RTX PRO 4500 32 GB** (`dense=nvfp4`) | 32K Solo Decode (`64 tok`) | `145.16` | **`153.03`** | **`+5.42%`** | **`4/4`** |
| **RTX PRO 4500 32 GB** (`dense=nvfp4`) | 32K MTP Decode (`96 tok`) | `123.06` | **`128.17`** | **`+4.15%`** | **`4/4`** |

---

## 4. Negative Control (Experiment A1: 2-Row -> 4-Row GEMV — REVERTED)

Evaluated alongside Lever A2 under the same clean-room ABBA discipline and **reverted**:
- `nc_bf16_gemv_4r` (`40 regs`, `0 spills`) & `nc_nvfp4_gemv_4r` (`62 regs`, `0 spills`):
  - `lm_head` (`262144×3072`) is already GDDR7 bandwidth-saturated (`+0.06%` BF16 / `-0.02%` NVFP4).
  - Smaller projections (`M ∈ {3072, 4096, 4608}`) halve CTA counts (`192 -> 96`, `256 -> 128`, `288 -> 144`) and hit wave quantization on `82/110` SMs (`+6%` to `+26%` microbench regression).
  - E2E Solo ABBA: `-0.51%` to `-2.72%` (`0/6` / `0/5` wins). Confirmed `2r` is the Blackwell Pareto optimum for `B=1` GEMV.

---

## 5. CUDA Sanitizer & Unit Verification

- `compute-sanitizer --tool memcheck --padding 65536` (`INT8 KV`, 18 edge cases + 12-tok MTP): **`ERROR SUMMARY: 0 errors`**
- `compute-sanitizer --tool synccheck` (`INT8 KV`, 18 edge cases + 12-tok MTP): **`ERROR SUMMARY: 0 errors`**
- `compute-sanitizer --tool memcheck --padding 65536` (`BF16 KV`, 18 edge cases + 12-tok decode): **`ERROR SUMMARY: 0 errors`**
- CPU unit test `nc_1331_mqa_prefetch_u4_ssot_and_trace_parity`: **PASS**
