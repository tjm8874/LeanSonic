# Issue #770 — Multi-Slot Zero-Copy Read-Only Shared-Prefix KV (`pc=6` Parity) & Wide-Batch Verify Optimization

- **Date**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` (`NVFP4` MoE `40/40 VRAM`, `PresetB-Q6Q8`, `DFlash 2` `spec=7`)
- **Formal Verification (Gate 1)**: `3,399` audited Lean 4 theorems across `47` modules (`0 sorry`, `0` custom axioms, `q4_v2260_prefix_cache_kernels_sm120_valid`, `q4_shared_prefix_write_disjoint_and_block_boundary_770`, `q4_shared_prefix_refcount_promotion_and_4q_causal_770`).
- **Memory & SASS Hygiene (Gate 2 / Gate 5)**:
  - `ci/audit_sass.py --cubin` PASS on BOTH `sm_120a` and `sm_121a` (`STACK: 0`, `LOCAL: 0` across all prefix & verify kernels).
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`** (`C=4 INT8 pc=6`, `C=4 NVFP4 pc=6`, `C=4 4K SPARSE NVFP4 pc=6`).
  - `compute-sanitizer --tool synccheck`: **`0 errors`** (`C=4 INT8 pc=6`).
  - **Bit-Exact Parity (Gate 3)**: **`100% 0-ULP`** (`first_diff=None`, `logits_0ulp=true`, identical `tokens_sha256` & `logits_sha256` against `C=1` Solo) across `C=4` (`INT8`, `NVFP4`, `4K` sparse `INT8` & `NVFP4`) and `C=16` (`INT8`).
  - **Leak Check**: `vram_leak_bytes = 0 B`, `rss_delta_bytes = 0 B` across multi-cycle runs.

## Key Architectural Changes (`100% 0-ULP`)

1. **Zero-Copy Read-Only Shared-Prefix State (`Q4SharedPrefixState` + `--prefix-cache-slots`)**:
   - Prefills the longest common prompt prefix once in `owner_slot` (`slots[0]`), broadcasts only recurrent state (`GDN ssm/conv`, `PLE conv/prev1/2`, `d_hc`, `qsa_idx_ring`, and `DFlash 2` ring via `broadcast_seq_ring_d2d`) with **`0 B` QSA prefix KV duplication**.
   - Refcount-safe owner promotion (`detach_slot_shared_prefix`): when `owner_slot` resets while `ref_count > 1`, promotes the lowest surviving attached slot via async GPU D2D (with VMM COW `ensure_slot_kv_rw`) before releasing the old owner.
   - Prefix-aware QSA kernels (`q4_ms_qsa_attn_verify_dense_4q_prefix`, `q4_ms_qsa_attn_decode_prefix`, `q4_ms_qsa_attn_decode_m_prefix`, `q4_ms_qsa_attn_decode_m_nvfp4_tc_prefix`, `q4_ms_qsa_score_blocks_prefix_m`) read `[0, prefix_len)` (`idx_block_k[0, prefix_len / 4)`) from `owner_slot` (L2-hot across all `C` slots) while strictly isolating slot-private writes to `pos >= prefix_len`.
2. **`nsys`-Guided Wide-Batch (`C=16/32`) `0-ULP` Verify Acceleration**:
   - **4-Query Shared-KV Dense Verify** (`q4_ms_qsa_attn_verify_dense_4q_prefix`) with `float4` (`LDG.128`/`STG.128`) Q/split-out vectorization, hoisted `all_unmasked` shared-prefix sweep, and `64`-row `d_split_out` chunking (`n_slots >= 16`, `0 B` extra VRAM on `16 GB` GPUs).
   - **2-Row Interleaved GDN Verify & Async Persist Commit** (`q4_ms_gdn_verify_8col` `REG:63`, `q4_ms_gdn_ssm_commit_all_persist` `REG:48` with next-pair `.cs` prefetch): `2×` fewer `s_k`/`s_q` SMEM reads and `2×` `warp_sum` shuffle ILP at `4 CTAs/SM`.
   - **L2-Cached Multi-Row BF16 Weight Reuse** (`__ldg` in `q4_bf16_gemv_b8` & `q4_bf16_gemv_small_pair_b8` when `B > 8/16`): eliminates `ld.global.cs` L2 bypass across `grid.y` waves.
   - **Lowered `pf64_ctas` threshold (`64 -> 32`)** and **Fused `pf_shared_gate_up_swiglu_w8a8`** (`b >= 192`, disjoint `pf.x_q8/x_sc`).

## `N=5` Interleaved ABBA Results (`RTX PRO 5000 72 GB`)

### `pc=0` vs `pc=6` (`--prefix-cache-slots`) & vs Pre-`#770` `main` (`fa62359`)

| Cell (`spec=7`, `same-prompt`) | Pre-`#770` `main` Decode / E2E | `#770` `pc=0` Prefill / Decode / E2E (med) | `#770` `pc=6` Prefill / Decode / E2E (med) | Prefill Speedup | Decode vs `main` | E2E vs `pc=0` (`N=5` ABBA) | E2E vs `main` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`C=16 INT8` (`struct`, `gen=256`)** | `4,611.6` / `3,153.7 tok/s` | `426.9 ms` / `4,935.6` / `3,255.5 tok/s` | **`30.6 ms`** / **`4,950.8`** / **`4,773.9 tok/s`** | **`13.95×`** | **`+7.36%`** | **`+46.64%` (`5/5`)** | **`+51.37%`** |
| **`C=32 INT8` (`struct`, `gen=256`)** | `5,986.3` / `3,745.8 tok/s` | `856.0 ms` / `6,375.9` / `3,820.8 tok/s` | **`36.4 ms`** / **`6,379.5`** / **`6,203.1 tok/s`** | **`23.52×`** | **`+6.57%`** | **`+62.35%` (`5/5`)** | **`+65.60%`** |
| **`C=16 NVFP4` (`struct`, `gen=256`)** | `4,553.7` / `3,106.7 tok/s` | `436.1 ms` / `4,852.3` / `3,195.7 tok/s` | **`31.4 ms`** / **`4,860.6`** / **`4,685.8 tok/s`** | **`13.89×`** | **`+6.74%`** | **`+46.63%` (`5/5`)** | **`+50.83%`** |
| **`C=32 NVFP4` (`struct`, `gen=256`)** | `5,905.6` / `3,686.3 tok/s` | `874.0 ms` / `6,282.2` / `3,756.0 tok/s` | **`37.1 ms`** / **`6,282.2`** / **`6,108.3 tok/s`** | **`23.56×`** | **`+6.38%`** | **`+62.63%` (`5/5`)** | **`+65.70%`** |
| **`C=16 INT8` (`4K` shared prefix, `gen=64`)** | — | `2,679.8 ms` / `932.3` / `268.0 tok/s` | **`178.0 ms`** / **`940.6`** / **`806.6 tok/s`** | **`15.06×`** | **`+0.89%` (`5/5` vs `pc=0`)** | **`+200.97%` (`3.01×`, `5/5`)** | — |

- **`C=1` Non-Regression Check (`RTX PRO 5000`, `INT8`, `struct`)**: `C=1 Solo = 298.1 tok/s` (`0%` regression), `C=1 DFlash2 = 966.1 tok/s` (`0%` regression).
