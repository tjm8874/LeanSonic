# Issue #755 — Ragged Multi-Slot Batched Prefill (`C = 2..32`) & Vectorized Scalar-Decay WY GDN (`2026-12-12`)

## Summary
- **Goal**: Eliminate `C×` redundant weight reads during multi-slot short-prompt prefill waves (`serve_qwen4.rs` Short-Prompt Folding & `Qwen4GpuEngine::prefill_ragged_slots`) by packing `C = 2..32` variable-length slot slices into one zero-padding ragged wave and launching ragged Chunk-64 WY GDN with a 2-warp vectorized `__shfl_up_sync` scalar-decay prefix scan (`kindlingai/tessera#2973`, MIT clean-room adaptation).
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`), `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`).
- **Outcome**: **`KEEP` (`24/24` ABBA wins across `C = 16 × {64, 128, 256, 512}`, `1.85×–6.71×` speedup, `100% 0-ULP`, `compute-sanitizer --padding 65536` `0 errors`, `C = 1` `16K` Cold Prefill `+0.59%–+0.79%` non-regression)**.

## 1. `N = 6` Interleaved ABBA Results (`RTX PRO 5000 72 GB`)

| Workload (`C = 16`) | Sequential (`16 × prefill_slot_chunk`) | Ragged (`prefill_ragged_slots`) | Speedup | ABBA Wins | Parity |
|---|---:|---:|---:|---:|:---:|
| **`C=16 × 64` (`1,024 tok`)** | `343.17 ms` (`2,983.9 tok/s`) | **`51.13 ms` (`20,028.2 tok/s`)** | **`6.71×`** | **`6/6`** | `100% 0-ULP` |
| **`C=16 × 128` (`2,048 tok`)** | `352.19 ms` (`5,815.0 tok/s`) | **`83.97 ms` (`24,388.9 tok/s`)** | **`4.19×`** | **`6/6`** | `100% 0-ULP` |
| **`C=16 × 256` (`4,096 tok`)** | `399.87 ms` (`10,243.4 tok/s`) | **`142.58 ms` (`28,727.3 tok/s`)** | **`2.80×`** | **`6/6`** | `100% 0-ULP` |
| **`C=16 × 512` (`8,192 tok`)** | `505.26 ms` (`16,213.3 tok/s`) | **`273.79 ms` (`29,920.3 tok/s`)** | **`1.85×`** | **`6/6`** | `100% 0-ULP` |

- **`C = 1` Non-Regression (`16K` Cold Prefill, `NVFP4` KV, default `0-ULP`)**: `584.44–585.62 ms` (`27,977.1–28,033.6 tok/s`, vs `v2.24.0` baseline `27,812.7 tok/s`), `prefill_logits_sha256=50feb7f029eb6d9282f941184b94d00185e08966fc81d04c761e25c3789ceff0` (`3/3` bit-exact).

## 2. `nsys` GDN Kernel Breakdown (`C = 16 × {64, 128, 256, 512}`, `N = 1` sweep)

| Stage | Sequential Kernels (Launches / Total GPU Time) | Ragged Kernels (Launches / Total GPU Time) | Delta |
|---|---:|---:|---:|
| **GDN Conv + Norm** | `3,840` / `27.81 ms` | `240` / `17.56 ms` | **`16×` fewer launches, `-36.9%`** |
| **GDN Chunk-64 WY Prep** | `3,840` / `142.85 ms` | `240` / `77.31 ms` | **`16×` fewer launches, `-45.9%`** |
| **GDN Conv Commit** | `3,840` / `6.48 ms` | `240` / `0.70 ms` | **`16×` fewer launches, `-89.2%`** |
| **GDN Chunk-64 WY Rec** | `3,840` / `63.75 ms` | `240` / `65.57 ms` | **`16×` fewer launches** |
| **Tail Gather (`d_hc` + `x_last`)** | — | `8` / `0.05 ms` (`6.2 us/wave`) | negligible |
| **Total GDN Stages** | **`15,360` / `240.88 ms`** | **`960` / `161.13 ms`** | **`16×` fewer launches, `-33.1%`** |

## 3. SASS Resource & Verification Summary (`sm_120a` & `sm_121a`)

| Kernel | `REG` | `STACK` | `SHARED` | `LOCAL` | `STL/LDL` | `odd_UR_LDGSTS` |
|---|---:|---:|---:|---:|---:|---:|
| `q4_ms_gdn_conv_norm_ragged` | `39` | `0` | `1,056 B` | `0` | `0` | `0` |
| `q4_ms_gdn_conv_commit_ragged` | `26` | `0` | `1,024 B` | `0` | `0` | `0` |
| `q4_ms_ragged_gather_tail` | `18` | `0` | `1,024 B` | `0` | `0` | `0` |
| `q4_ms_gdn_wy_ragged_prep` | `127` | `0` | `31,824 B` | `0` | `0` | `0` |
| `q4_ms_gdn_wy_ragged_rec` | `255` | `0` | `46,848 B` | `0` | `0` | `0` |
| `q4_ms_gdn_wy_ragged_prep_fp8` | `160` | `0` | `29,920 B` | `0` | `0` | `0` |
| `q4_ms_gdn_wy_ragged_rec_fp8` | `160` | `0` | `24,320 B` | `0` | `0` | `0` |

- **Gate 1 (Lean 4)**: `q4_v2240_ragged_wy_sm120_resources_755`, `ragged_chunk_meta_disjoint_and_sum_755`, `ragged_prefill_slot_state_equiv_755` (`2,893` audited theorems across `42` modules, `0 sorry`, `0` custom axioms).
- **Gate 2 (Sanitizer)**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` passed with **`0 errors`** on both `q4_ms_gdn_wy_ragged_0ulp_755` (all 4 `(FP16/FP8) × (FP32/BF16)` modes) and full-model `q4_prefill_ragged_slots_full_model_parity_755`.
- **Gate 3 (`0-ULP` Parity)**:
  - Isolated WY GDN (`{17, 64, 129, 200}`): **`100% 0-ULP`** on `o_raw`, `conv_state`, `ssm_state` across all 4 modes.
  - Full-model `Qwen4-35B-A3B` (`Solo` & `+ DFlash 2`): exact 5-step trajectory match on `{64, 128, 129, 256}` vs sequential `prefill_slot_chunk`, plus zero cross-slot contamination on sub-64 slot (`len = 17`) across distinct neighbor batches.
