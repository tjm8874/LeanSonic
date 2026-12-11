# Issue #732: `C=1` Short `conv` / `prose` DFlash 2 Acceptance & Stream-0 Race Fix (`2026-12-11`)

## Root Cause Analysis

On `Qwen4-35B-A3B` with `DFlash 2` and the default `65,536`-row L2-resident FR-Spec compact head (`61,164` base tokens + `4,372`-slot dynamic ring), `conv` and `prose` prompts collapsed unpredictably to `2.9%–37.9%` acceptance (`171.6–337.0 tok/s`) while `struct` remained at `92.1%–94.5%` (`982–1,004 tok/s`):

1. **Legacy Stream-0 vs `CU_STREAM_NON_BLOCKING` Race**: `Qwen4DFlash2Drafter::note_tokens()` wrote newly encountered out-of-base token IDs (`tok >= 61,164`, e.g., token `94096` in `conv`) into `cv.ids` via legacy Stream-0 `cuMemcpyHtoD_v2` (which stages transfers `<= 64 KiB` asynchronously inside the CUDA driver) and immediately launched `quant_head_rows()` (`q4_df2_bf16_to_q4` / `q4_df2_q8row_to_q4` / `q4_df2_bf16_to_q8_64` / `q4_df2_q8row_to_q8_64`) on `CU_STREAM_NON_BLOCKING` `compute_stream`. Because a non-blocking stream does not synchronize with legacy Stream 0, the quantization kernel raced ahead and read the stale empty-slot sentinel `row_ids[r] == -1` (`0xFFFFFFFF`).
2. **Signed-to-Unsigned Sign-Extension UB**: Casting `int32_t(-1)` via `static_cast<size_t>(row_ids[r])` read 4 KiB *before* `lm_head` in VRAM (inside a valid prior allocation, causing no segfault), quantizing garbage scales (`NaN` / `~1e35`) into `w_q4_sc64[dst_row]`. Moments later, Stream 0 committed the real token ID into `cv.ids[dst_row]`, permanently poisoning that compact row so it hijacked DFlash 2 Top-1 predictions with `conf = 1.0`/`NaN` for the remainder of the sequence. `struct` was unaffected because its tokens stay almost entirely inside `< 61,164`.

## Fix Summary

1. **Legacy Stream-0 Synchronization** (`crates/leansonic-core/src/qwen4_dflash2.rs`): Synchronize Stream 0 (`cuStreamSynchronize(null)`) immediately after `cuMemcpyHtoD_v2` in `note_tokens()` and `restore_cur_seq_ring()`, and after `cuMemsetD8_v2` in `reset()`, before any `compute_stream` kernel reads `cv.ids`.
2. **Defensive Row-ID Bounds Guard** (`kernels/qwen4_dflash2_sm120.cu`): Guard `raw_r < 0 || raw_r >= kDf2Vocab` before converting `raw_r` to `size_t` across all 4 compact-vocab head-quantization kernels (`q4_df2_bf16_to_q4`, `q4_df2_q8row_to_q4`, `q4_df2_bf16_to_q8_64`, `q4_df2_q8row_to_q8_64`).
3. **WeaverTree Aux-Overlap Wiring** (`crates/leansonic-core/src/qwen4_gpu/weaver_tree.rs`): Mark `df2.mark_aux_precomputed_c1(b)` in `verify_weaver_tree_tokens` (matching `verify_draft_tokens`; reset automatically on branch compaction).
4. **Formal Proof & Regression Tests**:
   - Lean 4 theorem `q4_df2_compact_row_id_guard_and_zero_ulp_732` in `spec/LeanSonic/Proofs/SpecVerify.lean` (`2,619` total theorems, `0 sorry`, `0` custom axioms).
   - Real Red->Green Rust tests `df2_quant_head_kernels_guard_negative_row_ids_732` and `df2_stream0_uploads_sync_before_nonblocking_compute_732`.

## Hardware Results (`NVIDIA RTX PRO 5000 72GB Blackwell`, `N = 5` Interleaved `ABBA`, `gen=256`, `spec=7`)

| Workload (`KV`) | Arm A Pre-Fix (`273ded5`) Mean / Median (Acc Range) | Arm B `#732` Mean / Median (Acc, `5/5` Exact) | Mean / Median Gain | `ABBA` Wins | `Solo == DFlash 2` Parity |
|---|---:|---:|---:|---:|---|
| `conv` (`INT8`) | `287.68` / `312.6 tok/s` (`28.9%–37.9%` non-det) | **`360.70`** / **`360.7 tok/s`** (`125/265 = 47.2%`) | **`+25.38%`** / **`+15.39%`** | **5/5** | **`100% 0-ULP`** |
| `prose` (`INT8`) | `246.72` / `257.5 tok/s` (`2.9%–44.1%` non-det) | **`343.30`** / **`343.3 tok/s`** (`116/263 = 44.1%`) | **`+39.15%`** / **`+33.32%`** | **5/5** | **`100% 0-ULP`** |
| `conv` (`NVFP4`) | `284.06` / `279.3 tok/s` (`21.7%–37.5%` non-det) | **`406.44`** / **`406.4 tok/s`** (`144/280 = 51.4%`) | **`+43.08%`** / **`+45.51%`** | **5/5** | **`100% 0-ULP`** |
| `prose` (`NVFP4`) | `274.94` / `274.4 tok/s` (`24.5%–28.9%` non-det) | **`351.02`** / **`351.0 tok/s`** (`121/264 = 45.8%`) | **`+27.67%`** / **`+27.92%`** | **5/5** | **`100% 0-ULP`** |
| `struct` (`INT8`) | `981.86` / `981.8 tok/s` (`92.1%`) | **`981.94`** / **`981.9 tok/s`** (`221/240 = 92.1%`) | `+0.01%` / `+0.01%` | Parity | **`100% 0-ULP`** |
| `struct` (`NVFP4`) | `1,004.16` / `1,004.2 tok/s` (`94.5%`) | **`1,004.40`** / **`1,004.5 tok/s`** (`222/235 = 94.5%`) | `+0.02%` / `+0.03%` | Parity | **`100% 0-ULP`** |

### `gen=1024` Warm Reference (`RTX PRO 5000 72GB`, `spec=7`)

| Workload (`KV`) | Speed (`tok/s`) | Acceptance | `tok/win` | `ms/win` |
|---|---:|---:|---:|---:|
| `conv` (`INT8`) | **`391.7 tok/s`** | `564/1085` (`52.0%`) | `2.23` | `5.70 ms` |
| `prose` (`INT8`) | **`334.1 tok/s`** | `453/945` (`47.9%`) | `1.79` | `5.37 ms` |
| `conv` (`NVFP4`) | **`448.5 tok/s`** | `641/1136` (`56.4%`) | `2.67` | `5.96 ms` |
| `prose` (`NVFP4`) | **`351.6 tok/s`** | `491/1004` (`48.9%`) | `1.92` | `5.46 ms` |

## Consumer 16 GB Gate (`NVIDIA GeForce RTX 5070 Ti 16GB`, `Official NVFP4` + `DFlash 2`)

- `NVFP4` KV (`13.62/15.47 GiB` VRAM, `26/40 VRAM + 14/40 HostPinned`, `0 OOM`, `gen=128`):
  - `conv`: **`157.8 tok/s`** (`106/114 = 93.0%` acc, `100% 0-ULP` `tokens_sha256 == Solo`)
  - `prose`: **`95.4 tok/s`** (`67/135 = 49.6%` acc, `100% 0-ULP` `tokens_sha256 == Solo`)
- `INT8` KV (`13.66/15.47 GiB` VRAM, `0 OOM`, `gen=128`):
  - `prose` (default): **`77.8 tok/s`** (`58/116 = 50.0%` acc, `100% 0-ULP` `tokens_sha256 == Solo`)
  - `conv` (`LEANSONIC_DF2_FRSPEC_VOCAB=65536`): **`185.3 tok/s`** (`80/102 = 78.4%` acc, `100% 0-ULP` `tokens_sha256` & `final_logits_sha256 == Solo`)

## Sanitizers (Gate 2, `conv`, `DFlash 2 spec=7`, `gen=32`)

- `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`** (`accepted=18/39 = 46.2%`)
- `compute-sanitizer --tool synccheck`: **`0 errors`** (`accepted=18/39 = 46.2%`, exact `tokens_sha256` & `final_logits_sha256` match)
- `compute-sanitizer --tool racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`**
