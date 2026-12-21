# NemoChonk Long-Context MTP Verify Shared INT8 DSA Indexer Pass 1 (`#1292`)

- **Date**: `2026-12-20`
- **Issue**: `#1292`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, `LEANSONIC_CTX=66560`, `DualSlotReplaySSM`)
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (all-resident On-VRAM, `vram_weights=48.48 GiB`, `default tau=0.0`)
  - `NVIDIA RTX PRO 4500 Blackwell` (`32 GB`, Clock-LFU cold-MoE offload `297/512` slots/layer + `12t` AVX-512 CPU cold MoE, `vram_weights=28.24 GiB`, `default tau=3.5`)
- **Decision**: **KEEP (Default ON, opt-out via `LEANSONIC_NC_VERIFY_IDX_SHARE=0`)**

## 1. Mechanism & Lean 4 SSOT Formalization

During `C=1` long-context MTP target verification (`P >= 2048`, `2 <= B <= 4`, `kv_int8`, `!use_dev_pos`), the existing single-row helper `launch_dsa_indexer_single_raw` invoked `nc_dsa_indexer_scores_hist_batch_int8` `B` separate times with `B=1`, re-reading the entire INT8 Lightning Indexer key cache `[0..P+t]` across all 8 DSA layers (`276,834,624 B/step` at `64K, B=4`).

Issue `#1292` borrows rows `0..B` of the already-allocated, idle `NcMacroPrefillScratch` buffers (`idx_q_sub`, `idx_w_sub`, `idx_scores_sub`, `idx_hist_sub`) — **`0 B` extra GPU VRAM**, **zero CUDA kernel changes**:
- Runs exact single-row `layernorm_3072` + `idx_wq_b` / `idx_weights_proj` GEMVs into `idx_q_sub[t]` / `idx_w_sub[t]` (`0-ULP` identical Q/W inputs).
- Launches `nc_dsa_indexer_scores_hist_batch_int8` **once** for all `B` rows (`grid = (ceil((P + B) / 256), 1, 1)`, `block = (128, 1, 1)`), reducing `64K B=4` logical INT8 index key reads from `276,834,624 B` to `69,210,240 B` (**`-207,624,384 B ≈ -198.01 MiB/step`**, `-75.0%`).
- Runs existing Pass 2 (`nc_dsa_topk2048_select_batch`, `B=1`, `pos0 = P + t`) + Split-KV MQA per row.

Formalized in `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean` (`0 sorry`, `0` custom axioms; `8,251` theorems across `131` modules):
- `LowRustIR` SSOT functions: `nc_dsa_verify_idx_share_eligible_1292_ir` and `nc_dsa_verify_idx_share_grid_x_1292_ir`.
- Proofs: `nc_verify_idx_share_all_rows_exceed_topk_1292`, `nc_verify_idx_share_row_bounds_and_disjoint_1292`, `nc_verify_idx_share_grid_covers_all_valid_keys_1292`, `nc_verify_idx_share_float4_aligned_1292`, and `nc_verify_idx_share_logical_bytes_saved_1292`.

## 2. Correctness, Safety & VRAM Verification

| Check | RTX PRO 5000 72 GB | RTX PRO 4500 32 GB |
| :--- | :--- | :--- |
| **Pass 1 Kernel Parity (`24` `(pos0, B)` grid points = `72` rows: `pos0 ∈ {2048, 2049, 2079, 2080, 2303, 2304, 16384, 65536}`, `B ∈ {2,3,4}`)** | **`0-ULP` `scores`**, **`0-bit` `hist`**, exact strict-above-threshold Top-2048 invariant (`A/A` & `A/B` tie-bin order variance only in Pass 2 `atomicAdd`) | **`0-ULP` `scores`**, **`0-bit` `hist`**, exact strict-above-threshold Top-2048 invariant |
| **Future-Key Poison (`pos_p+1..pos_p+3` set to `i8::MAX` / `1e6`)** | **`0-bit` leak** into row `0` `scores` & `hist` | **`0-bit` leak** into row `0` `scores` & `hist` |
| **Full-Model `verify_tokens_batch` Logits (`ReadOnlyReplay`, same KV+SSM)** | `P=2047`: `preds=EXACT`, `cos=0.9999961` (A/A `0.9999847`); `P=2048`: `preds=EXACT`, `cos=0.9999992`; `P=16384`: `preds=EXACT`, `cos=0.9999661` (A/A `0.9998005`) | `P=2047`: `preds=EXACT`, `cos=0.9999806`; `P=2048`: `preds=EXACT`, `cos=0.9999953` (A/A `0.9999888`) |
| **E2E `256`-Token Generation Parity (`16K` & `64K`, all 6 long-context configs)** | **`100%` bit-exact (`AA=true, AB=true`)** across all 6 cases (+ `512` `AA=true, AB=true`) | **`100%` bit-exact (`AA=true, AB=true`)** across all 6 long-context cases (`512` is below `min_pos=2048`, path inactive) |
| **`compute-sanitizer --tool memcheck` (`P=2100`, `B=4`, `11` shared verify steps)** | **`ERROR SUMMARY: 0 errors`** | — (same PTX/SASS kernel path) |
| **`compute-sanitizer --tool synccheck` (`P=2100`, `B=4`, `11` shared verify steps)** | **`ERROR SUMMARY: 0 errors`** | — |
| **VRAM Resident Delta (`CTX=66560`)** | **`0 B`** (`free_before=20,261 MiB`, `free_after=20,261 MiB`, `0 OOM`) | **`0 B`** (`free_before=677 MiB`, `free_after=677 MiB`, `0 OOM`) |

## 3. Pass 1 CUDA-Event ABBA (`8` DSA Layers, `N = 6` Quartets)

| Context `P` | `B` | RTX PRO 5000 (`A -> B`) | Delta | RTX PRO 4500 (`A -> B`) | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `2048` | `2` | `0.256 -> 0.186 ms` | **`-27.57%`** | `0.231 -> 0.167 ms` | **`-27.54%`** |
| `2048` | `3` | `0.383 -> 0.242 ms` | **`-36.84%`** | `0.347 -> 0.219 ms` | **`-37.08%`** |
| `2048` | `4` | `0.510 -> 0.298 ms` | **`-41.55%`** | `0.462 -> 0.270 ms` | **`-41.67%`** |
| `4096` | `4` | `0.513 -> 0.299 ms` | **`-41.73%`** | `0.463 -> 0.271 ms` | **`-41.58%`** |
| `16384` | `4` | `0.514 -> 0.299 ms` | **`-41.80%`** | `0.466 -> 0.272 ms` | **`-41.74%`** |
| `65536` | `2` | `0.359 -> 0.251 ms` | **`-29.98%`** | `0.379 -> 0.288 ms` | **`-23.96%`** |
| `65536` | `3` | `0.529 -> 0.308 ms` | **`-41.65%`** | `0.537 -> 0.339 ms` | **`-36.80%`** |
| **`65536`** | **`4`** | **`0.711 -> 0.370 ms`** | **`-47.99%`** | **`0.709 -> 0.403 ms`** | **`-43.18%`** |

Every `(P, B)` from `P = 2048` through `65536` improves by **`-23.96%` to `-47.99%`** with zero small-`P` occupancy regression, confirming `ncVerifyIdxShareMinPos1292 = 2048`.

## 4. End-to-End Verify & Decode Same-Binary ABBA (`N = 6` Quartets = `12 A + 12 B`, `gen = 256`)

| Case | RTX PRO 5000 Verify (`vf_wins`) | RTX PRO 5000 Decode (`dec_wins`) | RTX PRO 4500 Verify (`vf_wins`) | RTX PRO 4500 Decode (`dec_wins`) |
| :--- | ---: | ---: | ---: | ---: |
| **`64K_conv_B4_d3_tau0`** | `10.189 -> 9.849 ms` (**`-3.34%`**, `6/6`) | `215.94 -> 221.25 tok/s` (**`+2.46%`**, `5/6`) | `11.892 -> 11.549 ms` (**`-2.89%`**, `6/6`) | `184.85 -> 190.23 tok/s` (**`+2.91%`**, `6/6`) |
| **`64K_json_B4_d3_tau0`** | `10.096 -> 9.762 ms` (**`-3.31%`**, `6/6`) | `251.93 -> 252.78 tok/s` (`+0.34%`, `5/6`; initial `+2.78%`) | `11.783 -> 11.446 ms` (**`-2.86%`**, `6/6`) | `213.24 -> 217.67 tok/s` (**`+2.08%`**, `4/6`) |
| **`64K_conv_B3_d2_tau0`** | `8.406 -> 8.180 ms` (**`-2.69%`**) | `238.89 -> 249.42 tok/s` (**`+4.40%`**, `6/6`) | `10.172 -> 9.962 ms` (**`-2.07%`**, `6/6`) | `204.36 -> 210.16 tok/s` (**`+2.83%`**, `4/6`) |
| **`64K_conv_B2_d1_tau0`** | `6.695 -> 6.588 ms` (**`-1.60%`**) | `254.58 -> 258.33 tok/s` (**`+1.47%`**, `6/6`) | `8.373 -> 8.259 ms` (**`-1.36%`**, `6/6`) | `206.69 -> 210.47 tok/s` (**`+1.83%`**, `6/6`) |
| **`64K_conv_normal_tau`** | `10.184 -> 9.856 ms` (**`-3.22%`**) | `215.40 -> 226.60 tok/s` (**`+5.20%`**, `6/6`) | `10.939 -> 10.643 ms` (**`-2.71%`**, `6/6`) | `193.48 -> 203.51 tok/s` (**`+5.19%`**, `5/6`) |
| **`16K_conv_B4_d3_tau0`** | `9.370 -> 9.149 ms` (**`-2.36%`**) | `275.21 -> 281.12 tok/s` (**`+2.15%`**, `6/6`) | `11.128 -> 10.947 ms` (**`-1.63%`**, `6/6`) | `229.67 -> 238.79 tok/s` (**`+3.97%`**, `5/6`) |
| **`512_short_B4_d3_tau0`** (inactive) | `7.463 -> 7.465 ms` (`+0.02%`) | `224.55 -> 224.51 tok/s` (`-0.02%`) | `10.746 -> 10.917 ms` (`+1.59%`, `A/A` offload noise) | `150.58 -> 146.47 tok/s` (`-2.73%`, `A/A` diverged at tok 47; feature inactive `< 2048`) |

## 5. Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_GPU=0 \
LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 LEANSONIC_CTX=66560 \
NC_1292_MODE=all NC_1292_ROUNDS=6 \
cargo test --release -p leansonic-core --lib nc_1292_gpu_aa_ab_parity_and_abba -- --ignored --nocapture
```
