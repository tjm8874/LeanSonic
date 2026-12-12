# Issue `#751` Benchmark & 3-Track ABBA Audit Receipt (`2026-12-12`)

## Summary

Evaluated all three Blackwell (`sm_120a` / `sm_121a`) `Qwen4-35B-A3B` tracks independently via `N = 5` Interleaved ABBA + `100% 0-ULP` SHA-256 verification on **`NVIDIA RTX PRO 5000 72GB Blackwell`**:

- **Track 1 — `0-ULP` 19-CAS 8-Element Sorting Network + `redux.sync.max.u32` Router Top-8 (`KEEP`)**:
  - Upgraded `q4_moe_router_top8`, `q4_pf_moe_router_top8` (`18 → 3` `BAR.SYNC`), and `q4_pf_moe_router_top8_shgate` to shared `q4_warp_max_redux` + `q4_router_warp0_top8_bitonic_redux`.
  - **Clean sweep across all 6 workloads** (`5/5` wins on 5/6 workloads, `4/5` on `C=32` mixed; **`100% 0-ULP`** `tokens_sha256`, `final_logits_sha256`, and `prefill_logits_sha256`):
    - `C = 1` Solo (`NVFP4` KV): **`278.75 → 282.00 tok/s` (`+1.17%`, `5/5`)**
    - `C = 1` Solo (`INT8` KV): **`278.75 → 281.45 tok/s` (`+0.97%`, `5/5`)**
    - `C = 1` `DFlash 2` (`NVFP4` KV): **`459.00 → 463.60 tok/s` (`+1.00%`, `5/5`)**
    - `C = 32` Mixed `DFlash 2` (`NVFP4` KV): **`62.90 → 63.10 tok/s/slot` (`+0.32%`, `4/5`)**
    - `16K` Cold Prefill (`NVFP4` KV): **`26,524.30 → 26,705.70 tok/s` (`+0.68%`, `5/5`)**
    - `64K` Cold Prefill (`NVFP4` KV): **`25,859.60 → 25,966.90 tok/s` (`+0.41%`, `5/5`)**
- **Track 2 — `__ldcs` / `st.global.cs` Norm/Gate Streaming (`REVERT`)**:
  - Tested incrementally (`T1` vs `T1+T2`) on `q4_hc_norm4`, `q4_pf_hc_norm4_fused_inj`, and `q4_pf_gdn_out_norm_vec` (`100% 0-ULP`).
  - Lost on `16K NVFP4` prefill (`26,755.6 → 26,701.8 tok/s`, **`-0.20%`, `2/5`**) because NVFP4 `moe_down_out` fits in `PRO 5000`'s `96 MiB` L2 cache; reverted cleanly per ABBA gate.
- **Track 3 — Dynamic SMEM `<= 64 KiB` Audit (`REVERT` Stream-K 1-stage `sA`; all other opt-in kernels already `<= 64 KiB`)**:
  - Audited every `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` kernel in `qwen4_gpu`: `q4_qsa_select_top512_radix` (`40,960 B`), `q4_pf_shared_gate_up_swiglu_w8a8` (`51,712 B`), `q4_pf_nvfp4_streamk_gemm` (`55,296 B`), and `q4_pf_moe_nvfp4_up_w4a4_bm64` (`55,296 B`) are all strictly `<= 64 KiB` (`+1 KiB` driver overhead `<= 65,536 B`).
  - Tested tightening the two `67,584 B` 2-stage Stream-K GEMMs (`q4_pf_fp8_streamk_gemm`, `q4_pf_w8a8_streamk_gemm`) to `50,688 B` (`1`-stage `sA` + `2`-stage `sB`, `64 KiB` L1 carveout): regressed `-1.71%` to `-2.01%` (`0/5` wins across `16K`/`64K` `NVFP4`/`INT8`) due to the extra per-K-block `__syncthreads()`; reverted cleanly per ABBA gate.

## 1. Track-by-Track `N = 5` Interleaved ABBA Table (`RTX PRO 5000 72 GB`)

| Track | Workload | Arm A Med | Arm B Med | Delta | Wins | `0-ULP` SHA-256 | Verdict |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **Track 1** (`A` vs `T1`) | `C=1` Solo `NVFP4` (`tok/s`) | `278.75` | **`282.00`** | **`+1.17%`** | **`5/5`** | `26614f08...` (`PASS`) | **`KEEP`** |
| **Track 1** (`A` vs `T1`) | `C=1` Solo `INT8` (`tok/s`) | `278.75` | **`281.45`** | **`+0.97%`** | **`5/5`** | `fbdb39fe...` (`PASS`) | **`KEEP`** |
| **Track 1** (`A` vs `T1`) | `C=1` `DFlash2` `NVFP4` (`tok/s`) | `459.00` | **`463.60`** | **`+1.00%`** | **`5/5`** | `26614f08...` (`PASS`) | **`KEEP`** |
| **Track 1** (`A` vs `T1`) | `C=32` Mixed `DFlash2` (`tok/s/slot`) | `62.90` | **`63.10`** | **`+0.32%`** | **`4/5`** | `522ef63d...` (`PASS`) | **`KEEP`** |
| **Track 1** (`A` vs `T1`) | `16K` Cold Prefill `NVFP4` (`tok/s`) | `26,524.30` | **`26,705.70`** | **`+0.68%`** | **`5/5`** | `be02c23c...` (`PASS`) | **`KEEP`** |
| **Track 1** (`A` vs `T1`) | `64K` Cold Prefill `NVFP4` (`tok/s`) | `25,859.60` | **`25,966.90`** | **`+0.41%`** | **`5/5`** | `b2f87eca...` (`PASS`) | **`KEEP`** |
| **Track 2** (`T1` vs `T1+T2`) | `16K` Cold Prefill `NVFP4` (`tok/s`) | `26,755.60` | `26,701.80` | `-0.20%` | `2/5` | `be02c23c...` (`PASS`) | `REVERT` |
| **Track 2** (`T1` vs `T1+T2`) | `16K` Cold Prefill `INT8` (`tok/s`) | `26,198.30` | `26,250.90` | `+0.20%` | `5/5` | `239f1161...` (`PASS`) | `REVERT` |
| **Track 2** (`T1` vs `T1+T2`) | `64K` Cold Prefill `NVFP4` (`tok/s`) | `25,946.40` | `25,955.70` | `+0.04%` | `4/5` | `b2f87eca...` (`PASS`) | `REVERT` |
| **Track 2** (`T1` vs `T1+T2`) | `C=1` Solo `NVFP4` (`tok/s`) | `281.15` | `281.25` | `+0.04%` | `4/5` | `26614f08...` (`PASS`) | `REVERT` |
| **Track 3** (`T1` vs `T1+T3`) | `16K` Cold Prefill `NVFP4` (`tok/s`) | `26,813.60` | `26,274.10` | `-2.01%` | `0/5` | `be02c23c...` (`PASS`) | `REVERT` |
| **Track 3** (`T1` vs `T1+T3`) | `16K` Cold Prefill `INT8` (`tok/s`) | `26,212.60` | `25,703.90` | `-1.94%` | `0/5` | `239f1161...` (`PASS`) | `REVERT` |
| **Track 3** (`T1` vs `T1+T3`) | `64K` Cold Prefill `NVFP4` (`tok/s`) | `25,952.60` | `25,509.90` | `-1.71%` | `0/5` | `b2f87eca...` (`PASS`) | `REVERT` |

## 2. SASS & Sanitizer Verification (`sm_120a` & `sm_121a`)

| Kernel (`KEEP`) | `REG` | `STACK` | `SHARED` | `REDUX` | `BAR.SYNC` | `CALL.REL.NOINC` | Odd-UR `LDGSTS` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q4_moe_router_top8` (`sm_120a`/`sm_121a`) | `42` | `0` | `2,112 B` | `9` | `3` | `0` | `0` |
| `q4_pf_moe_router_top8` (`sm_120a`/`sm_121a`) | `42` | `0` | `2,112 B` | `9` | `3` *(was 18)* | `0` | `0` |
| `q4_pf_moe_router_top8_shgate` (`sm_120a`/`sm_121a`) | `42` | `0` | `2,144 B` | `9` | `3` | `0` | `0` |

- `compute-sanitizer --tool memcheck --padding 65536` (`DFlash 2` decode + `2K` prefill): **`0 errors`**.
