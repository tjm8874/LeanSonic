# Dory2.0-4B Recurrent-Depth SOL, Hybrid Suffix Spec & Tiered Cache Receipt (`v3.10.2`, `#1447`)

- **Date (UTC)**: `2026-12-24`
- **Target Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`Q8_K_XL` `4.00 GiB` vs official `BF16` `7.50 GiB`, `52` physical / `124` logical layers @ `K=4`)
- **Resolved Scope**: `#1447` Follow-Up (`issuecomment-8039861053`) — Phase 0 Recurrent-Depth Telemetry (`A.1`–`A.4`) & `0-ULP` Optimizations (`B.1`–`B.4`):
  - `A.1`: `K ∈ {1, 2, 3, 4}` Solo `step_ms(K)` slope decomposition (`Recurrent-24` 1-loop vs `Fixed Input-14 + Output-14 + LM + Seam`)
  - `A.2`: `loop_draft` weight amortization, `save_hist_ms = 0.00 ms`, `accept_hist[0..=7]`, and `avg_emit` breakdown
  - `A.3`: `per_loop` (`15` Target Attn KV slots) vs `last_loop` (`6` Target Attn KV slots) long-context comparison (`4K`, `16K`)
  - `A.4`: Looped Error Compounding `K ∈ {1, 2, 3, 4}` `Q8_K_XL` vs official `BF16` KLD monitor
  - `B.1`: Asymmetric L2 Cache Protection (`__ldcs` `evict_first`) Dual-Blackwell `N=6` ABBA evaluation & honest Keep-or-Revert retraction
  - `B.2`: Fused `dory2_ad_up_res_q8_f32` (`-192` launches @ `K=4`), register-cached `dory2_seam_entry_f32` (`block=512`), and fused `dory2_bf16_state_update_exit_f32` (`0` `y_buf` roundtrip)
  - `B.3`: Zero-weight `Dory2SuffixDrafter` (`min_match = 6`, `g <= 7`, single CUDA Graph `suffix_verify_graphs`) + Lean-verified `CurveK`-style `Dory2DynamicGamma` (`4..7`)
  - `B.4`: Zero-clone `FullState` restore (`80.8×–97.5×`) & loop-count-agnostic `Input-14` lightweight boundary tier (`4.24×` smaller host RAM)

---

## 1. `A.1` Elastic Loop Scaling Decomposition (`K ∈ {1, 2, 3, 4}`, `N=6` Median, `100% 0-ULP`)

| Metric (`Dory2.0-4B-Q8_K_XL`) | `RTX PRO 5000 72 GB` (`Copy SOL = 1,081.6 GB/s`) | `RTX PRO 4500 32 GB` (`Copy SOL = 734.2 GB/s`) |
| :--- | ---: | ---: |
| **`K=1` Solo (`52` layers)** | **`253.41 tok/s`** (`3.946 ms`, **`89.8%` SOL**) | **`184.80 tok/s`** (`5.411 ms`, **`96.4%` SOL**) |
| **`K=2` Solo (`76` layers)** | **`177.43 tok/s`** (`5.636 ms`) | **`129.92 tok/s`** (`7.697 ms`) |
| **`K=3` Solo (`100` layers)** | **`136.47 tok/s`** (`7.328 ms`) | **`100.18 tok/s`** (`9.982 ms`) |
| **`K=4` Solo (`124` layers)** | **`110.87 tok/s`** (`9.020 ms`, **`87.9%` SOL**) | **`81.52 tok/s`** (`12.267 ms`, **`95.3%` SOL**) |
| **Pure `Recurrent-24` 1-Loop Slope (`(t4 - t1)/3`)** | **`1.691 ms`** (`934.2 GB/s` = **`86.4%` Copy SOL**) | **`2.285 ms`** (`691.4 GB/s` = **`94.2%` Copy SOL**) |
| **Fixed Overhead (`Input-14 + Output-14 + LM + Seam`)** | **`2.255 ms`** (`997.9 GB/s` = **`92.3%` Copy SOL**) | **`3.126 ms`** (`719.7 GB/s` = **`98.0%` Copy SOL**) |

*(B.2 Fusions alone lift `v3.10.1 → v3.10.2`: `PRO 5000` `K=1` `249.09 → 253.41` `+1.7%`, `K=4` `108.24 → 110.87` `+2.4%`, `loop_draft` `161.31 → 164.98` `+2.3%`; `PRO 4500` `K=1` `182.69 → 184.80`, `K=4` `80.24 → 81.52`, `loop_draft` `118.58 → 120.40`.)*

---

## 2. `B.3 + A.2` Hybrid `SuffixDrafter` + `CurveK` Dynamic `γ` (`K=4`, `N=6` ABBA, `100% 0-ULP`)

| Workload (`K=4`, `128 tok`) | GPU | Solo | Fixed `g=4` | Default `Suffix+FixedG4` (`min_match=6`) | Opt-In `Suffix+DynG(4..7)` | Telemetry (`save_hist`, `suf_rnd`, `avg_emit`, `hist[0..7]`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`std_json`** | `RTX PRO 5000` | `110.77` | `164.97` | **`164.98 tok/s` (`+0.00%`, `1.49×`)** | `155.70` | `save_hist=0.00ms`, `suf=0/27`, `avg_emit=4.70`, `[0,0,2,4,21,0,0,0]` |
| **`std_json`** | `RTX PRO 4500` | `81.42` | `120.41` | **`120.40 tok/s` (`-0.01%`, `1.48×`)** | `115.31` | `save_hist=0.00ms`, `suf=0/27`, `avg_emit=4.70`, `[0,0,2,4,21,0,0,0]` |
| **`struct_repeat`** | `RTX PRO 5000` | `100.68` | `155.86` | **`199.24 tok/s` (`+27.83%`, `1.98×`)** | **`206.40 tok/s` (`+32.4%`, `2.05×`)** | `save_hist=0.00ms`, `suf=8/24 (45 acc)`, `avg_emit=5.29`, `[2,0,0,1,14,2,0,5]` |
| **`struct_repeat`** | `RTX PRO 4500` | `76.45` | `117.24` | **`149.78 tok/s` (`+27.76%`, `1.96×`)** | **`155.69 tok/s` (`+32.8%`, `2.04×`)** | `save_hist=0.00ms`, `suf=8/24 (45 acc)`, `avg_emit=5.29`, `[2,0,0,1,14,2,0,5]` |

*Keep-or-Revert Decision*: Because `d=1` draft steps cost `3.83 GB/step`, expanding `d=1` `gamma` past `4` regresses non-repetitive prose/JSON (`-5.6%`), whereas zero-weight `SuffixDrafter` (`min_match=6`, `g <= 7`) adds **`0.00%` overhead** on non-repetitive text while accelerating structured/repetitive JSON & code by **`+27.8%` (`1.98×` vs Solo)** at `100% 0-ULP`. Accordingly, `hybrid_suffix_spec = true` is **KEEP ON BY DEFAULT**, and `dynamic_gamma` (`4..7`) ships opt-in via `set_hybrid_spec_mode(true, true)`.

---

## 3. `B.4` Zero-Clone `FullState` & `Input-14` Lightweight Tiered Prefix Cache (`4,849 tok`, `K=4`, `0-ULP`)

| GPU | Cold Prefill | `v3.10.1` Full Hit | **`v3.10.2` Zero-Clone Full Hit** | **`Input-14` Boundary Tier** | Host RAM (`Input-14` vs `Full`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`RTX PRO 5000 72 GB`** | `2,113.50 ms` | `100.46 ms` (`20.88×`) | **`26.17 ms` (`80.77×`!)** | `1,864.71 ms` (`-11.8%`, cross-`K`, `0-ULP`) | **`100.0 MiB` vs `424.0 MiB` (`4.24×` smaller)** |
| **`RTX PRO 4500 32 GB`** | `2,521.24 ms` | `97.08 ms` (`25.64×`) | **`25.87 ms` (`97.46×`!)** | `2,235.88 ms` (`-11.3%`, cross-`K`, `0-ULP`) | **`100.0 MiB` vs `424.0 MiB` (`4.24×` smaller)** |

---

## 4. `A.3`, `A.4`, and `B.1` (Honest Keep-or-Revert Retraction) Receipts

- **`A.3` `per_loop` (`15` Target Attn KV) vs `last_loop` (`6` Target Attn KV, `2.5×` smaller KV VRAM; `73` GDP slots independent)**:
  - `RTX PRO 5000`: `4K` `PerLoop 96.11` vs `LastLoop 96.19 tok/s` | `16K` `PerLoop 63.18` vs `LastLoop 63.20 tok/s` (`0-ULP` verified).
  - `RTX PRO 4500`: `4K` `PerLoop 74.13` vs `LastLoop 74.17 tok/s` | `16K` `PerLoop 54.43` vs `LastLoop 54.40 tok/s` (`0-ULP` verified).
- **`A.4` Looped Error Compounding (`Q8_K_XL` vs official `BF16` KLD, `RTX PRO 5000`)**:
  - `K=1`: `0.000911` (`top1 1049 == 1049`), `K=2`: `0.000436` (`1049 == 1049`), `K=3`: `0.000750` (`1049 == 1049`), `K=4`: `0.000474` (`1049 == 1049`). Default remains lossless-fidelity `Q8_K_XL` (no lossy PTQ on Recurrent layers).
- **`B.1` Asymmetric L2 `evict_first` (`__ldcs`) — Honest ABBA Retraction (Kept OFF by Default)**:
  - `EVICT_1PASS K=4 ABBA`: `PRO 5000` `110.84 → 109.38 tok/s (-1.31%)` | `PRO 4500` `81.48 → 80.35 tok/s (-1.39%)`.
  - `EVICT_KV 4K / 16K`: `PRO 5000` `-0.83% / -2.18%` (`PerLoop`), `-0.89% / -2.22%` (`LastLoop`) | `PRO 4500` `-0.60% / -1.90%` (`PerLoop`), `-0.66% / -1.83%` (`LastLoop`).
  - *Conclusion*: Blackwell `sm_120` default cached `LDG.E` strictly outperforms `.cs` (`__ldcs`) across all 1-pass weight and 16K KV streams; `evict_first` remains OFF by default (`set_evict_first_mode(false, false)`).

---

## 5. Formal Verification, `sm_120a` SASS, and 4-Tool `compute-sanitizer`

- **Lean 4 SSOT (`spec/LeanSonic/Proofs/Dory2RecurrentOpt1447V2.lean`)**: **`10,136` Lean 4 theorems across `155` project modules** (`0 sorry`, `0` custom axioms, `57` EmitKernel theorems, `276` locked statements+closures).
- **`sm_120a` SASS**: **`V3102_STL_LDL_COUNT=0`**, `STACK: 0`, `LOCAL: 0`; `dory2_ad_up_res_q8_f32` (`36` regs, `1` barrier, `416 B` SMEM), `dory2_bf16_state_update_exit_f32` (`46` regs, `0` barriers), `dory2_q8_dp4a_gemv_evict_f32` (`44` regs, `0` barriers).
- **4-Tool `compute-sanitizer`**: `memcheck --padding 65536` (Eager & CUDA Graphs) `0 errors`, `synccheck 0 errors`, `initcheck 0 errors`, `racecheck 0 hazards`, plus planted-OOB red control `rc == 77`.
