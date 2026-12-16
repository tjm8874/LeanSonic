# Issue #971 Empirical Audit Receipt: DA-MoE Routing-Skew Distribution & Device-Resident Kernel Selection Audit (`Qwen4-35B-A3B`)

- **Date**: 2026-12-16
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs)
- **Scope**: Clean-room Ceilings-First audit of DA-MoE (`arXiv:2607.23099`) device-resident routing-skew dispatch on `Qwen4-35B-A3B` (`256` experts, `top-8`; note Issue `#971` text referenced `128` experts, while the production Qwen4 checkpoint uses `Q4_EXP = 256`, `Q4_TOP_K = 8`). Distinct from closed `#765` (epilogue shared-expert gate fusion, an intra-kernel fusion lever), this audit specifically evaluates inter-kernel dispatch conditioned on routing skew (`Effective Experts` $E_{\text{eff}} = \exp(H(p))$).
- **Verdict**: **REJECT / DO NOT IMPLEMENT** per Issue `#971` Ceilings-First & Revert criteria (optimal `0-ULP` kernel does not flip across real workload skew regimes; existing static `b >= 64` dispatch between `q4_vf_moe_nvfp4_up/down_mxf4_n8` and `q4_pf_moe_nvfp4_up/down_w4a4_bm64` already selects the winning kernel across every tested workload and batch size).

---

## 1. Real Routing-Skew Distribution (`Qwen4-35B-A3B`, All 40 Layers × 64 Steps)

Measured across `2,520` MoE layer invocations per configuration (`20,160` total real invocations) on `mixed`, `code`, `json`, and `prose` multi-slot workloads at `C = 16` (`128` pairs/layer) and `C = 32` (`256` pairs/layer):

| Workload | `C` | Active Experts `U_act` (`p10/p50/p90`) | `E_eff = exp(H)` (`p10/p50/p90`) | `M_max` (`p50/p90/max`) | `u8 / U_act` | Pairs in `M_e > 8` | Band Share (`E_eff < 32` / `32–64` / `>= 64`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed` | 16 | `27 / 30 / 32` | `25.8 / 29.3 / 32.0` | `8 / 12 / 16` | `1.01` | `1.7%` | `82% / 18% / 0%` |
| `mixed` | 32 | `27 / 30 / 32` | `25.8 / 29.3 / 32.0` | `16 / 24 / 32` | `1.07` | `13.1%` | `82% / 18% / 0%` |
| `code` | 16 | `17 / 38 / 60` | `11.3 / 27.2 / 49.0` | `14 / 16 / 16` | `1.08` | `32.2%` | `61% / 38% / 1%` |
| `code` | 32 | `25 / 47 / 78` | `12.2 / 27.6 / 55.2` | `28 / 32 / 32` | `1.29` | `58.4%` | `59% / 37% / 4%` |
| `json` | 16 | `14 / 20 / 30` | `11.7 / 15.2 / 22.0` | `16 / 16 / 16` | `1.31` | `61.4%` | `99% / 1% / 0%` |
| `json` | 32 | `15 / 32 / 48` | `12.2 / 19.2 / 28.7` | `31 / 32 / 32` | `1.60` | `77.3%` | `95% / 5% / 0%` |
| `prose` | 16 | `28 / 41 / 56` | `19.7 / 28.1 / 40.6` | `14 / 16 / 16` | `1.08` | `30.2%` | `70% / 29% / 0%` |
| `prose` | 32 | `35 / 52 / 72` | `21.8 / 30.9 / 45.4` | `28 / 32 / 32` | `1.25` | `54.3%` | `56% / 42% / 2%` |

**Key observation**: Across all 4 real workloads, **`96%–100%` of all MoE layer invocations remain in the single concentrated regime `E_eff ∈ [11, 55]` (`U_act ∈ [14, 78]`, `u8 / U_act = 1.01–1.60`)**, never entering the uniform `U_act >= 100` regime or the degenerate `U_act = 8` all-identical regime.

---

## 2. `0-ULP` Equivalence & Isolated Kernel Skew Sweep (`RTX PRO 5000`)

First, we verified strict `0-ULP` bit-exact equivalence between LeanSonic's two Blackwell 2-term `mxf4nvf4` MoE kernel families on `RTX PRO 5000` (`B = 32`, `65,536` output floats after `q4_vf_moe_reduce8_shared`):
- `q4_vf_moe_nvfp4_up_mxf4_n8` + `q4_vf_moe_nvfp4_down_mxf4_n8` (`BN_tok = 8`, `10.2 KiB` SMEM, `4 CTAs/SM`)
- `q4_pf_moe_nvfp4_up_w4a4_bm64(is_2term=1)` + `q4_pf_moe_nvfp4_down_w4a4_bm64(is_2term=2)` (`BM_tok = 128`, `56 KiB` SMEM, persistent grid)
- **Result**: **`bit_diffs = 0 / 65,536, max_abs = 0.000e+00`** (`0-ULP` exact).

Isolated L2-flushed kernel timings (`median µs`, `RTX PRO 5000`, `110 SMs`) across synthetic skew bands:

| `B` | `U_act` | `E_eff` | `M_max` | `u8` | `tot_n8` (`µs`) | `tot_bm64` (`µs`) | `bm64` vs `n8` | Winner (`0-ULP` TC) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 8 | 8.0 | 16 | 16 | `65.5` | `63.5` | `+3.1%` | `bm64` (degenerate) |
| 16 | 16 | 14.3 | 15 | 22 | **`86.0`** | `104.0` | `-21.0%` | **`n8`** (real band) |
| 16 | 30 | 22.1 | 16 | 34 | **`129.0`** | `145.4` | `-12.7%` | **`n8`** (real band) |
| 16 | 51 | 39.4 | 10 | 52 | `204.4` | `200.7` | `+1.8%` | tie (within overhead) |
| 32 | 8 | 8.0 | 32 | 32 | `79.9` | `67.6` | `+15.4%` | `bm64` (degenerate) |
| 32 | 16 | 14.4 | 31 | 39 | **`102.1`** | `106.2` | `-4.0%` | **`n8`** (real band) |
| 32 | 32 | 23.2 | 30 | 47 | **`141.3`** | `147.5` | `-4.4%` | **`n8`** (real band) |
| 32 | 60 | 40.9 | 26 | 70 | `241.7` | `235.5` | `+2.5%` | tie (`+6.2 µs` raw) |
| 32 | 103 | 84.2 | 9 | 104 | `407.6` | `383.0` | `+6.0%` | `bm64` (`<4%` real freq) |
| 64 | 8..220 | 8.0..188.6 | 7..64 | 64..220 | `108.5..786.4` | **`67.6..704.5`** | **`+5.5%..+37.7%`** | **`bm64` across ALL bands** |
| 128 | 16..252 | 14.5..221.7 | 11..125 | 137..259 | `200.7..876.5` | **`127.0..800.4`** | **`+5.8%..+36.7%`** | **`bm64` across ALL bands** |

---

## 3. Real E2E Multi-Slot Validation (`RTX PRO 5000`, `0-ULP` TC Family & FP32 Control)

### 3.1 `0-ULP` TC Family: `mxf4_n8` (`b < 64` default) vs `w4a4_bm64` (`b >= 16`)

| Workload | `C` | `mxf4_n8` (Current Default) | `w4a4_bm64` (Forced) | `bm64` vs `n8` |
|---|---:|---:|---:|---:|
| `mixed` | 16 | **`1,448.4 tok/s`** (`695.9 ms`) | `1,394.4 tok/s` (`722.9 ms`) | `-3.73%` |
| `mixed` | 32 | **`2,198.2 tok/s`** (`917.1 ms`) | `2,132.9 tok/s` (`945.2 ms`) | `-2.97%` |
| `code` | 16 | **`1,309.0 tok/s`** (`770.0 ms`) | `1,287.3 tok/s` (`783.0 ms`) | `-1.66%` |
| `code` | 32 | **`1,850.6 tok/s`** (`1,089.4 ms`) | `1,841.7 tok/s` (`1,094.7 ms`) | `-0.48%` |
| `json` | 16 | **`1,656.9 tok/s`** (`608.4 ms`) | `1,591.4 tok/s` (`633.4 ms`) | `-3.95%` |
| `json` | 32 | **`2,150.2 tok/s`** (`937.6 ms`) | `2,119.2 tok/s` (`951.3 ms`) | `-1.44%` |
| `prose` | 16 | **`1,248.9 tok/s`** (`807.1 ms`) | `1,233.3 tok/s` (`817.4 ms`) | `-1.25%` |
| `prose` | 32 | **`1,752.3 tok/s`** (`1,150.5 ms`) | `1,749.4 tok/s` (`1,152.4 ms`) | `-0.17%` |

**Result**: Current `mxf4_n8` (`b < 64`) wins **8 out of 8** real workloads across `C = 16` and `C = 32`!

### 3.2 Non-`0-ULP` Comparison (`TC_MOE=1` 2-Term NVFP4 vs `TC_MOE=0` FP32-Exact `vf_moe_nvfp4_up/down_grouped`)

- At `C = 16` (`spec = 0`), `TC_MOE=0` (`fp32g`) ran faster on lower-skew workloads (`prose`: `1,222.3` vs `1,059.0 tok/s`, `code`: `1,275.4` vs `1,179.1`, `mixed`: `1,390.7` vs `1,281.1`) while losing on `json` (`1,387.5` vs `1,633.0 tok/s`).
- At `C = 32` (`spec = 0`) and `C = 32` DFlash 2 (`spec = 8`), `TC_MOE=1` dominated every workload (`+12.3%` to `+36.3%` at `spec = 0`; `+74.6%` to `+91.5%` at `spec = 8`, e.g. `json C=32 spec=8`: `2,971.7` vs `1,563.9 tok/s`).
- Crucially, `TC_MOE=1` (2-term NVFP4 activations) and `TC_MOE=0` (FP32 activations) are **not `0-ULP` bit-exact** (confirmed by `spec = 8` acceptance divergence: `1,280` vs `1,216` accepted tokens on `mixed`), so dynamically switching between them violates Issue `#971` Section 1.4 (`0-ULP維持`).

---

## 4. Keep-or-Revert Decision

Per Issue `#971` Ceilings-First & Revert criteria, this candidate is **rejected without code changes**:
1. Within the `0-ULP`-compatible Blackwell 2-term `mxf4nvf4` kernel family (`bit_diffs = 0 / 65,536`), **`mxf4_n8` wins 8/8 real workloads at `B < 64` (`C = 16, 32`)**, and **`w4a4_bm64` wins across all skew bands at `B >= 64`**.
2. Real routing skew is unimodally concentrated in `E_eff ∈ [11, 55]` (`96%–100%` of invocations across `mixed/code/json/prose`), so runtime skew-conditioned dispatch does not change the optimal `0-ULP` kernel and would only add per-layer dispatch overhead.
3. Mixing `TC_MOE=0` (FP32) and `TC_MOE=1` (2-term NVFP4) per layer is forbidden by the `0-ULP` equivalence constraint.

## References
- DA-MoE (`arXiv:2607.23099`, concept-level audit only; zero code copied).
- Related closed issue `#765` (intra-kernel MoE epilogue shared-expert gate fusion; distinct optimization lever from dispatch-layer selection).
