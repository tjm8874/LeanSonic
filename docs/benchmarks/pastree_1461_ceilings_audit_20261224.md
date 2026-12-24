# Issue #1461 Ceilings-First Audit: PASTree Adaptation on Blackwell (`sm_120a`)

- **Date**: 2026-12-24
- **Target Issue**: `#1461` (`PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters`, Cha et al., arXiv:2612.38485)
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, PCIe Gen5, CUDA Graphs active, profiled with `nsys profile --cuda-graph-trace=node --trace=cuda`)
- **Models Audited**:
  - Primary: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8` Dense/HC, 5-layer `DFlash-2` block-diffusion drafter + 1-layer NVFP4 `MTP` head, `WeaverTree` / `OnlineSpec` / `PcTree`)
  - Secondary: `Qwen3.8-Flash-Next` (`3.5bpw` FLiST + 1-layer QSA+MoE `MTP` drafter)
- **Verdict**: **CEILINGS-FIRST NO-GO (Audit-Only Close — 0 runtime changes, 0 opt-in flags left behind)**

---

## 1. Executive Summary (Stop-Rule Evaluation)

Issue `#1461` defines a strict Ceilings-First stop rule prior to implementation:

> Measure `(GDN + Attention share of verify/decode time) × (wasted tree node ratio)` on the current tree verification path. If the E2E ceiling is `< 3.0%`, **do not implement** and close with the empirical audit receipt alone.

Every tested workload on `RTX PRO 5000 72GB Blackwell` falls strictly below the `3.0%` E2E bar — by **1.8× to >60×** — and three architectural findings explain why SGLang's reported `1.14×–1.17×` speedup does not transfer to LeanSonic on `sm_120a`:

1. **Topological Shared-Prefix GDN & QSA Verification Is Already Implemented (`0%` Residual Prefix Duplication)**:
   - `verify_weaver_tree_tokens` (`crates/leansonic-core/src/qwen4_gpu/weaver_tree.rs`) + `q4_gdn_verify_8col_impl` (`kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh`) already execute every unique tree node `t ∈ [0..B-1]` **exactly once** in topological order, saving GDN state at fork points in **4 zero-SMEM register slots** (`s_fork..s_fork3` via `fork_save_lo/hi` and `fork_load_lo/hi`) and ordering the primary chain last (`main_leaf == B - 1`) for `O(1)` rollback-free pointer swaps.
   - `q4_qsa_attn_verify_dense_2q` and `q4_qsa_attn_decode` (`kernels/include/qwen4/01_helpers_and_decode.cuh`) already write unique KV once per tree node and attend strictly to tree ancestors via packed 4-bit `anc_lo/anc_hi` tables with `0` additional SMEM (`128 KiB` L1 preserved).
2. **`GDN + QSA` Is Only `3.2%–9.1%` (Verify Core) / `6.3%–11.3%` (Total) of Decode+Verify+Draft Time**:
   - `Dense/HC` (`40.6%–45.8%`) + `MoE` (`24.2%–32.0%`) dominate `65%–75%` of total decode+verify+draft GPU kernel time on `Qwen4-35B-A3B NVFP4` (`90.1%` on `Qwen3.8-Flash-Next`).
   - Tree-weighted E2E ceilings (`(GDN + Attn) × wasted_node_rate × tree_fire_rate`) are **`0.42%`** (Code), **`1.47%`** (Prose 54 tok, `0.80%` verify-core), **`1.64%`** (Prose `PcTree`, `0.90%` verify-core), **`< 0.05%`** (Math), **`1.07%`** (Prose 5K sparse-QSA, `0.86%` verify-core), and **`0.00%`** (`Qwen3.8-Flash-Next` MTP).
   - At long context (`> 2048` tokens), QSA sparse top-512 block selection caps `eff_len = 2048`, so the 5K-context `1.07%` (`0.86%` verify-core) ceiling bounds all longer contexts (`8K–128K`).
3. **True Pairwise Conditioning on `DFlash-2` Costs `+0.82 ms` to `+1.31 ms` per Tree Window (Net Negative)**:
   - `DFlash-2` is a parallel block-diffusion drafter (`[anchor, MASK×7]`): one forward pass outputs per-position marginals $P_{\text{df2}}(x_i \mid x_0, \text{ctx})$, not pairwise conditionals $P(x_{i+1} \mid x_i = \text{alt})$.
   - One `DFlash-2` forward pass costs **`0.82 ms`** at 54 tok (`15.1%` of `5.40 ms/win`) and **`1.31 ms`** at 5K ctx (`20.4%` of `6.42 ms/win`). Even a single conditioned second drafter pass on tree windows adds `+4.5%` to `+5.7%` E2E latency, exceeding any realistic rescue gain.
   - Zero-extra-pass branching (`OnlineSpec` + `WeaverTree` + `PcTree`) is already active in LeanSonic, combining free `alt_step0`/`alt_step1` runner-ups, online suffix bigrams, and conditional 1-layer autoregressive `MTP` (`P_MTP(x_2 | x_1)` when `p_d1 < 0.22`) within the Blackwell `B <= 6` direct-PDL NVFP4 MoE cliff (`q4_spec_tree_max_b_1366_ir`).

---

## 2. Empirical Telemetry & Ceilings Table (`RTX PRO 5000 72GB Blackwell`)

All runs measured warm steady-state (`--repeat 2`, run 1 warm CUDA Graphs, `256` generated tokens, greedy `0-ULP` bit-exact across `default` and `LEANSONIC_PCTREE=1` verified by `tokens_sha256` and `final_logits_sha256`).

| Workload & Mode | Warm `tok/s` | `ms/win` | `tok/win` | `accepted / drafted` | Wasted Rate `w` | Tree Fire Rate `f_tree` | Tree Rescues | `GDN + Attn` Verify-Core / Total | `Verify × w` (All Win) | **Tree-Weighted Ceiling (`Total × w × f_tree`)** | Stop `< 3%`? |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|:---:|
| **Qwen4 Code** (`53 tok`, default) | `527.3` | `5.58` | `2.93` | `168 / 296` (`56.8%`) | `43.24%` | `12.6%` (`11/87`) | `2` (`18.2%` fires) | `3.18%` / `7.63%` | `1.37%` | **`0.42%`** (`0.17%` vf) | **STOP** |
| **Qwen4 Code** (`53 tok`, `PCTREE=1`) | `534.5` | `5.57` | `2.97` | `169 / 299` (`56.5%`) | `43.48%` | `10.5%` (`9/86`) | `2` (`22.2%` fires) | — | — | — | **STOP** |
| **Qwen4 Prose** (`54 tok`, default) | `405.2` | `5.40` | `2.18` | `138 / 279` (`49.5%`) | `50.54%` | `37.6%` (`44/117`) | `13` (`29.5%` fires) | `4.20%` / `7.76%` | `2.12%` | **`1.47%`** (`0.80%` vf) | **STOP** |
| **Qwen4 Prose** (`54 tok`, `PCTREE=1`) | `406.3` | `5.48` | `2.22` | `140 / 297` (`47.1%`) | `52.86%` | `40.0%` (`46/115`) | `11` (`23.9%` fires) | `4.24%` / `7.74%` | `2.24%` | **`1.64%`** (`0.90%` vf) | **STOP** |
| **Qwen4 Math** (`61 tok`, default) | `826.7` | `6.59` | `5.43` | `208 / 296` (`70.3%`) | `29.73%` | `2.1%` (`1/47`) | `0` (`0.0%` fires) | `~3.2%` / `~7.6%` | `~0.95%` | **`< 0.05%`** | **STOP** |
| **Qwen4 Math** (`61 tok`, `PCTREE=1`) | `827.7` | `6.58` | `5.43` | `208 / 295` (`70.5%`) | `29.49%` | `2.1%` (`1/47`) | `1` (`100%` fires) | — | — | — | **STOP** |
| **Qwen4 Prose 5K** (`4991 tok`, default, sparse QSA) | `350.0` | `6.42` | `2.24` | `141 / 248` (`56.9%`) | `43.15%` | `21.9%` (`25/114`) | `9` (`36.0%` fires) | `9.07%` / `11.31%` | `3.91%`* | **`1.07%`** (`0.86%` vf) | **STOP** |
| **Qwen3.8-Flash-Next Prose** (`43 tok`, MTP) | `183.5` | `10.18` | `1.87` | `118 / 199` (`59.3%`) | `40.70%` | `0.0%` (`B=2` 84.7%) | `0` | `3.68%` / `6.31%` | `1.50%` | **`0.00%`** | **STOP** |

*\*Note: Even at 5K context where QSA sparse top-2048 runs at maximum `eff_len = 2048`, `3.91%` assumes the physically impossible case that 100% of windows are branched trees AND 100% of `q4_qsa_attn_decode` + `q4_gdn_verify_8col` (including the root and accepted path) disappears on unaccepted nodes. Weighting by actual tree windows (`21.9%`) yields **`0.86%`** verify-core (`1.07%` total `GDN + QSA`).*

---

## 3. Graph-Unfolded `nsys --cuda-graph-trace=node` Kernel Breakdown

Without `--cuda-graph-trace=node`, `nsys` hides captured CUDA Graph replay (~98% of decode/verify GPU time). All figures below are extracted from `CUPTI_ACTIVITY_KIND_KERNEL` with `--cuda-graph-trace=node` across both runs (`prefill` separated cleanly via `_pf_` kernels).

### 3.1 `Qwen4-35B-A3B NVFP4` — Short Context Prose (`54 tok`, `tree_fires = 37.6%`)

| Category | `default` (`OnlineSpec + WeaverTree`) | `LEANSONIC_PCTREE=1` | Notes |
|---|---:|---:|---|
| **Total Decode+Verify+Draft GPU** | `1,458.92 ms` | `1,450.04 ms` | 2 × 256 tok (`234` / `230` windows) |
| Dense + Hyper-Connections (`PresetB-Q6Q8`) | `668.49 ms` (`45.82%`) | `661.12 ms` (`45.59%`) | Bandwidth-bound weight reads (`B <= 6`) |
| MoE (`NVFP4` up/down/shared) | `400.73 ms` (`27.47%`) | `403.51 ms` (`27.83%`) | 2-launch direct PDL GEMV at `B <= 6` |
| `DFlash-2` Drafter (5-layer block diffusion) | `191.17 ms` (`13.10%`) | `187.66 ms` (`12.94%`) | **`0.817 ms` / pass** |
| `LM Head` / `CertHead` Shortlist | `71.24 ms` (`4.88%`) | `71.15 ms` (`4.91%`) | `q4_cert_head_proxy_scan_mxf4` |
| **GDN (All non-prefill)** | **`59.50 ms` (`4.08%`)** | **`59.52 ms` (`4.10%`)** | `q4_gdn_verify_8col` = **`2.82%` / `2.90%`** |
| **QSA Attention (All non-prefill)** | **`53.67 ms` (`3.68%`)** | **`52.85 ms` (`3.64%`)** | `q4_qsa_attn_verify_dense_2q` = **`1.03%` / `0.99%`** |
| Other | `14.11 ms` (`0.97%`) | `14.23 ms` (`0.98%`) | — |

### 3.2 `Qwen4-35B-A3B NVFP4` — Short Context Code (`53 tok`, `tree_fires = 12.6%`) & 5K Context Prose (`4991 tok`, `tree_fires = 21.9%`, Sparse QSA)

| Category | Code (`53 tok`, default) | Prose 5K (`4991 tok`, default) |
|---|---:|---:|
| **Total Decode+Verify+Draft GPU** | `1,133.20 ms` | `1,597.47 ms` |
| Dense + HC (+ misc) | `491.59 ms` (`43.38%`) + `4.52 ms` | `649.27 ms` (`40.64%`) |
| MoE (incl. `q4_reuse_*`/`q4_down_fix6occ`) | `362.32 ms` (`31.97%`) | `385.85 ms` (`24.15%`) |
| `DFlash-2` Drafter | `139.13 ms` (`12.28%`, `0.80 ms`/pass) | `298.72 ms` (`18.70%`, **`1.31 ms`/pass**) |
| `LM Head` / `CertHead` | `49.19 ms` (`4.34%`) | `83.00 ms` (`5.20%`) |
| **GDN (All non-prefill)** | **`46.25 ms` (`4.08%`)** (`q4_gdn_verify_8col` `1.86%`) | **`53.86 ms` (`3.37%`)** (`q4_gdn_verify_8col` `2.23%`) |
| **QSA Attention (All non-prefill)** | **`40.20 ms` (`3.55%`)** (`verify_dense_2q` `0.97%`) | **`126.78 ms` (`7.94%`)** (`q4_qsa_attn_decode` `5.71%`) |

### 3.3 `Qwen3.8-Flash-Next` (`3.5bpw` FLiST + 1-Layer MTP) — Secondary Confirmation (`43 tok` Prose)

| Category | GPU Kernel Time (2 × 256 tok) | Share |
|---|---:|---:|
| **Total Decode+Verify+Draft GPU** | `2,922.02 ms` | `100.00%` |
| Dense + HC + Other | `1,533.33 ms` | `52.48%` |
| MoE (`FLiST 3.5bpw`) | `1,099.72 ms` | `37.64%` |
| **GDN (All non-prefill)** | **`116.33 ms`** | **`3.98%`** (`q38_gdn_recurrent_step_ckpt_b8_r32` `2.47%`) |
| `LM Head` | `104.68 ms` | `3.58%` |
| **QSA Attention (All non-prefill)** | **`67.96 ms`** | **`2.33%`** (`q38_qsa_attn_split_i8` `1.21%`) |

---

## 4. Clean-Room Decision & Revisit Trigger

Per Issue `#1461` ("天井監査で見込み不足、または +3% 未達の場合はレシートを残して Revert（オプトインフラグ残置もしない）"), **no runtime code or opt-in flag is added**.

**Conditions under which PASTree pairwise scoring could be revisited in the future**:
- A multi-step autoregressive or KV-cached drafter capable of evaluating conditional pairs $P(x_{i+1} \mid x_i = \text{alt})$ in `< 0.15 ms` without rerunning a full block-diffusion pass, **and**
- A target architecture where wide trees (`B >= 16`) are not penalized by a Blackwell `B <= 6` direct-PDL MoE cliff and where `GDN + Attention` exceeds `>= 25%` of total verify time.

---

## 5. Attribution (Clean-Room Idea Reference Only)

- Cha et al., *PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters*, arXiv:2612.38485 (2026-12-23). Zero external code referenced or copied.
