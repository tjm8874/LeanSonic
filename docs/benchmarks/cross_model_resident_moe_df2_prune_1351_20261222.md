# Issue `#1351`: Cross-Model `#1319` Resident-First MoE & `#1272` Qwen4 DFlash-2 Empty-Split Pruning

- **Date**: `2026-12-22`
- **Target Architecture**: NVIDIA Blackwell (`sm_120a`) — dual-GPU physical verification (`RTX PRO 5000 72 GB` + `RTX PRO 4500 32 GB`)
- **Lean 4 SSOT Proofs**: `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean` (`0 sorry`, `0` custom axioms)
  - `q4_df2_empty_split_iff_1351`: proves split `sp < 16` is non-empty (`sp * chunk < total`) iff `sp < q4Df2ActiveSplits1351 total`, certifying `0-ULP` empty-split pruning in both `split` and `merge`.
  - `resident_first_slot_partition_1351`: proves disjoint completeness of Wave 1 (resident VRAM hits) + Wave 2 (PCIe/offload misses), preserving fixed-order `0-ULP` slot reduction.
  - Generated `LowRustIR` guards: `q4_df2_prune_empty_splits_1351_ir`, `q4_moe_resident_first_1351_ir`, `q38_decode_resident_first_1351_ir`.
- **Extra VRAM**: `0 B` (Qwen4 Resident-First reuses the already-allocated `1,024`-`i32` `d_remapped_ids` buffer; Qwen4 DFlash-2 pruning uses `0 B` extra; Qwen3.8 persistent prefill CPU pool uses host RAM only).

## 1. `ptxas -v` Register & Spill Audit (`sm_120a`)

| Kernel | Registers | Stack Frame | Spill Stores / Loads | SMEM |
|---|---:|---:|---:|---:|
| `q4_df2_attn_gqa8x8_split` (empty-split prune) | `56` | `0 B` | `0 B / 0 B` | `8,192 B` |
| `q4_df2_attn_gqa8x8_merge` (active-split loop) | `32` | `0 B` | `0 B / 0 B` | `512 B` |
| `q4_vf_moe_nvfp4_up_mxf4_n8` (`w_exp < 0` skip) | `85` | `0 B` | `0 B / 0 B` | `10,464 B` |
| `q4_vf_moe_nvfp4_down_mxf4_n8` (`w_exp < 0` skip) | `63` | `0 B` | `0 B / 0 B` | `5,824 B` |

## 2. Physical Blackwell `0-ULP` & `N=6` ABBA Results

### Part B: Qwen4 DFlash-2 Split-KV Empty-Split Pruning (`LEANSONIC_Q4_DF2_PRUNE_EMPTY_SPLITS=1`, default ON)
Measured on `RTX PRO 5000 72 GB` (`100` calls/arm, CUDA Event timing, `N=6` ABBA, with `split_out` pre-poisoned with `0x7F` NaN bytes before every pruned run to prove `merge` never reads any pruned empty split):

| KV Range `total = hi - lo` | Active Splits / 16 | Baseline `A` (µs) | Pruned `B` (µs) | Delta | ABBA Wins | `0-ULP` Parity |
|---:|---:|---:|---:|---:|---:|---|
| `9` | `9/16` | `5.59` | `4.93` | **`-11.92%`** | `6/6` | `EXACT` (`xq` + `xs` bit-exact) |
| `17` | `9/16` | `5.93` | `5.24` | **`-11.67%`** | `6/6` | `EXACT` |
| `40` | `14/16` | `6.36` | `6.26` | **`-1.53%`** | `6/6` | `EXACT` |
| `120` | `15/16` | `7.81` | `7.84` | `+0.45%` | `1/6` | `EXACT` |
| `200` | `16/16` | `9.62` | `9.63` | `+0.08%` | `1/6` | `EXACT` |
| `520` | `16/16` | `16.45` | `16.45` | `+0.03%` | `2/6` | `EXACT` |
| `1024` | `16/16` | `26.48` | `26.46` | **`-0.08%`** | `6/6` | `EXACT` |
| `2048` | `16/16` | `47.76` | `47.75` | **`-0.02%`** | `6/6` | `EXACT` |

### Part A: Resident-First MoE & Persistent Lock-Free Prefill CPU Pool
1. **Qwen4 Unified NVFP4 Offload (`LEANSONIC_Q4_MOE_RESIDENT_FIRST=1`, `0 B` extra VRAM)**:
   - `14 GiB` budget (`55.3%` unified cache, `5,662/10,240` experts): `A=98.92 -> B=98.90 tok/s (-0.01%, 3/6)`, `0-ULP=EXACT` (FP32 logits + 64 tokens).
   - `10 GiB` budget (`32.1%` unified cache, `3,291/10,240` experts): `A=120.10 -> B=120.16 tok/s (+0.04%, 4/6)`, `0-ULP=EXACT` (FP32 logits + 64 tokens).
2. **Qwen3.8 Hybrid Spilled MoE (`LEANSONIC_Q38_MOE_RESIDENT_FIRST=1` + persistent lock-free `CpuMoePool::run_prefill_experts_0ulp`)**:
   - Eliminates `48×` per-layer `std::thread::scope` + `7 × n_workers` heap `vec!` allocations per prefill chunk (`0-ULP=EXACT` vs `run_cpu_experts_parallel_0ulp`).
   - `RTX PRO 4500 32 GB` (`24/48 VRAM + 24/48 HostPinned`): `A=11.71 -> B=11.92 tok/s (+1.81%)`, `0-ULP=EXACT`.
3. **Inkling-2 Audit**:
   - Confirmed `expert_weights: Vec<[TierBuf; 2]>` is strictly per-layer (`100% VRAM` or `100% HostPinned` per layer, zero per-expert mixed residency within a layer); existing `select_host_up_staging` + `d_w13_prefetch` async H2D prefetch already overlaps PCIe transfer across layers.

## 3. `compute-sanitizer` Audit

- Qwen4 DFlash-2 empty-split pruning (`q4_df2_attn_gqa8x8_{split,merge}`): `memcheck --padding 65536` = **`0 errors`**, `synccheck` = **`0 errors`**.
- Qwen4 Unified Offload Resident-First (`q4_vf_moe_nvfp4_{up,down}_mxf4_n8`): `memcheck --padding 65536` = **`0 errors`**, `synccheck` = **`0 errors`**.
