# `NemoChonk-Nano-95B-A7B-Preview` On-VRAM Blackwell Proof & Optimization Receipt (`#1270`)

- **Date**: `2026-12-20`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, `71.12 GiB` usable VRAM, `1,344 GB/s` theoretical GDDR7 peak, `~1,234 GB/s` empirical STREAM peak)
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`40` hybrid blocks: `32` GDP `r=3` Householder + `8` DSA NoPE MQA `topk=2048`; `28` Shortcut Latent MoE `512` experts `top-10` + `4` Dense FFN; `3`-stream Wide Residual; Tekken v15 `262,144` vocab)
- **Formal SSOT**: `spec/LeanSonic/Proofs/NemoChonk.lean` (`nc_mxfp4_to_nvfp4_exact_identity_1270`, `nc_hybrid_block_counts_1270`, `nc_gdp_state_exact_24mib_1270`, `nc_mxfp4_exp_to_e4m3_1270_ir`)

## 1. On-VRAM Footprint & Algebraic `MXFP4 -> NVFP4` Audit

- **Total On-VRAM weights**: **`53.93 GiB`** (`16.62 GiB` free on `RTX PRO 5000 72 GB` with `max_ctx=8192` + `chunk=128` scratch + `32 MiB` `cuBLASLt` workspace)
- **Load + parallel algebraic packing time**: **`8.6–9.4 s`**
- **Algebraic `MXFP4 (UE8M0)` → Half-Rate `NVFP4 (UE4M3 + scale2)` exactness across all `28 × 512 × 2 = 28,672` expert matrices**:
  - **`99.3015%` (`2,798,884,919 / 2,818,572,288` blocks) bit-exact `0-ULP`** (`+0 B` scale overhead vs MXFP4)
  - Remaining `0.6985%` are dead blocks (`e < e_max - 17`, `< 2^-18` of peak) flushed cleanly to `0x00`
- **GDP recurrent state**: **`24.0 MiB`** exact (`32 × 24 × 64 × 128 × 4 B`)
- **DSA MQA KV cache**: **`8 KiB/token`** (`8 × 1 × 256 × 2 × 2 B`)

## 2. Bottleneck Progression on `RTX PRO 5000 72GB Blackwell`

Active weights read per `B=1` decode token: **`9.28 GB`** (`3.94 GB` GDP BF16 + `1.61 GB` LM head BF16 + `1.41 GB` shared experts BF16 + `0.94 GB` NVFP4 routed MoE + `0.60 GB` dense FFN BF16 + `0.78 GB` DSA/router/latent BF16).

| Benchmark | Baseline (Eager) | Pass 1 (Graph + W2-Part + Fused WR) | Pass 2 (+ 2-Row GEMV + `float4` WR + `cuBLASLt` Prefill) | **Pass 3 (+ Split-KV `uint4` MQA + Chunk 128)** | Net Gain |
|---|---:|---:|---:|---:|---:|
| **Decode `B=1` (Chat 64-tok)** | `108.2 tok/s` (`9.24 ms`) | `112.0 tok/s` (`8.93 ms`) | `114.1 tok/s` (`8.77 ms`) | **`114.9 tok/s` (`8.70 ms`)** | **`+6.2%`** (`1,067 GB/s` wall, `86.5%` empirical GDDR7 roof) |
| **Decode after `256` ctx** | — | — | `110.1 tok/s` (`9.09 ms`) | **`114.8 tok/s` (`8.71 ms`)** | **Zero drop vs short ctx** |
| **Decode after `1,024` ctx** | — | — | `97.7 tok/s` (`10.23 ms`) | **`114.1 tok/s` (`8.76 ms`)** | **`+16.8%` (`-1.47 ms/tok`, flat cliff)** |
| **Decode after `2,048` ctx (Indexer)** | — | — | `80.2 tok/s` (`12.46 ms`) | **`107.0 tok/s` (`9.34 ms`)** | **`+33.4%` (`-3.12 ms/tok`)** |
| **Prefill (23-tok chat)** | `126.4 tok/s` (`181.9 ms`) | `129.6 tok/s` (`177.4 ms`) | `1,033.3 tok/s` (`22.3 ms`) | **`1,032.3 tok/s` (`22.3 ms`)** | **`8.17×`** |
| **Prefill (`synth:256`)** | `~128 tok/s` | — | `1,506.6 tok/s` (`169.9 ms`) | **`1,686.1 tok/s` (`151.8 ms`)** | **`13.2×`** |
| **Prefill (`synth:1024`)** | `~128 tok/s` | — | `1,445.8 tok/s` (`708.3 ms`) | **`1,615.6 tok/s` (`633.8 ms`)** | **`12.6×`** |
| **Prefill (`synth:2048`)** | `~128 tok/s` | — | `1,395.6 tok/s` (`1,467.5 ms`) | **`1,578.9 tok/s` (`1,297.1 ms`)** | **`12.3×`** |

### ABBA Verification (Pass 1 `--no-graph` vs CUDA Graph, `gen=64`, `repeat=3`)
- `A1` (`--no-graph`): `110.6 / 110.6 / 110.6 tok/s` (`9.04 ms/tok`)
- `B1` (`CUDA Graph`): `111.9 / 112.0 / 112.0 tok/s` (`8.93 ms/tok`)
- `B2` (`CUDA Graph`): `111.9 / 112.0 / 112.0 tok/s` (`8.93 ms/tok`)
- `A2` (`--no-graph`): `110.6 / 110.6 / 110.6 tok/s` (`9.04 ms/tok`)

## 3. Correctness & Safety Verification

- **64-token greedy parity**: `64/64` bit-identical token IDs across Baseline, Pass 1 (`--no-graph` & CUDA Graph), Pass 2 (`cuBLASLt` BF16 TC prefill + 2-row GEMV), and Pass 3 (Split-KV `uint4` MQA + `chunk=128`).
- **Coherent English & Japanese generation**:
  - `"What is 17 * 23? Explain briefly in one sentence."` → `"17 × 23 = 391, because 17 × 20 = 340 and 17 × ..."`
  - `"日本の首都はどこですか？一文で簡潔に答えてください。"` → `"日本の首都は東京です。"` (`stop=true`)
- **Register spills (`nsys` SQLite)**: **`0` (`lmem = 0`)** across every `nc_*` kernel (`regs <= 48`).
- **`compute-sanitizer`**:
  - `--tool synccheck`: **`0 errors`**
  - `--tool memcheck`: **`0 errors`**

## 4. Phase 2: `DualSlotReplaySSM` + Native 3-Token MTP + 2-Parity Verify CUDA Graph + `chonk.cpp` `0-ULP` Exact Router-Lookahead Offload

- **Formal SSOT (`spec/LeanSonic/Proofs/NemoChonk.lean`)**:
  - `nc_gdp_compact_replay_compression_1270` (`7.13 MiB` compact replay for `B=4` across 32 layers = `> 14×` VRAM reduction vs `96 MiB` per-row snapshots)
  - `nc_dualslot_replay_traffic_strictly_dominates_1270` (`2S+C < 3S+2C < 4S` full accept, `4S+2C < 8S` partial reject)
  - `nc_expert_offload_bytes_exact_1270` (`3,342,344 B`/expert, `44.625 GiB` total, `40` min slots `>= B=4` wave)
  - `nc_shortcut_moe_lookahead_zero_dep_1270` (algebraic `0-ULP` invariance of pre-mixer exact router on `shortcut_moe_pos1`)
  - LowRustIR codegen: `nc_gdp_rollback_action_1270_ir`, `nc_offload_lfu_score_1270_ir`, `nc_offload_needs_spill_1270_ir`

### 4.1 `NemoChonk-Nano-95B` Native MTP + `DualSlotReplaySSM` + 2-Parity Verify CUDA Graph ABBA (`RTX PRO 5000 72GB`, `N=3` interleaved A-B-B-A, 128-tok Fibonacci Rust)

All Phase 2 CUDA kernels compiled for `sm_120a` with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`<= 64` regs). Single-read weight-sharing `nc_bf16_gemv_batch_wshare` cuts `B=4` verify from `23.1 ms -> 11.4 ms` (`2.03×`); 2-parity Verify CUDA Graph (`verify_graphs[B-2][mode][ssm_parity]`) replaces ~450 CPU launches per verify step with one `cuGraphLaunch`.

| Mode (`RTX PRO 5000 72GB`, On-VRAM) | Throughput (mean) | Verify / Commit (`128 tok`) | Accept / `tok/step` | vs `NaiveSnapshot` | vs `Solo` | `0-ULP` Parity |
|---|---:|---:|---:|---:|---:|---:|
| Solo (`B=1` CUDA Graph) | `114.78 tok/s` | — | `1.00` | — | `1.00×` | Reference |
| MTP `depth=2` + `NaiveSnapshot` (`VERIFY_GRAPH=0`) | `166.59 tok/s` | `572.6 / 21.7 ms` | `68.2% / 2.35` | — | `1.45×` | `128/128 PASS` |
| MTP `depth=2` + `DualSlotReplaySSM` (`VERIFY_GRAPH=0`) | `168.26 tok/s` | `567.0 / 19.8 ms` | `68.2% / 2.35` | **`+1.00%`** (`6/6` pairs) | `1.47×` | `128/128 PASS` |
| MTP `depth=2` + `NaiveSnapshot` (`VERIFY_GRAPH=1`) | `168.23 tok/s` | `564.6 / 21.7 ms` | `68.2% / 2.35` | — | `1.47×` | `128/128 PASS` |
| **MTP `depth=2` + `DualSlotReplaySSM` (`VERIFY_GRAPH=1`)** | **`169.86 tok/s`** (peak **`169.94`**) | **`559.6 / 19.8 ms`** | **`68.2% / 2.35`** | **`+0.97%`** (`6/6` pairs) | **`1.48×`** | **`128/128 PASS`** |
| MTP `depth=3` + `NaiveSnapshot` (`VERIFY_GRAPH=1`) | `163.70 tok/s` | `531.6 / 25.2 ms` | `57.1% / 2.70` | — | `1.43×` | `128/128 PASS` |
| MTP `depth=3` + `DualSlotReplaySSM` (`VERIFY_GRAPH=1`) | `165.19 tok/s` | `527.5 / 22.8 ms` | `57.1% / 2.70` | **`+0.91%`** (`6/6` pairs) | **`1.44×`** | `128/128 PASS` |

### 4.2 Cross-Application to `Qwen3.8-Flash-Next` (`RTX PRO 5000 72GB`, `--spec 3`, `N=3` interleaved A-B-B-A, 24+2 runs, 256-tok)

Upgraded `q38_gdn_recurrent_step_replay_ssm_b8_r32` -> `q38_gdn_recurrent_step_dualslot_b8_r32` (`0` spill, `64` regs) + 2-parity `verify_graphs_p1` + `O(1)` `swap_gdn_states_with_alt()` governed by `nc_gdp_rollback_action_1270_ir` (`LEANSONIC_Q38_DUALSLOT_SSM=1`).

| Rollback Strategy (`Qwen3.8-Flash-Next`, `--spec 3`) | `verify B=4` latency | Mean `ms/step` | Mean Throughput | Traffic vs Snapshot |
|---|---:|---:|---:|---|
| Arm A: Legacy `Snapshot` (`112.5 MiB` pre-verify snap + restore) | `12.4 ms` (`9/12` runs) | `14.23 ms` | `219.9 tok/s` | `4S` full / `8S` partial |
| Reference: `ReplaySSM` (`0 B` snap, replays even on full accept) | `12.2 ms` | `14.25 ms` | `214.2 tok/s` | `3S+2C` full / `4S+2C` partial |
| **Arm B: `DualSlotReplaySSM` (`O(1)` swap on full accept, `0 B` snap/restore)** | **`12.3 ms` (`12/12` runs)** | **`14.08 ms`** | **`222.8 tok/s`** (**`+1.32%`**) | **`2S+C` full / `4S+2C` partial** |

(`Inkling-2-Mini` was audited and confirmed to use SWA + Global Attention + DepthMix with zero linear-attention recurrent state, so speculative rollback is already `O(1)` KV cursor reset.)

### 4.3 `chonk.cpp`-Inspired `0-ULP` Exact Router-Lookahead + Clock-LFU Offload ABBA (`RTX PRO 4500 32GB Blackwell`, `N=3` interleaved A-B-B-A, `18/18` pairs won)

Exploits `NemoChonk`'s `shortcut_moe_pos1 = true` to fire the exact router BEFORE each block's GDP/DSA mixer, overlapping split `w1`/`w2` async H2D (`h2d_stream`) with BOTH the mixer AND the shared expert, with a zero-miss fast path (`40 B` `d_slot_ids` on `compute_stream`, `0` cross-stream events when all 10 experts hit).

| Configuration (`RTX PRO 4500 32GB Blackwell`, PCIe Gen5 x16) | VRAM Weights | Cache Hit | Arm A (`SerialPostMixer`) | **Arm B (`ExactRouterLookahead`)** | Gain (`B` vs `A`) | Prefill (`A -> B`) | `0-ULP` Parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **32 GB Native Solo** (`220/512` slots/layer) | `28.48 GiB` | `96.3%` | `70.03 tok/s` | **`74.68 tok/s`** | **`+6.65%`** (`6/6` pairs) | `116.2 -> 108.5 ms` | `64/64 PASS` |
| **16–24 GB Tier Solo** (`64/512` slots, fits `RTX 5070 Ti 16GB`) | `14.89 GiB` | `67.1%` | `37.47 tok/s` | **`45.35 tok/s`** | **`+21.02%`** (`6/6` pairs) | `592 -> 495 ms` | `64/64 PASS` |
| **32 GB Native + Native MTP `depth=2`** (`212/512` slots) | `27.79 GiB` | `92.9%` | `82.49 tok/s` | **`93.19 tok/s`** (peak **`93.73`**) | **`+12.98%`** (`6/6` pairs) | `176.8 -> 159.8 ms` | `128/128 PASS` |

### 4.4 Phase 2 Sanitizer Verification (`RTX PRO 4500`, Offload + Native MTP + `DualSlotReplaySSM` + `ExactRouterLookahead`)
- `compute-sanitizer --tool synccheck`: **`0 errors`**
- `compute-sanitizer --tool memcheck`: **`0 errors`**

## 5. Remaining Future Opportunities
1. GPU-side top-2048 Lightning Indexer selection (`seq_len > 2048`).
2. Expert-grouped `mxf4nvf4` Tensor Core MoE prefill (`B >= 128`).
