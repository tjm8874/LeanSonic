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

## 4. Follow-Up Scope (Next Phase of `#1270`)

1. GPU-side top-2048 Lightning Indexer selection (eliminating the remaining `0.6 ms/tok` host sync at `seq_len > 2048`).
2. Expert-grouped `mxf4nvf4` Tensor Core MoE prefill (`B >= 128` -> `> 5,000 tok/s`).
3. `chonk.cpp`-inspired MoE router lookahead offload (for 16–32 GB GPUs) and GDP/GDN MTP rollback state compression (with cross-application to `Inkling` and `Qwen3.8-Flash-Next`).
