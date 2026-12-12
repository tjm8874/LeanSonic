# Issue #748: QSA Indexer (`BM=32` Register-Q 2-Stage `cp.async.cg`), 3-CTA/SM 2-Pass Zero-3rd-Read Top-512 & Sparse Verify 2q Audit (`2026-12-12`)

- **Model**: `Qwen4-35B-A3B` (`NVFP4` + `DFlash 2`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`110 SMs`, `96 MiB` L2, `sm_120a`) & `NVIDIA RTX PRO 4500 Blackwell` (`32 GB`, `82 SMs`, `sm_120a`)
- **Precision / Parity**: `100% 0-ULP` bit-exact (`prefill_logits_sha256` identical across all runs)
- **Attribution**: Clean-room Blackwell adaptation inspired by `kindlingai/tessera` (`#2935`, `#2937`, `#2942`, `#2944`, MIT License); zero external code copied.

## 1. Per-Track Decision Summary (Gate 4 ABBA Discipline)

| Track | Kernel / Scope | SASS (`sm_120a` & `sm_121a`) | Micro-Kernel (`nsys`, `PRO 5000`) | Decision |
|---|---|---|---|---|
| **Track 1** | Scalar 2-Query Shared-KV Sparse Verify (`q4_qsa_attn_verify_sparse_2q` / `q4_ms_qsa_attn_verify_sparse_2q`) | v1: `REG: 96–100, STACK: 0` (`2 CTAs/SM`); v2: `REG: 80, STACK: 0` (`3 CTAs/SM`) | `C=16 4K`: v1 `76.6 us` / `163.9 us` (`+31.6%` slower); v2 `65.1 us` / `108.0 us` vs baseline `39.2 us` / `89.0 us` (`-1.66%` E2E decode) | **REVERT** (2,048 NVFP4 KV tokens = `1.18 MiB/slot` are 100% L2-resident; scalar FMAs are compute-bound and `4 -> 3 CTAs/SM` + split misalignment loses) |
| **Track 2** | `BM=32` Register-Q 2-Stage `cp.async.cg` XOR-Swizzled Persistent QSA Indexer (`q4_pf_qsa_score_blocks_tc`) | `REG: 64, STACK: 0, LOCAL: 0, SHARED: 17,408 B` (`3 CTAs/SM`), `STL/LDL: 0`, `odd_UR_LDGSTS: 0` | `64K` Cold Prefill: **`77.50 ms -> 57.03 ms` (`-26.4%`, `-20.47 ms`)**, median `148.4 -> 108.7 us` | **KEEP** (`6/6` ABBA wins on `32K`/`64K` on both `PRO 5000` & `PRO 4500`, `100% 0-ULP`) |
| **Track 2b** | `BK=64` MX8 FP8 Dense `< 2048` Prefill (`q4_pf_qsa_flash_attn_2q_sparse_fp4`) | — | Dense `< 2048` accounts for `2.93 ms` (`0.5%` of `16K` prefill, `0.1%` of `64K`) | **SKIP/REVERT** (sub-`0.3%` E2E ceiling with unnecessary KLD risk vs `0-ULP`) |
| **Track 3** | 3-CTA/SM 2-Pass Zero-3rd-Read + 64-elem/warp Register Bitonic Top-512 (`q4_pf_qsa_select_top512_fast`) + Pass-1 `aligned4 &&` fix | `REG: 52, STACK: 0, LOCAL: 0, SHARED: 17,616 B` (`3 CTAs/SM`, down from `21,696 B` `2 CTAs/SM`), `STL/LDL: 0` | `64K` Cold Prefill: **`50.76 ms -> 46.14 ms` (`-9.1%`, `-4.62 ms`)**; `C=16 4K`: `15.40 -> 15.45 ms` (parity; `<= 2048` `uint64_t` bitonic variant was `16.60 ms` `+7.8%` and cleanly gated to `n_blocks > 2048`) | **KEEP** (`6/6` ABBA wins isolated on `64K`, `100% 0-ULP`, fixes Pass-1 unaligned `float4` latent bug) |

## 2. `N = 6` Interleaved ABBA Benchmarks (`100% 0-ULP`)

### NVIDIA RTX PRO 5000 72GB Blackwell (`110 SMs`)

| Configuration | Workload | Baseline `A` (med) | Candidate `B` (med) | Delta | ABBA Wins | `0-ULP` SHA-256 |
|---|---|---:|---:|---:|---:|---|
| Track 3 Only | `64K` Cold Prefill (`--kv nvfp4`) | `26,071.7 tok/s` (`2,513.7 ms`) | **`26,106.8 tok/s`** (`2,510.3 ms`) | **`+0.13%`** | **`6/6`** | `b2f87eca69c34903` (exact) |
| **Track 2 + 3** | **`64K` Cold Prefill (`--kv nvfp4`)** | `25,964.5 tok/s` (`2,524.1 ms`) | **`26,206.3 tok/s`** (`2,500.8 ms`) | **`+0.93%` (`-23.3 ms`)** | **`6/6`** | `b2f87eca69c34903` (exact) |
| **Track 2 + 3** | **`32K` Cold Prefill (`--kv nvfp4`)** | `26,563.2 tok/s` (`1,233.6 ms`) | **`26,661.7 tok/s`** (`1,229.0 ms`) | **`+0.37%` (`-4.6 ms`)** | **`6/6`** | `a0aae003155c5bcb` (exact) |
| **Track 2 + 3** | `16K` Cold Prefill (`--kv nvfp4`) | `26,798.1 tok/s` (`611.4 ms`) | **`26,826.0 tok/s`** (`610.8 ms`) | **`+0.10%`** | `3/6` | `be02c23c145d1fab` (exact) |
| **Track 2 + 3** | `16K` Cold Prefill (`--kv int8`) | `26,270.2 tok/s` (`623.7 ms`) | **`26,295.6 tok/s`** (`623.1 ms`) | **`+0.10%`** | **`5/6`** | `239f11619e344718` (exact) |
| **Track 2 + 3** | `C=16 4K` Sparse Multiseq (`--kv nvfp4`) | `1,150.3 tok/s` (`876.3 ms`) | `1,148.9 tok/s` (`877.4 ms`) | `-0.12%` (noise) | `1/6` | `MULTISEQ CHECK PASS` |

### NVIDIA RTX PRO 4500 Blackwell (`32 GB`, `82 SMs`, Cross-SKU Portability)

| Configuration | Workload | Baseline `A` (med) | Candidate `B` (med) | Delta | ABBA Wins | `0-ULP` SHA-256 |
|---|---|---:|---:|---:|---:|---|
| **Track 2 + 3** | **`32K` Cold Prefill (`--kv nvfp4`)** | `17,426.7 tok/s` (`1,880.3 ms`) | **`17,468.5 tok/s`** (`1,875.8 ms`) | **`+0.24%` (`-4.5 ms`)** | **`6/6`** | `a0aae003155c5bcb` (exact) |
| **Track 2 + 3** | **`64K` Cold Prefill (`--kv nvfp4`)** | `16,818.8 tok/s` (`3,896.6 ms`) | **`16,918.0 tok/s`** (`3,873.8 ms`) | **`+0.59%` (`-22.8 ms`)** | **`6/6`** | `b2f87eca69c34903` (exact) |

## 3. Formal, Sanitizer & Unit Verification

- **Lean 4 (`spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`)**: Added `q4_v2240_qsa_indexer_top512_sm120_resources_748`, `q4_pf_qsa_score_blocks_tc_bm32_swizzle_bijection_748`, and `q4_pf_qsa_select_top512_2pass_union_bounds_748` (`2,888` theorems, `0 sorry`, `0` custom axioms, `0` faithfulness violations).
- **Compute Sanitizer (`--tool memcheck --padding 65536 --error-exitcode 77`)**: `0 errors` across:
  - `q4_pf_qsa_select_top512_fast_bitonic_2pass_0ulp_748` (12-case matrix: `n_blocks = 512..16384`, monotonic, `-0.0/+0.0`, `<=512` ties, `>512` ties, `>1280` fallback, unaligned pointers),
  - `q4_pf_qsa_select_top512_fast_device_meta_0ulp_ties_742`,
  - `q4_pf_qsa_score_blocks_tc_bm32_0ulp_748` (`gx=1` vs `gx=4` persistent `0-ULP` + CPU parity + causal tail zeroing),
  - Live `Qwen4-35B-A3B` `4K` Sparse Prefill (`--kv nvfp4`).
