# Issue #769 Audit & Benchmark Receipt — `__syncthreads()` Deadlock Fixes, Static Barrier Gate & Track 2 Evaluation (`2026-12-11`)

Comprehensive static & runtime synchronization audit of all 33 CUDA/PTX files under `kernels/` for NVIDIA Blackwell (`sm_120a` / `sm_121a`) across `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, and `Inkling-2-Mini`.

## Track 1 — Correctness Fixes & Permanent Static Gate (**KEEP**)

1. **6 Divergent `__syncthreads()` Deadlock Fixes (`kernels/qwen38_sm120.cu`)**:
   - `q38_qsa_prep_and_cache` (`blk < 30` and `else` branches: 4 sites) and `q38_qsa_prep_batch` (`blk < 30` branch: 2 sites): hoisted `__syncthreads()` outside `if (tid < 128)` so all 256 CTA threads reach `bar.sync 0` uniformly (`REG:21 STACK:0 SHARED:2080`, `100% 0-ULP` token parity).
2. **13 Fault-Injection Single-Thread Early-Return Fixes**:
   - `kernels/include/certified_head_sm120.cuh` (6 sites: `fault_mode == 1..6`) and `kernels/include/qwen4/05_spec_verify_and_mask.cuh` (7 sites: `fault_mode == 1..6`): converted `if (fault_mode == N && ... && tid == 0) { ...; return; }` to CTA-uniform `if (fault_mode == N && ...) { if (tid == 0) ...; return; }`.
3. **Permanent Static Gate (`tools/audit_ptx_lean.py`)**:
   - Added `audit_uniform_barriers` detecting (a) any `__syncthreads*()` inside thread-dependent control flow (`tid`/`threadIdx`/`lane`/`warp`/`warp_id`/`wid`) and (b) thread-dependent early `return` preceding a subsequent `__syncthreads()` on the same enclosing execution path (correctly respecting C++ lambda returns and self-contained CTA-uniform early-exit blocks).
   - Verified `--self-test`: `1 clean + 7 planted-fault mutations (100% kill rate)`, and `0 violations` across all `33` CUDA/PTX files.
4. **Gate 1 Formal Specification (`spec/LeanSonic/Proofs/PtxKernelSafety.lean`)**:
   - Added `UniformBarrierSpec`, `uniformBarrierSafe`, `uniform_syncthreads_and_named_bar_safe_769`, and `mutation_divergent_syncthreads_rejected_769` (`2,697` total Lean 4 theorems, `0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified`).

## Track 2 — Idle-Warp & Barrier-Consolidation ABBA Evaluation (`RTX PRO 5000 72 GB`)

| Candidate | Hypothesis | `N = 5` Interleaved ABBA (`RTX PRO 5000 72 GB`) | `0-ULP` | Decision |
|---|---|---|:---:|:---:|
| `q4_pf_hc_norm4_fused_inj` (`6 -> 3` barriers/tok via 2-stream pair batching + separate `sm_inj[2][4][8]`) | Halve norm barriers & eliminate pre-inj barrier (`REG:64 STACK:0 SHARED:1536`) | `16K Cold Prefill`: `26,649.1 -> 26,635.1 tok/s (-0.05%, 2/5)`; `64K Cold Prefill`: `25,896.6 -> 25,926.7 tok/s (+0.12%, 4/5)` (below `+0.5%` KEEP bar) | Exact SHA-256 (`1fedebdbb91b` / `4861f09a7127`) | **REVERT** |
| `df2_select_impl` (`qwen4_dflash2_sm120.cu`) | Parallelize `threadIdx.x == 0` loop | Greedy skips sampling sort; total kernel share `0.1–0.3%` in `nsys` (`< +0.5%` ceiling) | — | **SKIP** |
| `02_prefill_dense_gdn_qsa.cuh` (`L3078/3531`) | Distribute `tid < 32` tile meta load | Legacy fallback superseded on `16K`/`64K` prefill by `08_prefill_28k_w8a8_w4a4.cuh` | — | **SKIP** |
| `04_mtp_nvfp4_and_qsa_index.cuh` (`q4_qsa_select_top512_radix`) | Compress radix `warp_id == 0` barriers | Already superseded on all 4 decode/verify call sites by `q4_pf_qsa_select_top512_fast` in `#742` (`PR #777`) | — | **SKIP** |

## Gate 2 Runtime Sanitizers (`RTX PRO 5000 72 GB`)

| Model | `synccheck` | `memcheck --padding 65536` | Parity |
|---|:---:|:---:|:---:|
| `Qwen3.8-Flash-Next` (`FLIST 3.5 bpw`) | **`0 errors`** | **`0 errors`** | Exact `tokens_sha256` (`7891d5445001...`) |
| `Inkling-2-Mini` | **`0 errors`** | **`0 errors`** | Exact SHA-256 (`0035999cdc8a...` / `9fc5bd2ff723...`) |
| `Qwen4-35B-A3B` (`NVFP4 + DFlash 2`) | **`0 errors`** | **`0 errors`** | Exact SHA-256 (`8a22a008a4d6...` / `76571c9973d5...`) |
| GPU Unit Test (`racecheck`) | **`0 hazards`** (`0 errors, 0 warnings`) | — | `0-ULP` unit test pass |
