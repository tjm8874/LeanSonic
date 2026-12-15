# LeanSonic `v3.0.0` Architecture — Empirical CUDA Axioms & 3-Layer Lean-to-Rust Execution

[Back to `README.md`](../README.md) | [Release Report (`v3.0.0`)](./releases/v3.0.0_report.md) | [Kernel & Architecture Map](./ARCHITECTURE_AND_KERNEL_MAP.md)

---

## 1. Design Principle: 3-Layer Verified Architecture

LeanSonic `v3.0.0` replaces hand-maintained heuristics and string-template Rust emitters with a **3-layer architecture** backed by Lean 4.36.0 (`4,228` theorems across `55` modules, `0 sorry`, `0` custom axioms, `0` external Rust crates):

```mermaid
flowchart TD
    L1["Layer 1: Lean 4 Upper Logic & PlanIR Compiler\nspec/LeanSonic/Core/{HardwareAxioms,MathAndIsa,Hypotheses,PlanIR}.lean\nStatically linked via Export/PlanFfi.lean (21 C-ABI exports, 0 Lean .so)"]
    L2["Layer 2: Typed LowRustIR -> Zero-Overhead Rust\nspec/LeanSonic/Core/LowRustIR.lean + Proofs/V3Foundation.lean\n18 formally proved pub const fn in generated_low_ir.rs (0 ns overhead)"]
    L3["Layer 3: Thin Impure CUDA Execution Shell\nplan_executor.rs + cuda_ffi.rs (dlopen libcuda.so.1)\nFail-closed Trace Guard + cuEventRecord/cuStreamWaitEvent/cuLaunchKernel"]
    EV["Empirical Evidence Vault (evidence/*.v1.json)\nNsight Compute Cold-L2 + cuda-xray SASS + Driver API queries\nDual-Blackwell: RTX PRO 5000 (110 SMs) & RTX PRO 4500 (82 SMs)"]

    EV --> L1
    L1 -->|"64-bit PlanOp bytecode\n(static C-FFI)"| L3
    L1 -->|"1-to-1 AST codegen\n(lake exe leansonic-gen)"| L2
    L2 -->|"Inline pub const fn\nlaunch planners & RNG"| L3
```

---

## 2. Epistemic Core: `Axiom` / `Hypothesis` / `Evidence` Separation

All 68 top-level declarations previously combined in `spec/LeanSonic/Axioms.lean` (kept untouched under Gate 0 Immutable Trust Core protection) are now classified into three explicit epistemological domains with formal equivalence proofs:

| Module | Domain | Contents |
| :--- | :--- | :--- |
| `spec/LeanSonic/Core/HardwareAxioms.lean` | Silicon & Driver Axioms | Driver-queried Blackwell SKU profiles (`rtxPro5000Cc120Drv13020` `110 SMs`, `rtxPro4500Cc120Drv13020` `82 SMs`), live `MAX_BLOCKS_PER_MULTIPROCESSOR = 24` ceiling (refuting legacy `32`), `RESERVED_SHARED_MEMORY_PER_BLOCK = 1024 B`, discrete SM120 SMEM carveout steps (`0/8/16/32/64/100/129 KiB`), separated `peakDramGBps` vs sustained D2D `sustainedDramGBps`, and 4-layer byte hierarchy (`storage`, `logicalReadWrite`, `observedDram`, `requestedInstr`). |
| `spec/LeanSonic/Core/MathAndIsa.lean` | Machine-Independent Math & ISA | SMEM interval disjointness & stage-liveness non-aliasing, exact NVFP4 `E2M1` 2× lifting LUT, non-associative `0-ULP` 4-way butterfly reduction tree, disjoint per-slot state bands, ping-pong causal DAGs, and pure 64-bit domain-separated SplitMix64 counter RNG (`#907`). |
| `spec/LeanSonic/Core/Hypotheses.lean` | Falsifiable Empirical Hypotheses | Explicit `EvidenceRef`, `HypothesisStatus` (`active` / `superseded` / `retracted`), Cold-L2 affine latency model (`t_0 = 6.6 µs`, `bw_asymp = 1,057.7 GB/s`, holdout error `<= 3.3%`), and retracted legacy claims (e.g., Q4 GEMV 2-array `23.73 MB` omitted `bi_u32` and `sm_120` `I2FP` XU pipe attribution). |
| `spec/LeanSonic/Policy/ModelAndServingPolicy.lean` | Product & Serving Policy | Inkling-2-Mini 48-visit looped schedule, Qwen3.8/Qwen4 3:1 GDN+QSA + Engram prefetch/inject visits, `HybridStatePool` no-clobber & speculative verify bounds, MoE dual-regime selector. |

---

## 3. Dual-Blackwell Empirical Evidence Summary (`sm_120`, CUDA 13.0)

All measurements were collected under Cold-L2 (`ncu --cache-control all`) with explicit `CUDA_DEVICE_ORDER=PCI_BUS_ID` on both **RTX PRO 5000 72 GB** (`110 SMs`, `96 MiB L2`, `1,344.1 GB/s` peak / `1,117.2 GB/s` D2D) and **RTX PRO 4500 32 GB** (`82 SMs`, `64 MiB L2`, `896.1 GB/s` peak / `741.2 GB/s` D2D):

| Kernel & Shape | RTX PRO 5000 (`110 SMs`) | RTX PRO 4500 (`82 SMs`) | Verified Hardware Finding | Evidence Bundle |
| :--- | ---: | ---: | :--- | :--- |
| `q4_pf_nvfp4_streamk_gemm` (`4096³`, `55,296 B` SMEM) | **`280.5 µs`** (`490.0 TFLOP/s`) | **`334.4 µs`** (`411.0 TFLOP/s`) | **`2.20×–2.27×`** vs BF16, **`2.43×–2.67×`** vs FP8; `64 KiB` carveout (`64 KiB` L1 intact), exact `1×` read (`18.94 MB`) | [`qwen4_dual_blackwell_v3.v1.json`](../evidence/qwen4_dual_blackwell_v3.v1.json) |
| `q4_pf_bf16_gemm_tc_128x128` (`4096³`, `32 KiB` SMEM) | `617.9 µs` (`222.4 TFLOP/s`) | `757.8 µs` (`181.4 TFLOP/s`) | Tensor pipe `83.7%–84.0%` active, `38.1%` math-pipe throttle, exact `1×` read (`67.15 MB`) | [`qwen4_dual_blackwell_v3.v1.json`](../evidence/qwen4_dual_blackwell_v3.v1.json) |
| `q4_pf_w8a8_streamk_gemm` (`4096³`, `67,584 B` SMEM) | `670.8 µs` (`204.9 TOP/s`) | `908.0 µs` (`151.4 TOP/s`) | Exact `1×` read (`34.39 MB`); crosses `64 KiB -> 100 KiB` carveout (`28 KiB` L1); preserves `#773` `split_k` | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q4_pf_fp8_streamk_gemm` (`4096³`, `67,584 B` SMEM) | `680.9 µs` (`201.8 TFLOP/s`) | `892.8 µs` (`153.9 TFLOP/s`) | Exact `1×` read (`34.40 MB`); Tensor pipe `59%` active, `7–10%` DRAM utilization | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q4_pf_qsa_flash_attn` (`B=4096`, `30,292 B` SMEM) | `4,246.6 µs` | `5,760.3 µs` | `96.4%` L2 hit, `3.4–3.9%` DRAM BW, **`40.4–41.8%` `long_scoreboard`** (KV load-to-use latency bound) | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q38_prefill_i8_gemm_64x128` vs `128` (`4096×4096×2560`) | `324.1` vs `356.3 µs` (`+10.0%`) | `404.7` vs `430.2 µs` (`+6.3%`) | `min_tokens_128` demoted from hardcoded Axiom to explicit Hypothesis parameter | [`dual_blackwell_prefill_tc_v3.v1.json`](../evidence/dual_blackwell_prefill_tc_v3.v1.json) |
| `q38_q4_gemv_2560` / `r2` (`16480×2560`) | `31.60 µs` (`r2`), `26.39 MB` DRAM | — | Refutes legacy `23.73 MB` (omitted `bi_u32`); proves `I2FP` runs on `pipe_fma`, not 16-wide XU pipe | [`rtx_pro_5000_cc120_v3.v1.json`](../evidence/rtx_pro_5000_cc120_v3.v1.json) |

---

### Four-GPU CUDA event measurements

The [RTX PRO 5000, PRO 4500, 5070 Ti and 5060 Ti comparison](benchmarks/blackwell_four_gpu_20261215.md) uses the same three cubins across 13 kernels, 21 launch cases and three copy directions per GPU. All four devices reported a 24-block limit per SM with Driver API 13020. Each 256 MiB D2D read-plus-write median enters Lean as a prediction-only `BandwidthEstimate`. Q4 GEMV timing depends on the input reuse protocol. Default dispatch remains unchanged.

## 4. Layer 1 Static C-FFI, Layer 2 `LowRustIR`, and Layer 3 `PlanExecutor`

### Layer 1 (`crates/leansonic-lean-ffi`, `--features lean-ffi`)
- Statically links `LeanSonic.Export.PlanFfi` (**21 C-ABI exports**) with Lean 4.36.0 archives (`libInit.a`, `libleanrt.a`, `libLeanc.a`, `libcadical.a`, `libgmp.a`, `libuv.a`, plus Lean's bundled `libc++.a` + `libc++abi.a` on Linux x86_64).
- Zero dynamic Lean shared libraries (`ldd` on Linux x86_64 depends exclusively on `linux-vdso`, `libm`, `libgcc_s`, `libc`, `ld-linux`).
- Compiles & causally verifies 64-bit `Core/PlanIR.lean` bytecode schedules (`compileModelPlanOpPacked`, `verifyModelPlan`, `verifyFaultInjectedPlan`).

### Layer 2 (`crates/leansonic-core/src/generated_low_ir.rs`)
- **18 formally verified `#[inline] pub const fn`** functions emitted 1-to-1 from `Core/LowRustIR.lean` (`0 ns` hot-path overhead, zero Clippy warnings):
  - Admission & Hardware Guards: `memory_plan_fits_ir`, `sm120_carveout_kib_ir`, `check_rtx_pro_5000_kernel_ir`, `check_rtx_pro_4500_kernel_ir`, `vram_ledger_can_reserve_ir`, `check_visit_op_ir`, `check_hybrid_state_pool_ir`, `select_moe_regime_packed_ir`.
  - Production Kernel Launch Planners: `plan_q4_gemv_2560_packed_ir`, `plan_prefill_i8_gemm_packed_ir`, `plan_q4_nvfp4_streamk_packed_ir`, `plan_q4_bf16_tc_packed_ir`, `plan_q4_w8a8_fp8_streamk_packed_ir`, `plan_q4_qsa_flash_attn_packed_ir`.
  - Bitwise RNG & Sampling Bounds (replacing `Emit.lean` string templates): `rng_domain_key_scalar_ir`, `rng_domain_key_gumbel_ir`, `splitmix64_from_lane_key_ir`, `shortlist_bound_k_sup_ir`.

### Layer 3 (`crates/leansonic-core/src/plan_executor.rs`)
- Thin impure execution shell decoding 64-bit `PlanOp` words with a fail-closed causal Trace Guard (`EmptyPlan`, `InvalidOpcode`, `NonMonotonicVisit`, `InvalidComputeDims`, `WaitWithoutPriorRecord`, `EngramInjectBeforePrefetch`).
- Dispatches verified instructions through `PlanBackend` — verified end-to-end on physical RTX PRO 5000 (`110 SMs`) and RTX PRO 4500 (`82 SMs`) executing Lean-compiled Qwen4+Engram plans directly via `libcuda.so.1` (`cuEventRecord`, `cuStreamWaitEvent`, `cuLaunchKernel`).
