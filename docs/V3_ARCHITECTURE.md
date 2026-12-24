# LeanSonic `v3.10.0` Architecture — Empirical CUDA Axioms, 3-Layer Execution & Constructive Synthesis

[Back to `README.md`](../README.md) | [Latest Release (`v3.10.0`)](./releases/v3.10.0_report.md) | [Foundational `v3.0.0` Report](./releases/v3.0.0_report.md) | [Kernel & Architecture Map](./ARCHITECTURE_AND_KERNEL_MAP.md)

---

## 1. Design Principle: 3-Layer Verified Architecture (`10,096` Lean 4 Theorems / `153` Modules)

LeanSonic `v3.x` (updated through **`v3.10.0`**) replaces hand-maintained heuristics and string-template emitters with a **3-layer formal architecture** backed by Lean 4.36.0 (**`10,096` theorems across `153` modules**, `0 sorry`, `0` custom axioms, `0` external Rust crates) serving **6 native NVIDIA Blackwell (`sm_120a` / `sm_121a`) model families**:
`Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`), `Qwen4-35B-A3B`, `Muse-Glimmer-1.5-30B`, `Inkling-2-Mini`, `Qwen3.8-Flash-Next`, and **`Dory2.0-4B`** (elastic recurrent loops `K=1..4` with `0 B` extra-weight `0-ULP` `loop_draft`).

```mermaid
flowchart TD
    L1["Layer 1: Lean 4 Upper Logic, ModelOptSynthesis & PlanIR\nspec/LeanSonic/Core/* + Proofs/{ModelOptSynthesis,ExpPackKv1425,Dory2LoopSpec1423}.lean\n10,096 theorems across 153 modules (0 sorry, 0 custom axioms)"]
    L2["Layer 2: Typed LowRustIR -> Zero-Overhead Rust\nspec/LeanSonic/Core/LowRustIR.lean -> generated_low_ir.rs & generated_opt_strategy.rs\nInline pub const fn planners, conflict-free strategy synthesis & ExpPack/BPE/KV guards"]
    L3["Layer 3: Thin Impure CUDA Execution Shell (6 Isolated Model Backends)\ninkling2 | qwen38 | qwen4 | muse_glimmer | nemochonk | dory2\nFail-closed Trace Guard, 4-tool Compute Sanitizer 0 errors, ExpPack PromptParkPool"]
    EV["Empirical Evidence Vault (evidence/*.v1.json)\nNsight Compute Cold-L2 + cuda-xray SASS + Driver API queries\nQuad-Blackwell: RTX PRO 5000 (110 SMs), PRO 4500 (82 SMs), 5070 Ti, 5060 Ti"]

    EV --> L1
    L1 -->|"64-bit PlanOp bytecode\n(static C-FFI)"| L3
    L1 -->|"1-to-1 AST codegen\n(lake exe leansonic-gen)"| L2
    L2 -->|"Inline pub const fn\nlaunch planners, strategy & guards"| L3
```

---

## 2. Epistemic Core: `Axiom` / `Hypothesis` / `Evidence` Separation

All 68 top-level declarations originally combined in `spec/LeanSonic/Axioms.lean` (kept untouched under Gate 0 Immutable Trust Core protection) are classified into explicit epistemological domains with formal equivalence proofs:

| Module | Domain | Contents |
| :--- | :--- | :--- |
| `spec/LeanSonic/Core/HardwareAxioms.lean` | Silicon & Driver Axioms | Driver-queried Blackwell SKU profiles (`RTX PRO 5000` `110 SMs`, `RTX PRO 4500` `82 SMs`, `RTX 5070 Ti`, `GB10`), live `MAX_BLOCKS_PER_MULTIPROCESSOR = 24` ceiling (refuting legacy `32`), `RESERVED_SHARED_MEMORY_PER_BLOCK = 1024 B`, discrete SM120 SMEM carveout steps (`0/8/16/32/64/100/129 KiB`), separated `peakDramGBps` vs sustained D2D `sustainedDramGBps`, and 4-layer byte hierarchy (`storage`, `logicalReadWrite`, `observedDram`, `requestedInstr`). |
| `spec/LeanSonic/Core/MathAndIsa.lean` | Machine-Independent Math & ISA | SMEM interval disjointness & stage-liveness non-aliasing, exact NVFP4 `E2M1` 2× lifting LUT, non-associative `0-ULP` 4-way butterfly reduction tree, disjoint per-slot state bands, ping-pong causal DAGs, and pure 64-bit domain-separated SplitMix64 counter RNG (`#907`). |
| `spec/LeanSonic/Core/Hypotheses.lean` | Falsifiable Empirical Hypotheses | Explicit `EvidenceRef`, `HypothesisStatus` (`active` / `superseded` / `retracted`), Cold-L2 affine latency model (`t_0 = 6.6 µs`, `bw_asymp = 1,057.7 GB/s`, holdout error `<= 3.3%`), and retracted legacy claims. |
| `spec/LeanSonic/Policy/ModelAndServingPolicy.lean` | Product & Serving Policy | Looped / hybrid / MoE model schedules, `HybridStatePool` no-clobber & speculative verify bounds, MoE dual-regime selector, and multi-session `PromptParkPool` invariants. |
| `spec/LeanSonic/Proofs/ModelOptSynthesis.lean` | Constructive Strategy Synthesis (`v3.9.0+`) | Maps `(ModelArchTraits × BlackwellSkuProfile × KvPrecisionMode × RuntimeMode)` to conflict-free `0-ULP` Blackwell optimization bitmasks (`19` canonical passes, `3` opt-in guards) via `generated_opt_strategy.rs` and `leansonic strategy`, covering both cataloged models and arbitrary `6th+` HuggingFace `config.json` files. |
| `spec/LeanSonic/Proofs/ExpPackKv1425.lean` | Lossless KV Parking (`v3.10.0+`) | Pure kernel-checked `BitVec 16` bijection (`rotr16(rotl16(x)) = x`) + fail-closed bounds proving `0-ULP` `1.49×–1.51×` BF16 KV compression (`exppack.rs`) for `+0 B` VRAM multi-session `PromptParkPool` switching (`17.42×` TTFT on `Muse-Glimmer-1.5`, `8.98×` on `Mistral-5-Nano`). |
| `spec/LeanSonic/Proofs/Dory2LoopSpec1423.lean` | Elastic Recurrent Loops (`v3.10.0+`) | Verifies `Dory2.0-4B` (`4.00 GiB` Q8) elastic loop schedule (`K=1..4`), `0-ULP` self-speculative `loop_draft` (`d=1 → K`, `0 B` extra weights), and `19/19` `STACK: 0` `dory2_sm120.cu` contracts. |

---

## 3. Dual-Blackwell Empirical Evidence Summary (`sm_120`, CUDA 13.0)

All foundational Cold-L2 measurements (`ncu --cache-control all`, explicit `CUDA_DEVICE_ORDER=PCI_BUS_ID`) span **RTX PRO 5000 72 GB** (`110 SMs`, `96 MiB L2`, `1,344.1 GB/s` peak / `1,117.2 GB/s` D2D) and **RTX PRO 4500 32 GB** (`82 SMs`, `64 MiB L2`, `896.1 GB/s` peak / `741.2 GB/s` D2D):

| Kernel & Shape | RTX PRO 5000 (`110 SMs`) | RTX PRO 4500 (`82 SMs`) | Verified Hardware Finding | Evidence Bundle |
| :--- | ---: | ---: | :--- | :--- |
| `q4_pf_nvfp4_streamk_gemm` (`4096³`, `55,296 B` SMEM) | **`280.5 µs`** (`490.0 TFLOP/s`) | **`334.4 µs`** (`411.0 TFLOP/s`) | **`2.20×–2.27×`** vs BF16, **`2.43×–2.67×`** vs FP8; `64 KiB` carveout (`64 KiB` L1 intact), exact `1×` read (`18.94 MB`) | [`qwen4_dual_blackwell_v3.v1.json`](../evidence/qwen4_dual_blackwell_v3.v1.json) |
| `q4_pf_bf16_gemm_tc_128x128` (`4096³`, `32 KiB` SMEM) | `617.9 µs` (`222.4 TFLOP/s`) | `757.8 µs` (`181.4 TFLOP/s`) | Tensor pipe `83.7%–84.0%` active, `38.1%` math-pipe throttle, exact `1×` read (`67.15 MB`) | [`qwen4_dual_blackwell_v3.v1.json`](../evidence/qwen4_dual_blackwell_v3.v1.json) |
| `q4_pf_w8a8_streamk_gemm` (`4096³`, `67,584 B` SMEM) | `670.8 µs` (`204.9 TOP/s`) | `908.0 µs` (`151.4 TOP/s`) | Exact `1×` read (`34.39 MB`); crosses `64 KiB -> 100 KiB` carveout (`28 KiB` L1); preserves `#773` `split_k` | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q4_pf_fp8_streamk_gemm` (`4096³`, `67,584 B` SMEM) | `680.9 µs` (`201.8 TFLOP/s`) | `892.8 µs` (`153.9 TFLOP/s`) | Exact `1×` read (`34.40 MB`); Tensor pipe `59%` active, `7–10%` DRAM utilization | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q4_pf_qsa_flash_attn` (`B=4096`, `30,292 B` SMEM) | `4,246.6 µs` | `5,760.3 µs` | `96.4%` L2 hit, `3.4–3.9%` DRAM BW, **`40.4–41.8%` `long_scoreboard`** (KV load-to-use latency bound) | [`qwen4_fp8_qsa_dual_blackwell_v3.v1.json`](../evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json) |
| `q38_prefill_i8_gemm_64x128` vs `128` (`4096×4096×2560`) | `324.1` vs `356.3 µs` (`+10.0%`) | `404.7` vs `430.2 µs` (`+6.3%`) | `min_tokens_128` demoted from hardcoded Axiom to explicit Hypothesis parameter | [`dual_blackwell_prefill_tc_v3.v1.json`](../evidence/dual_blackwell_prefill_tc_v3.v1.json) |
| `q38_q4_gemv_2560` / `r2` (`16480×2560`) | `31.60 µs` (`r2`), `26.39 MB` DRAM | — | Refutes legacy `23.73 MB` (omitted `bi_u32`); proves `I2FP` runs on `pipe_fma`, not 16-wide XU pipe | [`rtx_pro_5000_cc120_v3.v1.json`](../evidence/rtx_pro_5000_cc120_v3.v1.json) |

### Four-GPU CUDA Event Measurements

The [RTX PRO 5000, PRO 4500, 5070 Ti and 5060 Ti comparison](benchmarks/blackwell_four_gpu_20261215.md) uses the same three cubins across 13 kernels, 21 launch cases and three copy directions per GPU. All four devices reported a 24-block limit per SM with Driver API 13020. Each 256 MiB D2D read-plus-write median enters Lean as a prediction-only `BandwidthEstimate`.

---

## 4. Layer 1 Static C-FFI, Layer 2 `LowRustIR`, and Layer 3 `PlanExecutor`

### Layer 1 (`crates/leansonic-lean-ffi`, `--features lean-ffi`)
- Statically links `LeanSonic.Export.PlanFfi` (C-ABI exports) with Lean 4.36.0 archives (`libInit.a`, `libleanrt.a`, `libLeanc.a`, `libcadical.a`, `libgmp.a`, `libuv.a`, plus bundled `libc++.a` + `libc++abi.a` on Linux x86_64).
- Zero dynamic Lean shared libraries (`ldd` on Linux x86_64 depends exclusively on `linux-vdso`, `libm`, `libgcc_s`, `libc`, `ld-linux`).
- Compiles & causally verifies 64-bit `Core/PlanIR.lean` bytecode schedules (`compileModelPlanOpPacked`, `verifyModelPlan`, `verifyFaultInjectedPlan`).

### Layer 2 (`crates/leansonic-core/src/generated_low_ir.rs` & `generated_opt_strategy.rs`)
- Formally verified `#[inline] pub const fn` functions emitted 1-to-1 from `Core/LowRustIR.lean` (`0 ns` hot-path overhead, zero Clippy warnings):
  - Admission & Hardware Guards: `memory_plan_fits_ir`, `sm120_carveout_kib_ir`, SKU checks, `vram_ledger_can_reserve_ir`, `check_visit_op_ir`, `check_hybrid_state_pool_ir`, `select_moe_regime_packed_ir`.
  - Constructive Strategy Synthesis (`#1374`): `synthesize_opt_mask_ir`, `check_opt_mask_conflict_free_1374_ir`, `check_backlog_ratchet_1374_ir`.
  - Production Kernel Launch Planners, SOL Roofline stop-certificates (`PerfBound.lean`), Bitwise RNG / Sampling Bounds, `Dory2.0-4B` elastic loop guards (`#1423`), and serving / BPE / bounded-KV merge guards (`#1424`).

### Layer 3 (`crates/leansonic-core/src/plan_executor.rs` & 6 Model Backends)
- Thin impure execution shell decoding 64-bit `PlanOp` words with a fail-closed causal Trace Guard (`EmptyPlan`, `InvalidOpcode`, `NonMonotonicVisit`, `InvalidComputeDims`, `WaitWithoutPriorRecord`, `EngramInjectBeforePrefetch`).
- Dispatches verified kernels across all 6 isolated Blackwell model backends (`inkling2_gpu`, `qwen38_gpu`, `qwen4_gpu`, `muse_glimmer_gpu`, `nemochonk_gpu`, `dory2_gpu`) backed by `ExpPack` multi-session `PromptParkPool` (`exppack.rs`).
