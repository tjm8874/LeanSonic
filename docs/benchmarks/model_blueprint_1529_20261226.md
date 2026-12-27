# Composable Verified Model-Block Architecture & Lean 4 `ModelBlueprint` Synthesis (`#1529`)

**Date**: `2026-12-26`  
**Scope**: Milestones A + B + C (Plan A `Muse-Glimmer-1.5` + Plan B `Dory2.0-4B` composable replacement)  
**Hardware Verified**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`) & `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`)

## 1. Architecture Summary (`#1529`)

- **Formal Lean 4 Declarative Blueprint (`spec/LeanSonic/Proofs/ModelBlueprint.lean`)**:
  - **`11,525` Lean 4 theorems across `186` modules** (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, `276` locked statements, Aeneas `#1499` `11/11` GREEN).
  - Proves `BlueprintSound` for `museGlimmerBlueprint1529`, `dory2Blueprint1529`, and `qwen4Blueprint1529`, exact trait equivalence with `#1374` `ModelOptSynthesis` (`blueprintToArchTraits`), `0-ULP` rollback reversibility (`rollback_commit_inverse_1529`, `rollback_partial_accept_1529`), and **5 compile-time negative controls** (dimension mismatch, SMEM cliff `> 65,536 B`, `grid.y > 65,535`, residual stream mismatch, VRAM overbudget).
  - Emits SSOT constants (`generated_spec.rs`) and 4 `LowRustIR` runtime validators (`blueprint_cliff_admit_1529_ir`, `blueprint_vram_admit_1529_ir`, `blueprint_layer_dim_ok_1529_ir`, `blueprint_rollback_pos_1529_ir`).
- **Zero-Cost Static-Dispatch Block Catalog (`crates/leansonic-core/src/blocks/` + `kernels/blocks/`)**:
  - Zero `dyn Trait` virtual dispatch on hot paths: monomorphized `MixerBlock`, `FfnBlock`, `ResidualBlock`, `MemoryBlock`, `HeadBlock`, `SpecBlock`, plus 13 Blackwell `.cuh` block headers registered in `common_cuda.rs::inline_common_cuda()`.
  - Generic `BlueprintEngine` (`crates/leansonic-core/src/blueprint_engine.rs`) + `DFlash2GraphRunner<K>` (wiring single-slot **Muse-Glimmer DFlash-2 CUDA Graph capture** at `+0 B` extra VRAM via `LEANSONIC_MG_DF2_GRAPH`, default `1`).
- **Milestone C Thin Model Adapters (`<= 1,500 LOC` Budget Proven)**:
  - **Plan A (`Muse-Glimmer-1.5-30B-NVFP4`)**: `crates/leansonic-core/src/muse_glimmer_gpu/` reduced to **`~67` production LOC** (`<< 1,500 LOC`), delegating at `+0 ns / +0 B` struct overhead (`size_of::<MuseGlimmerGpuEngine>() == size_of::<SwaGqaDenseNvfp4Engine>()`) to `blocks/swa_gqa_dense_nvfp4/` after Lean 4 `BlueprintEngine` validation.
  - **Plan B (`Dory2.0-4B`)**: `crates/leansonic-core/src/dory2_gpu/` reduced to **`~54` production LOC** (`<< 1,500 LOC`), delegating at `+0 ns / +0 B` struct overhead (`size_of::<Dory2GpuEngine>() == size_of::<LoopGdpGqaEngine>()`) to `blocks/loop_gdp_gqa/` after Lean 4 `BlueprintEngine` validation.
  - **Shared-Layer Ratchet (`tools/audit_shared_layer.py`)**: Shared CUDA **`15.63%`** (`16,986 / 108,665 LOC`, `0` dup `ptx_sincos_rope`, `0` dup rank-key `argmax`), Shared Rust **`46.37%` ALL / `49.57%` PROD** (`156,571 / 337,680 LOC`, up from `30.9%` pre-`#1527`), `Models = 6/6`.

## 2. Live Dual-Blackwell Hardware Verification (`0-ULP` & Interleaved ABBA)

### Plan A — `Muse-Glimmer-1.5-30B-NVFP4` (`~67 LOC` Blueprint Adapter + DFlash-2 CUDA Graph)

| GPU (`sm_120a`) | Suite | `0-ULP` Parity | Interleaved ABBA Median | VRAM Delta |
| :--- | :--- | :--- | :--- | :--- |
| `RTX PRO 4500 32GB` | DFlash-2 CUDA Graph (`LEANSONIC_MG_DF2_GRAPH` 0 vs 1, `N=6`, `gen=128`, `avg_acc=12.40`) | `128/128` EXACT (`graph_stats=(5 hits, 1 capture)`) | `252.44 → 252.28 ms` (`507.04 → 507.38 tok/s`, **`+0.07%`**) | **`+0 B`** (`14.67 + 1.75 GiB`) |
| `RTX PRO 5000 72GB` | DFlash-2 CUDA Graph (`LEANSONIC_MG_DF2_GRAPH` 0 vs 1, `N=6`, `gen=128`, `avg_acc=12.50`) | `128/128` EXACT (`graph_stats=(5 hits, 1 capture)`) | `186.47 → 186.33 ms` (`686.45 → 686.96 tok/s`, **`+0.07%`**) | **`+0 B`** (`14.67 + 1.75 GiB`) |
| `RTX PRO 4500 32GB` | SWA Checkpoints `#1535` + Exact Reuse `#1536` (`N=6`, `16K`, `has_df2=true`, `exppack=true`) | `100%` EXACT (`N ∈ {2048, 2049, 4096, 16384}`) | `#1535` Turn4 TTFT **`17.25×` (`-94.20%`, `6/6`)**; `#1536` First-Delta **`4.04×` (`-75.22%`, `6/6`)** | **`+0 B`** |

### Plan B — `Dory2.0-4B` (`~54 LOC` Blueprint Adapter, `Q8_K_XL`, `K=4` Loop + `loop_draft`)

| GPU (`sm_120a`) | Suite | `0-ULP` Parity (`Graph ON & OFF`) | Interleaved `N=12` ABBA Median | VRAM Delta |
| :--- | :--- | :--- | :--- | :--- |
| `RTX PRO 5000 72GB` | `#1518` WY-Hist `19.6K→128` + `#1519` Short Suffix `N ∈ {4,8}` | `4/4` EXACT (`Row6=SURVIVED`, `Row7=SURVIVED`) | `#1518` TTFT `4051.57 → 746.77 ms` (**`-81.57%`, `12/12`**), E2E **`-68.07%`**; `#1519` SuffixCPU **`-98.87%..-99.97%` (`12/12`)** | **`+0 B`** (`4.00 GiB`) |
| `RTX PRO 4500 32GB` | `#1518` WY-Hist `19.6K→128` + `#1519` Short Suffix `N ∈ {4,8}` | `4/4` EXACT (`Row6=SURVIVED`, `Row7=SURVIVED`) | `#1518` TTFT `5617.01 → 1009.43 ms` (**`-82.03%`, `12/12`**), E2E **`-67.85%`**; `#1519` SuffixCPU **`-99.22%..-99.97%` (`12/12`)** | **`+0 B`** (`4.00 GiB`) |

## 3. SASS & Compute Sanitizer Verification

- `nvcc -arch=sm_120a`: `kernels/muse_glimmer_dflash2_sm120.cu` & `kernels/qwen38_sm120.cu` `STACK:0 / STL_LDL:0`.
- `compute-sanitizer` on `mg_df2_cuda_graph_0ulp_and_abba_1529` (`RTX PRO 4500`):
  - `--tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors`**
  - `--tool synccheck --error-exitcode 77`: **`0 errors`**
  - `--tool initcheck --error-exitcode 77`: **`0 errors`**
- `non_interference_gate`: **`4/4` PASS** (`0` unclassified files, `0` cross-model edges, `0` upward `CommonCore` leaks).
- `ci/measure_lean_coverage.py --ratchet`: **PASS** (`Critical Domain 100.0%`).
