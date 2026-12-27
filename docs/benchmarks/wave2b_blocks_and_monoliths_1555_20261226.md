# Wave 2B: Shared CUDA/Host Functional Blocks, 6-Model `ModelBlueprint` Migration & Gate 2 Ratchet (`#1555`)

- **Date**: `2026-12-26`
- **Issue**: `#1555` (Architectural continuation of `#1527`, `#1529`, and Wave 2A `#1554`)
- **Scope**:
  - **Workstream A (Lean 4 `ModelBlueprint.lean` All-6-Models Coverage)**: Extended `spec/LeanSonic/Proofs/ModelBlueprint.lean` with `qwen38Blueprint1555`, `inkling2Blueprint1555`, `nemoChonkBlueprint1555`, `canonicalBlueprintOf1555`, `mkPleContract`, `mkMtpContract`, and attached `pleMemory` to `qwen4Blueprint1529`. Proved all-6-model soundness (`all_six_canonical_blueprints_sound_1555`), opt-synthesis matching (`all_six_blueprints_match_opt_synthesis_1555`), and Blackwell `sm_120` SMEM/grid cliff compliance (`wave2b_cuda_block_budgets_respect_sm120_cliffs_1555`). Generated one-way SSOT constants into both `crates/leansonic-core/src/generated_spec.rs` and `kernels/include/leansonic_verified.cuh` with `static_assert` cliff checks. Registered all 6 canonical `ModelBlueprint` descriptors in `crates/leansonic-core/src/blueprint_engine.rs` and wired load-time validation across all 6 engines (`Muse-Glimmer-1.5`, `Dory2.0-4B`, `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Inkling-2-Mini`, `Mistral-5-Nano / NemoChonk-95B`).
  - **Workstream B (Phase 1 Host Block Consolidation)**: Consolidated shared host blocks into `crates/leansonic-core/src/blocks/`: `blocks/memory/bounded_kv.rs` (`BoundedKvSharedBuffers` + `bounded_kv_merge` re-export), `blocks/dense_quant_block.rs` (`qwen4_gpu/dense_quant.rs` reduced to 2-line re-export), `blocks/head/nc_cert_head.rs` (`nemochonk_gpu/cert_head.rs` reduced to thin adapter), and `qwen4_dflash2.rs::Qwen4DFlash2Drafter` aliased directly to `DFlash2W8Drafter`.
  - **Workstream C (Phase 2 Real Templated CUDA Blocks in `kernels/blocks/`)**: Added shared Blackwell `sm_120` device primitives + Lean `static_assert` cliff checks to `kernels/blocks/mixer/gdn_sm120.cuh`, `kernels/blocks/mixer/qsa_sm120.cuh`, and `kernels/blocks/ffn/routed_moe_sm120.cuh`, and promoted `25,182 LOC` of real CUDA block bodies into `kernels/blocks/{mixer,ffn}/` (`gdn_wy_kernels_sm120.cuh`, `gdn_qsa_prefill_sm120.cuh`, `qsa_kernels_sm120.cuh`, `qsa_index_nvfp4_sm120.cuh`, `routed_moe_nvfp4_sm120.cuh`, `routed_moe_w8a8_sm120.cuh`) registered in `common_cuda.rs`, turning the legacy model `.cu`/`.cuh` files into thin `#include` instantiations.
  - **Workstream D (Phase 3 Monolith Blueprint Migration & Gate 2 Ratchet)**: Migrated `nemochonk_gpu/` production engine into `blocks/gdp_dsa_moe/` (thin `~55 LOC` `ModelBlueprint` adapter in `nemochonk_gpu/mod.rs`) and `qwen4_gpu/` production engine + `qwen4_mtp.rs` into `blocks/gdn_qsa_moe/` (thin `~95 LOC` `ModelBlueprint` adapter in `qwen4_gpu/mod.rs`), while wiring load-time `BlueprintEngine` validation into `inkling2_gpu/load.rs` and `qwen38_gpu/load.rs`. Ratcheted `tools/audit_shared_layer.py` to **`MIN_CUDA_SHARED_PCT = 35.0%`**, **`MIN_RUST_SHARED_PCT = 60.0%` (ALL & PROD)**, `6/6` Blueprint descriptors, and duplicate GDN WY / QSA / MoE kernel guards outside `kernels/blocks/**` (`12/12` planted-fault mutants killed).

---

## 1. Gate 0, Gate 1 & Gate 2 Verification Summary

| Gate | Check | Verified Result |
| :--- | :--- | :--- |
| **Gate 0** | `ci/check_immutable_core.py` & `ci/check_supply_chain_pins.py` | **PASS** (`0` immutable trust core files modified, all pins matched) |
| **Gate 1 (Formal)** | `lake build`, `leansonic-gen`, `ci/check_lean_axioms.py` | **PASS**: **`11,679` Lean 4 theorems across `192` modules** (`0 sorry`, `0` custom axioms, `0` unsafe/opaque, `57` EmitKernel theorems, `276` locked statements+closures, `receipt.v1.json` synced) |
| **Gate 1 (Faithfulness)** | `ci/check_lean_spec_faithfulness.py --env-check --spec-mutation` | **PASS**: `2,806` theorems in `192` files, `0` violations, **`135/135` spec mutations killed**, `0` survived |
| **Gate 1 (Lean FFI)** | `cargo test -p leansonic-lean-ffi --features lean-ffi` | **PASS** (`3/3` Layer-1 vs Layer-2 differential tests) |
| **Gate 2 (Shared Layer Ratchet)** | `python3 tools/audit_shared_layer.py --self-test && python3 tools/audit_shared_layer.py` | **PASS**: **`CUDA = 38.91%`** (`42,347 / 108,829 LOC`, floor `>= 35.0%`, `0` dup `rope`/`rank_key`/`gdn_wy`/`qsa`/`moe`), **`Rust = 68.09% ALL / 78.32% PROD`** (`233,478 / 342,883 LOC`, floor `>= 60.0%`), **`Serving = 5/5`**, **`Blueprints = 6/6`**, **`Models = 6/6`**, **`12/12` mutants killed** |
| **Gate 2 (Non-Interference & PDL)** | `cargo test -p leansonic-core --test non_interference_gate --test qwen4_pdl_wait_contract` | **PASS** (`0` unclassified files, `0` cross-model edges, all PDL-launched kernels transitively call `q4_pdl_wait()`) |
| **Gate 2 (Static, Hygiene & PTX/SASS)** | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `tools/check_hygiene.py --all --expected-lean-theorems 11679`, `ci/measure_lean_coverage.py --ratchet`, `tools/audit_ptx_lean.py --self-test && tools/audit_ptx_lean.py`, `nvcc -O3 -arch=sm_120a/sm_121a` + `cuobjdump -res-usage` | **PASS** (`0` clippy warnings, `2,181` tracked files clean, `67/67` CUDA/PTX files clean, `Constants 90.0%` / `CUDA 93.3%` / `Rust 89.0%`; `sm_120a`/`sm_121a` cubins: `inkling2_sm120` `303/303` `STACK:0`, `nemochonk_sm120` `91/91` `STACK:0`, `qwen38_sm120` `171/171` `STACK:0`, `qwen4_sm120` `0` new spills) |
| **Gate 3 (CPU Workspace)** | `cargo test --workspace -- --skip gpu_ --skip bench_` | **PASS** (`74/74` `leansonic-cli`, `608/608` `leansonic-core` lib, all integration tests + `leansonic-tuner` + `leansonic-lean-ffi` green) |

---

## 2. Gate 3, Gate 4 & Gate 5 Physical Dual-Blackwell Verification (`sm_120a`)

Verified on physical **NVIDIA RTX PRO 5000 72 GB Blackwell** (GPU 1) and **NVIDIA RTX PRO 4500 32 GB Blackwell** (GPU 0) with `+0 B` extra VRAM across all 6 canonical models and all 5 `serve_*.rs` OpenAI HTTP backends:

### 2.1 Six-Model `0-ULP` Parity & `N >= 3` Non-Regression vs Wave 2A (`#1554`)

| Model | GPU | Blueprint & Block Path | `0-ULP` Parity | Wave 2A Baseline (`#1554`) | Wave 2B (`#1555`) Result | Delta vs Wave 2A |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: |
| **Qwen4-35B-A3B** (`NVFP4`) | `RTX PRO 5000 72 GB` | `qwen4_blueprint_descriptor` + `blocks/gdn_qsa_moe/` + `kernels/blocks/{mixer,ffn}` | **EXACT (`0-ULP`)** | Solo `311.11` / DF2 `669.85 tok/s` | Solo `310.78` / **DF2 `681.89 tok/s`** (`2.19×`) | **`+1.80%`** |
| **Inkling-2-Mini** (`BF16`) | `RTX PRO 5000 72 GB` | `inkling2_blueprint_descriptor` + `kernels/blocks/ffn/routed_moe_w8a8_sm120.cuh` | **EXACT (`0-ULP`)** | Solo `226.16` / DF2 `240.99 tok/s` | Solo `226.18` / **DF2 `241.08 tok/s`** (`1.07×`) | **`+0.04%`** |
| **Qwen3.8-Flash-Next** (`Z24`) | `RTX PRO 5000 72 GB` | `qwen38_blueprint_descriptor` + `kernels/blocks/mixer/{gdn_wy,qsa}_kernels_sm120.cuh` | **EXACT (`0-ULP`)** | Solo `178.15` / MTP `182.12 tok/s` | Solo `178.14` / **MTP `181.80 tok/s`** (`1.02×`) | `-0.18%` (noise) |
| **Mistral-5-Nano (`NemoChonk-95B`)** (`NVFP4`, `KV INT8`) | `RTX PRO 5000 72 GB` | `nemochonk_blueprint_descriptor` + `blocks/gdp_dsa_moe/` + `blocks/head/nc_cert_head.rs` | **EXACT (`0-ULP`)** | Solo `248.12` / MTP `277.38 tok/s` | Solo `248.16` / **MTP `277.35 tok/s`** (`1.12×`) | `-0.01%` (noise) |
| **Dory2.0-4B** (`Q8_K_XL`, `K=4`) | `RTX PRO 4500 32 GB` | `dory2_blueprint_descriptor` + `blocks/loop_gdp_gqa/` | **EXACT (`0-ULP`)** | Solo `82.50` / `loop_draft` `121.30 tok/s` | Solo `82.70` / **`loop_draft` `121.70 tok/s`** (`1.47×`) | **`+0.33%`** |
| **Muse-Glimmer-1.5** (`NVFP4`, `DF2`) | `RTX PRO 4500 32 GB` | `muse_glimmer_blueprint_descriptor` + `blocks/swa_gqa_dense_nvfp4/` (`N=6` ABBA) | **EXACT (`0-ULP`, `128 tok`)** | Eager vs Graph `0-ULP` | Eager `506.44` → **Graph `506.75 tok/s`** (`acc=124/10 cyc`) | **`+0.06%`** |

### 2.2 All 5 `serve_*.rs` Backends Live OpenAI HTTP E2E

| Serving Backend | GPU | Seeded Sampling (`T=0.6, top_p=0.95, seed=12345`) | `reasoning_budget_tokens=8` | `tool_choice="required"` | Stream Disconnect Cancel + Recovery |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `serve_qwen4.rs` | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |
| `serve_batch.rs` (`Inkling-2`) | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |
| `serve_nemochonk.rs` | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`, `tool_calls=true`) | **RECOVERED** (`HTTP 200`) |
| `serve_dory2.rs` | `RTX PRO 4500 32 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`, `tool_calls=true`) | **RECOVERED** (`HTTP 200`) |
| `serve_muse_glimmer.rs` | `RTX PRO 4500 32 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |

---

## 3. Reproduction Commands

```bash
# Gate 1 + Gate 2 + CPU Gate 3
(cd spec && lake build && lake exe leansonic-gen ..)
python3 ci/check_lean_axioms.py
python3 ci/check_lean_spec_faithfulness.py spec --env-check --spec-mutation --locks spec/theorem_locks.json
python3 tools/audit_shared_layer.py --self-test && python3 tools/audit_shared_layer.py
python3 tools/audit_ptx_lean.py --self-test && python3 tools/audit_ptx_lean.py
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings
cargo test -p leansonic-core --test non_interference_gate --test qwen4_pdl_wait_contract --test blocks_milestone_a_1529 --test blocks_milestone_b_1529 --test blocks_milestone_c_1529
cargo test --workspace -- --skip gpu_ --skip bench_
cargo test -p leansonic-lean-ffi --features lean-ffi
```
