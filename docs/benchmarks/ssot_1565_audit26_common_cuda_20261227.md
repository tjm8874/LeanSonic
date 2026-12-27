# Self-SSOT % Audit #26 — `kernels/include/common/*`, FLIST CUDA, `cuda_ffi.rs` & `nvme_prefix_cache.rs` (`#1565`)

- **Date**: `2026-12-27`
- **Issue**: `#1565`
- **Target**: `spec/LeanSonic/Proofs/CommonCudaSsot1565.lean`, `kernels/include/common/{dflash2_common,cert_head_common}.cuh`, `kernels/blocks/mixer/qsa_kernels_sm120.cuh`, `kernels/{qwen38_mtp,flist_quant,inkling2_flist}_sm120.cu`, `crates/leansonic-core/src/{cuda_ffi,nvme_prefix_cache,flist_codec,flist_quant_gpu}.rs`

## 1. Gate 1 — Formal Verification (Lean 4)

- **Module**: `spec/LeanSonic/Proofs/CommonCudaSsot1565.lean` (imported by `AllProofs.lean`, emitted via `Emit.lean` into `crates/leansonic-core/src/generated_spec.rs` and `kernels/include/leansonic_verified.cuh` with `static_assert`s).
- **Theorems & Axioms**: `11,795` Lean 4 theorems across `195` project modules (`0 sorry`, `0` custom axioms, `0` `implemented_by`/`extern`/`unsafe`/`opaque`, `57` `EmitKernel` theorems, `276` locked statements+closures, `receipt.v1.json` synced).
- **Faithfulness**: `ci/check_lean_spec_faithfulness.py spec` — `0` violations across `195` files (`11` pre-existing modularity warnings).
- **Aeneas Pilot (`#1499`)**: `crates/leansonic-core/src/generated_low_ir.rs` unchanged (`0` diff); `aeneas_pilot_1499_diff` `3/3` PASS.

## 2. Gate 2 — SSOT Coverage Ratchet & Static Audits

| Scope | Before (`#1565` baseline) | After (`#1565`) | Delta |
| :--- | ---: | ---: | ---: |
| **CUDA Constants SSOT** | `637 / 683` (`93.3%`, `46` unv) | **`681 / 703` (`96.9%`, `22` unv)** | **`+3.6 pp` (`>= 96.5%` target met)** |
| **Rust Constants SSOT** | `2,043 / 2,299` (`88.9%`, `255` unv) | **`2,100 / 2,332` (`90.0%`, `231` unv)** | **`+1.1 pp`** |
| **Overall Constants SSOT** | `2,680 / 2,982` (`89.9%`, `301` unv) | **`2,781 / 3,035` (`91.6%`, `253` unv)** | **`+1.7 pp`** |
| **Critical Domain (4 Axes)** | `100.0%` / `0` magic | **`100.0%` (`1636/1636` consts, `1517/1517` fns, `1685/1685` decisions, `0` magic)** | **Preserved** |

- `ci/measure_lean_coverage.py . --config ci/lean_coverage.toml --baseline ci/lean_coverage_baseline.json --ratchet`: **PASS**
- `tools/audit_ptx_lean.py`: **PASS** (`67` CUDA/PTX files clean)
- `tools/audit_shared_layer.py`: **PASS** (`CUDA 38.92%`, `Rust 68.11% ALL / 78.33% PROD`, `0` duplicates, `Serving=5/5`, `Blueprints=6/6`, `Models=6/6`)
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `vram_admission_wiring` (`9/9`), `non_interference_gate` (`4/4`): **PASS**

## 3. Gate 3 & 4 — NVRTC + Blackwell `sm_120a` / `sm_121a` Compile & SASS Audit

- **NVRTC Preprocessor (`inline_common_cuda`)**: Wired `flist_codec.rs` and `flist_quant_gpu.rs` through `crate::common_cuda::inline_common_cuda` and moved `#include "include/leansonic_verified.cuh"` outside `#ifndef __CUDACC_RTC__` in `flist_quant_sm120.cu` and `inkling2_flist_sm120.cu`. Verified by `crates/leansonic-core/tests/ssot_audit26_1565.rs` (`2/2` PASS).
- **Physical CUDA 13.0 Compilation (`14/14` cubins PASS)**:
  - `qwen38_dmtp_sm120.cu`, `qwen38_mtp_sm120.cu`, `qwen38_sm120.cu`, `flist_quant_sm120.cu`, `inkling2_flist_sm120.cu`, `qwen4_dflash2_sm120.cu`, `qwen4_sm120.cu` — compiled cleanly for both **`-arch=sm_120a`** and **`-arch=sm_121a`**.
- **SASS Static Audit (`ci/audit_sass.py --cubin`)**: `flist_quant_sm120`, `inkling2_flist_sm120`, `qwen38_mtp_sm120`, `qwen38_dmtp_sm120` — **`4/4` PASS** (`STACK: 0`, zero register-spill regression, `+0 B` VRAM).
