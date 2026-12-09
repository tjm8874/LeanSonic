# Rust-to-Lean 4 Refinement for `vram_admission.rs` (Issue `#637`)

## Stage 0 Tool Evaluation (`anneal` / `Aeneas`)

- **Environment probe (`2026-12-09`)**: `cargo-anneal`, `anneal`, `aeneas`, and `charon` are not present in the LeanSonic build environment and require external nightly Rust toolchains (`anneal` alpha / Charon nightly MIR extraction), which conflicts with LeanSonic's pinned stable Rust (`1.96.1`, `rust-toolchain.toml`) and zero-external-dependency CI policy.
- **Deterministic Clean-Room Extractor**: Implemented `tools/extract_vram_refinement.py` (0 external dependencies), which parses the exact production Rust function bodies directly from `crates/leansonic-core/src/vram_admission.rs` (`kv_mode_supported`, `kv_footprint_bytes`, `unembed_vram_bytes`, `plan_bytes`, `max_fit_layers`, `solve_vram_plan`), fails closed on any wrapping/unchecked arithmetic (`wrapping_mul`, `wrapping_add`, etc.), and emits `spec/LeanSonic/Generated/VramAdmissionRustModel.lean` pinned by source-slice SHA-256.

## Stage 1 & Stage 2 Formal Refinement Theorems (`spec/LeanSonic/Proofs/VramAdmissionRefinement.lean`)

All 9 theorems are verified in the Lean 4 kernel (`0 sorry`, `0` custom axioms) and replayed by `leanchecker` and `con-ron --verified`:

| Theorem | Invariant |
| :--- | :--- |
| `rust_kv_mode_supported_exact` | Lowered Rust `kv_mode_supported` == `VramAdmission.kvModeSupported` |
| `rust_unembed_vram_bytes_exact` | Lowered Rust `unembed_vram_bytes` == `VramAdmission.unembedVramBytes` |
| `rust_max_fit_layers_exact` | Lowered Rust `max_fit_layers` == `VramAdmission.maxFitLayers` |
| `rust_kv_footprint_refines_nat_no_overflow` | **I1**: `kvFootprintBytes < 2^64` ⇒ exact equality with unbounded `Nat` spec |
| `rust_kv_footprint_saturates_to_u64_max` | **I2a**: `kvFootprintBytes >= 2^64` ⇒ saturates to `usize::MAX` (`2^64 - 1`) |
| `rust_plan_bytes_eq_min_u64_max` | Exact `min (planBytes ...) u64MaxNat` characterization |
| `rust_solve_vram_plan_rejects_saturated_kv` | **I2b**: Saturated KV (`>= 2^64`) never admits on any physical GPU (`freeVram < usize::MAX`) |
| `rust_solve_vram_plan_never_oom` | 64-bit Rust `solve_vram_plan` never exceeds `freeVram` even under saturation |
| `rust_solve_vram_plan_refines_nat_no_overflow` | Exact `AdmissionResult` equality with `VramAdmission.solveVramPlan` below `2^64` |

## Negative & Boundary Verification (`crates/leansonic-core/tests/vram_admission_wiring.rs`)

- **Planted fault (`--self-test`)**: Mutating `.saturating_mul(n_seqs)` → `.wrapping_mul(n_seqs)` fails closed immediately.
- **Zero-drift (`--check`)**: `spec/LeanSonic/Generated/VramAdmissionRustModel.lean` is verified byte-exact against `crates/leansonic-core/src/vram_admission.rs`.
- **3-way boundary differential test**: Cross-checks Rust runtime vs lowered 64-bit saturating model vs unbounded `u128` mathematical spec at `0`, `1`, `2^63` (no-overflow), `2^64` (exact saturation boundary), and `usize::MAX`.
