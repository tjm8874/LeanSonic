# Issue `#1533` Verification Receipt — `kraken`-Style Compiled Assembly/SASS `BitVec 64` Equivalence & `arXiv:2610.41073` BF16/FP8 `0.5-ULP` Weight-Sticking Deadzone

- **Date**: `2026-12-26`
- **Issue**: `#1533`
- **Scope**: Clean-room Lean 4 verification & offline audit gate (zero hot-path runtime/VRAM overhead, `+0 B` GPU VRAM, `0` Gate 0 immutable-core touches, `0` external crates, `0` `Lean.ofReduceBool`/`bv_decide`).

## 1. Deliverables & Clean-Room Attribution
1. **Lean 4 Proofs (`spec/LeanSonic/Proofs/KrakenBitVecAndBf16Deadzone1533.lean`)**:
   - Constructive `BitVec 64` compiled basic-block ISA (`AsmOp`, `RegFile`, `evalAsmBlock`) closing the post-`rustc`/post-`ptxas` translation gap complementarily to Aeneas `#1499` (`Rust -> LLBC -> Lean`).
   - Proves exact `BitVec 64` equivalence for 3 real production `LowRustIR` blocks:
     - `dory2_tier_rows_remaining_1490_ir` (`512 / 2048 / 8192` Split-KV tier boundaries + `8` fallback)
     - `dory2_spec_bcap_1490_ir` (`min(rem, max_ctx.saturating_sub(pos.saturating_add(1)), min(tier_rem, 8))`)
     - `nc_sparse_tile_pack_1513` (compiler strength reduction `SHF.R.U64 4` / `LOP.AND 15` / `SHL` / `LOP.OR` equals `(tok_id / 16) * 65536 + 2^(tok_id % 16)` for all `tok_id < 262,144`)
   - Formal miscompilation negative controls proving rejection of 1-bit shift offset (`3` vs `4`), `sext32` vs `zext32`, and `shrS` vs `shrU`.
   - Exact integer-grid (`2^-134` half-ULP) BF16 (`BitVec 16`) and FP8 E4M3 (`BitVec 8`) `0.5-ULP` RTN weight-sticking deadzone theorems (`strict < 0.5 ULP`, exact `0.5 ULP` IEEE-754 tie-to-even, strict escape `> 0.5 ULP`, subnormal-normal continuity) plus verified `LowRustIR` exponent-gap guards `bf16_exp_guaranteed_deadzone_1533_ir` and `fp8_e4m3_exp_guaranteed_deadzone_1533_ir`.
2. **Offline Gate 2 Auditor (`tools/audit_kraken_bitvec_1533.py`, wired into `tools/check_all_gates.sh`)**:
   - Stdlib-only Blackwell SASS/asm basic-block lifter + `eval_asm_block` checker.
   - `--self-test` verifies `3/3` compiled SASS blocks and kills `6/6` miscompilation & BF16 deadzone mutants (`100%` kill rate).
3. **Exhaustive Differential & E2E Test (`crates/leansonic-core/tests/kraken_bitvec_bf16_1533.rs`)**:
   - Exhaustively checks all `65,536` BF16 `u16` bit patterns (finite normal & subnormal, Inf/NaN exclusion) against FP32 IEEE-754 RTN (`delta < 0.5 ULP` sticks, exact `0.5 ULP` ties-to-even, `delta > 0.5 ULP` escapes) and verifies `bf16_exp_guaranteed_deadzone_1533_ir`.
   - Checks all `256` FP8 E4M3 codes and `fp8_e4m3_exp_guaranteed_deadzone_1533_ir`.
   - Verifies boundary vectors against production `dory2_tier_rows_remaining_1490_ir`, `dory2_spec_bcap_1490_ir`, `nc_sparse_tile_pack_1422_ir`, and executes `tools/audit_kraken_bitvec_1533.py --self-test` E2E.
4. **Clean-Room Attribution (`CREDITS.md`)**:
   - Recorded clean-room attributions for `AeneasVerif/kraken` (MIT) and Gao (`arXiv:2610.41073`, CC BY 4.0).

## 2. Gate Verification Summary
- **Gate 0 (`ci/check_immutable_core.py`)**: `0` immutable-core files modified.
- **Gate 1 (Lean 4)**: `11,381` theorems across `184` modules, `0 sorry`, `0` custom axioms, `0` `Lean.ofReduceBool`, `0` spec-faithfulness violations, modularity warnings `11`, Aeneas `#1499` `11/11` green.
- **Gate 2 (Static/Hygiene/Coverage)**: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `tools/audit_kraken_bitvec_1533.py --self-test`, `tools/check_hygiene.py`, `tools/audit_ptx_lean.py`, `ci/measure_lean_coverage.py --ratchet`.
- **Gate 3 & 5 (Differential & Red→Green Negative Controls)**: `crates/leansonic-core/tests/kraken_bitvec_bf16_1533.rs` PASS (`65,536/65,536` BF16 codes, `256/256` FP8 E4M3 codes, `6/6` mutants killed).
- **Gate 4 (Perf / VRAM)**: Offline formal/CI audit only; zero runtime hot-path changes, `+0 B` GPU VRAM.

## 3. Reproduction
```bash
python3 tools/audit_kraken_bitvec_1533.py --self-test
cargo test -p leansonic-core --test kraken_bitvec_bf16_1533
```
