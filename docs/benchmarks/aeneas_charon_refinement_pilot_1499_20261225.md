# Independent Aeneas / Charon `Rust → MIR → LLBC → Lean 4` Refinement Pilot (Issue `#1499`)

- **Date**: `2026-12-25`
- **Scope**: Phase 1 isolated verification pilot (`tools/aeneas_pilot_1499/`, `tools/run_aeneas_pilot_1499.py`, `crates/leansonic-core/tests/aeneas_pilot_1499_diff.rs`)
- **Gate 0 / Production Impact**: `0` Immutable Trust Core changes (`ci/**`, `.github/**`, `spec/LeanSonic/Core/**`, `spec/LeanSonic/Axioms.lean`, `spec/theorem_locks.json`, `benches/goldens/**` untouched), `0` external runtime Rust crates added (`Cargo.toml` unchanged), `0` `spec/lean-toolchain` changes, `0` CUDA kernel or inference hot-path changes.

---

## 1. Pinned Verification Toolchain & Reproducibility Record

All verification tools run in a completely isolated external workspace (`CHARON_BIN`, `AENEAS_BIN`, `AENEAS_LEAN_DIR`); production builds remain on stable Rust `1.96.1` with zero third-party dependencies.

| Component | Pinned Version / Revision | SHA-256 / Commit Hash |
| :--- | :--- | :--- |
| **Aeneas** (`Apache-2.0`) | `aeneas 2e3d448` (`Lean v4.36.0` backend) | git `2e3d4488280bb8a95411db81019a7854a784861f` / bin `d995f1d63eb83083...` |
| **Charon** (`Apache-2.0`) | `0.1.322` (`charon-pin` matched) | git `9e193f0317dacc822cc864c1798b117c70dcf7df` / bin `db516bde8eafb7a5...` |
| **Charon Extraction Rustc** | `nightly-2026-09-17` (`1.100.0-nightly`, 64-bit `usize`) | commit `923c95cdf5ba65cea505aa2ea829f578e1506ed8` |
| **Production Rustc** | `1.96.1` (stable, 64-bit `usize`) | commit `31fca3adb283cc9dfd56b49cdee9a96eb9c96ffd` |
| **Lean 4 Toolchain** | `leanprover/lean4:v4.36.0` | commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9` |
| **Mathlib** (`v4.36.0`) | `leanprover-community/mathlib4@v4.36.0` | rev `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` |
| **Upstream Smoke Proof** | `aeneas/tests/lean/BoolCmp.lean` | **PASS** (`3,613` jobs, `0` errors) |

### Extraction & Build Timings / Artifact Sizes
- **Charon MIR → LLBC** (`--preset=aeneas --start-from ... --include core::num::_::saturating_mul`): **`3.32 s`** (`981,724 B` LLBC, SHA-256 `25ad06490128ba2c...`)
- **Aeneas LLBC → Lean 4** (`-backend lean -use-lean-modules false -abort-on-error`): **`0.42 s`** (`9,514 B` `LeansonicPilot1499.lean`, `238` lines, **`0` axioms, `0` `noncomputable`, `0` `sorry`**)
- **Lean 4 Proof Check + `Lean.collectAxioms` Audit** (`lake build` + `AxiomAudit.lean`): **`1.78–2.04 s`** incremental (`12 s` clean module rebuild after `mathlib v4.36.0` cache)

---

## 2. Enabled / Verified / Wrapper / Unsupported Function Manifest

Every verified item is extracted **directly from real production `crates/leansonic-core`** (`--start-from` on `crates/leansonic-core/Cargo.toml`) and proved directly against the live LeanSonic SSOT modules (`require leansonic from "../../spec"` — zero duplicated definitions).

| Category | Production Item | Status | Independent Refinement Proved |
| :--- | :--- | :--- | :--- |
| **Part A (Generated `LowRustIR`)** | `leansonic_core::generated_low_ir::dory2_tier_rows_remaining_1490_ir` | **VERIFIED** | Total `Result.ok`, exact equality with `dory2TierRowsRemaining1490` across all `U64` + explicit `0/511/512/2047/2048/8191/8192/u64::MAX` boundary check |
| **Part A (Generated `LowRustIR`)** | `leansonic_core::generated_low_ir::dory2_spec_bcap_1490_ir` | **VERIFIED** | Total `Result.ok`, exact equality with `dory2SpecBcap1490` across ALL $2^{192}$ `U64` triples (including `pos = u64::MAX`, where `max_ctx.saturating_sub(u64::MAX) = 0 = max_ctx - 2^64`), plus closed loop with `LowRustIR.evalU64` (`#1488`) |
| **Part B (Hand-Written Scalar)** | `leansonic_core::vram_admission::effective_memory_budget` | **VERIFIED** | Total `Result.ok`, exact equality with `rustEffectiveMemoryBudget` across `DiscreteVram` & `UnifiedMemory` |
| **Part B (Hand-Written Scalar)** | `leansonic_core::vram_admission::memory_plan_fits` | **VERIFIED** | Total `Result.ok`, exact equality with `rustMemoryPlanFits` under explicit `h64 : System.Platform.numBits = 64` |
| **Part B (Hand-Written Scalar)** | `leansonic_core::vram_admission::ModelFootprint::kv_footprint_bytes` | **VERIFIED** | Total `Result.ok`, exact equality with `rustKvFootprintBytes`, exact `Nat` equality `< 2^64` (I1), and deterministic saturation to `u64MaxNat` at `>= 2^64` (I2a) |
| **Part B (Transparent `libcore`)** | `core::num::{usize}::saturating_mul` | **VERIFIED** | Extracted transparently from `libcore` MIR (`Usize.checked_mul` + `core.num.Usize.MAX`) — **`0` external axioms**, proved total & equal to `rustSaturatingMul` under `h64` |
| **Part B (Mutable `&mut self`)** | `leansonic_core::vram_admission::VramBudgetLedger::release` | **VERIFIED** | Total `Result.ok l'`, preserves `budget_bytes`, equals `ledgerRelease`, preserves `committed <= budget`, clamps to `0` on over-release |
| **Part B (Mutable `&mut self` + `Result`)** | `leansonic_core::vram_admission::VramBudgetLedger::try_reserve_checked` | **VERIFIED** | Total `Result.ok (ret, l')`, exact bidirectional equivalence with unbounded `Nat` `ledgerTryReserve` & `#761` `rustLedgerTryReserve` even at `budget = usize::MAX`; proves **`l' = l` (no mutation)** on both `Err Overflow` and `Err ExceedsBudget`, plus concrete `usize::MAX` overflow counterexample |
| **Wrapper (String Formatting)** | `leansonic_core::vram_admission::VramBudgetLedger::try_reserve` | **WRAPPER_DELEGATION_ONLY** | `format!` (`core::fmt` / `alloc::string::String`) is outside Aeneas's pure subset. Refactored as a pure wrapper delegating state mutation exclusively to `try_reserve_checked` (enforced by `#637` `extract_vram_refinement.py` + `aeneas_pilot_1499_diff.rs`); string formatting itself is NOT claimed formally verified. |
| **Out of Scope / Unsupported** | CUDA/PTX/SASS kernels, `cuda_ffi.rs`, raw pointers, atomics, concurrency, `std::io`/`format!`, rustc LLVM codegen | **UNSUPPORTED (EXPLICIT)** | Covered by existing PTX/SASS static audits, 4-tool Compute Sanitizer, Dual-Blackwell `0-ULP` parity, and hardware ABBA gates — never conflated with Aeneas scope. |

### What Aeneas/Charon Newly Verified Beyond `#637` & `#1488`
1. **Compiler-MIR-level independence (Part A & B)**: Rather than trusting regex/AST extraction (`#637`) or forward `LowRustIR` emission (`#1488`) alone, `rustc` MIR → Charon LLBC → Aeneas Lean translates the actual compiler-elaborated control flow, integer casts, `Option` matching, and `&mut self` borrow continuations back into Lean 4 and closes the loop against the **exact same SSOT definitions**.
2. **Real `&mut self` state-preservation proof on error paths**: `aeneas_ledger_try_reserve_checked_exact_64bit` proves directly on the Aeneas backward-continuation state pair `(ret, l')` that **neither** `Err Overflow` **nor** `Err ExceedsBudget` can mutate `self.committed_bytes` or `self.budget_bytes` (`l' = l`).
3. **Zero-axiom transparent `libcore` extraction discovery**: Pinned Aeneas `2e3d4488` omits `saturating_mul` from `Aeneas.Std.Scalar.SaturatingOps` (which emits an `axiom` by default). Using Charon's full-MIR sysroot with `--include "core::num::_::saturating_mul"` transparently lowers Rust's real `libcore` `saturating_mul` to built-in `Usize.checked_mul` + `Usize.MAX`, eliminating all external axioms (`0` axioms / `0` `noncomputable`).

---

## 3. `Lean.collectAxioms` Audit & TCB Boundaries

`tools/aeneas_pilot_1499/LeanSonicAeneasPilot/AxiomAudit.lean` audits all **11** theorems via `Lean.collectAxioms` at build time:

| Result | Count | Transitive Axiom Closure |
| :--- | :---: | :--- |
| **PASS** | `11 / 11` | **`[propext, Classical.choice, Quot.sound]` ONLY** (`0 sorry`, `0` custom axioms, `0` opaque stubs, `0` `native_decide`) |

**Explicit Trusted Computing Base (TCB)**:
- Lean 4 kernel (`v4.36.0`), Aeneas Lean standard library (`Aeneas.Std`, `UScalar`/`checked_add`/`checked_mul`/`saturating_{add,sub}`), Charon MIR-to-LLBC frontend (`9e193f03` on `nightly-2026-09-17`), Aeneas LLBC-to-Lean translator (`2e3d4488`), and 64-bit `usize` parity (`System.Platform.numBits = 64` matched with `usize::BITS == 64` on 64-bit Linux/macOS targets).
- Does **not** prove `rustc` stable `1.96.1` LLVM codegen correctness or cover `try_reserve`'s `format!` error string construction.

---

## 4. Disposable Mutation Negative Controls (`7 / 7` REAL SEMANTIC RED) & 4-Way Differential Check

Executed via `python3 tools/run_aeneas_pilot_1499.py --check --mutate-negative` in a disposable temporary workspace (first verifying unmodified disposable workspace = **GREEN**, leaving `main` completely untouched):

| Control / Mutation | Expected | Observed Stage & Result |
| :--- | :---: | :--- |
| **Positive control (live repo + disposable mirror)** | GREEN | **PASS** (`7` prod fns + `libcore` `saturating_mul`, byte-exact LLBC→Lean, `11/11` theorems, `0` bad axioms) |
| **`mut1`: `saturating_mul → wrapping_mul`** (`kv_footprint_bytes`) | RED | **PASS (REAL RED)** `stage=lean_proof` (`RefinementProofs.lean:493:17: unsolved goals`) |
| **`mut2`: `checked_add → saturating_add`** (`try_reserve_checked`) | RED | **PASS (REAL RED)** `stage=lean_proof` (`RefinementProofs.lean:596:4: unsolved goals`) |
| **`mut3`: Error path mutates `self.committed_bytes`** (`try_reserve_checked`) | RED | **PASS (REAL RED)** `stage=lean_proof` (`RefinementProofs.lean:610:21: omega could not prove the goal`) |
| **`mut4`: Dory2 `512` boundary off-by-one (`512u64 → 511u64`)** | RED | **PASS (REAL RED)** `stage=lean_proof` (`RefinementProofs.lean:187:53: unsolved goals`) |
| **`mut5`: Stale source SHA-256 digest in `manifest.json`** | RED | **PASS (REAL RED)** `stage=digest_gate` (`source SHA-256 mismatch detected fail-closed`) |
| **`mut6`: Opaque/external axiom injection** (omit transparent `saturating_mul`) | RED | **PASS (REAL RED)** `stage=hygiene` (`forbidden external axiom stub matched axiom`) |
| **`mut7`: Theorem weakening / `sorry` injection** (`RefinementProofs.lean`) | RED | **PASS (REAL RED)** `stage=axiom_audit` (`DISALLOWED axioms=[sorryAx]`) |

**4-Way Differential Test (`cargo test -p leansonic-core --test aeneas_pilot_1499_diff`)**: **`3 / 3` PASS** (`0.03 s`), checking production stable Rust runtime vs unbounded `u128` SSOT vs `#637` saturating model vs committed `manifest.json` + `LeansonicPilot1499.lean` digests across `0, 1, 511, 512, 2047, 2048, 8191, 8192, 2^63, usize::MAX, u64::MAX`.

---

## 5. Reproduction & Readiness for `#1498` Private Hive

### Reproduction Commands
```bash
# 1. Verify 4-way differential test + manifest SHA-256 + zero-axiom hygiene (no Aeneas required, works in standard CI)
cargo test -p leansonic-core --test aeneas_pilot_1499_diff

# 2. Full independent re-extraction + Lean kernel proof + Lean.collectAxioms + 7 mutation controls
CHARON_BIN=/path/to/charon@9e193f03/bin/charon \
AENEAS_BIN=/path/to/aeneas@2e3d4488/bin/aeneas \
AENEAS_LEAN_DIR=/path/to/aeneas@2e3d4488/backends/lean \
python3 tools/run_aeneas_pilot_1499.py --check --mutate-negative
```

### Design Bridge to `#1498` (LeanSonic Private Hive)
The exact same pure-core + thin-IO-wrapper pattern validated here on `VramBudgetLedger::try_reserve_checked` extends cleanly to `#1498` Private Hive in a subsequent PR:
- **Aeneas-verifiable pure safe Rust core**: `HiveStateMachine` (`queued → leased → discovered → verification_queued → validated / rejected / interrupted`), single-live-lease fencing (`epoch`), terminal state immutability, monotonic GPU-minute budget accounting, and idempotent one-shot promotion guards (`&mut self -> Result<..., HiveError>`).
- **Contract boundary left to runtime/hardware gates**: `flock`, NVML/GPU telemetry, subprocess execution, file IO, and GitHub API publishing remain outside Aeneas scope and are verified by fault-injection red/green tests and Gate 4 hardware ABBA receipts.
