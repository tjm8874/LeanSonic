# Wave 2A: Serving Turn Pipeline & Speculative Decoding Host Unification (`#1554`)

- **Date**: `2026-12-26`
- **Issue**: `#1554` (Architectural continuation of `#1527` & `#1529` / `v3.12.0`)
- **Scope**:
  - **Track 1**: Wire `ServingTurnPipeline<D>` + 5 token-ID-authoritative `ChannelDialect` adapters (`QwenDialect`, `InklingDialect`, `MuseAtemDialect`, `TekkenDialect`, `Dory2Dialect`) across ALL 5 CLI serving backends (`serve_qwen4.rs`, `serve_nemochonk.rs`, `serve_batch.rs`, `serve_muse_glimmer.rs`, `serve_dory2.rs`), removing standalone per-model `ReasoningBudgetGuard` / `ToolChoiceEnforcer` turn state machines in production code.
  - **Track 2**: Consolidate DFlash-2 & MTP/DMTP/DSpark host orchestrators into `crates/leansonic-core/src/blocks/spec/` (`dflash2_w8_host.rs`, `dflash2_compact_host.rs`, `dmtp_host.rs`, `dspark_host.rs`, `mtp_host.rs`, `Df2SharedCertHead`, `SpecTargetModel`, `SpecVerifyRunner` unifying `#1546` proposal-only draft-width invariance & `#1560` `O(V + |p| + |q|)` indexed Leviathan verification), turning model-domain files (`qwen4_dflash2.rs`, `inkling2_dflash2.rs`, `qwen38_dmtp.rs`, `inkling2_mtp.rs`, `qwen38_mtp.rs`) into thin `Deref`/`DerefMut` adapters with `0` cross-model edges.
  - **Track 3**: Formalize `ServingTurnPipeline` turn-decision & `SpecVerifyRunner` width-invariance laws in `spec/LeanSonic/Proofs/Wave2AServingAndSpec1554.lean`, emit 4 `LowRustIR` guards, and ratchet `tools/audit_shared_layer.py` to `MIN_RUST_SHARED_PCT = 50.0%` (ALL & PROD) plus 5/5 `serve_*.rs` pipeline wiring & zero standalone `ReasoningBudgetGuard::new(` assertions.

---

## 1. Gate 1 & Gate 2 Verification Summary

| Gate | Check | Verified Result |
| :--- | :--- | :--- |
| **Gate 0** | `ci/check_immutable_core.py` & `ci/check_supply_chain_pins.py` | **PASS** (`0` immutable core touches, all pins matched) |
| **Gate 1 (Formal)** | `lake build`, `leansonic-gen`, `ci/check_lean_axioms.py` | **PASS**: **`11,669` Lean 4 theorems across `192` modules** (`0 sorry`, `0` custom axioms, `0` unsafe/opaque, `57` EmitKernel theorems, `276` locked statements+closures, `receipt.v1.json` synced) |
| **Gate 1 (Faithfulness)** | `ci/check_lean_spec_faithfulness.py --env-check --spec-mutation` | **PASS**: `2,796` theorems in `192` files, `0` violations, **`135/135` spec mutations killed**, `0` survived |
| **Gate 1 (Lean FFI)** | `cargo test -p leansonic-lean-ffi --features lean-ffi` | **PASS** (`3/3` Layer-1 vs Layer-2 differential tests) |
| **Gate 2 (Shared Layer)** | `python3 tools/audit_shared_layer.py --self-test && python3 tools/audit_shared_layer.py --json` | **PASS**: **`Rust = 50.08% ALL / 54.87% PROD`** (`171,294 / 342,055 LOC`, floor `>= 50.0%`), **`CUDA = 15.67%`** (`17,031 / 108,710 LOC`, `dup_rope=0`, `dup_rank_key=0`), **`Serving = 5/5`** (`0` missing, `0` standalone `ReasoningBudgetGuard::new`), **`Models = 6/6`**, **`8/8` mutants killed** |
| **Gate 2 (Non-Interference)** | `cargo test -p leansonic-core --test non_interference_gate` | **PASS** (`4/4`, `0` unclassified files, `0` cross-model edges) |
| **Gate 2 (Static / Hygiene)** | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `tools/check_hygiene.py --all --expected-lean-theorems 11669`, `ci/measure_lean_coverage.py --ratchet`, `tools/audit_ptx_lean.py`, `tools/audit_constant_provenance.py`, `tools/audit_ffi_aliasing.py` | **PASS** (`0` warnings, `0` hygiene issues across `2,174` tracked files, `61/61` CUDA/PTX clean, `Constants 90.1%` / `Rust 89.2%` / `CUDA 93.2%`) |
| **Gate 3 (CPU Workspace)** | `cargo test --workspace` | **PASS** (`serving::` `80/80`, `blocks::spec::` `4/4`, `hardening_1545_1546` `3/3`, `hygiene_gate` `5/5`, `serve_batch` `red_green_1502`, all workspace tests green) |

---

## 2. Gate 3, Gate 4 & Gate 5 Physical Dual-Blackwell Verification (`sm_120a`)

Verified on physical **NVIDIA RTX PRO 5000 72 GB Blackwell** (GPU 1) and **NVIDIA RTX PRO 4500 32 GB Blackwell** (GPU 0) with `+0 B` extra VRAM across all 6 canonical models and all 5 `serve_*.rs` OpenAI HTTP backends:

### 2.1 Six-Model `0-ULP` Parity & Speculative Throughput (`N = 3` Median)

| Model | GPU | Spec Path (Shared Host Block) | `0-ULP` Parity | Solo Median | Spec Median | Result |
| :--- | :--- | :--- | :---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** (`NVFP4`) | `RTX PRO 5000 72 GB` | `DFlash-2 (K=7)` (`blocks/spec/dflash2_w8_host.rs`) | **EXACT (`0-ULP`)** | `311.11 tok/s` | **`669.85 tok/s`** (`2.15×`) | **PASS** |
| **Inkling-2-Mini** (`BF16`) | `RTX PRO 5000 72 GB` | `DFlash-2 (K=7)` (`blocks/spec/dflash2_compact_host.rs`) | **EXACT (`0-ULP`)** | `226.16 tok/s` | **`240.99 tok/s`** (`1.07×`) | **PASS** |
| **Qwen3.8-Flash-Next** (`Z24`) | `RTX PRO 5000 72 GB` | `MTP (auto)` (`blocks/spec/mtp_host.rs` + `SpecVerifyRunner`) | **EXACT (`0-ULP`)** | `178.15 tok/s` | **`182.12 tok/s`** (`1.02×`) | **PASS** |
| **Mistral-5-Nano (`NemoChonk-95B`)** (`NVFP4`, `KV INT8`) | `RTX PRO 5000 72 GB` | `MTP (K=3)` (`serve_nemochonk.rs` `ServingTurnPipeline<TekkenDialect>`) | **EXACT (`0-ULP`)** | `248.12 tok/s` (`257.9 ms`) | **`277.38 tok/s`** (`230.7 ms`, `1.12×`) | **PASS** |
| **Dory2.0-4B** (`Q8_K_XL`, `K=4`) | `RTX PRO 4500 32 GB` | `loop_draft (K=4)` (`serve_dory2.rs` `ServingTurnPipeline<Dory2Dialect>`) | **EXACT (`0-ULP`)** | `82.50 tok/s` (`690.9 ms`) | **`121.30 tok/s`** (`469.7 ms`, `1.47×`) | **PASS** |
| **Muse-Glimmer-1.5** (`NVFP4`, `DF2`) | `RTX PRO 4500 32 GB` | `DFlash-2` (`#1548/#1549` canonical `0-ULP` + `N=3` ABBA) | **EXACT (`0-ULP`)** | `41.874 ms` / `125.81 ms` | **`0.011 ms` (`3,659.7×`) / `79.29 ms` (`1.59×`, `3/3`)** | **PASS** |

- **Additional `N=3` Interleaved ABBA Non-Regression (`RTX PRO 4500 32 GB`, Dory2 `#1518/#1519`)**:
  - `#1518` `19.6K→128` fork TTFT: `5,566.20 → 998.10 ms` (**`-82.07%`**, `3/3`), E2E: `6,735.52 → 2,167.36 ms` (**`-67.82%`**, `3/3`), Graph ON/OFF `0-ULP` EXACT.
  - `#1519` `19.6K` short-gen Suffix CPU: **`-99.23%..-99.86%`** (`3/3` all 4 cases), Resend E2E **`-1.22%..-5.12%`** (`3/3` all 4 cases), `0-ULP` EXACT.

### 2.2 All 5 `serve_*.rs` Backends Live OpenAI HTTP E2E (`ServingTurnPipeline<D>`)

| Serving Backend | Dialect Adapter | GPU | Seeded Sampling (`T=0.6, top_p=0.95, seed=12345`) | `reasoning_budget_tokens=8` | `tool_choice="required"` | Stream Disconnect Cancel + Recovery |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `serve_qwen4.rs` | `QwenDialect` | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |
| `serve_batch.rs` | `InklingDialect` | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |
| `serve_nemochonk.rs` | `TekkenDialect` | `RTX PRO 5000 72 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`, `tool_calls=true`) | **RECOVERED** (`HTTP 200`) |
| `serve_dory2.rs` | `Dory2Dialect` | `RTX PRO 4500 32 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`, `tool_calls=true`) | **RECOVERED** (`HTTP 200`) |
| `serve_muse_glimmer.rs` | `MuseAtemDialect` | `RTX PRO 4500 32 GB` | **EXACT** (`HTTP 200`) | **PASS** (`HTTP 200`) | **PASS** (`HTTP 200`) | **RECOVERED** (`HTTP 200`) |

---

## 3. Reproduction Commands

```bash
# Gate 1 + Gate 2 + CPU Gate 3
(cd spec && lake build && lake exe leansonic-gen ..)
python3 ci/check_lean_axioms.py
python3 ci/check_lean_spec_faithfulness.py spec --env-check --spec-mutation --locks spec/theorem_locks.json
python3 tools/audit_shared_layer.py --self-test && python3 tools/audit_shared_layer.py --json
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings
cargo test -p leansonic-core --test non_interference_gate --test hygiene_gate --test config_docs_coverage --test hardening_1545_1546
cargo test --workspace
```
