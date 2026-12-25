# Self-SSOT % Audit #22 (`#1481`) & Deep-Research Verification (`#1488`) Receipt (`2026-12-25`)

- **Issues**: `#1481` (Self-SSOT % Audit #22 — Qwen3.8 GDN-WY / FLIST / Engram-SSD & CUDA Kernel Cluster) & `#1488` (`trust-lean` `CodeGenSound` + `KernelArmor` packed/shuffle/`cp.async` + `SafeFFI` boundary gate)
- **Lean 4 Modules Added (`0` Gate 0 Immutable Trust Core touches)**:
  - [`spec/LeanSonic/Proofs/SelfSsotAudit22_1481.lean`](../../spec/LeanSonic/Proofs/SelfSsotAudit22_1481.lean)
  - [`spec/LeanSonic/Proofs/LowRustIrCodeGenSound1488.lean`](../../spec/LeanSonic/Proofs/LowRustIrCodeGenSound1488.lean)
- **Total Gate 1 Formal Audit**: **`10,943` Lean 4 theorems across `170` project modules** (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Critical Domain `100.0%` across all 4 axes / `0` magic)

---

## 1. Issue `#1481` — Cluster SSOT Coverage Before vs After

| Target File | Before Const SSOT | After Const SSOT | Before Rust `unvD` | After Rust `unvD` |
| :--- | :---: | :---: | ---: | ---: |
| `crates/leansonic-core/src/engram_ssd.rs` | `10/33 (30.3%, unvC=23)` | **`33/33 (100.0%, unvC=0)`** | `142` | **`130`** |
| `crates/leansonic-core/src/flist_quant.rs` | `9/11 (81.8%, unvC=2)` | **`11/11 (100.0%, unvC=0)`** | `189` | **`131`** |
| `crates/leansonic-core/src/qwen38_gdn_wy_exact.rs` | `0/1 (0.0%, unvC=1)` | `0/1` *(string list)* | `208` | **`60`** |
| `kernels/qwen38_gdn_wy_sm120.cu` | `0/18 (0.0%, unvC=18)` | **`18/18 (100.0%, unvC=0)`** | — | — |
| `kernels/qwen38_sm120.cu` | `0/8 (0.0%, unvC=8)` | **`7/7 (100.0%, unvC=0)`** | — | — |
| **Cluster Total** | **`19/71 (26.8%)`** | **`69/70 (98.6% >= 90%)`** | **`539`** | **`321 (-40.4% >= 40%)`** |

- Both `kernels/qwen38_sm120.cu` and `kernels/qwen38_gdn_wy_sm120.cu` compile cleanly on Blackwell `sm_120a` (`nvcc -O3 -arch=sm_120a -cubin`) with `leansonic_verified.cuh` `static_assert` enforcement and `+0 B` VRAM / `0` extra runtime overhead.

---

## 2. Issue `#1488` — `trust-lean` `CodeGenSound` + `KernelArmor` + `SafeFFI`

1. **`trust-lean` `CodeGenerable1488` / `CodeGenSound1488`**:
   - Proved verbatim pretty-printer equivalence `printRustU64_eq_emitU64_1488` & `printRustBool_eq_emitBool_1488` against `LowRustIR.emitU64` / `emitBool`.
   - Proved identifier hygiene (`identHygiene1488`) excluding internal temps (`_d`, `_a`, `_b`, `_s`) and Rust keywords, non-shadowing irrelevance (`evalU64_bind_temp_irrelevant_1488`), full semantic preservation (`evalRustU64_sound_1488` / `evalRustBool_sound_1488`), and bounded-loop fuel monotonicity (`evalBoundedLoop_fuel_mono_1488`).
2. **`KernelArmor` CUDA/PTX Contracts (`tools/audit_ptx_lean.py`)**:
   - Packed vector alignment & static `.shared` bounds (`ld/st.(global|shared).v[24]`), CUDA `__shfl*_sync` active-lane mask provenance, and `cp.async` commit/wait pre-completion shared-memory non-access with source-line + thread/offset counterexamples.
   - Planted-fault self-test: **`2 clean + 6 mutants verified (100% kill rate)`**; all `41` production CUDA/PTX files clean.
3. **`SafeFFI` Boundary Concentration (`tools/audit_ffi_aliasing.py` + `safeffi_boundary_span_ok_1488_ir`)**:
   - Verifies pure safe hot-path modules (`exppack.rs`, `tile_partition.rs`, `sha256.rs`, `generated_low_ir.rs`) contain `0` raw `extern "C"` / `cuMemcpy*` boundaries (`0` sanitizer overhead on safe hot paths).
   - Planted-fault self-test: **`4 clean + 13 mutants verified (100% kill rate)`**.

---

## 3. 1-Command Reproduction

```bash
python3 ci/measure_lean_coverage.py . --config ci/lean_coverage.toml --baseline ci/lean_coverage_baseline.json --ratchet \
  && python3 tools/audit_ptx_lean.py --self-test && python3 tools/audit_ffi_aliasing.py --self-test \
  && cargo test -p leansonic-core --test ssot_audit22_1481 --test deep_research_1488
```
