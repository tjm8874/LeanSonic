# Issue `#1366` — Self-SSOT % Audit #16: Speculative Decoding & DFlash-2 / MTP Control Cluster

- **Date**: 2026-12-22
- **Target Cluster**:
  - `crates/leansonic-core/src/qwen4_mtp.rs`
  - `crates/leansonic-core/src/qwen4_dflash2.rs`
  - `crates/leansonic-core/src/qwen38_mtp.rs`
- **Lean 4 SSOT Modules Added**:
  - `spec/LeanSonic/Proofs/SpecDecodeClusterSsot1366.lean` (58 `LowRustIR` functions, 5 SSOT constants, formal bounds/invariants)
  - `spec/LeanSonic/Proofs/SpecDecodeClusterTree1366.lean` (22 `LowRustIR` functions for tree verify, forward-range head dispatch, and speculative decode control)

## 1. SSOT Coverage Delta (`origin/main@fb0aa5b1` → `#1366`)

| File | Baseline (`origin/main`) | After `#1366` | `unvD` Eliminated |
|---|---:|---:|---:|
| `qwen4_mtp.rs` | `20/691` (`unvD=671`) | `205/606` (`33.8%`, `unvD=401`) | **`-270`** |
| `qwen4_dflash2.rs` | `69/234` (`unvD=165`) | `93/219` (`42.5%`, `unvD=126`) | **`-39`** |
| `qwen38_mtp.rs` | `26/186` (`unvD=160`) | `79/179` (`44.1%`, `unvD=100`) | **`-60`** |
| **Cluster Total** | **`115/1111` (`unvD=996`)** | **`377/1004` (`37.5%`, `unvD=627`)** | **`-369` (`-37.0%`)** |

- **Acceptance Bar**: `>= 35%` cluster `unvD` eliminated → **PASS (`37.0%`, `369` eliminated)**.
- **Critical Domain**: `100.0%` across all 4 axes (`911/911` consts, `1122/1122` fns, `1328/1328` decisions, `0` magic).
- **Overall Rust Decisions**: `19.9%` Lean-guarded (`2,985/15,003`), `21.2%` verified (`3,187/15,003`).
- **Lean 4 Proof Suite**: **`9,435` theorems across `142` modules** (`+125` theorems, `0 sorry`, `0` custom axioms, `0` faithfulness violations).

## 2. Gate 5 Fail-Closed Boundary & Parity Tests

- `crates/leansonic-core/tests/spec_decode_cluster_ssot_1366.rs`: exhaustive differential parity and fail-closed boundary assertions for `Q4_DF2_META_SLOTS_1366_SSOT` (`slot >= 8`), `q4_verify_k_keep_valid_1366_ir` (`k_keep > draft_len`, `pos + k_keep > max_ctx`, overflow), `q4_mtp_ctx_admit_1366_ir`, `q4_verify_rope_pos_1366_ir`, `q4_verify_tree_row_of_1366_ir`, `q4_verify_tree_valid_1366_ir`, `df2_tau_regime_1366_ir`, `q4_spec_df2_k_mode_1366_ir`, `q4_suffix_disambig_take_1366_ir`, and `q38_mtp_qsa_use_sparse_1366_ir`.
- Production fail-closed unit guards: `Q4Df2CommitBatchScratch::checked_meta_slot_offset` (`qwen4_dflash2.rs`) and `Qwen4GpuEngine::checked_verify_k_keep_1366` (`qwen4_mtp.rs`).

## 3. Gate 4 Physical Blackwell Verification (`RTX PRO 5000 72GB`, `Qwen4-35B-A3B-NVFP4 + DFlash-2 + MTP`)

- **Workload**: 256-token structured JSON generation (`--effort none --max-tokens 256 --spec 7`, On-VRAM `40/40` layers, `PresetB-Q6Q8`, `max_ctx=4096`).
- **4-Way `0-ULP` Greedy Parity**: `Arm A (--spec 0) == Arm B (--spec 0) == Arm A (--spec 7) == Arm B (--spec 7)` (`SHA256 = 0601321b7bd8280b`, bit-exact across all 12 interleaved ABBA runs).
- **VRAM**: `22.18 / 71.12 GiB` → `22.18 / 71.12 GiB` (**`+0 B`**).
- **`N=6` Interleaved `A-B-B-A` Decode Throughput**:
  - Round 1: `A = [670.93, 671.55]`, `B = [665.77, 672.94]` tok/s
  - Round 2: `A = [672.98, 672.22]`, `B = [674.74, 671.31]` tok/s
  - Round 3: `A = [672.34, 671.97]`, `B = [665.02, 672.66]` tok/s
  - **Median**: Arm A **`672.10 tok/s` (`380.9 ms`)** → Arm B **`671.98 tok/s` (`381.0 ms`)** (**`-0.02%`**, zero regression).
