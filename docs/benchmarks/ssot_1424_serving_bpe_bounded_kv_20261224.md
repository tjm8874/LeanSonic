# Issue `#1424`: Self-SSOT % Audit #19 — CLI Serving, Batch Scheduler, Bounded-KV Merge & BPE Cluster (`2026-12-24`)

## 1. Summary & Formal Proofs (Gate 1)

- **New Lean 4 SSOT Module**: `spec/LeanSonic/Proofs/ServingBpeBoundedKvSsot1424.lean` — **`10,096` Lean 4 theorems across `153` modules (`0 sorry`, `0` custom axioms)**.
- **Constants Lifted (`18/31 → 31/31 = 100.0%` across the 4-file cluster)**:
  - `crates/leansonic-core/src/bounded_kv_merge.rs` (`7/7`): `BM_DEFAULT_SINKS_1424_SSOT` (`64`), `BM_DEFAULT_SUMMARY_1424_SSOT` (`1024`), `BM_DEFAULT_RECENT_1424_SSOT` (`512`), `BM_DEFAULT_HEADROOM_1424_SSOT` (`512`), `BM_PHYS_HEADROOM_1424_SSOT` (`16`), `BM_MAX_KV_ROW_BYTES_CHECK_1424_SSOT` (`8192`), `BM_DEFAULT_FRAME_CAP_1424_SSOT` (`2112`).
  - `crates/leansonic-cli/src/serve_batch.rs` (`3/3` + `SB_DEFAULT_SPEC_MAX_1424_SSOT`): `SB_MOE_EXPERTS_1424_SSOT` (`128.0`), `SB_MOE_TOPK_1424_SSOT` (`8.0`), `SB_BUSY_COPY_MIN_ROWS_1424_SSOT` (`2`).
  - `crates/leansonic-core/src/qwen_bpe.rs` (`3/3`): `BPE_PIECE_HASH_K_1424_SSOT`, `BPE_NODE_NONE_1424_SSOT`, `BPE_NODE_DEAD_1424_SSOT`.
- **`LowRustIR` Guards Emitted (`13` `pub const fn *_1424_ir`)**: Wired into `bounded_kv_merge.rs`, `serve_batch.rs`, `qwen_bpe.rs`, and `main.rs` (`write_utf8_prefix` incomplete trailing-byte boundary), compiling to zero-overhead inlined `const fn` instructions (`+0 B` VRAM, `0%` hot-path overhead).

## 2. AST Coverage Ratchet (`ci/measure_lean_coverage.py --ratchet`)

| Scope | Constants Verified | Functions Verified | Decisions Verified | Critical Domain |
| :--- | :--- | :--- | :--- | :--- |
| **Before (`main@5fd971a3`)** | `1,737 / 2,378` (`73.0%`, `641` unv) | `2,541 / 6,882` (`36.9%`, LOC `40.8%`) | `4,057 / 26,900` (`15.1%`) | `100.0%` (`0` unv / `0` magic) |
| **After (`#1424`)** | **`1,764 / 2,392` (`73.8%`, `628` unv, `-13`)** | **`2,560 / 6,895` (`37.1%`, LOC `40.8%`)** | **`4,076 / 26,909` (`15.2%`)** | **`100.0%` (`1103/1103` C, `1317/1317` F, `1471/1471` D)** |
| **Rust Only** | `1,705/1,976` → **`1,732/1,990` (`87.0%`)** | `2,528/5,195` → **`2,547/5,208` (`48.9%`)** | `4,042/15,805` → **`4,061/15,814` (`25.7%`)** | — |

## 3. Gate 3 & Gate 5 Verification
- `crates/leansonic-core/tests/ssot_audit19_1424.rs`: verifies all 13 SSOT constants, planted zero/overflow `BoundedMergeFrame` mutants, `serve_batch` `n*(1+extra) <= max_rows` & busy-copy threshold boundaries, `BpePieceCache` span/auto-disable bounds, and UTF-8 incomplete multi-byte trailing boundary hold-back (`0-ULP` exact).
