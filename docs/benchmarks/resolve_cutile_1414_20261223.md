# `#1414` Receipt: Timing-Perturbation Race Detection / Minimal Reduction (`RESOLVE`) & Static Tile Ownership Disjointness SSOT (`cuTile Rust`)

- **Date**: `2026-12-23`
- **Issue**: `#1414`
- **Hardware (Gate 4 ABBA)**: `NVIDIA RTX PRO 5000 Blackwell (72 GB, sm_120)`
- **Clean-Room References**:
  - **RESOLVE** (`arXiv:2610.05683`, Ashkan Vedadi Gargary et al., Oct 2026, CC BY 4.0) — Timing-perturbation testing, minimal counterexample reduction, and two-layer algebraic-vs-rounding separation.
  - **`cuTile Rust` (`cutile-rs`)** (`arXiv:2606.15991`, Jun 2026, Apache-2.0) — Ownership-based static multi-dimensional tile partition exclusivity.

---

## 1. Gate 1 (Formal — Lean 4 SSOT)

- Module: `spec/LeanSonic/Proofs/TilePartitionResolve1414.lean` (`CommonSpec`, imports only `LeanSonic.Core.LowRustIR`).
- Verified totals: **`9,952` Lean 4 theorems across `147` modules** (`0 sorry`, `0` custom axioms, `0 implemented_by`/`extern`/`unsafe`/`opaque`, `276` locked statements+closures).
- Exported SSOT artifacts (`lake exe leansonic-gen`):
  - `6` constants (`TILE_PARTITION_MIN_SEEDS_1414_SSOT = 16`, `TILE_PARTITION_MAX_DIMS_1414_SSOT = 4`, `RESOLVE_REDUCE_MAX_STEPS_1414_SSOT = 64`, `RESOLVE_MIN_RACE_WARPS_1414_SSOT = 2`, `RESOLVE_MAX_ULP_TIGHT_1414_SSOT = 0`, `RESOLVE_DEFAULT_SCHEDULE_SEEDS_1414_SSOT = 32`).
  - `8` `LowRustIR` functions (`tile_partition_2d_valid_1414_ir`, `tile_partition_grid_dim_1414_ir`, `tile_ranges_disjoint_1414_ir`, `tile_2d_linear_in_bounds_1414_ir`, `resolve_error_within_envelope_1414_ir`, `resolve_barrier_order_valid_1414_ir`, `resolve_seed_count_sufficient_1414_ir`, `resolve_step_in_budget_1414_ir`).
- Key constructive proofs:
  - `tile_ranges_disjoint_exclusive_1414` & `tile_partition_2d_disjoint_and_covering_1414` (every `(r, c)` is covered by a unique tile, distinct tiles map to strictly distinct linear addresses, and `rows * strideR <= u64MaxNat`).
  - `resolve_layer_a_tiled_dot_equiv_1414`, `resolve_layer_a_fused_affine_equiv_1414`, `resolve_layer_a_warp_perm_invariant_1414`, and `resolve_layer_b_error_separation_1414` (exact separation of Layer A integer/algebraic fusion equivalence from Layer B rounding error envelopes).
  - `ir_tile_ranges_disjoint_exact_1414`, `ir_tile_partition_2d_valid_exact_1414`, and `resolve_missing_barrier_race_witness_1414`.

---

## 2. Gate 2 (Static, Clippy & Lean SSOT Coverage)

- `cargo clippy --workspace --tests -- -D warnings`: **PASS** (`0` warnings).
- `python3 ci/measure_lean_coverage.py --config ci/lean_coverage.toml`: **`status=PASS`**, Critical Domain **`100.0%` constants / `100.0%` functions / `100.0%` decisions (`0` unverified magic)**.

---

## 3. Gate 3 & Gate 5 (Differential 0-ULP, Timing-Perturbation Red→Green, & Static Tile Rejection)

- Suite: `cargo test -p leansonic-core --test resolve_cutile_gate_1414` (`2/2` PASS):
  1. `cutile_static_2d_tile_ownership_disjoint_and_rejects_overlap_1414`:
     - Non-overlapping 2D tile partitions (`TilePartition2D` -> `TileMut<'a, T>` / `TileView<'a, T>`) verify full coverage & disjoint writes; overlapping tile ranges and invalid strides/zero dims fail closed via Lean SSOT predicates.
  2. `resolve_timing_perturbation_detects_missing_barrier_and_reduces_counterexample_1414`:
     - Under `32 >= 16` deterministic warp-schedule perturbation seeds, synchronized fused kernels match reference at **`0-ULP`** (`max_ulp = 0`, `C=1 == C=N`).
     - **Real Red→Green mutant**: Removing a single shared-memory barrier (`has_smem_barrier = false`) is deterministically caught under timing perturbation (`barrier_epoch < writer_epoch` / `reader_epoch < barrier_epoch`), and `reduce_minimal_counterexample` binary-shrinks a large failing config (`tile_m=64, tile_n=64, k_stages=8, n_warps=8, iters=16`) to the minimal reproducing kernel `(tile_m=1, tile_n=1, k_stages=1, n_warps=2, iters=1)` within `<= 64` steps. Restoring the barrier passes all `32` seeds at `0-ULP`.

---

## 4. Gate 4 (ABBA Non-Regression — Physical Blackwell Hot Path)

- Production integration: `crates/leansonic-core/src/nemochonk_gpu/mod.rs` (`launch_dsa_indexer_single_impl`) validates the `16x4` DSA Pass-1 CTA output score tile layout via `TilePartition2D::new(1, seq_len, 1, 256, self.max_ctx)` and derives `grid_x = tile_part.grid_c`.
- Benchmark command (`N=6` interleaved ABBA pairs, `64` launches/sample, `+0 B` VRAM):
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    cargo test -p leansonic-core --release --lib gpu_1414_cutile_static_partition_abba -- --ignored --nocapture
  ```
- **Results (`RTX PRO 5000 Blackwell`)**:

| Sequence Length (`S`) | Raw `grid_x` Median (`µs`) | `TilePartition2D` Median (`µs`) | Delta | `0-ULP` Bit-Exact | Extra VRAM |
| ---: | ---: | ---: | ---: | :---: | ---: |
| `4,096` | `6.35` | `6.31` | `-0.54%` | PASS | `+0 B` |
| `32,768` | `7.06` | `7.06` | `-0.07%` | PASS | `+0 B` |
| `65,536` | `9.16` | `9.16` | `-0.03%` | PASS | `+0 B` |
| `131,072` | `14.20` | `14.21` | `+0.04%` | PASS | `+0 B` |

Zero statistically significant regression across all tested context lengths (`-0.54% .. +0.04%`), `0-ULP` bit-exact output parity, and `+0 B` VRAM overhead.
