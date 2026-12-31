//! Issue `#1414` Gate 3 & Gate 5 Verification Suite:
//! - Static 2D Tile Ownership Disjointness (`cuTile Rust` adaptation)
//! - Deterministic Timing-Perturbation Race Probe & Minimal Counterexample Reduction (`RESOLVE`)
//! - Two-Layer Algebraic vs Round-Off Envelope Separation

use leansonic_core::generated_low_ir::{
    resolve_barrier_order_valid_1414_ir, resolve_error_within_envelope_1414_ir,
    tile_partition_2d_valid_1414_ir, tile_ranges_disjoint_1414_ir,
};
use leansonic_core::generated_spec::{
    RESOLVE_DEFAULT_SCHEDULE_SEEDS_1414_SSOT, RESOLVE_MIN_RACE_WARPS_1414_SSOT,
    TILE_PARTITION_MIN_SEEDS_1414_SSOT,
};
use leansonic_core::tile_partition::{
    reduce_minimal_counterexample, run_timing_perturbation_probe,
    verify_tile_ranges_mutually_disjoint, FusedKernelConfig, TileOwnershipError, TilePartition2D,
};

#[test]
fn cutile_static_2d_tile_ownership_disjoint_and_rejects_overlap_1414() {
    // 1. Valid 2D partition splits mutable buffer into strictly disjoint row-band owners
    let part = TilePartition2D::new(65, 32, 16, 8, 32).expect("valid 2D partition");
    assert_eq!(part.grid_r, 5);
    assert_eq!(part.grid_c, 4);
    let mut buf = vec![0u32; part.required_elems()];
    {
        let mut tiles = part
            .split_disjoint_row_tiles_mut(&mut buf)
            .expect("disjoint row tiles");
        assert_eq!(tiles.len(), 5);
        for (gr, tile) in tiles.iter_mut().enumerate() {
            for dr in 0..tile.h {
                let row = tile.row_mut(dr).expect("row in tile");
                for (c, slot) in row.iter_mut().enumerate() {
                    *slot = ((gr * 16 + dr) * 100 + c) as u32;
                }
            }
        }
    }
    // Verify zero cross-tile overwrite via TileView
    for gr in 0..part.grid_r {
        for gc in 0..part.grid_c {
            let v = part.view(&buf, gr, gc).expect("tile view");
            for dr in 0..v.h {
                for dc in 0..v.w {
                    let expected = ((v.r0 + dr) * 100 + (v.c0 + dc)) as u32;
                    assert_eq!(v.get(dr, dc), Some(expected));
                }
            }
        }
    }

    // 2. Fail-closed rejection of overlapping output tile ranges (Gate 5)
    assert!(verify_tile_ranges_mutually_disjoint(&[(0, 64), (64, 128), (128, 192)], 192).is_ok());
    assert_eq!(
        verify_tile_ranges_mutually_disjoint(&[(0, 65), (64, 128)], 128),
        Err(TileOwnershipError::OverlappingTiles { idx_a: 0, idx_b: 1 })
    );
    assert!(!tile_ranges_disjoint_1414_ir(10, 20, 19, 30));
    assert!(tile_ranges_disjoint_1414_ir(10, 20, 20, 30));
    assert!(!tile_partition_2d_valid_1414_ir(0, 32, 16, 8, 32));
    assert!(!tile_partition_2d_valid_1414_ir(64, 32, 16, 8, 16)); // stride < cols
    assert!(!tile_partition_2d_valid_1414_ir(u64::MAX, 32, 16, 8, 32)); // overflow
}

#[test]
fn resolve_timing_perturbation_detects_missing_barrier_and_reduces_counterexample_1414() {
    // Gate 3: Properly synchronized fused kernel passes >= 32 perturbed schedules with 0-ULP parity
    let valid_cfg = FusedKernelConfig {
        tile_m: 16,
        tile_n: 16,
        k_stages: 8,
        n_warps: 4,
        n_iters: 4,
        has_smem_barrier: true,
    };
    let out = run_timing_perturbation_probe(valid_cfg, RESOLVE_DEFAULT_SCHEDULE_SEEDS_1414_SSOT)
        .expect("properly synchronized kernel must pass all 32 perturbed schedules");
    assert_eq!(out.len(), 256);

    // Gate 5 (Red -> Green): Planted missing shared-memory barrier mutant is reliably detected
    let mutant_cfg = FusedKernelConfig {
        tile_m: 64,
        tile_n: 64,
        k_stages: 16,
        n_warps: 8,
        n_iters: 8,
        has_smem_barrier: false,
    };
    let race = run_timing_perturbation_probe(mutant_cfg, TILE_PARTITION_MIN_SEEDS_1414_SSOT)
        .expect_err("missing barrier mutant MUST fail timing perturbation");
    let fail = race.expect("must fail with PerturbationFailure, not config error");
    assert!(!resolve_barrier_order_valid_1414_ir(
        fail.writer_epoch,
        fail.barrier_epoch,
        fail.reader_epoch
    ));

    // Automatic minimal counterexample reduction converges to (1, 1, 1, 2, 1)
    let reduced = reduce_minimal_counterexample(mutant_cfg, TILE_PARTITION_MIN_SEEDS_1414_SSOT)
        .expect("reducer must produce minimal counterexample");
    assert_eq!(reduced.minimal.tile_m, 1);
    assert_eq!(reduced.minimal.tile_n, 1);
    assert_eq!(reduced.minimal.k_stages, 1);
    assert_eq!(reduced.minimal.n_warps, RESOLVE_MIN_RACE_WARPS_1414_SSOT);
    assert_eq!(reduced.minimal.n_iters, 1);
    assert!(reduced.probe_steps <= 32);

    // Restoring the barrier on the minimal counterexample passes all 32 perturbed schedules (Green!)
    let mut repaired = reduced.minimal;
    repaired.has_smem_barrier = true;
    run_timing_perturbation_probe(repaired, RESOLVE_DEFAULT_SCHEDULE_SEEDS_1414_SSOT)
        .expect("restored barrier must pass all 32 perturbed schedules");

    // Seed-count gate rejects insufficient schedules (< 16) fail-closed
    assert_eq!(
        run_timing_perturbation_probe(valid_cfg, TILE_PARTITION_MIN_SEEDS_1414_SSOT - 1),
        Err(Err(TileOwnershipError::InsufficientScheduleSeeds(15)))
    );

    // Layer B error envelope predicate checks
    assert!(resolve_error_within_envelope_1414_ir(0, 0));
    assert!(!resolve_error_within_envelope_1414_ir(1, 0));
    assert!(resolve_error_within_envelope_1414_ir(2, 2));
}
