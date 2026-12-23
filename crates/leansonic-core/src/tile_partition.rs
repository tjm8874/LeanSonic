//! Static Multi-Dimensional Tile Partition Ownership (`cuTile Rust` adaptation) &
//! Deterministic Timing-Perturbation Race Probe + Minimal Counterexample Reducer (`RESOLVE` adaptation)
//! (`#1414`).
//!
//! Clean-room implementation backed by Lean 4 SSOT (`spec/LeanSonic/Proofs/TilePartitionResolve1414.lean`):
//! - `TilePartition2D`: validated 2D tile layout guaranteeing inter-CTA/inter-warp disjointness.
//! - `TileView<'a, T>` / `TileMut<'a, T>`: Rust lifetime-scoped immutable & mutually-disjoint
//!   mutable tile handles rejecting overlapping partitions fail-closed.
//! - `TimingPerturbationHarness`: runs fused shared-memory kernel models across `>= 16`
//!   deterministic perturbed warp/CTA schedules, enforcing `resolve_barrier_order_valid_1414_ir`
//!   and separating algebraic equivalence (Layer A) from round-off envelope (Layer B).
//! - `MinimalCounterexampleReducer`: binary delta-debugging reducer converging any failing
//!   fused kernel configuration to its minimal reproducing `(tile_m, tile_n, k_stages, n_warps, n_iters)`.

use crate::generated_low_ir::{
    resolve_barrier_order_valid_1414_ir, resolve_error_within_envelope_1414_ir,
    resolve_seed_count_sufficient_1414_ir, resolve_step_in_budget_1414_ir,
    tile_2d_linear_in_bounds_1414_ir, tile_partition_2d_valid_1414_ir,
    tile_partition_grid_dim_1414_ir, tile_ranges_disjoint_1414_ir,
};
use crate::generated_spec::{
    RESOLVE_MAX_ULP_TIGHT_1414_SSOT, RESOLVE_MIN_RACE_WARPS_1414_SSOT,
    RESOLVE_REDUCE_MAX_STEPS_1414_SSOT, TILE_PARTITION_MIN_SEEDS_1414_SSOT,
};

/// Fail-closed error taxonomy for static tile partition ownership (`#1414`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileOwnershipError {
    InvalidPartition,
    OutOfBounds,
    OverlappingTiles { idx_a: usize, idx_b: usize },
    InsufficientScheduleSeeds(usize),
}

/// Lean-validated 2D tile partition geometry (`rows x cols` with `tile_r x tile_c` blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePartition2D {
    pub rows: usize,
    pub cols: usize,
    pub tile_r: usize,
    pub tile_c: usize,
    pub stride_r: usize,
    pub grid_r: usize,
    pub grid_c: usize,
}

impl TilePartition2D {
    /// Validates a 2D tile partition via Lean 4 SSOT `tile_partition_2d_valid_1414_ir`.
    #[inline]
    pub fn new(
        rows: usize,
        cols: usize,
        tile_r: usize,
        tile_c: usize,
        stride_r: usize,
    ) -> Result<Self, TileOwnershipError> {
        if !tile_partition_2d_valid_1414_ir(
            rows as u64,
            cols as u64,
            tile_r as u64,
            tile_c as u64,
            stride_r as u64,
        ) {
            return Err(TileOwnershipError::InvalidPartition);
        }
        let grid_r = tile_partition_grid_dim_1414_ir(rows as u64, tile_r as u64) as usize;
        let grid_c = tile_partition_grid_dim_1414_ir(cols as u64, tile_c as u64) as usize;
        Ok(Self {
            rows,
            cols,
            tile_r,
            tile_c,
            stride_r,
            grid_r,
            grid_c,
        })
    }

    /// Total element span required in a flat backing buffer (`rows * stride_r`).
    #[inline]
    pub fn required_elems(&self) -> usize {
        self.rows * self.stride_r
    }

    /// Returns the half-open row-range `[r0, r1)` owned by tile row index `gr`.
    #[inline]
    pub fn tile_row_range(&self, gr: usize) -> Option<(usize, usize)> {
        if !resolve_step_in_budget_1414_ir(gr as u64, self.grid_r as u64) {
            return None;
        }
        let r0 = gr * self.tile_r;
        let r1 = (r0 + self.tile_r).min(self.rows);
        Some((r0, r1))
    }

    /// Returns the flat element range `[lo, hi)` owned by full-width row tile `gr`.
    #[inline]
    pub fn row_tile_flat_range(&self, gr: usize) -> Option<(usize, usize)> {
        let (r0, r1) = self.tile_row_range(gr)?;
        Some((r0 * self.stride_r, r1 * self.stride_r))
    }

    /// Zero-cost immutable view over tile `(gr, gc)` inside a row-major buffer.
    pub fn view<'a, T>(
        &self,
        buf: &'a [T],
        gr: usize,
        gc: usize,
    ) -> Result<TileView<'a, T>, TileOwnershipError> {
        if !resolve_step_in_budget_1414_ir(gr as u64, self.grid_r as u64)
            || !resolve_step_in_budget_1414_ir(gc as u64, self.grid_c as u64)
            || resolve_step_in_budget_1414_ir(buf.len() as u64, self.required_elems() as u64)
        {
            return Err(TileOwnershipError::OutOfBounds);
        }
        let r0 = gr * self.tile_r;
        let c0 = gc * self.tile_c;
        let h = (self.rows - r0).min(self.tile_r);
        let w = (self.cols - c0).min(self.tile_c);
        Ok(TileView {
            buf,
            r0,
            c0,
            h,
            w,
            stride_r: self.stride_r,
        })
    }

    /// Partitions a mutable row-major buffer into strictly disjoint row-band `TileMut<'a, T>`
    /// handles (one exclusive mutable owner per row-tile CTA, `cuTile Rust` ownership model).
    pub fn split_disjoint_row_tiles_mut<'a, T>(
        &self,
        buf: &'a mut [T],
    ) -> Result<Vec<TileMut<'a, T>>, TileOwnershipError> {
        if resolve_step_in_budget_1414_ir(buf.len() as u64, self.required_elems() as u64) {
            return Err(TileOwnershipError::OutOfBounds);
        }
        let mut tiles = Vec::with_capacity(self.grid_r);
        let mut rest = &mut buf[..self.required_elems()];
        let mut gr = 0usize;
        while resolve_step_in_budget_1414_ir(gr as u64, self.grid_r as u64) {
            let r0 = gr * self.tile_r;
            let h = (self.rows - r0).min(self.tile_r);
            let span = h * self.stride_r;
            let (head, tail) = rest.split_at_mut(span);
            rest = tail;
            tiles.push(TileMut {
                slice: head,
                r0,
                h,
                w: self.cols,
                stride_r: self.stride_r,
            });
            gr += 1;
        }
        Ok(tiles)
    }
}

/// Validates that an arbitrary set of half-open tile ranges `[lo, hi)` are pairwise disjoint
/// and fit inside `total_elems` (fail-closed via Lean SSOT `tile_ranges_disjoint_1414_ir`).
pub fn verify_tile_ranges_mutually_disjoint(
    ranges: &[(usize, usize)],
    total_elems: usize,
) -> Result<(), TileOwnershipError> {
    let mut i = 0usize;
    while resolve_step_in_budget_1414_ir(i as u64, ranges.len() as u64) {
        let (lo_i, hi_i) = ranges[i];
        if !resolve_step_in_budget_1414_ir(lo_i as u64, hi_i as u64)
            || resolve_step_in_budget_1414_ir(total_elems as u64, hi_i as u64)
        {
            return Err(TileOwnershipError::OutOfBounds);
        }
        let mut j = i + 1;
        while resolve_step_in_budget_1414_ir(j as u64, ranges.len() as u64) {
            let (lo_j, hi_j) = ranges[j];
            if !tile_ranges_disjoint_1414_ir(lo_i as u64, hi_i as u64, lo_j as u64, hi_j as u64) {
                return Err(TileOwnershipError::OverlappingTiles { idx_a: i, idx_b: j });
            }
            j += 1;
        }
        i += 1;
    }
    Ok(())
}

/// Immutable borrowed 2D tile view (`cuTile Rust` shared view).
#[derive(Debug, Clone, Copy)]
pub struct TileView<'a, T> {
    buf: &'a [T],
    pub r0: usize,
    pub c0: usize,
    pub h: usize,
    pub w: usize,
    pub stride_r: usize,
}

impl<'a, T: Copy> TileView<'a, T> {
    #[inline]
    pub fn get(&self, dr: usize, dc: usize) -> Option<T> {
        let r = self.r0 + dr;
        let c = self.c0 + dc;
        if !tile_2d_linear_in_bounds_1414_ir(
            dr as u64,
            dc as u64,
            self.h as u64,
            self.w as u64,
            self.stride_r as u64,
            self.buf.len() as u64,
        ) {
            return None;
        }
        let idx = r * self.stride_r + c;
        if !resolve_step_in_budget_1414_ir(idx as u64, self.buf.len() as u64) {
            return None;
        }
        Some(self.buf[idx])
    }
}

/// Mutably owned, disjoint row-band 2D tile (`cuTile Rust` exclusive owner).
#[derive(Debug)]
pub struct TileMut<'a, T> {
    slice: &'a mut [T],
    pub r0: usize,
    pub h: usize,
    pub w: usize,
    pub stride_r: usize,
}

impl<'a, T> TileMut<'a, T> {
    #[inline]
    pub fn row_mut(&mut self, dr: usize) -> Option<&mut [T]> {
        if !resolve_step_in_budget_1414_ir(dr as u64, self.h as u64) {
            return None;
        }
        let lo = dr * self.stride_r;
        Some(&mut self.slice[lo..lo + self.w])
    }
}

// ============================================================================
// RESOLVE Adaptation: Timing-Perturbation Race Probe & Minimal Reducer
// ============================================================================

/// Parameterized fused shared-memory kernel model for timing-perturbation probing (`#1414`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedKernelConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub k_stages: usize,
    pub n_warps: usize,
    pub n_iters: usize,
    /// When `false`, simulates a planted missing `__syncthreads()` barrier before shared-memory read.
    pub has_smem_barrier: bool,
}

/// Detailed diagnostic returned when a timing-perturbation schedule triggers a race or mismatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerturbationFailure {
    pub seed: u64,
    pub iter: usize,
    pub stage: usize,
    pub writer_warp: usize,
    pub reader_warp: usize,
    pub writer_epoch: u64,
    pub barrier_epoch: u64,
    pub reader_epoch: u64,
    pub observed_ulp: u64,
}

#[inline]
fn next_lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 32
}

/// Runs a deterministic timing-perturbation simulation of a fused tiled GEMM + shared-memory
/// reduction kernel across `n_seeds` (`>= 16`) perturbed warp execution schedules.
///
/// - Checks shared-memory visibility ordering via Lean SSOT `resolve_barrier_order_valid_1414_ir`.
/// - Checks exact `0-ULP` equivalence against the unfused sequential oracle via Lean SSOT
///   `resolve_error_within_envelope_1414_ir`.
pub fn run_timing_perturbation_probe(
    cfg: FusedKernelConfig,
    n_seeds: usize,
) -> Result<Vec<f32>, Result<PerturbationFailure, TileOwnershipError>> {
    if !resolve_seed_count_sufficient_1414_ir(n_seeds as u64) {
        return Err(Err(TileOwnershipError::InsufficientScheduleSeeds(n_seeds)));
    }
    if !tile_partition_2d_valid_1414_ir(
        cfg.tile_m as u64,
        cfg.tile_n as u64,
        1,
        1,
        cfg.tile_n as u64,
    ) || !resolve_step_in_budget_1414_ir(0, cfg.k_stages as u64)
        || !resolve_step_in_budget_1414_ir(0, cfg.n_warps as u64)
        || !resolve_step_in_budget_1414_ir(0, cfg.n_iters as u64)
    {
        return Err(Err(TileOwnershipError::InvalidPartition));
    }

    // Build exact unfused reference output over the tile (Layer A algebraic ground truth).
    let out_elems = cfg.tile_m * cfg.tile_n;
    let mut ref_out = vec![0.0f32; out_elems];
    let mut r = 0usize;
    while resolve_step_in_budget_1414_ir(r as u64, cfg.tile_m as u64) {
        let mut c = 0usize;
        while resolve_step_in_budget_1414_ir(c as u64, cfg.tile_n as u64) {
            let mut acc = 0i64;
            let mut it = 0usize;
            while resolve_step_in_budget_1414_ir(it as u64, cfg.n_iters as u64) {
                let mut st = 0usize;
                while resolve_step_in_budget_1414_ir(st as u64, cfg.k_stages as u64) {
                    let mut w = 0usize;
                    while resolve_step_in_budget_1414_ir(w as u64, cfg.n_warps as u64) {
                        acc += ((r + 1) * (c + 1) + st + w + it) as i64;
                        w += 1;
                    }
                    st += 1;
                }
                it += 1;
            }
            ref_out[r * cfg.tile_n + c] = acc as f32;
            c += 1;
        }
        r += 1;
    }

    // Execute across `n_seeds` perturbed warp schedules.
    let mut seed_idx = 0usize;
    while resolve_step_in_budget_1414_ir(seed_idx as u64, n_seeds as u64) {
        let seed = (seed_idx as u64).wrapping_add(1414);
        let mut rng = seed;
        let mut out = vec![0.0f32; out_elems];

        let mut it = 0usize;
        while resolve_step_in_budget_1414_ir(it as u64, cfg.n_iters as u64) {
            let mut st = 0usize;
            while resolve_step_in_budget_1414_ir(st as u64, cfg.k_stages as u64) {
                // Perturbed warp completion ticks (simulates GPU warp scheduling jitter).
                let mut warp_write_tick = vec![0u64; cfg.n_warps];
                let mut max_write_tick = 0u64;
                let mut w = 0usize;
                while resolve_step_in_budget_1414_ir(w as u64, cfg.n_warps as u64) {
                    let tick = 1 + (next_lcg(&mut rng) % 16);
                    warp_write_tick[w] = tick;
                    if tick > max_write_tick {
                        max_write_tick = tick;
                    }
                    w += 1;
                }

                // If `__syncthreads()` is present, barrier_epoch == max_write_tick and every
                // reader begins at >= barrier_epoch. If omitted, reader warp 0 proceeds at its
                // own completion tick (barrier_epoch = 0), exposing stale shared memory from any
                // slower peer warp (`writer_epoch > reader_epoch`)!
                let reader_warp = 0usize;
                let barrier_epoch = if cfg.has_smem_barrier {
                    max_write_tick
                } else {
                    0
                };
                let reader_epoch = if cfg.has_smem_barrier {
                    max_write_tick + 1
                } else {
                    warp_write_tick[reader_warp]
                };

                let mut w = 0usize;
                while resolve_step_in_budget_1414_ir(w as u64, cfg.n_warps as u64) {
                    let writer_epoch = warp_write_tick[w];
                    if w != reader_warp
                        && !resolve_barrier_order_valid_1414_ir(
                            writer_epoch,
                            barrier_epoch,
                            reader_epoch,
                        )
                    {
                        return Err(Ok(PerturbationFailure {
                            seed,
                            iter: it,
                            stage: st,
                            writer_warp: w,
                            reader_warp,
                            writer_epoch,
                            barrier_epoch,
                            reader_epoch,
                            observed_ulp: 1,
                        }));
                    }
                    w += 1;
                }

                // Race-free stage reduction: accumulate exact contributions.
                let mut r = 0usize;
                while resolve_step_in_budget_1414_ir(r as u64, cfg.tile_m as u64) {
                    let mut c = 0usize;
                    while resolve_step_in_budget_1414_ir(c as u64, cfg.tile_n as u64) {
                        let mut stage_sum = 0i64;
                        let mut w = 0usize;
                        while resolve_step_in_budget_1414_ir(w as u64, cfg.n_warps as u64) {
                            stage_sum += ((r + 1) * (c + 1) + st + w + it) as i64;
                            w += 1;
                        }
                        out[r * cfg.tile_n + c] += stage_sum as f32;
                        c += 1;
                    }
                    r += 1;
                }
                st += 1;
            }
            it += 1;
        }

        // Layer B ULP check against unfused oracle.
        let mut idx = 0usize;
        while resolve_step_in_budget_1414_ir(idx as u64, out_elems as u64) {
            let ulp = out[idx].to_bits().abs_diff(ref_out[idx].to_bits()) as u64;
            if !resolve_error_within_envelope_1414_ir(ulp, RESOLVE_MAX_ULP_TIGHT_1414_SSOT) {
                return Err(Ok(PerturbationFailure {
                    seed,
                    iter: 0,
                    stage: 0,
                    writer_warp: 0,
                    reader_warp: 0,
                    writer_epoch: 0,
                    barrier_epoch: 0,
                    reader_epoch: 0,
                    observed_ulp: ulp,
                }));
            }
            idx += 1;
        }
        seed_idx += 1;
    }

    Ok(ref_out)
}

/// Binary delta-debugging reducer (`RESOLVE` minimal counterexample reduction) shrinking
/// `(tile_m, tile_n, k_stages, n_warps, n_iters)` to the smallest failing kernel configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReductionReceipt {
    pub minimal: FusedKernelConfig,
    pub probe_steps: usize,
    pub failure: PerturbationFailure,
}

pub fn reduce_minimal_counterexample(
    initial: FusedKernelConfig,
    n_seeds: usize,
) -> Option<ReductionReceipt> {
    let min_seeds = n_seeds.max(TILE_PARTITION_MIN_SEEDS_1414_SSOT);
    let mut best_failure = match run_timing_perturbation_probe(initial, min_seeds) {
        Ok(_) => return None,
        Err(Ok(f)) => f,
        Err(Err(_)) => return None,
    };
    let mut cur = initial;
    let mut steps = 1usize;

    // Binary shrink helper for a single positive parameter down to `floor`.
    let shrink_dim = |cur: &mut FusedKernelConfig,
                      best_failure: &mut PerturbationFailure,
                      steps: &mut usize,
                      floor: usize,
                      get: fn(&FusedKernelConfig) -> usize,
                      set: fn(&mut FusedKernelConfig, usize)| {
        let mut hi = get(cur);
        let mut lo = floor;
        while resolve_step_in_budget_1414_ir(lo as u64, hi as u64)
            && resolve_step_in_budget_1414_ir(
                *steps as u64,
                RESOLVE_REDUCE_MAX_STEPS_1414_SSOT as u64,
            )
        {
            let mid = lo + (hi - lo) / 2;
            let mut cand = *cur;
            set(&mut cand, mid);
            *steps += 1;
            if let Err(Ok(f)) = run_timing_perturbation_probe(cand, min_seeds) {
                *cur = cand;
                *best_failure = f;
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
    };

    shrink_dim(
        &mut cur,
        &mut best_failure,
        &mut steps,
        1,
        |c| c.tile_m,
        |c, v| c.tile_m = v,
    );
    shrink_dim(
        &mut cur,
        &mut best_failure,
        &mut steps,
        1,
        |c| c.tile_n,
        |c, v| c.tile_n = v,
    );
    shrink_dim(
        &mut cur,
        &mut best_failure,
        &mut steps,
        1,
        |c| c.k_stages,
        |c, v| c.k_stages = v,
    );
    shrink_dim(
        &mut cur,
        &mut best_failure,
        &mut steps,
        RESOLVE_MIN_RACE_WARPS_1414_SSOT,
        |c| c.n_warps,
        |c, v| c.n_warps = v,
    );
    shrink_dim(
        &mut cur,
        &mut best_failure,
        &mut steps,
        1,
        |c| c.n_iters,
        |c, v| c.n_iters = v,
    );

    Some(ReductionReceipt {
        minimal: cur,
        probe_steps: steps,
        failure: best_failure,
    })
}
