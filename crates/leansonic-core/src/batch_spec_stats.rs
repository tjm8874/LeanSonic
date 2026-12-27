#![allow(unused_imports)]
//! Dory2.0-4B Batch C Deep Blackwell GPU Optimizations (`#1478`, `#1480`, `#1484`).
//!
//! All state, CUDA Graph caches, and methods live here so `dory2_gpu/mod.rs` remains
//! strictly within the 150 KiB modularity ceiling (`+0 B` extra resident GPU VRAM):
//! 1. **Issue `#1478`**: Full-accept `B=2` fused draft catchup + next step-0 draft
//!    (`38` draft layers read once instead of twice; split rollback `emit_count` vs `emit_count-1`).
//! 2. **Issue `#1484`**: Direct sparse Q8_0 DP4A LM head + 1,024-CTA even/odd bitmask argmax
//!    (skips forbidden vocab weights; reuses pre-allocated `1,024`-element `argmax_vals`/`argmax_ids`).
//! 3. **Issue `#1480`**: Grammar-proposed multi-token batch (`g = 2..6`, `B <= 7`) + per-row
//!    masked Target verify (reuses unused Row `7` of `logits_buf` for `<= 7 × 16 KiB` masks).

use crate::prefix_park_tiered::Dory2KvMode;

use core::ffi::c_void;
use std::cell::Cell;
use std::collections::HashMap;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CapturedGraphExec};
use crate::generated_low_ir::{
    dory2_ctx_pos_in_bounds_1465_ir, dory2_grammar_batch_eligible_1480_ir,
    dory2_named_tool_batch_eligible_1514_ir, dory2_named_tool_batch_len_1514_ir,
    dory2_sparse_batch_lmhead_eligible_1508_ir, dory2_sparse_lmhead_eligible_1484_ir,
    dory2_spec_bcap_1490_ir, dory2_spec_bcap_no_tier_1490_ir, dory2_tok_is_stop_1465_ir,
    dory2_valid_num_loops_1423_ir,
};
use crate::generated_spec::{
    DORY2_ALLOW_MASK_WORDS_1454_SSOT, DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT,
    DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT, DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT,
    DORY2_GRAMMAR_BATCH_MAX_DRAFT_1480_SSOT, DORY2_HIDDEN_1423_SSOT,
    DORY2_MASK_ROW1_BYTE_OFFSET_1454_SSOT, DORY2_MAX_LOOPS_1423_SSOT,
    DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT, DORY2_TOTAL_GDP_SLOTS_1423_SSOT, DORY2_VOCAB_1423_SSOT,
};
use crate::grammar::{AllowBitset, CompiledGrammar};

/// Speculative decode telemetry counters (`loop_draft` + `Suffix` + `#1473` + `#1490`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Dory2SpecStats {
    pub verify_rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub total_emitted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
    pub save_hist_ms: f64,
    pub suffix_rounds: usize,
    pub suffix_accepted: usize,
    pub gamma_sum: usize,
    pub accept_hist: [usize; 8],
    pub forbid_reselects: usize,
    pub forbid_d2h_bytes: u64,
    pub boundary_solo_steps: usize,
    pub rollback_count: usize,
    pub catchup_count: usize,
    pub width_hist: [usize; 8],
    /// Issue `#1518`: Number of `g=7` Suffix verify rounds routed into idle `wy_gdp_ws`.
    pub wy_hist_rounds_1518: usize,
    /// Issue `#1519`: Cumulative host CPU time (ms) spent in Suffix index build/push/query/drop.
    pub suffix_cpu_ms: f64,
    /// Issue `#1519`: Number of 2-slice reverse top-16 Suffix queries executed (0-alloc path).
    pub short_suffix_queries_1519: usize,
}

/// Graph caches & feature toggles for Batch C (`#1478`, `#1480`, `#1484`), `#1490`/`#1491`, and `#1497`.
pub struct Dory2BatchCState {
    pub fused_catchup_enabled: bool,
    pub sparse_lmhead_enabled: bool,
    pub grammar_batch_enabled: bool,
    /// Issue `#1508`: Union-masked batched Q8_0 DP4A LM-head projection for `#1480` grammar windows.
    pub sparse_batch_lmhead_enabled_1508: bool,
    /// Issue `#1518`: Route `g=7` Suffix verify history into idle `wy_gdp_ws` to preserve Row-6 fork.
    pub wy_hist_1518_enabled: bool,
    /// Issue `#1519`: 2-slice reverse top-16 Suffix scan for `P > 16,384` & `max_tokens 4..8`.
    pub short_suffix_1519_enabled: bool,
    /// Issue `#1514`: NamedFunction forced-prefix batch verification (`0` = Solo A, `1` = GrammarBatch B, `2` = Shifted Single-Row Q8 C [default]).
    pub named_tool_batch_mode_1514: u8,
    pub named_tool_batch_rounds_1514: u64,
    pub named_tool_batch_tokens_1514: u64,
    /// Issue `#1490`: `0 = legacy A`, `1 = B (rem+ctx only)`, `2 = C (rem+ctx+tier, default ON)`.
    pub spec_width_clamp_mode_1490: u8,
    /// Issue `#1497`: `0 = full A`, `1 = skip Layer-51 MLP B`, `2 = stop after Layer-50 GDP state C (default ON)`.
    pub state_only_tail_mode_1497: u8,
    /// Verified at model load: `layers.len() == 52 && layer[50] is Gdp && layer[51] is Mlp`.
    pub tail_is_gdp_mlp_1497: bool,
    pub skipped_gdp50_oproj_calls_1497: Cell<u64>,
    pub skipped_mlp51_calls_1497: Cell<u64>,
    pub prefill_target_layer_calls: u64,
    pub prefill_draft_layer_calls: u64,
    pub fused_catchup_rounds: u64,
    pub sparse_lmhead_steps: u64,
    pub grammar_batch_rounds: u64,
    pub grammar_batch_accepted: u64,
    pub fused_spec_round_graphs:
        HashMap<(usize, usize, Dory2KvMode, usize, u8, usize), CapturedGraphExec>,
    pub split_rollback_graphs: HashMap<(usize, usize, usize), CapturedGraphExec>,
    pub sparse_masked_solo_graphs: HashMap<(usize, Dory2KvMode, u8), CapturedGraphExec>,
    pub grammar_batch_verify_graphs:
        HashMap<(usize, Dory2KvMode, usize, u8, bool), CapturedGraphExec>,
    pub named_tool_batch_graphs_1514: HashMap<(usize, Dory2KvMode, usize, u8), CapturedGraphExec>,
    pub target_only_rollback_graphs: HashMap<(usize, usize), CapturedGraphExec>,
}

impl Dory2BatchCState {
    pub fn new(tail_is_gdp_mlp_1497: bool) -> Self {
        Self {
            fused_catchup_enabled: true,
            sparse_lmhead_enabled: true,
            grammar_batch_enabled: true,
            sparse_batch_lmhead_enabled_1508: true,
            wy_hist_1518_enabled: true,
            short_suffix_1519_enabled: true,
            // Issue `#1514` Keep-or-Revert: Arm B (`#1480` reuse) cuts forced span by -72.6%..-75.5%
            // (12/12 on PRO 5000 & PRO 4500); Arm C adds only -0.10% (< 5% threshold), so default = Arm B (1).
            named_tool_batch_mode_1514: 1,
            named_tool_batch_rounds_1514: 0,
            named_tool_batch_tokens_1514: 0,
            spec_width_clamp_mode_1490: 2,
            state_only_tail_mode_1497: 2,
            tail_is_gdp_mlp_1497,
            skipped_gdp50_oproj_calls_1497: Cell::new(0),
            skipped_mlp51_calls_1497: Cell::new(0),
            prefill_target_layer_calls: 0,
            prefill_draft_layer_calls: 0,
            fused_catchup_rounds: 0,
            sparse_lmhead_steps: 0,
            grammar_batch_rounds: 0,
            grammar_batch_accepted: 0,
            fused_spec_round_graphs: HashMap::new(),
            split_rollback_graphs: HashMap::new(),
            sparse_masked_solo_graphs: HashMap::new(),
            grammar_batch_verify_graphs: HashMap::new(),
            named_tool_batch_graphs_1514: HashMap::new(),
            target_only_rollback_graphs: HashMap::new(),
        }
    }

    #[inline]
    pub fn on_skip_gdp50_oproj_1497(&self) {
        self.skipped_gdp50_oproj_calls_1497
            .set(self.skipped_gdp50_oproj_calls_1497.get() + 1);
    }

    #[inline]
    pub fn on_skip_mlp51_1497(&self) {
        self.skipped_mlp51_calls_1497
            .set(self.skipped_mlp51_calls_1497.get() + 1);
    }
}

/// Telemetry counters for Batch C (`#1478`, `#1480`, `#1484`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Dory2BatchCStats {
    pub fused_catchup_rounds: u64,
    pub sparse_lmhead_steps: u64,
    pub grammar_batch_rounds: u64,
    pub grammar_batch_accepted: u64,
}

#[cfg(test)]
mod tests {
    use crate::generated_low_ir::{
        dory2_fused_catchup_eligible_1478_ir, dory2_fused_draft_rollback_row_1478_ir,
        dory2_grammar_batch_eligible_1480_ir, dory2_hist_write_preserves_row7_1479_ir,
        dory2_sparse_batch_lmhead_eligible_1508_ir, dory2_sparse_lmhead_eligible_1484_ir,
    };
    use crate::generated_spec::{
        DORY2_ALLOW_MASK_WORDS_1454_SSOT, DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT,
        DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT, DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT,
        DORY2_VOCAB_1423_SSOT,
    };

    /// Real Red->Green Gate 5 test for Issue `#1514` NamedFunction shifted 8-slot batch verification.
    #[test]
    fn red_green_1514_named_tool_batch_invariants() {
        use crate::generated_low_ir::{
            dory2_named_tool_batch_eligible_1514_ir, dory2_named_tool_batch_len_1514_ir,
        };
        assert_eq!(dory2_named_tool_batch_len_1514_ir(14, 32), 7);
        assert_eq!(dory2_named_tool_batch_len_1514_ir(5, 32), 5);
        assert_eq!(dory2_named_tool_batch_len_1514_ir(10, 4), 4);
        assert_eq!(dory2_named_tool_batch_len_1514_ir(2, 32), 2);
        assert!(dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 7, 4, true, true, true, 128, 8192, 0, 0
        ));
        // Fail-closed negative controls:
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            false, 4, 7, 4, true, true, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 2, 7, 4, true, true, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 2, 4, true, true, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 8, 4, true, true, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 7, 4, false, true, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 7, 4, true, false, true, 128, 8192, 0, 0
        ));
        assert!(!dory2_named_tool_batch_eligible_1514_ir(
            true, 4, 7, 4, true, true, true, 128, 8192, 0, 1
        ));
    }

    /// Real Red->Green Gate 5 test for Issue `#1508` union-masked batched Q8 LM-head:
    /// verifies eligibility boundaries (`2 <= B <= 7`, Q8 only, toggleable), OR-union skip
    /// soundness (no allowed vocab bit across any row `r < B` can ever be skipped), and strict
    /// disjointness between output logits rows `0..B` and Row-7 masks.
    #[test]
    fn red_green_1508_sparse_batch_lmhead_invariants() {
        assert!(!dory2_sparse_batch_lmhead_eligible_1508_ir(1, true, true));
        for b in 2u64..=7 {
            assert!(dory2_sparse_batch_lmhead_eligible_1508_ir(b, true, true));
            assert!(!dory2_sparse_batch_lmhead_eligible_1508_ir(b, false, true));
            assert!(!dory2_sparse_batch_lmhead_eligible_1508_ir(b, true, false));
            let logits_end = (b as usize) * DORY2_VOCAB_1423_SSOT * 4;
            assert!(logits_end <= DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT);
            assert!(
                (b as usize) * DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT
                    <= DORY2_VOCAB_1423_SSOT * 4
            );
        }
        assert!(!dory2_sparse_batch_lmhead_eligible_1508_ir(8, true, true));

        // Exhaustive union-mask skip soundness check on representative sparse masks across B=7
        let masks: [[u32; 4]; 7] = [
            [0x0000_0001, 0, 0, 0],
            [0x0000_0000, 0x0000_0010, 0, 0],
            [0x8000_0000, 0, 0, 0],
            [0, 0, 0x0000_0100, 0],
            [0, 0, 0, 0x0001_0000],
            [0x0000_0001, 0, 0, 0x0001_0000],
            [0, 0x0000_0020, 0, 0],
        ];
        for w in 0..4 {
            let mut u = 0u32;
            for row in &masks {
                u |= row[w];
            }
            for bit in 0..32 {
                let any_allowed = masks.iter().any(|row| ((row[w] >> bit) & 1) != 0);
                let union_allowed = ((u >> bit) & 1) != 0;
                assert_eq!(union_allowed, any_allowed);
            }
        }
    }

    /// Real Red->Green Gate 5 test for Batch C (`#1478`, `#1480`, `#1484`):
    /// - `#1478`: fused catchup eligibility, split rollback offset (`emit_count` vs `emit_count-1`),
    ///   and `#1479` Row-7 preservation across all fused draft steps.
    /// - `#1484`: 1,024-CTA × 8-warp even/odd bitmask partition bijection over all 131,072 vocab IDs.
    /// - `#1480`: Row-7 mask disjointness from `B <= 7` logit rows and eligibility boundaries.
    #[test]
    fn red_green_1478_1480_1484_batch_c_ssot_invariants() {
        // 1. `#1478` fused catchup & split rollback
        assert!(dory2_fused_catchup_eligible_1478_ir(
            true, true, false, 4, 1, 1, 105, 104, 10
        ));
        assert!(!dory2_fused_catchup_eligible_1478_ir(
            true, true, true, 4, 1, 1, 105, 104, 10
        )); // Suffix excluded
        assert!(!dory2_fused_catchup_eligible_1478_ir(
            true, true, false, 4, 0, 1, 513, 512, 10
        )); // Tier boundary excluded
        for e in 1u64..=4 {
            assert_eq!(dory2_fused_draft_rollback_row_1478_ir(e, true), e);
            assert_eq!(dory2_fused_draft_rollback_row_1478_ir(e, false), e - 1);
        }
        for step in 0u64..4 {
            let base = if step == 0 { 0 } else { step + 1 };
            let rows = if step == 0 { 2 } else { 1 };
            assert!(dory2_hist_write_preserves_row7_1479_ir(base, rows, true));
        }

        // 2. `#1484` 1,024-CTA × 8-warp even/odd partition exact bijection over all 131,072 vocab IDs!
        let mut seen = vec![false; DORY2_VOCAB_1423_SSOT];
        let mut count = 0usize;
        for cta in 0usize..1024 {
            for warp in 0usize..8 {
                let word_idx = cta + ((warp >> 1) << 10);
                let mut m = 0x5555_5555u32 << (warp & 1);
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let row = (word_idx << 5) + bit;
                    assert!(!seen[row], "duplicate vocab row {row}");
                    seen[row] = true;
                    count += 1;
                }
            }
        }
        assert_eq!(count, DORY2_VOCAB_1423_SSOT);
        assert!(dory2_sparse_lmhead_eligible_1484_ir(
            DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT as u64,
            DORY2_VOCAB_1423_SSOT as u64,
            DORY2_ALLOW_MASK_WORDS_1454_SSOT as u64,
            true,
            true,
        ));
        assert!(!dory2_sparse_lmhead_eligible_1484_ir(
            (DORY2_SPARSE_LMHEAD_MAX_ALLOWED_1484_SSOT + 1) as u64,
            DORY2_VOCAB_1423_SSOT as u64,
            DORY2_ALLOW_MASK_WORDS_1454_SSOT as u64,
            true,
            true,
        ));

        // 3. `#1480` Row-7 mask layout disjointness & eligibility
        const {
            assert!(
                7 * DORY2_VOCAB_1423_SSOT * 4 <= DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT
            );
            assert!(
                DORY2_GRAMMAR_BATCH_MASK_ROW7_OFFSET_1480_SSOT
                    + 7 * DORY2_GRAMMAR_BATCH_MASK_STRIDE_1480_SSOT
                    <= 8 * DORY2_VOCAB_1423_SSOT * 4
            );
        }
        assert!(dory2_grammar_batch_eligible_1480_ir(
            2, 10, 100, 8192, 0, 0, true, true
        ));
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            1, 10, 100, 8192, 0, 0, true, true
        )); // g < 2 rejected
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            7, 10, 100, 8192, 0, 0, true, true
        )); // g > 6 rejected
        assert!(!dory2_grammar_batch_eligible_1480_ir(
            4, 10, 510, 8192, 0, 1, true, true
        )); // tier cross rejected
    }

    /// Real Red->Green Gate 5 test for `#1490` (speculative width clamping & final-token bugfix)
    /// and `#1491` (cold uncacheable long-prompt short-output draft prefill skip).
    #[test]
    fn red_green_1490_1491_spec_width_and_cold_draft_skip() {
        use crate::generated_low_ir::{
            dory2_cold_long_short_out_skip_draft_1491_ir, dory2_dyn_gamma_can_observe_1490_ir,
            dory2_gqa3_tier_for_pos_1452_ir, dory2_host_prefix_save_eligible_1491_ir,
            dory2_spec_bcap_1490_ir, dory2_spec_bcap_no_tier_1490_ir, dory2_spec_draft_cap_1490_ir,
            dory2_suffix_index_needed_1490_ir, dory2_tier_rows_remaining_1490_ir,
        };

        // 1. Concrete `#1490` final-token bugfix: P=8190, max_ctx=8192, max_new=2 (rem=1 after 1st)
        // Legacy `ctx_rem = max_ctx.saturating_sub(pos + 2) = 0` dropped the 2nd token!
        let legacy_ctx_rem = 8192usize.saturating_sub(8190 + 2);
        assert_eq!(legacy_ctx_rem, 0);
        assert_eq!(dory2_spec_bcap_no_tier_1490_ir(1, 8190, 8192), 1);
        assert_eq!(dory2_spec_bcap_1490_ir(1, 8190, 8192), 1);
        assert_eq!(dory2_spec_bcap_1490_ir(1, 8191, 8192), 0);

        // 2. Concrete `#1490` tier clamping at 508, 2044, 8188 & zero-rollback at P=128, rem=1
        assert_eq!(dory2_spec_bcap_1490_ir(1, 128, 8192), 1);
        assert_eq!(dory2_spec_bcap_1490_ir(31, 508, 8192), 4);
        assert_eq!(dory2_spec_draft_cap_1490_ir(4), 3);
        assert_eq!(dory2_spec_bcap_1490_ir(31, 2044, 8192), 4);
        assert_eq!(dory2_spec_bcap_1490_ir(31, 8188, 18432), 4);
        assert_eq!(dory2_spec_bcap_1490_ir(31, 511, 8192), 1);

        // 3. Exhaustive simulator parity vs Solo across boundaries, max_new, gamma, suffix, stop!
        let mut legacy_mismatches = 0usize;
        for &p in &[128usize, 508, 511, 2045, 8188, 8190, 9000] {
            for max_new in 2usize..=10 {
                for &ctx_extra in &[0usize, 1, 8] {
                    let max_ctx = p + max_new + ctx_extra;
                    for &stop_at in &[None, Some(2usize), Some(max_new)] {
                        // Solo reference (1st token emitted at pos = p)
                        let mut solo_emitted = 1usize;
                        let mut solo_pos = p;
                        let mut solo_stop = false;
                        while solo_emitted < max_new && solo_pos + 2 <= max_ctx {
                            solo_pos += 1;
                            let next_ord = solo_emitted + 1;
                            if stop_at == Some(next_ord) {
                                solo_stop = true;
                                break;
                            }
                            solo_emitted += 1;
                        }
                        for &gamma in &[1usize, 4, 7] {
                            for &acc_avail in &[0usize, 1, 3, 7] {
                                // Check Mode A (legacy), Mode B, and Mode C
                                for mode in 0u8..=2 {
                                    let mut emitted = 1usize;
                                    let mut pos = p;
                                    let mut stopped = false;
                                    let mut rollbacks = 0usize;
                                    while emitted < max_new {
                                        let rem = max_new - emitted;
                                        let g_cap = match mode {
                                            0 => {
                                                let cr = max_ctx.saturating_sub(pos + 2);
                                                let m = rem.min(cr).min(7);
                                                if m == 0 {
                                                    break;
                                                }
                                                m
                                            }
                                            1 => {
                                                let bc = dory2_spec_bcap_no_tier_1490_ir(
                                                    rem as u64,
                                                    pos as u64,
                                                    max_ctx as u64,
                                                )
                                                    as usize;
                                                if bc == 0 {
                                                    break;
                                                }
                                                if bc == 1 {
                                                    pos += 1;
                                                    if stop_at == Some(emitted + 1) {
                                                        stopped = true;
                                                        break;
                                                    }
                                                    emitted += 1;
                                                    continue;
                                                }
                                                dory2_spec_draft_cap_1490_ir(bc as u64) as usize
                                            }
                                            _ => {
                                                let bc = dory2_spec_bcap_1490_ir(
                                                    rem as u64,
                                                    pos as u64,
                                                    max_ctx as u64,
                                                )
                                                    as usize;
                                                if bc == 0 {
                                                    break;
                                                }
                                                if bc == 1 {
                                                    pos += 1;
                                                    if stop_at == Some(emitted + 1) {
                                                        stopped = true;
                                                        break;
                                                    }
                                                    emitted += 1;
                                                    continue;
                                                }
                                                dory2_spec_draft_cap_1490_ir(bc as u64) as usize
                                            }
                                        };
                                        let g_this = gamma.min(g_cap);
                                        let t0 = dory2_gqa3_tier_for_pos_1452_ir(pos as u64);
                                        let te =
                                            dory2_gqa3_tier_for_pos_1452_ir((pos + g_this) as u64);
                                        if mode == 2 {
                                            assert_eq!(t0, te, "Mode C must never cross tier");
                                        }
                                        if t0 != te {
                                            pos += 1;
                                            if stop_at == Some(emitted + 1) {
                                                stopped = true;
                                                break;
                                            }
                                            emitted += 1;
                                            continue;
                                        }
                                        let accepted = acc_avail.min(g_this);
                                        let ec_max = (accepted + 1).min(rem);
                                        let mut ec = ec_max;
                                        let mut hit_s = false;
                                        for k in 0..ec_max {
                                            if stop_at == Some(emitted + k + 1) {
                                                ec = k + 1;
                                                hit_s = true;
                                                break;
                                            }
                                        }
                                        if ec < g_this + 1 {
                                            rollbacks += 1;
                                        }
                                        pos += ec;
                                        if hit_s {
                                            emitted += ec - 1;
                                            stopped = true;
                                            break;
                                        }
                                        emitted += ec;
                                    }
                                    if mode == 0 {
                                        if (emitted, pos, stopped)
                                            != (solo_emitted, solo_pos, solo_stop)
                                        {
                                            legacy_mismatches += 1;
                                        }
                                    } else {
                                        assert_eq!(
                                            (emitted, pos, stopped),
                                            (solo_emitted, solo_pos, solo_stop),
                                            "Mode {mode} mismatch at p={p} max_new={max_new} max_ctx={max_ctx} stop={stop_at:?} gamma={gamma} acc={acc_avail}"
                                        );
                                        if p == 128 && max_new == 2 && stop_at.is_none() {
                                            assert_eq!(
                                                rollbacks, 0,
                                                "P=128 max_new=2 must have 0 rollbacks"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            legacy_mismatches > 0,
            "Legacy Mode A must exhibit the known ctx_rem=0 final-token bug"
        );

        // 4. Dynamic gamma clamping guard & suffix index skip
        assert!(!dory2_dyn_gamma_can_observe_1490_ir(4, 2, 2)); // clamped full-accept: ignore
        assert!(dory2_dyn_gamma_can_observe_1490_ir(4, 2, 1)); // clamped reject: observe
        assert!(dory2_dyn_gamma_can_observe_1490_ir(4, 4, 4)); // unclamped full-accept: observe
        assert!(!dory2_suffix_index_needed_1490_ir(1));
        assert!(!dory2_suffix_index_needed_1490_ir(2));
        assert!(dory2_suffix_index_needed_1490_ir(3));
        assert_eq!(dory2_tier_rows_remaining_1490_ir(508), 4);
        assert_eq!(dory2_tier_rows_remaining_1490_ir(9000), 8);

        // 5. Issue `#1491`: Uncacheable long prompt + short output skip predicate
        assert!(dory2_host_prefix_save_eligible_1491_ir(16_384));
        assert!(!dory2_host_prefix_save_eligible_1491_ir(16_385));
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, false, true, false, false, true
        ));
        // Every exclusion fails closed:
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            16_384, 1, 4, 1, true, false, false, false, true, false, false, true
        )); // cacheable
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 3, 4, 1, true, false, false, false, true, false, false, true
        )); // max_new >= 3
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, false, true, true, false, true
        )); // reusable parent / Input14 / Row7 hit
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, false, true, false, true, true
        )); // keep_draft_for_resend
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, true, false, true, false, false, true
        )); // tools present
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, true, false, false, true, false, false, true
        )); // grammar present
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, true, true, false, false, true
        )); // thinking ON
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 3, 1, true, false, false, false, true, false, false, true
        )); // K != 4
    }

    /// Real Red->Green Gate 5 test for `#1496` (GPU Row-6 chunk-boundary fork cache + 10-event
    /// 5-step state-machine exhaustiveness) and `#1497` (state-only early-stop at Layer 50 GDP
    /// state write with `#1484` external-reader protection).
    #[test]
    fn red_green_1496_1497_row6_fork_and_layer50_state_only() {
        use crate::generated_low_ir::{
            dory2_hist_write_preserves_row6_1496_ir, dory2_hist_write_preserves_row7_1479_ir,
            dory2_row6_boundary_len_1496_ir, dory2_row6_fork_hit_eligible_1496_ir,
            dory2_row6_fork_save_eligible_1496_ir, dory2_row6_kv_write_preserves_1496_ir,
            dory2_state_only_skip_layer51_1497_ir, dory2_state_only_stop_layer50_gdp_1497_ir,
            dory2_state_only_tail_mode_1497_ir,
        };
        use crate::generated_spec::{
            DORY2_LAST_GDP_LAYER_IDX_1497_SSOT, DORY2_LAST_MLP_LAYER_IDX_1497_SSOT,
            DORY2_LONG_FORK_ROW_IDX_1496_SSOT, DORY2_STATE_ONLY_SKIPPED_WEIGHTS_1497_SSOT,
        };

        // 1. `#1496` boundary arithmetic & Row-6/Row-7 isolation
        assert_eq!(DORY2_LONG_FORK_ROW_IDX_1496_SSOT, 6);
        assert_eq!(dory2_row6_boundary_len_1496_ir(19_600, 4_096), 16_384);
        assert_eq!(dory2_row6_boundary_len_1496_ir(16_385, 4_096), 16_384);
        assert_eq!(dory2_row6_boundary_len_1496_ir(20_480, 4_096), 16_384);
        assert_eq!(dory2_row6_boundary_len_1496_ir(20_481, 4_096), 20_480);
        assert_eq!(dory2_row6_boundary_len_1496_ir(4_096, 4_096), 0);

        assert!(dory2_hist_write_preserves_row6_1496_ir(0, 4, true));
        assert!(dory2_hist_write_preserves_row6_1496_ir(0, 5, true)); // #1478 fused g=4
        assert!(dory2_hist_write_preserves_row6_1496_ir(0, 6, true));
        assert!(!dory2_hist_write_preserves_row6_1496_ir(0, 7, true)); // g=7 Suffix invalidates Row 6
        assert!(dory2_hist_write_preserves_row7_1479_ir(0, 7, true)); // Row 7 survives g=7!
        assert!(dory2_row6_kv_write_preserves_1496_ir(16_384, 16_384));
        assert!(!dory2_row6_kv_write_preserves_1496_ir(16_383, 16_384));

        // Save & hit eligibility (including host_best_len priority and C-1/C/C+1 boundary check)
        assert!(dory2_row6_fork_save_eligible_1496_ir(
            19_600, 4_096, 4, 1, true, true, false, false, true
        ));
        assert!(!dory2_row6_fork_save_eligible_1496_ir(
            16_384, 4_096, 4, 1, true, true, false, false, true
        ));
        assert!(dory2_row6_fork_hit_eligible_1496_ir(
            19_600, 16_384, 4_096, 0, true, true, true, true, true, true, true, true, true, true,
            true, true, false
        ));
        // Host candidate equal or longer blocks Row 6
        assert!(!dory2_row6_fork_hit_eligible_1496_ir(
            19_600, 16_384, 4_096, 16_384, true, true, true, true, true, true, true, true, true,
            true, true, true, false
        ));
        // Mismatched boundary (P=20,481 -> C=20,480 != 16,384) fails closed
        assert!(!dory2_row6_fork_hit_eligible_1496_ir(
            20_481, 16_384, 4_096, 0, true, true, true, true, true, true, true, true, true, true,
            true, true, false
        ));

        // 2. `#1496` 10-event 4-step exhaustive model check (10,000 sequences): 0 ownership mismatch
        #[derive(Clone, Copy)]
        struct SimState {
            r6_valid: bool,
            r7_valid: bool,
            r6_kv_ok: bool,
            r7_kv_ok: bool,
            r6_hist_ok: bool,
            r7_hist_ok: bool,
        }
        let init = SimState {
            r6_valid: true,
            r7_valid: true,
            r6_kv_ok: true,
            r7_kv_ok: true,
            r6_hist_ok: true,
            r7_hist_ok: true,
        };
        let step = |mut s: SimState, ev: u8| -> SimState {
            match ev {
                0 => {
                    // Normal g=4 write [0, 4)
                    if !dory2_hist_write_preserves_row6_1496_ir(0, 4, s.r6_valid) {
                        s.r6_valid = false;
                    }
                    if !dory2_hist_write_preserves_row7_1479_ir(0, 4, s.r7_valid) {
                        s.r7_valid = false;
                    }
                }
                1 => {
                    // Fused #1478 g=4 write [0, 5)
                    if !dory2_hist_write_preserves_row6_1496_ir(0, 5, s.r6_valid) {
                        s.r6_valid = false;
                    }
                    if !dory2_hist_write_preserves_row7_1479_ir(0, 5, s.r7_valid) {
                        s.r7_valid = false;
                    }
                }
                2 => {
                    // Suffix g=7 write [0, 7) -> corrupts physical Row 6 ONLY!
                    s.r6_hist_ok = false;
                    if !dory2_hist_write_preserves_row6_1496_ir(0, 7, s.r6_valid) {
                        s.r6_valid = false;
                    }
                    if !dory2_hist_write_preserves_row7_1479_ir(0, 7, s.r7_valid) {
                        s.r7_valid = false;
                    }
                }
                3 => {
                    // Tail append at pos = C (16384): corrupts KV >= C (so R7 KV invalid), R6 KV OK
                    s.r7_kv_ok = false;
                    s.r7_valid = false;
                    if !dory2_row6_kv_write_preserves_1496_ir(16_384, 16_384) {
                        s.r6_valid = false;
                    }
                }
                4 => {
                    // Overwrite before C (pos = C - 1)
                    s.r6_kv_ok = false;
                    s.r7_kv_ok = false;
                    s.r7_valid = false;
                    if !dory2_row6_kv_write_preserves_1496_ir(16_383, 16_384) {
                        s.r6_valid = false;
                    }
                }
                5 => {
                    // Fork via Row 6 if valid: overwrites KV >= C, publishes fresh R7, keeps R6
                    if s.r6_valid {
                        assert!(s.r6_kv_ok && s.r6_hist_ok, "stale Row 6 hit!");
                        s.r7_kv_ok = true;
                        s.r7_hist_ok = true;
                        s.r7_valid = true;
                    }
                }
                6 => {
                    // Resend via Row 7 if valid
                    if s.r7_valid {
                        assert!(s.r7_kv_ok && s.r7_hist_ok, "stale Row 7 hit!");
                    }
                }
                7..=9 => {
                    // Reset / partial failure / config change -> invalidate both
                    s.r6_valid = false;
                    s.r7_valid = false;
                    s.r6_kv_ok = false;
                    s.r7_kv_ok = false;
                    s.r6_hist_ok = false;
                    s.r7_hist_ok = false;
                }
                _ => unreachable!(),
            }
            s
        };
        for a in 0u8..10 {
            let s1 = step(init, a);
            for b in 0u8..10 {
                let s2 = step(s1, b);
                for c in 0u8..10 {
                    let s3 = step(s2, c);
                    for d in 0u8..10 {
                        let s4 = step(s3, d);
                        if s4.r6_valid {
                            assert!(s4.r6_kv_ok && s4.r6_hist_ok);
                        }
                        if s4.r7_valid {
                            assert!(s4.r7_kv_ok && s4.r7_hist_ok);
                        }
                    }
                }
            }
        }

        // 3. `#1497` State-only early-stop at Layer 50 GDP state write + `#1484` protection
        assert_eq!(DORY2_LAST_GDP_LAYER_IDX_1497_SSOT, 50);
        assert_eq!(DORY2_LAST_MLP_LAYER_IDX_1497_SSOT, 51);
        assert_eq!(
            DORY2_STATE_ONLY_SKIPPED_WEIGHTS_1497_SSOT,
            3072 * 3072 + 2 * 3072 * 12288
        );
        // `#1484` sparse LM head (`project_all=false, project_last=false, state_only_req=false`) MUST be mode 0!
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(false, false, false, true, false, 2),
            0
        );
        // Any projection, non-GDP-MLP tail, or tap/debug MUST be mode 0!
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, true, false, true, false, 2),
            0
        );
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, false, true, true, false, 2),
            0
        );
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, false, false, false, false, 2),
            0
        );
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, false, false, true, true, 2),
            0
        );
        // Valid state-only callers get Mode 1 (B) or Mode 2 (C)
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, false, false, true, false, 1),
            1
        );
        assert_eq!(
            dory2_state_only_tail_mode_1497_ir(true, false, false, true, false, 2),
            2
        );
        for l in 0u64..50 {
            assert!(!dory2_state_only_skip_layer51_1497_ir(2, l));
            assert!(!dory2_state_only_stop_layer50_gdp_1497_ir(2, l));
        }
        assert!(dory2_state_only_stop_layer50_gdp_1497_ir(2, 50));
        assert!(!dory2_state_only_stop_layer50_gdp_1497_ir(1, 50));
        assert!(dory2_state_only_skip_layer51_1497_ir(1, 51));
        assert!(dory2_state_only_skip_layer51_1497_ir(2, 51));
    }
}
