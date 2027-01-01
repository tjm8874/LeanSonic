//! Issue `#1527` Phase 2: Lean 4-Governed Speculative Copy & Pattern Extrapolation Controller.
//!
//! 100% Critical-Domain Lean-verified wrapper coordinating:
//! - [`crate::copy_drafter::suffix_policy::SuffixDrafter`] (`#297`/`#912` Verbatim Suffix Cursor)
//! - [`crate::copy_drafter::dory_suffix::Dory2SuffixDrafter`] (`#1447` 4-gram suffix + dynamic gamma)
//! - [`crate::pattern_extrap::extrapolate_pattern_tokens`] (`#1297`/`#1311` Repeat/Periodic/Step)
//! - Lean 4 `LowRustIR` verify-width & admissibility guards (`pattern_extrap_enabled_1297_ir`,
//!   `pattern_verify_window_len_1297_ir`, `suffix_clamp_verify_b_1259_ir`).

pub use crate::copy_drafter::dory_suffix::{
    argmax_excluding_tok_1473, Dory2DynamicGamma, Dory2SuffixDrafter,
};
pub use crate::copy_drafter::suffix_policy::{DraftPolicy, SuffixDrafter};

use crate::generated_low_ir::{
    curvek_idx_le_1007_ir, curvek_idx_lt_1007_ir, ms_ema_calibrate_neural_window_1740_ir,
    ms_history_prefix_append_1740_ir, ms_skip_next_cooldown_1740_ir, ms_skip_next_streak_1740_ir,
    ms_skip_precheck_1740_ir, ms_slot_skip_neural_draft_ir, pattern_extrap_enabled_1297_ir,
    pattern_verify_window_len_1297_ir, suffix_clamp_verify_b_1259_ir,
};
use crate::generated_spec::PATTERN_EXTRAP_MAX_LEN_SSOT;
use crate::pattern_extrap::{extrapolate_pattern_tokens, pattern_extrap_env_enabled, PatternKind};

/// Source of a zero-weight copy/extrapolation draft chosen by [`SpecCopyController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecCopySource {
    /// Context n-gram / verbatim suffix cursor hit (`#297`/`#912`).
    VerbatimSuffix,
    /// Deterministic Repeat / Periodic / Step pattern extrapolation (`#1297`/`#1311`).
    PatternExtrap(PatternKind),
    /// No zero-weight hit: caller should invoke neural drafter (`MTP`/`DFlash-2`/`LoopDraft`).
    FallbackToDrafter,
}

/// Decision returned by [`SpecCopyController::propose_copy_first`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecCopyDecision {
    pub source: SpecCopySource,
    pub draft_tokens: Vec<u32>,
    pub verify_width: usize,
    pub skip_neural_drafter: bool,
}

/// Multi-slot per-slot neural-draft skip decision (`Issue #1740`, `basalt#5771`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiSlotCopySkipDecision {
    pub skip_neural_drafter: bool,
    pub draft_tokens: Vec<u32>,
    pub suffix_match_len: usize,
}

/// Returns `true` iff a speculative window should update neural drafter acceptance EMA / `CurveK`
/// (`Issue #1740`, `TensorFold#12961`: excludes zero-draft, suffix-copied, and grammar-forced rows).
#[inline]
pub fn should_calibrate_neural_ema_1740(
    drafted_len: usize,
    is_suffix_copy: bool,
    is_grammar_forced: bool,
) -> bool {
    ms_ema_calibrate_neural_window_1740_ir(drafted_len as u64, is_suffix_copy, is_grammar_forced)
}

/// Unified Copy-First speculative controller shared across all 6 Blackwell model families.
pub struct SpecCopyController {
    suffix: SuffixDrafter,
    history: Vec<u32>,
    vocab_size: usize,
    max_verify_b: usize,
    pattern_extrap_enabled: bool,
    pending_skip_draft_1740: Vec<u32>,
    skip_cooldown_1740: u64,
    skip_reject_streak_1740: u64,
    pub copy_first_hits: u64,
    pub pattern_extrap_hits: u64,
    pub drafter_fallbacks: u64,
}

impl SpecCopyController {
    pub fn new(prompt_tokens: &[u32], vocab_size: usize, max_verify_b: usize) -> Self {
        let mut suffix = SuffixDrafter::new();
        suffix.extend(prompt_tokens);
        let bounded_b = suffix_clamp_verify_b_1259_ir(max_verify_b as u64).max(1) as usize;
        Self {
            suffix,
            history: prompt_tokens.to_vec(),
            vocab_size,
            max_verify_b: bounded_b,
            pattern_extrap_enabled: pattern_extrap_env_enabled(),
            pending_skip_draft_1740: Vec::new(),
            skip_cooldown_1740: 0,
            skip_reject_streak_1740: 0,
            copy_first_hits: 0,
            pattern_extrap_hits: 0,
            drafter_fallbacks: 0,
        }
    }

    #[inline]
    pub fn commit_tokens(&mut self, tokens: &[u32]) {
        let _ = suffix_clamp_verify_b_1259_ir(self.max_verify_b as u64);
        let prop_len = self.pending_skip_draft_1740.len() as u64;
        if curvek_idx_lt_1007_ir(0, prop_len) {
            let matched = self
                .pending_skip_draft_1740
                .iter()
                .zip(tokens.iter())
                .take_while(|(a, b)| a == b)
                .count() as u64;
            let prev_s = self.skip_reject_streak_1740;
            self.skip_reject_streak_1740 = ms_skip_next_streak_1740_ir(matched, prop_len, prev_s);
            self.skip_cooldown_1740 = ms_skip_next_cooldown_1740_ir(matched, prop_len, prev_s);
            self.pending_skip_draft_1740.clear();
        }
        self.suffix.extend(tokens);
        self.history.extend_from_slice(tokens);
    }

    pub fn reset(&mut self, prompt_tokens: &[u32]) {
        let _ = suffix_clamp_verify_b_1259_ir(self.max_verify_b as u64);
        self.suffix = SuffixDrafter::new();
        self.suffix.extend(prompt_tokens);
        self.history.clear();
        self.history.extend_from_slice(prompt_tokens);
        self.pending_skip_draft_1740.clear();
        self.skip_cooldown_1740 = 0;
        self.skip_reject_streak_1740 = 0;
    }

    #[inline]
    pub fn history_len(&self) -> usize {
        let _ = suffix_clamp_verify_b_1259_ir(self.max_verify_b as u64);
        self.history.len()
    }

    /// Synchronizes `self` to `committed` in `O(delta)` on monotonic appends (verified by exact
    /// prefix equality `committed.starts_with(&self.history)`) and `O(N)` clean `reset` on any
    /// rollback, interior truncation, or slot reuse (`Issue #1740`).
    pub fn sync_to_committed_history(&mut self, committed: &[u32]) {
        let cur_len = self.history.len();
        let new_len = committed.len();
        if ms_history_prefix_append_1740_ir(
            committed.starts_with(&self.history),
            cur_len as u64,
            new_len as u64,
        ) {
            if curvek_idx_lt_1007_ir(cur_len as u64, new_len as u64) {
                self.commit_tokens(&committed[cur_len..]);
            }
        } else {
            self.reset(committed);
        }
    }

    /// Evaluates per-slot multi-slot neural-draft skip (`Issue #1740`, `basalt#5771`) governed by
    /// Lean 4 `ms_slot_skip_neural_draft_ir` (`MIN_MATCH = 16`, full `slot_draft_share` within
    /// `min(rem_ctx, rem_out)`, `!script_guard_active`, non-mutating grammar preview, and
    /// exponential `2..16`-step rejection cooldown).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_multislot_neural_skip_1740(
        &mut self,
        extra_anchor: &[u32],
        slot_draft_share: usize,
        rem_ctx: usize,
        rem_out: usize,
        is_greedy: bool,
        active_count_stable: bool,
        script_guard_active: bool,
        grammar_opt: Option<&crate::grammar::CompiledGrammar>,
    ) -> MultiSlotCopySkipDecision {
        if !ms_skip_precheck_1740_ir(is_greedy, slot_draft_share as u64, self.skip_cooldown_1740) {
            self.skip_cooldown_1740 = self.skip_cooldown_1740.saturating_sub(1);
            self.drafter_fallbacks = self.drafter_fallbacks.saturating_add(1);
            return MultiSlotCopySkipDecision {
                skip_neural_drafter: false,
                draft_tokens: Vec::new(),
                suffix_match_len: 0,
            };
        }
        let (tokens, match_len) = self
            .suffix
            .propose_with_anchor(extra_anchor, slot_draft_share)
            .map_or_else(
                || (Vec::new(), 0),
                |(prop, _src_pos)| (prop.tokens, prop.match_len),
            );
        let grammar_preview_ok = grammar_opt.is_none_or(|g| {
            curvek_idx_le_1007_ir(slot_draft_share as u64, tokens.len() as u64)
                && g.preview_accepts_unforced_draft_1740(&tokens[..slot_draft_share])
        });
        if ms_slot_skip_neural_draft_ir(
            match_len as u64,
            tokens.len() as u64,
            slot_draft_share as u64,
            rem_ctx as u64,
            rem_out as u64,
            active_count_stable,
            script_guard_active,
            grammar_preview_ok,
        ) {
            let drafted = tokens[..slot_draft_share].to_vec();
            self.pending_skip_draft_1740.clone_from(&drafted);
            self.copy_first_hits = self.copy_first_hits.saturating_add(1);
            MultiSlotCopySkipDecision {
                skip_neural_drafter: true,
                draft_tokens: drafted,
                suffix_match_len: match_len,
            }
        } else {
            self.pending_skip_draft_1740.clear();
            self.drafter_fallbacks = self.drafter_fallbacks.saturating_add(1);
            MultiSlotCopySkipDecision {
                skip_neural_drafter: false,
                draft_tokens: Vec::new(),
                suffix_match_len: match_len,
            }
        }
    }

    /// Evaluates Copy-First zero-weight drafting governed by Lean 4 `LowRustIR` admissibility
    /// and verify-width clamping (`0-ULP` exact target verification).
    pub fn propose_copy_first(
        &mut self,
        is_greedy: bool,
        has_grammar_conflict: bool,
        rem_ctx: usize,
        max_draft_len: usize,
    ) -> SpecCopyDecision {
        let allowed =
            pattern_extrap_enabled_1297_ir(is_greedy, has_grammar_conflict, rem_ctx as u64);
        let max_win = pattern_verify_window_len_1297_ir(
            max_draft_len as u64,
            (self.max_verify_b as u64).min((PATTERN_EXTRAP_MAX_LEN_SSOT + 1) as u64),
            rem_ctx as u64,
            self.max_verify_b as u64,
        ) as usize;
        let cap = max_win.saturating_sub(1);
        let suffix_hit = allowed
            .then(|| self.suffix.propose(cap))
            .flatten()
            .filter(|p| !p.tokens.is_empty());
        let suffix_len = suffix_hit.as_ref().map_or(0, |p| p.tokens.len());
        if suffix_clamp_verify_b_1259_ir((suffix_len + 1) as u64) > 1 {
            let prop = suffix_hit.unwrap();
            let b = (suffix_clamp_verify_b_1259_ir((prop.tokens.len() + 1) as u64) as usize)
                .min(self.max_verify_b);
            let draft_len = b.saturating_sub(1).min(prop.tokens.len());
            self.copy_first_hits = self.copy_first_hits.saturating_add(1);
            return SpecCopyDecision {
                source: SpecCopySource::VerbatimSuffix,
                draft_tokens: prop.tokens[..draft_len].to_vec(),
                verify_width: draft_len + 1,
                skip_neural_drafter: draft_len > 0,
            };
        }

        let pat_hit = (allowed && self.pattern_extrap_enabled)
            .then(|| {
                extrapolate_pattern_tokens(
                    &self.history,
                    &[],
                    cap,
                    self.vocab_size,
                    is_greedy,
                    has_grammar_conflict,
                    rem_ctx,
                )
            })
            .flatten()
            .filter(|p| !p.tokens.is_empty());
        if pattern_verify_window_len_1297_ir(
            pat_hit.as_ref().map_or(0, |p| p.tokens.len()) as u64,
            (cap + 1) as u64,
            rem_ctx as u64,
            self.max_verify_b as u64,
        ) > 1
        {
            let pat = pat_hit.unwrap();
            let win = pattern_verify_window_len_1297_ir(
                pat.tokens.len() as u64,
                (cap + 1) as u64,
                rem_ctx as u64,
                self.max_verify_b as u64,
            ) as usize;
            let draft_len = win.saturating_sub(1).min(pat.tokens.len());
            self.pattern_extrap_hits = self.pattern_extrap_hits.saturating_add(1);
            return SpecCopyDecision {
                source: SpecCopySource::PatternExtrap(pat.kind),
                draft_tokens: pat.tokens[..draft_len].to_vec(),
                verify_width: draft_len + 1,
                skip_neural_drafter: draft_len > 0,
            };
        }

        self.drafter_fallbacks = self.drafter_fallbacks.saturating_add(1);
        SpecCopyDecision {
            source: SpecCopySource::FallbackToDrafter,
            draft_tokens: Vec::new(),
            verify_width: 1,
            skip_neural_drafter: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_1527_spec_copy_controller_copy_first_pattern_and_non_greedy_gate() {
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40];
        let mut ctrl = SpecCopyController::new(&prompt, 131_072, 16);
        let d = ctrl.propose_copy_first(true, false, 1024, 8);
        assert_eq!(d.source, SpecCopySource::VerbatimSuffix);
        assert!(d.skip_neural_drafter);
        assert_eq!(&d.draft_tokens[..4], &[50, 60, 70, 80]);
        assert_eq!(d.verify_width, d.draft_tokens.len() + 1);

        let ng = ctrl.propose_copy_first(false, false, 1024, 8);
        assert_eq!(ng.source, SpecCopySource::FallbackToDrafter);
        assert!(!ng.skip_neural_drafter);
        assert!(ng.draft_tokens.is_empty());

        let gc = ctrl.propose_copy_first(true, true, 1024, 8);
        assert_eq!(gc.source, SpecCopySource::FallbackToDrafter);
        assert!(!gc.skip_neural_drafter);

        ctrl.reset(&[99, 99, 99, 99]);
        let pat = ctrl.propose_copy_first(true, false, 1024, 8);
        assert!(pat.skip_neural_drafter);
        assert!(!pat.draft_tokens.is_empty());
        assert!(pat.draft_tokens.iter().all(|&t| t == 99));
    }
}
