//! Zero-weight suffix drafting and an online draft policy for Qwen3.8 speculative decode (#297).
//!
//! [`SuffixDrafter`] proposes the tokens that followed the latest earlier occurrence of the
//! current context suffix (prompt + generated tokens). It holds no weights, uses no GPU memory and
//! launches no kernels, so structured output, tool calls and code edits that repeat earlier text
//! get long drafts for free. [`DraftPolicy`] picks, per verify cycle, between a suffix draft and
//! the built-in MTP drafter at depth `1..=k_max`, from running acceptance and measured cycle times.
//!
//! Every draft is still checked by the target's greedy verify, which emits the target's own argmax
//! at the first mismatch, so the output equals plain greedy decode for any drafter (`0-ULP`;
//! `spec/LeanSonic/Proofs/SpecVerify.lean`).
//!
//! Attribution: the ideas of a suffix (n-gram) drafter combined with an adaptive draft policy are
//! credited to Basalt (<https://github.com/jesdga95/basalt>, MIT License, Copyright (c) jesdga95
//! and contributors) and Strata (<https://github.com/Niko1221/Strata>, MIT License, Copyright (c)
//! 2026 Niko1221 and the Strata contributors). The single parametric cycle-time model and `0.4%`
//! exploration probe (#321) are clean-room distillations credited to fngine
//! (<https://github.com/satellitedown/fngine>, Apache-2.0 License, commit `eb18deb`), and
//! structured-mode hysteresis is credited to tessera (<https://github.com/kindlingai/tessera>,
//! MIT License, PRs `#1230` & `#1260`). No code was copied. See `CREDITS.md`.

use std::collections::HashMap;

use crate::generated_low_ir::{
    suffix_clamp_match_len_1259_ir, suffix_clamp_proposal_len_1259_ir,
    suffix_clamp_verify_b_1259_ir, suffix_cursor_in_bounds_1259_ir,
    suffix_cursor_match_valid_1259_ir, suffix_dirac_cap_1259_ir,
    suffix_dirac_clamp_max_cap_1259_ir, suffix_dirac_full_accept_1259_ir,
    suffix_dirac_step_eligible_1259_ir, suffix_dirac_warmup_upper_1259_ir,
    suffix_exact_full_accept_1259_ir, suffix_fast_lr_window_1259_ir, suffix_is_first_obs_1259_ir,
    suffix_is_solo_b_1259_ir, suffix_keep_mtp_allowed_1259_ir, suffix_mode_dwell_ready_1259_ir,
    suffix_ngram_end_valid_1259_ir, suffix_probe_cooldown_ready_1259_ir,
    suffix_solo_guard_active_1259_ir, suffix_solo_guard_until_1259_ir,
    suffix_span_nonempty_1259_ir, suffix_spec_guard_trigger_1259_ir,
    suffix_streak_gated_cap_1259_ir, suffix_tier_1259_ir, suffix_tier_is_high_1259_ir,
    suffix_tier_is_mid_1259_ir,
};
use crate::generated_spec::{
    SUFFIX_ALPHA_SSOT, SUFFIX_COLD_PROBE_MAX_SSOT, SUFFIX_CONF_BUCKETS_SSOT,
    SUFFIX_DEFAULT_STREAK_THRESH_SSOT, SUFFIX_HIGH_M_MAX_SSOT, SUFFIX_HIGH_M_MIN_SSOT,
    SUFFIX_MAX_DRAFT_SSOT, SUFFIX_MAX_MATCH_SSOT, SUFFIX_PROBE_BUDGET_SSOT,
    SUFFIX_PROBE_COOLDOWN_SSOT, SUFFIX_TIERS_SSOT,
};

/// The longest draft one verify can check (`Q38_MAX_VERIFY_BATCH - 1`).
pub const MAX_SUFFIX_DRAFT: usize = SUFFIX_MAX_DRAFT_SSOT;

/// n-gram orders tried longest first.
const ORDERS: [usize; 3] = [8, 4, 3];

/// Longest backward match measured for confidence.
pub const MAX_MATCH: usize = SUFFIX_MAX_MATCH_SSOT;

/// A suffix proposal: the continuation after the latest earlier occurrence of the context suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixProposal {
    pub tokens: Vec<u32>,
    /// Length of the matched suffix (`3..=MAX_MATCH`).
    pub match_len: usize,
}

/// Stateful source cursor for O(1) verbatim copy continuation (`#912`, Basalt `#2682` clean-room):
/// tracks the predicted next source index in `history` so copying an earlier block `A` never
/// jumps to a duplicate n-gram later in block `B`, and skips re-hashing/scanning on every step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixCursor {
    pub src_pos: usize,
    pub match_len: usize,
    pub anchored_hist_len: usize,
}

/// Prompt + generated-token history with one `n-gram -> latest end` index per order
/// plus an optional stateful [`SuffixCursor`] (`#912`).
///
/// An n-gram is indexed only once the token after it exists, so a lookup of the current suffix
/// always returns an earlier occurrence that has a continuation.
#[derive(Debug, Default, Clone)]
pub struct SuffixDrafter {
    history: Vec<u32>,
    index: [HashMap<u64, u32>; 3],
    cursor: Option<SuffixCursor>,
}

fn ngram_hash(tokens: &[u32]) -> u64 {
    // FNV-1a over the token ids; collisions are rejected by comparing the tokens.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_history(tokens: &[u32]) -> Self {
        let mut d = Self::new();
        d.extend(tokens);
        d
    }

    #[inline]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub fn clear(&mut self) {
        self.history.clear();
        for m in &mut self.index {
            m.clear();
        }
        self.cursor = None;
    }

    /// Arms the stateful O(1) source cursor at `src_pos` for the current `history.len()` (`#912`).
    pub fn arm_cursor(&mut self, src_pos: usize, match_len: usize) {
        let len = self.history.len();
        if suffix_cursor_in_bounds_1259_ir(src_pos as u64, len as u64) {
            self.cursor = Some(SuffixCursor {
                src_pos,
                match_len: suffix_clamp_match_len_1259_ir(match_len as u64) as usize,
                anchored_hist_len: len,
            });
        } else {
            self.cursor = None;
        }
    }

    /// Resets the stateful source cursor (`#912`: called on mismatch, rollback, or slot reset).
    pub fn reset_cursor(&mut self) {
        self.cursor = None;
    }

    /// Returns the active stateful source cursor, if any (`#912`).
    pub fn cursor(&self) -> Option<SuffixCursor> {
        self.cursor
    }

    pub fn push(&mut self, tok: u32) {
        let t = self.history.len();
        if let Some(mut c) = self.cursor {
            if suffix_cursor_match_valid_1259_ir(
                c.anchored_hist_len as u64,
                t as u64,
                c.src_pos as u64,
                0,
            ) && self.history[c.src_pos] == tok
            {
                c.src_pos += 1;
                c.match_len = suffix_clamp_match_len_1259_ir((c.match_len + 1) as u64) as usize;
                c.anchored_hist_len = t + 1;
                self.cursor = Some(c);
            } else {
                self.cursor = None;
            }
        }
        for (o, &n) in ORDERS.iter().enumerate() {
            if t >= n {
                let key = ngram_hash(&self.history[t - n..t]);
                self.index[o].insert(key, t as u32);
            }
        }
        self.history.push(tok);
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    /// Up to `max_len` tokens that followed the active cursor or latest earlier occurrence of the
    /// longest matching suffix (orders 8, 4, 3), or `None` when no suffix of length 3 recurs.
    /// Pure read-only (`&self`), so repeated calls in the same round are strictly idempotent.
    pub fn propose(&self, max_len: usize) -> Option<SuffixProposal> {
        self.propose_after(&[], max_len)
    }

    /// Like [`Self::propose`], also returning the source continuation offset `src_pos` so callers
    /// can arm the stateful O(1) cursor via [`Self::arm_cursor`] (`#912`).
    pub fn propose_with_anchor(
        &self,
        extra: &[u32],
        max_len: usize,
    ) -> Option<(SuffixProposal, usize)> {
        let len = self.history.len();
        let max_len = suffix_clamp_proposal_len_1259_ir(max_len as u64) as usize;
        if suffix_is_first_obs_1259_ir(max_len as u64) {
            return None;
        }
        // O(1) stateful cursor fast path (#912): if an active cursor matches `extra` verbatim and
        // still has unread continuation inside `history`, stay locked onto the original source
        // block without re-hashing or jumping to later duplicate n-grams.
        if let Some(c) = self.cursor {
            if suffix_cursor_match_valid_1259_ir(
                c.anchored_hist_len as u64,
                len as u64,
                c.src_pos as u64,
                extra.len() as u64,
            ) && self.history[c.src_pos..c.src_pos + extra.len()] == *extra
            {
                let start = c.src_pos + extra.len();
                let stop = (start + max_len).min(len);
                if suffix_span_nonempty_1259_ir(start as u64, stop as u64) {
                    return Some((
                        SuffixProposal {
                            tokens: self.history[start..stop].to_vec(),
                            match_len: suffix_clamp_match_len_1259_ir(
                                (c.match_len + extra.len()) as u64,
                            ) as usize,
                        },
                        c.src_pos,
                    ));
                }
            }
        }

        let total = len + extra.len();
        let at = |i: usize| -> u32 {
            if i < len {
                self.history[i]
            } else {
                extra[i - len]
            }
        };
        let mut tail = [0u32; 8];
        for (o, &n) in ORDERS.iter().enumerate() {
            if total < n {
                continue;
            }
            for (j, t) in tail[..n].iter_mut().enumerate() {
                *t = at(total - n + j);
            }
            let tail = &tail[..n];
            let Some(&end) = self.index[o].get(&ngram_hash(tail)) else {
                continue;
            };
            let end = end as usize;
            if !suffix_ngram_end_valid_1259_ir(end as u64, n as u64, len as u64)
                || self.history[end - n..end] != *tail
            {
                continue;
            }
            // Measure the real match length backwards (for confidence).
            let mut m = n;
            while m < SUFFIX_MAX_MATCH_SSOT
                && m < end
                && m < total
                && self.history[end - m - 1] == at(total - m - 1)
            {
                m += 1;
            }
            let stop = (end + max_len).min(len);
            // Source cursor corresponding to `history.len()` (right before `extra`).
            let anchor_pos = end.saturating_sub(extra.len());
            return Some((
                SuffixProposal {
                    tokens: self.history[end..stop].to_vec(),
                    match_len: m,
                },
                anchor_pos,
            ));
        }
        None
    }

    /// Like [`Self::propose`], for the context `history ++ extra` without recording `extra`
    /// (the lookup chain of #306: continue an MTP draft `extra` with copied tokens). Matches and
    /// continuations come from the recorded history only.
    pub fn propose_after(&self, extra: &[u32], max_len: usize) -> Option<SuffixProposal> {
        self.propose_with_anchor(extra, max_len).map(|(p, _)| p)
    }

    /// Clean-room Repeat / Periodic-Cycle / Constant-Step / Periodic-Step greedy pattern
    /// extrapolation (`#1297`), delegated to `crate::pattern_extrap::extrapolate_pattern_tokens`.
    pub fn propose_pattern_extrap(
        &self,
        extra: &[u32],
        max_len: usize,
        vocab_size: usize,
        is_greedy: bool,
        has_grammar_conflict: bool,
        rem_ctx: usize,
    ) -> Option<SuffixProposal> {
        if !crate::pattern_extrap::pattern_extrap_env_enabled() {
            return None;
        }
        crate::pattern_extrap::extrapolate_pattern_tokens(
            &self.history,
            extra,
            max_len,
            vocab_size,
            is_greedy,
            has_grammar_conflict,
            rem_ctx,
        )
        .map(|p| SuffixProposal {
            tokens: p.tokens,
            match_len: suffix_clamp_match_len_1259_ir(p.match_len as u64) as usize,
        })
    }

    /// Tries exact history n-gram [`Self::propose_with_anchor`] first, falling back to
    /// [`Self::propose_pattern_extrap`] (`#1297`) when no exact n-gram matches or when pattern
    /// extrapolation yields a strictly longer continuation (`>= 4` vs `< 4`).
    pub fn propose_with_anchor_or_pattern(
        &self,
        extra: &[u32],
        max_len: usize,
        vocab_size: usize,
        is_greedy: bool,
        has_grammar_conflict: bool,
        rem_ctx: usize,
    ) -> Option<(SuffixProposal, Option<usize>)> {
        let exact = self.propose_with_anchor(extra, max_len);
        if let Some((ref p, anchor)) = exact {
            if p.tokens.len() >= 4 {
                return Some((p.clone(), Some(anchor)));
            }
        }
        if let Some(pat) = self.propose_pattern_extrap(
            extra,
            max_len,
            vocab_size,
            is_greedy,
            has_grammar_conflict,
            rem_ctx,
        ) {
            let exact_len = exact.as_ref().map_or(0, |(p, _)| p.tokens.len());
            if pat.tokens.len() > exact_len {
                return Some((pat, None));
            }
        }
        exact.map(|(p, a)| (p, Some(a)))
    }
}

/// Suffix confidence tiers by match length: `3..=4`, `5..=7`, `8..=15`, `16+`.
const SUFFIX_TIERS: usize = SUFFIX_TIERS_SSOT;

pub fn suffix_tier(match_len: usize) -> usize {
    suffix_tier_1259_ir(match_len as u64) as usize
}

/// MTP confidence buckets (top-1 softmax probability of the drafter).
const CONF_EDGES: [f32; 7] = [0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999];
const CONF_BUCKETS: usize = SUFFIX_CONF_BUCKETS_SSOT;
const _: () = assert!(CONF_BUCKETS == CONF_EDGES.len() + 1);

fn conf_bucket(conf: f32) -> Option<usize> {
    if conf.is_nan() {
        return None;
    }
    Some(CONF_EDGES.iter().take_while(|&&e| conf >= e).count())
}

/// What one verify cycle drafted, for [`DraftPolicy::observe`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CycleDrafts {
    /// Top-1 probability of each MTP draft, in order (`NaN` when the cubin cannot report it).
    pub mtp_confs: Vec<f32>,
    /// Match-length tier and count of the copied tokens that follow the MTP drafts.
    pub suffix: Option<(usize, usize)>,
}

impl CycleDrafts {
    pub fn drafts(&self) -> usize {
        self.mtp_confs.len() + self.suffix.map_or(0, |(_, n)| n)
    }
}

/// Single monotone parametric cycle-time model (#321):
/// `T(source, B) = t_base + d_mtp(source, B) * t_draft + phi(B) * t_verify`
/// where `phi(B) = VERIFY_REL[B - 1] - 1.0` is strictly increasing in verify width `B = 1..=8`,
/// and `d_mtp = B - 1` for MTP-led cycles (`source == 0`) or `0` for pure suffix copies (`source == 1`).
///
/// Updated online from every observed cycle `(source, B, ms)` with Huber outlier damping, so a
/// transient latency spike (clock ramp or Pinned-MTP LRU miss) on a wide width `B >= 5` decays
/// away automatically instead of permanently locking the policy into narrow widths.
#[derive(Debug, Clone)]
pub struct ParametricTimeModel {
    pub t_base: f64,
    pub t_draft: f64,
    pub t_verify: f64,
    pub obs_count: u64,
    /// Per-width (`B = 1..=9`) empirical verify-time EWMA (excluding extra MTP draft steps),
    /// blended smoothly with the parametric prior so non-linear verify slopes (e.g. `Z24`'s
    /// cheap `B=2->3` vs steep `B=1->2`) never trap `DraftPolicy` at `B = 2`.
    width_verify_ewma: [f64; 16],
    width_verify_cnt: [u32; 16],
}

impl Default for ParametricTimeModel {
    fn default() -> Self {
        Self {
            t_base: 6.0,
            t_draft: 0.6,
            t_verify: 2.2,
            obs_count: 0,
            width_verify_ewma: [0.0; 16],
            width_verify_cnt: [0; 16],
        }
    }
}

impl ParametricTimeModel {
    /// Strictly increasing Blackwell `sm_120a` verify-width shape curve (`B = 1..=16`),
    /// calibrated to single-pass `M16 × N16` `q38_q4_gemm_b8_tc_bf16` + CSR `dp4a` verify times.
    const PHI_TABLE: [f64; 16] = [
        0.0, 0.35, 0.80, 1.25, 1.72, 2.12, 2.48, 2.80, 3.15, 3.38, 3.60, 3.81, 4.01, 4.20, 4.38,
        4.55,
    ];

    #[inline]
    pub fn phi(b: usize) -> f64 {
        Self::PHI_TABLE[suffix_clamp_verify_b_1259_ir(b as u64) as usize - 1]
    }

    #[inline]
    fn predict_verify_only(&self, b: usize) -> f64 {
        let b = suffix_clamp_verify_b_1259_ir(b as u64) as usize;
        let prior = (self.t_base + Self::phi(b) * self.t_verify).max(0.25);
        let cnt = self.width_verify_cnt[b - 1];
        let blended = if suffix_is_first_obs_1259_ir(cnt as u64) {
            prior
        } else {
            let emp = self.width_verify_ewma[b - 1].clamp(prior * 0.75, prior * 1.25);
            let w = (cnt as f64) / (cnt as f64 + 3.0);
            (1.0 - w) * prior + w * emp
        };
        if suffix_is_solo_b_1259_ir(b as u64) {
            blended.max(0.25)
        } else {
            let prev = self.predict_verify_only(b - 1);
            blended.max(prev + 0.05)
        }
    }

    #[inline]
    pub fn predict_split(&self, mtp_drafts: usize, b: usize) -> f64 {
        let b = suffix_clamp_verify_b_1259_ir(b as u64) as usize;
        // The first MTP draft is produced during the prior cycle's extend; extra MTP drafts
        // beyond the first pay `t_draft` each (`mtp_drafts.saturating_sub(1)`). Copied suffix
        // tokens pay zero drafter steps.
        let d_mtp = mtp_drafts.saturating_sub(1) as f64;
        (self.predict_verify_only(b) + d_mtp * self.t_draft).max(0.25)
    }

    #[inline]
    pub fn predict(&self, source: usize, b: usize) -> f64 {
        let mtp_drafts = if source == 0 {
            (suffix_clamp_verify_b_1259_ir(b as u64) as usize).saturating_sub(1)
        } else {
            0
        };
        self.predict_split(mtp_drafts, b)
    }

    /// Online damped stochastic-gradient update from any observed `(mtp_drafts, b, ms)` cycle.
    /// Applies Huber clipping (`±0.6 × pred`) so one cold spike never corrupts the global curve.
    pub fn observe_split(&mut self, mtp_drafts: usize, b: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let b = suffix_clamp_verify_b_1259_ir(b as u64) as usize;
        let d_mtp = mtp_drafts.saturating_sub(1) as f64;
        let phi = Self::phi(b);
        if suffix_is_first_obs_1259_ir(self.obs_count) {
            if phi <= 0.4 {
                let prior = self.predict_split(mtp_drafts, b);
                let scale = (ms / prior).clamp(0.1, 10.0);
                self.t_base = (self.t_base * scale).clamp(2.0, 200.0);
                self.t_draft = (self.t_draft * scale).clamp(0.05, 50.0);
                self.t_verify = (self.t_verify * scale).clamp(0.05, 200.0);
            } else {
                self.t_base = self.t_base.min(ms * 0.75).clamp(2.0, 200.0);
                let rem = (ms - self.t_base - d_mtp * self.t_draft).max(0.05 * phi);
                self.t_verify = (rem / phi).clamp(0.05, 200.0);
            }
            self.obs_count = 1;
            return;
        }
        let pred = self.predict_split(mtp_drafts, b);
        let cap = pred * 0.6;
        let err = (ms - pred).clamp(-cap, cap);
        let norm2 = 1.0 + d_mtp * d_mtp + phi * phi;
        let lr = if suffix_fast_lr_window_1259_ir(self.obs_count) {
            0.35
        } else {
            0.22
        };
        let step = (lr * err) / norm2;
        // Leverage-weighted intercept update: low-B cycles anchor `t_base`, high-B cycles anchor `t_verify`.
        self.t_base = (self.t_base + step / (1.0 + phi)).clamp(2.0, 200.0);
        self.t_draft = (self.t_draft + step * d_mtp).clamp(0.05, 50.0);
        self.t_verify = (self.t_verify + step * phi).clamp(0.05, 200.0);
        self.obs_count = self.obs_count.saturating_add(1);

        // Update per-width empirical verify-time EWMA (Huber-clamped to reject cold spikes).
        let v_obs = (ms - d_mtp * self.t_draft).max(0.25);
        let idx = b - 1;
        if suffix_is_first_obs_1259_ir(self.width_verify_cnt[idx] as u64) {
            self.width_verify_ewma[idx] = v_obs;
            self.width_verify_cnt[idx] = 1;
        } else {
            let cur = self.width_verify_ewma[idx];
            let clamped = v_obs.clamp(cur * 0.5, cur * 1.6);
            self.width_verify_ewma[idx] = 0.75 * cur + 0.25 * clamped;
            self.width_verify_cnt[idx] = self.width_verify_cnt[idx].saturating_add(1);
        }
    }

    pub fn observe(&mut self, source: usize, b: usize, ms: f64) {
        let mtp_drafts = if source == 0 {
            b.clamp(1, 8).saturating_sub(1)
        } else {
            0
        };
        self.observe_split(mtp_drafts, b, ms);
    }
}

/// Generation context mode for drafter-switch hysteresis (#321, tessera#1230).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContextMode {
    #[default]
    Prose,
    Structured,
}

/// Decides each verify cycle's drafts to maximise expected emitted tokens per millisecond
/// (#297 part C, #306, #321):
///
/// * a pure suffix copy of `L` tokens yields `1 + q + .. + q^L` (`q`: recency-weighted running
///   per-token acceptance of its match-length tier);
/// * MTP drafts are added one at a time while each extra draft raises the rate (or falls within
///   the `0.4%` throughput-budget `+1` exploration probe);
/// * after the MTP drafts, copied tokens that continue the same context (the lookup chain) are
///   appended while they raise the rate;
/// * cycle time is predicted by [`ParametricTimeModel`] updated online from every cycle,
///   eliminating independent per-width censored-bandit lock-in.
///
/// Only speed depends on these choices: the target's verify decides every token (`SpecVerify.lean`).
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    k_max: usize,
    /// Per-depth fallback acceptance when no confidence is reported.
    mtp_depth: Vec<f64>,
    /// Per-confidence-bucket conditional acceptance of an MTP draft.
    mtp_conf: [f64; CONF_BUCKETS],
    /// Running acceptance of the first MTP draft (its confidence is only known after a full
    /// drafter step, which is skipped before a pure suffix cycle).
    mtp_first: f64,
    suffix_accept: [f64; SUFFIX_TIERS],
    /// Single monotone parametric cycle-time model shared across all widths `B = 1..=8`.
    time_model: ParametricTimeModel,
    /// Total observed cycles (drives the `0.4%` `+1` exploration probe cadence).
    cycles_seen: u64,
    /// Last cycle index at which a `+1` exploration probe was granted.
    last_probe_cycle: u64,
    /// Current generation context mode (Prose vs Structured code/JSON) with dwell hysteresis.
    mode: ContextMode,
    mode_dwell: u32,
    /// Issue #383 Track 3: Solo non-regression guard (`--spec auto >= Solo`).
    /// Tracks observed moving-average `tok/ms` for speculative (`B >= 2`) vs Solo (`B == 1`).
    solo_rate_ewma: f64,
    spec_rate_ewma: f64,
    spec_cycles_seen: u64,
    solo_guard_until: u64,
    /// Issue #442 Track 2: Consecutive full-acceptance streak counter for streak-gated 2x
    /// suffix lookahead expansion. Resets to 0 on any partial rejection.
    accept_streak: u32,
    streak_thresh: u32,
}

impl DraftPolicy {
    /// Recency-weighted acceptance EWMA alpha (`0.14` for fast `<think>` -> code phase shifts).
    const ALPHA: f64 = SUFFIX_ALPHA_SSOT;
    /// Maximum throughput regression budget (`0.4%`) allowed for `+1` depth exploration probes.
    pub const PROBE_BUDGET: f64 = SUFFIX_PROBE_BUDGET_SSOT;
    /// Minimum cycles between `+1` exploration probes.
    pub const PROBE_COOLDOWN: u64 = SUFFIX_PROBE_COOLDOWN_SSOT;
    /// Default consecutive full-acceptance streak required to unlock 2x suffix lookahead (#442).
    pub const DEFAULT_STREAK_THRESH: u32 = SUFFIX_DEFAULT_STREAK_THRESH_SSOT;

    pub fn new(k_max: usize) -> Self {
        let k_max = k_max.clamp(1, SUFFIX_CONF_BUCKETS_SSOT);
        // Prior: near each bucket's midpoint (the drafter is roughly calibrated); the first draft
        // keeps it calibrated even when gated off (see `observe_first`).
        let mtp_conf = [0.2, 0.45, 0.62, 0.8, 0.9, 0.97, 0.99, 0.998];
        Self {
            k_max,
            mtp_depth: (0..k_max)
                .map(|d| (0.8 - 0.1 * d as f64).max(0.3))
                .collect(),
            mtp_conf,
            mtp_first: 0.7,
            suffix_accept: [0.60, 0.75, 0.88, 0.94],
            time_model: ParametricTimeModel::default(),
            cycles_seen: 0,
            last_probe_cycle: 0,
            mode: ContextMode::Prose,
            mode_dwell: 0,
            solo_rate_ewma: 0.0,
            spec_rate_ewma: 0.0,
            spec_cycles_seen: 0,
            solo_guard_until: 0,
            accept_streak: 0,
            streak_thresh: SUFFIX_DEFAULT_STREAK_THRESH_SSOT,
        }
    }

    /// Current consecutive full-acceptance streak count (`#442` Track 2).
    #[inline]
    pub fn accept_streak(&self) -> u32 {
        self.accept_streak
    }

    /// Issue #442 Track 2: Streak-gated 2x suffix lookahead cap.
    ///
    /// Mirrors the Lean 4 proof `SpecVerify::streak_gated_suffix_cap_bounded`:
    /// doubles `base_cap` only when `accept_streak >= streak_thresh`, always clamped to
    /// `<= MAX_SUFFIX_DRAFT` (`15`).
    #[inline]
    pub fn streak_gated_suffix_cap(&self, base_cap: usize) -> usize {
        suffix_streak_gated_cap_1259_ir(
            self.accept_streak as u64,
            self.streak_thresh as u64,
            base_cap as u64,
        ) as usize
    }

    /// Issue #383 Track 3: Returns `true` when the Solo non-regression guard is active
    /// (observed speculative `tok/ms` fell below Solo baseline, forcing `K = 0` until re-probe).
    pub fn solo_guard_active(&self) -> bool {
        suffix_solo_guard_active_1259_ir(self.cycles_seen, self.solo_guard_until)
    }

    pub fn k_max(&self) -> usize {
        self.k_max
    }

    pub fn time_model(&self) -> &ParametricTimeModel {
        &self.time_model
    }

    pub fn mode(&self) -> ContextMode {
        self.mode
    }

    /// Updates structured-context hysteresis (Prose <-> Code/JSON).
    /// Requires `2` consecutive structured hints to enter `Structured`, and `4` consecutive prose
    /// hints to exit, preventing drafter-switch chatter inside code fences / JSON tool calls.
    pub fn observe_context_hint(&mut self, is_structured: bool) {
        let target = if is_structured {
            ContextMode::Structured
        } else {
            ContextMode::Prose
        };
        if target == self.mode {
            self.mode_dwell = 0;
        } else {
            self.mode_dwell = self.mode_dwell.saturating_add(1);
            if suffix_mode_dwell_ready_1259_ir(
                self.mode_dwell as u64,
                self.mode == ContextMode::Structured,
            ) {
                self.mode = target;
                self.mode_dwell = 0;
            }
        }
    }

    pub fn time_ms(&self, source: usize, b: usize) -> f64 {
        self.time_model.predict(source, b)
    }

    /// Expected tokens per ms of a cycle that emits `tokens` in expectation with `drafts` drafts.
    pub fn rate(&self, source: usize, tokens: f64, drafts: usize) -> f64 {
        tokens / self.time_ms(source, drafts + 1)
    }

    /// Acceptance estimate of an MTP draft at `depth` (`0`-based) with drafter confidence `conf`.
    pub fn mtp_p(&self, depth: usize, conf: f32) -> f64 {
        match conf_bucket(conf) {
            Some(b) => self.mtp_conf[b],
            None => self.mtp_depth[depth.min(self.mtp_depth.len() - 1)],
        }
    }

    fn suffix_tokens(&self, tier: usize, len: usize, lead: f64) -> f64 {
        let q = self.suffix_accept[tier].clamp(0.0, 1.0);
        // Suffix copy matches are positively correlated (once token 1 of a long match agrees,
        // continuation tokens agree with much higher probability than independent geometric q^l).
        let q_cont = if suffix_tier_is_high_1259_ir(tier as u64) {
            1.0 - (1.0 - q) * 0.35
        } else if suffix_tier_is_mid_1259_ir(tier as u64) {
            1.0 - (1.0 - q) * 0.65
        } else {
            q
        };
        let (mut e, mut run) = (0.0, lead);
        for i in 0..len {
            run *= if i == 0 { q } else { q_cont };
            e += run;
        }
        e
    }

    /// Whether the next cycle should skip MTP and verify a pure suffix copy, decided before the
    /// first MTP draft exists: the best copy length beats one MTP draft at its running rate
    /// (with structured-mode hysteresis margin to suppress chatter).
    pub fn prefer_suffix(&self, proposal: Option<&SuffixProposal>, cap: usize) -> Option<usize> {
        if self.solo_guard_active() {
            return None;
        }
        let p = proposal?;
        let tier = suffix_tier(p.match_len);
        let mtp_rate = self.rate(0, 1.0 + self.mtp_first, 1);
        // In Structured mode, require only 98% of MTP rate to hold suffix copies; in Prose, 100%.
        let margin = match self.mode {
            ContextMode::Prose => 1.0,
            ContextMode::Structured => 0.98,
        };
        // Issue #442 Track 2: Never throttle below `cap` on cold cycles; when `accept_streak >= thresh`,
        // expand lookahead up to `min(cap * 2, MAX_SUFFIX_DRAFT)` (bounded by proposal length).
        let eff_cap = self.streak_gated_suffix_cap(cap);
        let max_l = suffix_clamp_proposal_len_1259_ir(p.tokens.len().min(eff_cap) as u64) as usize;
        let mut best = None;
        let mut best_rate = mtp_rate * margin;
        for l in 1..=suffix_clamp_proposal_len_1259_ir(max_l as u64) as usize {
            let r = self.rate(1, 1.0 + self.suffix_tokens(tier, l, 1.0), l);
            if r > best_rate {
                best_rate = r;
                best = Some(l);
            }
        }
        // Prevent censored-bandit lock-in at narrow suffix widths (e.g. B=4 when B=8 is faster):
        // grant a +1 (or jump-to-max_l) exploration probe within the 0.4% rate budget.
        if let Some(b_l) = best {
            if b_l < max_l {
                let probe_l = (b_l + 1).min(max_l);
                let r_probe = self.rate(1, 1.0 + self.suffix_tokens(tier, probe_l, 1.0), probe_l);
                if self.probe_eligible(r_probe, best_rate) {
                    best = Some(probe_l);
                }
            }
        }
        best
    }

    /// Whether a `+1` exploration probe is currently eligible within the `0.4%` rate budget.
    fn probe_eligible(&self, candidate_rate: f64, current_rate: f64) -> bool {
        suffix_probe_cooldown_ready_1259_ir(self.cycles_seen, self.last_probe_cycle)
            && candidate_rate >= current_rate * (1.0 - Self::PROBE_BUDGET)
    }

    /// Whether to keep MTP draft number `k` (`1`-based, all earlier drafts kept): `tokens_before`
    /// is the expected yield of the first `k - 1` drafts (including the target's own token) and
    /// `p_all` the probability that all `k` drafts are accepted.
    ///
    /// Grants a `+1` exploration probe when `rate(k)` is within `0.4%` of `rate(k - 1)` and the
    /// probe cooldown has elapsed, keeping deep draft positions calibrated.
    pub fn keep_mtp_draft(&self, k: usize, tokens_before: f64, p_all: f64) -> bool {
        if !suffix_keep_mtp_allowed_1259_ir(k as u64, self.k_max as u64, self.solo_guard_active()) {
            return false;
        }
        let r_cur = self.rate(0, tokens_before, k - 1);
        let r_next = self.rate(0, tokens_before + p_all, k);
        r_next > r_cur || self.probe_eligible(r_next, r_cur)
    }

    /// How many of a lookup-chain proposal's copied tokens to append after `drafts` MTP drafts,
    /// given their expected yield `tokens_before` and all-accepted probability `p_all`.
    pub fn chain_len(
        &self,
        proposal: &SuffixProposal,
        drafts: usize,
        room: usize,
        tokens_before: f64,
        p_all: f64,
    ) -> usize {
        let tier = suffix_tier(proposal.match_len);
        let max_l = proposal.tokens.len().min(room);
        let mut best = 0;
        let mut best_rate = tokens_before / self.time_model.predict_split(drafts, drafts + 1);
        for l in 1..=max_l {
            let r = (tokens_before + self.suffix_tokens(tier, l, p_all))
                / self.time_model.predict_split(drafts, drafts + l + 1);
            if r > best_rate {
                best_rate = r;
                best = l;
            }
        }
        // 0.4% throughput-budget +1 exploration probe on lookup-chain length
        if best < max_l {
            let r_probe = (tokens_before + self.suffix_tokens(tier, best + 1, p_all))
                / self.time_model.predict_split(drafts, drafts + best + 2);
            if self.probe_eligible(r_probe, best_rate) {
                best += 1;
            }
        }
        best
    }

    /// Records whether a first MTP draft that was *not* verified (gated off) matched the target's
    /// next token anyway, so its confidence bucket keeps learning.
    pub fn observe_first(&mut self, conf: f32, hit: bool) {
        let hit = if hit { 1.0 } else { 0.0 };
        self.mtp_first += Self::ALPHA * (hit - self.mtp_first);
        match conf_bucket(conf) {
            Some(b) => self.mtp_conf[b] += Self::ALPHA * (hit - self.mtp_conf[b]),
            None => self.mtp_depth[0] += Self::ALPHA * (hit - self.mtp_depth[0]),
        }
    }

    /// Issue `#1635`: Zero-extra-row depth-2 bonus-token shadow calibration.
    /// Updates depth-2 MTP acceptance calibration (`mtp_conf[b]` / `mtp_depth[1]`) from the
    /// already-computed bonus token `ver[1]` without altering `mtp_first` or target output.
    pub fn observe_depth2_shadow(&mut self, conf: f32, hit: bool) {
        let hit = if hit { 1.0 } else { 0.0 };
        match conf_bucket(conf) {
            Some(b) => self.mtp_conf[b] += Self::ALPHA * (hit - self.mtp_conf[b]),
            None => self.mtp_depth[1] += Self::ALPHA * (hit - self.mtp_depth[1]),
        }
        self.last_probe_cycle = self.cycles_seen;
    }

    /// Whether depth-2 bonus-token shadow calibration is due (uses Lean-verified probe cooldown
    /// so normal high-depth `k >= 2` steps incur zero overhead).
    #[inline]
    pub fn depth2_shadow_probe_due(&self) -> bool {
        suffix_probe_cooldown_ready_1259_ir(self.cycles_seen, self.last_probe_cycle)
    }

    /// Records a verify of `drafts` that accepted the first `accepted` of them in `ms`.
    pub fn observe(&mut self, drafts: &CycleDrafts, accepted: usize, ms: f64) {
        for (d, &c) in drafts.mtp_confs.iter().enumerate() {
            if d > accepted {
                break;
            }
            let hit = if d < accepted { 1.0 } else { 0.0 };
            if d == 0 {
                self.mtp_first += Self::ALPHA * (hit - self.mtp_first);
            }
            match conf_bucket(c) {
                Some(b) => self.mtp_conf[b] += Self::ALPHA * (hit - self.mtp_conf[b]),
                None => {
                    if let Some(p) = self.mtp_depth.get_mut(d) {
                        *p += Self::ALPHA * (hit - *p);
                    }
                }
            }
        }
        if let Some((tier, n)) = drafts.suffix {
            let m = drafts.mtp_confs.len();
            for d in m..m + n {
                if d > accepted {
                    break;
                }
                let hit = if d < accepted { 1.0 } else { 0.0 };
                let q = &mut self.suffix_accept[tier];
                *q += Self::ALPHA * (hit - *q);
            }
        }
        let total_drafts = drafts.drafts();
        if suffix_exact_full_accept_1259_ir(total_drafts as u64, accepted as u64) {
            self.accept_streak = self.accept_streak.saturating_add(1);
        } else {
            self.accept_streak = 0;
        }
        let b = suffix_clamp_verify_b_1259_ir((total_drafts + 1) as u64) as usize;
        self.time_model.observe_split(drafts.mtp_confs.len(), b, ms);
        self.cycles_seen = self.cycles_seen.saturating_add(1);
        if ms.is_finite() && ms > 0.0 {
            let obs_rate = ((accepted + 1) as f64) / ms;
            if suffix_is_solo_b_1259_ir(b as u64) {
                if self.solo_rate_ewma <= 0.0 {
                    self.solo_rate_ewma = obs_rate;
                } else {
                    self.solo_rate_ewma += Self::ALPHA * (obs_rate - self.solo_rate_ewma);
                }
            } else {
                self.spec_cycles_seen = self.spec_cycles_seen.saturating_add(1);
                if self.spec_rate_ewma <= 0.0 {
                    self.spec_rate_ewma = obs_rate;
                } else {
                    self.spec_rate_ewma += Self::ALPHA * (obs_rate - self.spec_rate_ewma);
                }
                // Issue #383 Track 3: Compare realized speculative tok/ms against Solo baseline
                // (observed `B = 1` EWMA if available, else parametric `1 / t_base`).
                let solo_ref = if self.solo_rate_ewma > 0.0 {
                    self.solo_rate_ewma
                } else {
                    1.0 / self.time_model.t_base.max(0.25)
                };
                if suffix_spec_guard_trigger_1259_ir(self.spec_cycles_seen)
                    && self.spec_rate_ewma < solo_ref * 0.99
                {
                    // Fall back to Solo (`K = 0`) for 32 cycles before re-probing.
                    self.solo_guard_until = suffix_solo_guard_until_1259_ir(self.cycles_seen);
                }
            }
        }
        if suffix_probe_cooldown_ready_1259_ir(self.cycles_seen, self.last_probe_cycle)
            && drafts.drafts() >= 2
        {
            self.last_probe_cycle = self.cycles_seen;
        }
    }
}

/// Issue #715 (`kindlingai/tessera#2848` clean-room design):
/// `0-TV` High-`M` Dirac Suffix scaler (`suffix_max = 64..160`) with cold-probe protection and
/// monotone `verify_ms(rows)` cost-benefit gating.
pub const HIGH_M_SUFFIX_MIN: usize = SUFFIX_HIGH_M_MIN_SSOT;
pub const HIGH_M_SUFFIX_MAX: usize = SUFFIX_HIGH_M_MAX_SSOT;
pub const COLD_PROBE_MAX_SUFFIX: usize = SUFFIX_COLD_PROBE_MAX_SSOT;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiracSuffixScaler {
    streak: usize,
    current_cap: usize,
    max_cap: usize,
}

impl Default for DiracSuffixScaler {
    fn default() -> Self {
        Self::new(HIGH_M_SUFFIX_MAX)
    }
}

impl DiracSuffixScaler {
    /// Progressive ramp schedule (`<= 6` rounds to reach `160`).
    const RAMP_STEPS: [usize; 6] = [15, 32, 64, 96, 128, 160];

    pub fn new(max_cap: usize) -> Self {
        Self {
            streak: 0,
            current_cap: SUFFIX_COLD_PROBE_MAX_SSOT,
            max_cap: suffix_dirac_clamp_max_cap_1259_ir(max_cap as u64) as usize,
        }
    }

    #[inline]
    pub fn streak(&self) -> usize {
        self.streak
    }

    #[inline]
    pub fn current_cap(&self) -> usize {
        self.current_cap
    }

    /// Computes the effective suffix draft cap for the next round given backward `match_len`
    /// and a monotone `verify_ms(rows)` latency curve:
    /// - Cold probe (`streak == 0`): stays `<= COLD_PROBE_MAX_SUFFIX` (`15`), zero overhead.
    /// - Short match `< 8` with `streak <= 1`: clamped `<= 32`.
    /// - Sustained streak: scales up to `64..160` while `tok / verify_ms(1 + k)` remains optimal.
    pub fn effective_cap(&self, match_len: usize, verify_ms: impl Fn(usize) -> f64) -> usize {
        let cap = suffix_dirac_cap_1259_ir(
            self.streak as u64,
            self.current_cap as u64,
            self.max_cap as u64,
            match_len as u64,
        ) as usize;
        if suffix_is_first_obs_1259_ir(self.streak as u64) {
            return cap;
        }
        // Cost-benefit check along monotone `verify_ms(1 + k)` curve: stop expanding if
        // throughput `(1 + k) / verify_ms(1 + k)` drops below the previous step.
        let mut best_k = COLD_PROBE_MAX_SUFFIX.min(cap);
        let mut best_tp = (1 + best_k) as f64 / verify_ms(1 + best_k).max(1e-6);
        for &step_k in &Self::RAMP_STEPS {
            if !suffix_dirac_step_eligible_1259_ir(step_k as u64, best_k as u64, cap as u64) {
                continue;
            }
            let tp = (1 + step_k) as f64 / verify_ms(1 + step_k).max(1e-6);
            if tp >= best_tp {
                best_tp = tp;
                best_k = step_k;
            } else {
                break;
            }
        }
        best_k
    }

    /// Returns the ordered High-`M` suffix verify bucket sizes (`s + 1`) to pre-warm up at
    /// engine load time (`#742` / Tessera `#2889`), strictly bounded by
    /// `min(suffix_max + 1, chunk_cap, max_ctx, 256)`.
    pub fn warmup_buckets(suffix_max: usize, chunk_cap: usize, max_ctx: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for &s in &Self::RAMP_STEPS {
            let b = s + 1;
            if b <= suffix_dirac_warmup_upper_1259_ir(
                suffix_max as u64,
                chunk_cap as u64,
                max_ctx as u64,
            ) as usize
            {
                out.push(b);
            }
        }
        out
    }

    /// Updates streak & cap from verifier outcome (`drafted`, `accepted`):
    /// - Full acceptance (`accepted >= drafted && drafted > 0`): advances along ramp (`<= 6` rounds to `160`).
    /// - Any partial rejection (`accepted < drafted`): immediately collapses to `COLD_PROBE_MAX_SUFFIX`.
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if suffix_dirac_full_accept_1259_ir(drafted as u64, accepted as u64) {
            self.streak = self.streak.saturating_add(1);
            let idx = self.streak.min(Self::RAMP_STEPS.len() - 1);
            self.current_cap = Self::RAMP_STEPS[idx].min(self.max_cap);
        } else {
            self.streak = 0;
            self.current_cap = COLD_PROBE_MAX_SUFFIX.min(self.max_cap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_non_regression_guard_falls_back_to_solo_when_spec_slower() {
        let mut p = DraftPolicy::new(8);
        // Establish Solo baseline at 6.0 ms/tok (`0.1667 tok/ms`)
        let solo = CycleDrafts::default();
        for _ in 0..4 {
            p.observe(&solo, 0, 6.0);
        }
        assert!(!p.solo_guard_active());
        // Feed 10 slow speculative cycles (`B = 2` taking 14 ms for 1.5 tokens = `0.107 tok/ms` < Solo!)
        let spec = CycleDrafts {
            mtp_confs: vec![0.9],
            suffix: None,
        };
        for i in 0..10 {
            p.observe(&spec, i % 2, 14.0);
        }
        assert!(
            p.solo_guard_active(),
            "guard must engage when realized spec rate < solo rate"
        );
        assert!(!p.keep_mtp_draft(1, 1.0, 0.95));
    }

    #[test]
    fn proposes_the_continuation_of_the_latest_earlier_match() {
        // "a b c d e f" ... later "c d e" -> propose "f g".
        let mut d = SuffixDrafter::with_history(&[1, 2, 3, 4, 5, 6, 7, 9, 9, 3, 4, 5]);
        let p = d.propose(7).unwrap();
        assert_eq!(p.tokens, vec![6, 7, 9, 9, 3, 4, 5]);
        assert_eq!(p.match_len, 3);
        // A longer, more recent match wins over an older one and caps at `max_len`.
        d.extend(&[6, 7, 9, 9, 3, 4, 5]);
        let p = d.propose(2).unwrap();
        assert_eq!(p.tokens, vec![6, 7]);
        assert!(p.match_len >= 8, "{}", p.match_len);
    }

    #[test]
    fn no_proposal_without_a_recurring_trigram() {
        let d = SuffixDrafter::with_history(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(d.propose(7).is_none());
        assert!(SuffixDrafter::new().propose(7).is_none());
        let d = SuffixDrafter::with_history(&[1, 2, 3, 1, 2]);
        assert!(d.propose(7).is_none(), "a bigram is not enough");
    }

    #[test]
    fn the_current_suffix_never_matches_itself() {
        // The only occurrence of the trigram is the suffix itself.
        let d = SuffixDrafter::with_history(&[5, 1, 2, 3]);
        assert!(d.propose(3).is_none());
        // Repeated token runs propose the run's continuation, bounded by the history.
        let d = SuffixDrafter::with_history(&[7, 7, 7, 7]);
        assert_eq!(d.propose(7).unwrap().tokens, vec![7]);
    }

    #[test]
    fn hash_collisions_are_rejected_by_token_comparison() {
        let mut d = SuffixDrafter::with_history(&[1, 2, 3, 4, 10, 11, 12]);
        // Corrupt the index so the suffix hash points at a non-matching earlier n-gram.
        let key = ngram_hash(&[10, 11, 12]);
        d.index[2].insert(key, 3);
        assert!(d.propose(7).is_none());
    }

    #[test]
    fn incremental_and_bulk_histories_agree() {
        let toks: Vec<u32> = (0..500).map(|i| (i * 7 % 13) as u32).collect();
        let mut a = SuffixDrafter::new();
        for (i, &t) in toks.iter().enumerate() {
            a.push(t);
            let b = SuffixDrafter::with_history(&toks[..=i]);
            assert_eq!(a.propose(7), b.propose(7), "at {i}");
        }
    }

    /// Cycle times as measured on RTX PRO 5000 (`forward_verify_tokens` + drafting).
    fn learn_times(p: &mut DraftPolicy) {
        for _ in 0..20 {
            for (b, ms) in [
                (2, 9.0),
                (3, 12.0),
                (4, 13.5),
                (5, 18.5),
                (6, 25.5),
                (7, 31.0),
                (8, 38.5),
            ] {
                let d = CycleDrafts {
                    mtp_confs: vec![],
                    suffix: Some((3, b - 1)),
                };
                // Timing only: keep acceptance neutral by re-observing on a scratch policy.
                let mut scratch = p.clone();
                scratch.observe(&d, b - 1, ms);
                p.time_model = scratch.time_model;
                let d = CycleDrafts {
                    mtp_confs: vec![0.5; b - 1],
                    suffix: None,
                };
                let mut scratch = p.clone();
                scratch.observe(&d, 0, ms + 0.6 * (b - 2) as f64);
                p.time_model = scratch.time_model;
            }
        }
    }

    #[test]
    fn policy_prefers_long_suffix_drafts_once_they_are_accepted() {
        let mut p = DraftPolicy::new(7);
        learn_times(&mut p);
        let prop = SuffixProposal {
            tokens: vec![1, 2, 3, 4, 5, 6, 7],
            match_len: 20,
        };
        for _ in 0..40 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![],
                    suffix: Some((3, 3)),
                },
                3,
                13.5,
            );
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.6],
                    suffix: None,
                },
                0,
                9.0,
            );
        }
        let l = p.prefer_suffix(Some(&prop), 7).expect("suffix copy");
        assert!(l >= 3, "{l}");
        // A suffix tier that keeps failing falls back to MTP.
        for _ in 0..60 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![],
                    suffix: Some((3, 3)),
                },
                0,
                13.5,
            );
        }
        assert_eq!(p.prefer_suffix(Some(&prop), 7), None);
    }

    #[test]
    fn confident_mtp_drafts_run_deep_and_unsure_ones_stop() {
        let mut p = DraftPolicy::new(7);
        learn_times(&mut p);
        // Confident drafts (>= 0.999) are always accepted, unsure ones (< 0.3) never.
        for _ in 0..60 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.9995; 3],
                    suffix: None,
                },
                3,
                13.5,
            );
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.1],
                    suffix: None,
                },
                0,
                9.0,
            );
        }
        let (mut tokens, mut p_all, mut k) = (1.0, 1.0, 0);
        while k < 7 {
            let q = p.mtp_p(k, 0.9995);
            if !p.keep_mtp_draft(k + 1, tokens, p_all * q) {
                break;
            }
            p_all *= q;
            tokens += p_all;
            k += 1;
        }
        assert!(k >= 3, "confident chain stopped at {k}");
        assert!(!p.keep_mtp_draft(1, 1.0, p.mtp_p(0, 0.1)));
        assert!(!p.keep_mtp_draft(8, 1.0, 1.0), "W = 8 caps the chain");
    }

    #[test]
    fn lookup_chain_extends_an_mtp_draft_with_copied_tokens() {
        let h = [10, 11, 12, 13, 14, 15, 16, 17, 18, 50, 51, 10, 11, 12, 13];
        let d = SuffixDrafter::with_history(&h);
        // The context continues with an MTP draft `14`: `.. 12 13 14` recurs, `15 16 ..` follows.
        let prop = d.propose_after(&[14], 7).expect("chain proposal");
        assert_eq!(prop.tokens, vec![15, 16, 17, 18, 50, 51, 10]);
        assert!(prop.match_len >= 5);
        assert_eq!(d.propose_after(&[], 2).unwrap().tokens, vec![14, 15]);
        assert!(d.propose_after(&[99], 3).is_none());
        let mut p = DraftPolicy::new(7);
        learn_times(&mut p);
        for _ in 0..40 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.99],
                    suffix: Some((2, 3)),
                },
                4,
                13.5,
            );
        }
        assert!(p.chain_len(&prop, 1, 6, 1.0 + 0.99, 0.99) >= 2);
    }

    #[test]
    fn censored_bandit_spike_recovers_to_wide_k_ge_5() {
        let mut p = DraftPolicy::new(7);
        // Simulate a fast, flat verify curve where wide K >= 5 is optimal (e.g. resident GPU)
        for _ in 0..8 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.9995; 5],
                    suffix: None,
                },
                5,
                8.0,
            );
        }
        // Inject a severe 6x transient latency spike at B = 6 (clock ramp / LRU cold miss)
        p.observe(
            &CycleDrafts {
                mtp_confs: vec![0.9995; 5],
                suffix: None,
            },
            5,
            48.0,
        );
        // Now run only narrow cycles (B = 2, 3) at normal fast latency — under independent
        // per-width averages B = 6 would remain permanently poisoned; under ParametricTimeModel
        // the shared curve recovers within a few cycles and re-enables K >= 5!
        for _ in 0..10 {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.9995; 1],
                    suffix: None,
                },
                1,
                6.2,
            );
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.9995; 2],
                    suffix: None,
                },
                2,
                6.8,
            );
        }
        let (mut tokens, mut p_all, mut k) = (1.0, 1.0, 0);
        while k < 7 {
            let q = p.mtp_p(k, 0.9995);
            if !p.keep_mtp_draft(k + 1, tokens, p_all * q) {
                break;
            }
            p_all *= q;
            tokens += p_all;
            k += 1;
        }
        assert!(
            k >= 5,
            "ParametricTimeModel must recover from cold spike to K >= 5, got K = {k} (model={:?})",
            p.time_model()
        );
    }

    #[test]
    fn parametric_time_model_is_monotone() {
        let mut p = DraftPolicy::new(7);
        for (i, ms) in [6.0, 40.0, 7.5, 9.0, 11.0, 8.2, 13.0]
            .into_iter()
            .enumerate()
        {
            p.observe(
                &CycleDrafts {
                    mtp_confs: vec![0.9; (i % 5) + 1],
                    suffix: None,
                },
                1,
                ms,
            );
        }
        for src in 0..2 {
            for b in 1..8 {
                assert!(
                    p.time_ms(src, b) <= p.time_ms(src, b + 1) + 1e-9,
                    "non-monotone time_ms at src={src}, b={b}: {} > {}",
                    p.time_ms(src, b),
                    p.time_ms(src, b + 1)
                );
            }
        }
    }

    #[test]
    fn mode_hysteresis_suppresses_chatter() {
        let mut p = DraftPolicy::new(7);
        assert_eq!(p.mode(), ContextMode::Prose);
        p.observe_context_hint(true);
        assert_eq!(p.mode(), ContextMode::Prose);
        p.observe_context_hint(true);
        assert_eq!(p.mode(), ContextMode::Structured);
        // Single prose token inside a code block must NOT flip mode back.
        p.observe_context_hint(false);
        p.observe_context_hint(false);
        p.observe_context_hint(false);
        assert_eq!(p.mode(), ContextMode::Structured);
        p.observe_context_hint(false);
        assert_eq!(p.mode(), ContextMode::Prose);
    }

    #[test]
    fn streak_gated_suffix_lookahead_doubles_on_streak_and_resets_on_partial_reject() {
        let mut p = DraftPolicy::new(7);
        assert_eq!(p.accept_streak(), 0);
        assert_eq!(p.streak_gated_suffix_cap(4), 4);

        // 1st full accept -> streak = 1 (< 2), still base cap
        let full4 = CycleDrafts {
            mtp_confs: vec![],
            suffix: Some((3, 4)),
        };
        p.observe(&full4, 4, 8.0);
        assert_eq!(p.accept_streak(), 1);
        assert_eq!(p.streak_gated_suffix_cap(4), 4);

        // 2nd consecutive full accept -> streak = 2 (>= 2), unlocks 2x lookahead (clamped <= 15)
        p.observe(&full4, 4, 8.0);
        assert_eq!(p.accept_streak(), 2);
        assert_eq!(p.streak_gated_suffix_cap(4), 8);
        assert_eq!(p.streak_gated_suffix_cap(10), MAX_SUFFIX_DRAFT);

        // Any partial rejection immediately resets streak to 0 and collapses back to base cap
        p.observe(&full4, 2, 8.0);
        assert_eq!(p.accept_streak(), 0);
        assert_eq!(p.streak_gated_suffix_cap(4), 4);
    }

    #[test]
    fn dirac_suffix_scaler_ramps_to_160_and_decays_on_partial_reject_715() {
        let mut s = DiracSuffixScaler::new(HIGH_M_SUFFIX_MAX);
        let verify_ms = |rows: usize| 3.5 + 0.02 * (rows as f64);

        // Cold probe: stays at legacy <= 15 (zero overhead).
        assert_eq!(s.effective_cap(4, verify_ms), COLD_PROBE_MAX_SUFFIX);
        assert_eq!(s.effective_cap(16, verify_ms), COLD_PROBE_MAX_SUFFIX);

        // Ramp over 5 consecutive full accepts -> reaches 160 in <= 6 rounds.
        let mut caps = Vec::new();
        for _ in 0..5 {
            let cap = s.effective_cap(16, verify_ms);
            s.observe(cap, cap);
            caps.push(s.effective_cap(16, verify_ms));
        }
        assert_eq!(caps, vec![32, 64, 96, 128, 160]);

        // Short match (< 8) at streak == 1 is clamped <= 32.
        let mut s2 = DiracSuffixScaler::new(HIGH_M_SUFFIX_MAX);
        s2.observe(15, 15);
        assert!(s2.effective_cap(4, verify_ms) <= 32);

        // Partial rejection immediately collapses back to 15.
        s.observe(160, 120);
        assert_eq!(s.streak(), 0);
        assert_eq!(s.effective_cap(16, verify_ms), COLD_PROBE_MAX_SUFFIX);
    }

    #[test]
    fn dirac_suffix_warmup_buckets_bounded_and_monotone_742() {
        assert_eq!(
            DiracSuffixScaler::warmup_buckets(HIGH_M_SUFFIX_MAX, 256, 65_536),
            vec![16, 33, 65, 97, 129, 161]
        );
        assert_eq!(
            DiracSuffixScaler::warmup_buckets(HIGH_M_SUFFIX_MAX, 128, 65_536),
            vec![16, 33, 65, 97]
        );
        assert_eq!(
            DiracSuffixScaler::warmup_buckets(COLD_PROBE_MAX_SUFFIX, 256, 65_536),
            vec![16]
        );
        assert_eq!(
            DiracSuffixScaler::warmup_buckets(HIGH_M_SUFFIX_MAX, 256, 8),
            Vec::<usize>::new()
        );
        for &(smax, cap, ctx) in &[(160, 256, 65_536), (128, 128, 1024), (64, 96, 64)] {
            let b = DiracSuffixScaler::warmup_buckets(smax, cap, ctx);
            let upper = (smax + 1).min(cap).min(ctx).min(256);
            assert!(b.iter().all(|&x| x <= upper && x <= 256));
            assert!(b.windows(2).all(|w| w[0] < w[1]));
        }
    }

    /// Real Red->Green test for Issue `#912` (`Basalt #2682` clean-room):
    /// Block A (`prefix_A + shared_8gram_X + cont_A`) appears earlier in history than Block B
    /// (`prefix_B + shared_8gram_X + cont_B`). Because `index[8]` overwrites with the latest
    /// occurrence (Block B), a stateless drafter jumps to `cont_B` (`0%` acceptance) as soon as
    /// `shared_8gram_X` is emitted, whereas the stateful `SuffixCursor` stays locked onto Block A
    /// (`100%` acceptance), remains idempotent under repeated `propose()`, and resets on mismatch.
    #[test]
    fn stateful_cursor_beats_duplicate_ngram_jump_and_is_idempotent_912() {
        let prefix_a: Vec<u32> = (100..112).collect();
        let shared_x: Vec<u32> = (500..508).collect();
        let cont_a: Vec<u32> = (200..216).collect();
        let prefix_b: Vec<u32> = (300..312).collect();
        let cont_b: Vec<u32> = (400..416).collect();

        let mut prompt = Vec::new();
        prompt.extend_from_slice(&prefix_a);
        prompt.extend_from_slice(&shared_x);
        prompt.extend_from_slice(&cont_a);
        prompt.push(999);
        prompt.extend_from_slice(&prefix_b);
        prompt.extend_from_slice(&shared_x);
        prompt.extend_from_slice(&cont_b);
        prompt.push(998);
        // Generation starts copying `prefix_a`
        prompt.extend_from_slice(&prefix_a);

        let mut stateless = SuffixDrafter::with_history(&prompt);
        let mut stateful = SuffixDrafter::with_history(&prompt);

        // Anchor stateful cursor in Block A right after `prefix_a`.
        let (p0, anchor0) = stateful
            .propose_with_anchor(&[], 8)
            .expect("initial anchor in A");
        assert_eq!(p0.tokens, shared_x);
        stateful.arm_cursor(anchor0, p0.match_len);
        // Repeated read-only `propose` must be strictly idempotent (never double-advance cursor!).
        let c_before = stateful.cursor();
        assert_eq!(stateful.propose(8).unwrap().tokens, shared_x);
        assert_eq!(stateful.propose(8).unwrap().tokens, shared_x);
        assert_eq!(stateful.cursor(), c_before);

        // Emit `shared_x` (verified accepted tokens).
        stateless.extend(&shared_x);
        stateful.extend(&shared_x);

        // Red baseline (stateless): latest index for `shared_x` points to Block B -> 0/8 match vs `cont_a`!
        let p_stateless = stateless.propose(8).expect("stateless proposal");
        assert_eq!(
            p_stateless.tokens,
            cont_b[..8],
            "stateless index must jump to later duplicate Block B"
        );
        assert_ne!(p_stateless.tokens[0], cont_a[0]);

        // Green (`#912` stateful cursor): stays locked onto Block A -> 8/8 (`100%`) match vs `cont_a`!
        let p_stateful = stateful.propose(8).expect("stateful proposal");
        assert_eq!(
            p_stateful.tokens,
            cont_a[..8],
            "stateful SuffixCursor must stay locked onto Block A across duplicate 8-gram"
        );

        // Mismatch immediately clears cursor and falls back cleanly.
        stateful.push(777_777);
        assert!(
            stateful.cursor().is_none(),
            "mismatch must reset cursor to None"
        );
    }
}
