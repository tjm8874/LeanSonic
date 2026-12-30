//! Clean-room Repeat / Periodic-Cycle / Constant-Step / Periodic-Step Greedy Pattern
//! Extrapolation Lookup (`#1297`).
//!
//! Zero weights, zero GPU memory, zero CUDA kernel launches. Strictly gated by Lean 4 `LowRustIR`
//! (`spec/LeanSonic/Proofs/SpecVerify/PatternExtrap1297.lean`):
//! - Unconditionally disabled when `!is_greedy` (`temperature > 0`), `has_grammar_conflict`, or
//!   `rem_ctx < 2` (`pattern_extrap_non_greedy_disabled_1297`).
//! - Every extrapolated constant-step token is checked for overflow/underflow and strict vocabulary
//!   closure `< vocab_size` (`pattern_next_step_token_vocab_closure_1297`).
//! - Verify window width is bounded by `pattern_verify_window_len_1297_ir` (`<= 32`).
//!
//! Conceptual attribution: `jesdga95/basalt` (MIT License, PR `#3741`). No code was copied.
//! See `CREDITS.md`.

use crate::generated_low_ir::{
    pattern_cycle_min_match_1297_ir, pattern_extrap_enabled_1297_ir,
    pattern_next_step_token_1297_ir, pattern_next_step_valid_1297_ir,
    pattern_verify_window_len_1297_ir,
};
use crate::generated_spec::{
    MG_HYBRID_DIRECT_MIN_MATCH_1662_SSOT, MG_HYBRID_GAPPED_MIN_MATCH_1662_SSOT,
    MG_HYBRID_SEARCH_WINDOW_1662_SSOT, PATTERN_CYCLE_MAX_PERIOD_SSOT, PATTERN_EXTRAP_MAX_LEN_SSOT,
    PATTERN_PERIODIC_STEP_MAX_PERIOD_SSOT, PATTERN_REPEAT_MIN_RUN_SSOT,
    PATTERN_STEP_MAX_DELTA_SSOT, PATTERN_STEP_MIN_RUN_SSOT,
};

/// Kind of deterministic pattern matched at the tail of the committed token stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternKind {
    /// Constant single-token repetition (`[t, t, t, ...]`).
    Repeat,
    /// Exact short-period cycle (`2 <= p <= 16`, confirmed over `>= max(2p, p + 2)` tokens).
    PeriodicCycle(usize),
    /// Direct constant-step token ID progression (`1 <= |delta| <= 16`, `>= 3` consecutive steps).
    ConstantStep(i64),
    /// Repeating template (`2 <= p <= 32`) with one or more constant-step variable slots
    /// (e.g., sequential JSON records `{"id": 1, ...}, {"id": 2, ...}, {"id": 3, ...}`).
    PeriodicStep(usize),
}

/// Deterministic zero-weight pattern extrapolation proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatternProposal {
    pub tokens: Vec<u32>,
    /// Confirmed trailing evidence length (tokens).
    pub match_len: usize,
    pub kind: PatternKind,
}

/// Runtime opt-out switch (`LEANSONIC_PATTERN_EXTRAP=0` disables; default enabled).
#[inline]
pub fn pattern_extrap_env_enabled() -> bool {
    !matches!(
        std::env::var("LEANSONIC_PATTERN_EXTRAP")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// Extrapolates up to `max_len` tokens (`<= PATTERN_EXTRAP_MAX_LEN_SSOT = 31`) from the combined
/// stream `history ++ extra` when a deterministic Repeat, Periodic Cycle, Constant-Step, or
/// Periodic-Step pattern is confirmed at the tail.
///
/// Strictly returns `None` if `!is_greedy` (`temperature > 0`), `has_grammar_conflict`, `rem_ctx < 2`,
/// `max_len == 0`, `vocab_size == 0`, or no pattern meets its confirmation threshold.
pub fn extrapolate_pattern_tokens(
    history: &[u32],
    extra: &[u32],
    max_len: usize,
    vocab_size: usize,
    is_greedy: bool,
    has_grammar_conflict: bool,
    rem_ctx: usize,
) -> Option<PatternProposal> {
    if !pattern_extrap_enabled_1297_ir(is_greedy, has_grammar_conflict, rem_ctx as u64)
        || vocab_size == 0
    {
        return None;
    }
    let win = pattern_verify_window_len_1297_ir(
        max_len as u64,
        (max_len.saturating_add(1)) as u64,
        rem_ctx as u64,
        (PATTERN_EXTRAP_MAX_LEN_SSOT + 1) as u64,
    ) as usize;
    let draft_cap = win.saturating_sub(1);
    if draft_cap == 0 {
        return None;
    }

    let h_len = history.len();
    let total = h_len + extra.len();
    if total < PATTERN_REPEAT_MIN_RUN_SSOT {
        return None;
    }
    let at = |idx: usize| -> u32 {
        if idx < h_len {
            history[idx]
        } else {
            extra[idx - h_len]
        }
    };

    // 1. Repeat (p = 1): trailing `r >= PATTERN_REPEAT_MIN_RUN_SSOT` (3) identical tokens.
    let last = at(total - 1);
    if (last as usize) < vocab_size {
        let mut r = 1usize;
        while r < total && at(total - 1 - r) == last {
            r += 1;
            if r >= 64 {
                break;
            }
        }
        if r >= PATTERN_REPEAT_MIN_RUN_SSOT {
            return Some(PatternProposal {
                tokens: vec![last; draft_cap],
                match_len: r,
                kind: PatternKind::Repeat,
            });
        }
    }

    // 2. Periodic Cycle (`2 <= p <= PATTERN_CYCLE_MAX_PERIOD_SSOT = 16`):
    //    confirmed over `m >= max(2 * p, p + 2)` trailing tokens.
    for p in 2..=PATTERN_CYCLE_MAX_PERIOD_SSOT {
        let min_m = pattern_cycle_min_match_1297_ir(p as u64) as usize;
        if total < min_m {
            continue;
        }
        let mut ok = true;
        for i in 0..min_m {
            if at(total - 1 - i) != at(total - 1 - (i % p)) {
                ok = false;
                break;
            }
        }
        if ok {
            let mut m = min_m;
            while m < total && m < 128 && at(total - 1 - m) == at(total - 1 - (m % p)) {
                m += 1;
            }
            let mut tokens = Vec::with_capacity(draft_cap);
            for j in 0..draft_cap {
                let tok = at(total - p + (j % p));
                if (tok as usize) >= vocab_size {
                    break;
                }
                tokens.push(tok);
            }
            if !tokens.is_empty() {
                return Some(PatternProposal {
                    tokens,
                    match_len: m,
                    kind: PatternKind::PeriodicCycle(p),
                });
            }
        }
    }

    // 3. Direct Constant-Step Progression (`p = 1`, `delta != 0`, `|delta| <= 16`, `>= 3` consecutive steps).
    if total >= PATTERN_STEP_MIN_RUN_SSOT {
        let t_last = i64::from(at(total - 1));
        let t_prev = i64::from(at(total - 2));
        let delta = t_last - t_prev;
        let delta_abs = delta.unsigned_abs();
        if delta != 0 && delta_abs <= PATTERN_STEP_MAX_DELTA_SSOT as u64 {
            let mut run = 2usize;
            while run < total && run < 32 {
                let a = i64::from(at(total - run));
                let b = i64::from(at(total - run - 1));
                if a - b == delta {
                    run += 1;
                } else {
                    break;
                }
            }
            if run >= PATTERN_STEP_MIN_RUN_SSOT {
                let is_neg = delta < 0;
                // Cap single-token numeric progressions at 9 forward steps to avoid overshooting
                // single-digit decimal carry boundaries (`0..9`).
                let step_cap = draft_cap.min(9);
                let mut cur = at(total - 1) as u64;
                let mut tokens = Vec::with_capacity(step_cap);
                for _ in 0..step_cap {
                    if !pattern_next_step_valid_1297_ir(cur, delta_abs, is_neg, vocab_size as u64) {
                        break;
                    }
                    let next =
                        pattern_next_step_token_1297_ir(cur, delta_abs, is_neg, vocab_size as u64);
                    if next >= vocab_size as u64 {
                        break;
                    }
                    tokens.push(next as u32);
                    cur = next;
                }
                if !tokens.is_empty() {
                    return Some(PatternProposal {
                        tokens,
                        match_len: run,
                        kind: PatternKind::ConstantStep(delta),
                    });
                }
            }
        }
    }

    // 4. Strided Periodic-Step (`2 <= p <= PATTERN_PERIODIC_STEP_MAX_PERIOD_SSOT = 32`):
    //    Confirmed over 3 full periods (`total >= 3 * p`) where every phase `j ∈ [0, p)` has
    //    constant delta `d_j = t[L - p + j] - t[L - 2p + j] == t[L - 2p + j] - t[L - 3p + j]`
    //    with `|d_j| <= 16`, at least one phase has `d_j != 0`, and stepping slots are sparse
    //    (`<= 3` variable slots per period, covering JSON `id`/`index`/`line` templates!).
    let mut deltas = [0i64; PATTERN_PERIODIC_STEP_MAX_PERIOD_SSOT];
    for p in 2..=PATTERN_PERIODIC_STEP_MAX_PERIOD_SSOT {
        if total < 3 * p {
            continue;
        }
        let mut ok = true;
        let mut n_step_slots = 0usize;
        for (j, slot) in deltas.iter_mut().enumerate().take(p) {
            let v2 = i64::from(at(total - p + j));
            let v1 = i64::from(at(total - 2 * p + j));
            let v0 = i64::from(at(total - 3 * p + j));
            let d1 = v2 - v1;
            let d0 = v1 - v0;
            if d1 != d0 || d1.unsigned_abs() > PATTERN_STEP_MAX_DELTA_SSOT as u64 {
                ok = false;
                break;
            }
            if d1 != 0 {
                n_step_slots += 1;
                if n_step_slots > 3 {
                    ok = false;
                    break;
                }
            }
            *slot = d1;
        }
        if !ok || n_step_slots == 0 {
            continue;
        }
        // Maintain per-phase current value initialized to the latest period `[total - p .. total)`.
        let mut phase_val = [0u64; PATTERN_PERIODIC_STEP_MAX_PERIOD_SSOT];
        for (j, slot) in phase_val.iter_mut().enumerate().take(p) {
            *slot = at(total - p + j) as u64;
        }
        let mut tokens = Vec::with_capacity(draft_cap);
        let mut step_cycles = 0usize;
        for j in 0..draft_cap {
            let ph = j % p;
            if ph == 0 {
                step_cycles += 1;
                // Stop after 6 extrapolated record cycles to prevent carry drift on decimal IDs.
                if step_cycles > 6 {
                    break;
                }
            }
            let d = deltas[ph];
            let next = if d == 0 {
                let v = phase_val[ph];
                if v >= vocab_size as u64 {
                    break;
                }
                v
            } else {
                let d_abs = d.unsigned_abs();
                let is_neg = d < 0;
                if !pattern_next_step_valid_1297_ir(phase_val[ph], d_abs, is_neg, vocab_size as u64)
                {
                    break;
                }
                let nv = pattern_next_step_token_1297_ir(
                    phase_val[ph],
                    d_abs,
                    is_neg,
                    vocab_size as u64,
                );
                if nv >= vocab_size as u64 {
                    break;
                }
                nv
            };
            phase_val[ph] = next;
            tokens.push(next as u32);
        }
        if !tokens.is_empty() {
            return Some(PatternProposal {
                tokens,
                match_len: 3 * p,
                kind: PatternKind::PeriodicStep(p),
            });
        }
    }

    None
}

/// Deterministic zero-weight verbatim suffix copy with periodic wrap-around (`#1311`).
/// Finds the latest earlier occurrence of the current suffix with exact match length `>= min_match`
/// inside `history` (scanning up to 2048 trailing tokens, `O(1)` heap overhead) and extrapolates up
/// to `max_draft` tokens via `history[src_pos + (k % (len - src_pos))]`.
pub fn extrapolate_verbatim_suffix_tokens(
    history: &[u32],
    min_match: usize,
    max_draft: usize,
) -> Option<Vec<u32>> {
    let n = history.len();
    if min_match < 4 || n <= min_match || max_draft == 0 {
        return None;
    }
    let last0 = history[n - 1];
    let last1 = history[n - 2];
    let last2 = history[n - 3];
    let last3 = history[n - 4];
    let search_lo = n.saturating_sub(2048).max(min_match);
    for end in (search_lo..n).rev() {
        if history[end - 1] != last0
            || history[end - 2] != last1
            || history[end - 3] != last2
            || history[end - 4] != last3
        {
            continue;
        }
        let mut m = 4usize;
        while m < min_match && history[end - 1 - m] == history[n - 1 - m] {
            m += 1;
        }
        if m >= min_match {
            let avail = n - end;
            let mut out = Vec::with_capacity(max_draft);
            for k in 0..max_draft {
                out.push(history[end + (k % avail)]);
            }
            return Some(out);
        }
    }
    None
}

/// Issue `#1662`: Hybrid post-`DFlash-2` N-gram suffix extension over `history ++ extra`
/// (`extra` = the `15` neural draft tokens `d_1..d_15`).
///
/// Combines:
/// 1. Direct longest backward suffix match (`match_len >= MG_HYBRID_DIRECT_MIN_MATCH_1662_SSOT = 5`,
///    or `4`-gram fallback if no gapped template scores higher) within the trailing
///    `MG_HYBRID_SEARCH_WINDOW_1662_SSOT` (`2048`) tokens.
/// 2. Gapped variable-slot template re-synchronization: matches a `>= 5`-token template prefix
///    before a 1- or 2-token variable span (`g_new ∈ {1, 2}`, e.g. BPE multi-digit IDs/values)
///    whose subsequent `a ∈ {1, 2, 3}` delimiter tokens re-synchronize after `g_old ∈ {1, 2}`
///    tokens in the historical template; when `g_old == 1 && g_new == 1`, substitutes `new_var`
///    at locally context-matched repeats (`left == full[end - 1] && right == full[end + 1]`).
pub fn extrapolate_hybrid_suffix_1662(
    history: &[u32],
    extra: &[u32],
    max_ext: usize,
) -> Option<Vec<u32>> {
    let h_len = history.len();
    let n = h_len + extra.len();
    if n < 8 || max_ext == 0 {
        return None;
    }
    let at = |idx: usize| -> u32 {
        if idx < h_len {
            history[idx]
        } else {
            extra[idx - h_len]
        }
    };
    let lo = n.saturating_sub(MG_HYBRID_SEARCH_WINDOW_1662_SSOT).max(4);

    // 1. Direct >= 4-gram backward scan, tracking longest backward match `best_m`.
    let mut best_m = 0usize;
    let mut best_src = 0usize;
    let mut have_direct = false;
    let t0 = at(n - 1);
    let t1 = at(n - 2);
    let t2 = at(n - 3);
    let t3 = at(n - 4);
    for end in (lo..n).rev() {
        if at(end - 1) == t0 && at(end - 2) == t1 && at(end - 3) == t2 && at(end - 4) == t3 {
            let mut m = 4usize;
            while m < 128 && end > m && n > m && at(end - 1 - m) == at(n - 1 - m) {
                m += 1;
            }
            if m > best_m {
                best_m = m;
                best_src = end;
                have_direct = true;
            }
        }
    }
    if have_direct && best_m >= MG_HYBRID_DIRECT_MIN_MATCH_1662_SSOT {
        let avail = n - best_src;
        let mut out = Vec::with_capacity(max_ext);
        for k in 0..max_ext {
            out.push(at(best_src + (k % avail)));
        }
        return Some(out);
    }

    // 2. Gapped template re-sync: [>=5-gram prefix] + [new_var (1..=2)] + [re-sync tail (1..=3)]
    struct GappedPlan {
        src: usize,
        var_pair: Option<(u32, u32, u32, u32)>,
    }
    let mut best_score = 0usize;
    let mut best_plan: Option<GappedPlan> = None;
    for a in 1usize..=3 {
        for g_new in 1usize..=2 {
            let Some(p_end) = n.checked_sub(a + g_new) else {
                continue;
            };
            if p_end < MG_HYBRID_GAPPED_MIN_MATCH_1662_SSOT {
                continue;
            }
            let p0 = at(p_end - 1);
            let p1 = at(p_end - 2);
            let p2 = at(p_end - 3);
            let p3 = at(p_end - 4);
            let scan_lo = lo.max(MG_HYBRID_GAPPED_MIN_MATCH_1662_SSOT).min(p_end);
            for end in (scan_lo..p_end).rev() {
                if at(end - 1) != p0 || at(end - 2) != p1 || at(end - 3) != p2 || at(end - 4) != p3
                {
                    continue;
                }
                for g_old in 1usize..=2 {
                    let src = end + g_old + a;
                    if src >= p_end {
                        continue;
                    }
                    let mut after_ok = true;
                    for off in 0..a {
                        if at(end + g_old + off) != at(n - a + off) {
                            after_ok = false;
                            break;
                        }
                    }
                    if !after_ok {
                        continue;
                    }
                    let mut m = 4usize;
                    while m < 128 && end > m && p_end > m && at(end - 1 - m) == at(p_end - 1 - m) {
                        m += 1;
                    }
                    if m < MG_HYBRID_GAPPED_MIN_MATCH_1662_SSOT {
                        continue;
                    }
                    let score = m + 2 * a;
                    if score > best_score {
                        best_score = score;
                        let var_pair = if g_old == 1 && g_new == 1 {
                            Some((at(end), at(p_end), at(end - 1), at(end + 1)))
                        } else {
                            None
                        };
                        best_plan = Some(GappedPlan { src, var_pair });
                    }
                }
            }
        }
    }
    if let Some(plan) = best_plan {
        let src = plan.src;
        let var_pair = plan.var_pair;
        let avail = n - src;
        let mut out = Vec::with_capacity(max_ext);
        for k in 0..max_ext {
            let idx = src + (k % avail);
            let mut tok = at(idx);
            if let Some((old_v, new_v, left_ctx, right_ctx)) = var_pair {
                if tok == old_v
                    && idx >= 1
                    && idx + 1 < n
                    && at(idx - 1) == left_ctx
                    && at(idx + 1) == right_ctx
                {
                    tok = new_v;
                }
            }
            out.push(tok);
        }
        return Some(out);
    }

    if have_direct {
        let avail = n - best_src;
        let mut out = Vec::with_capacity(max_ext);
        for k in 0..max_ext {
            out.push(at(best_src + (k % avail)));
        }
        return Some(out);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_1297_pattern_extrap_all_modes_and_guards() {
        let vocab = 1000usize;

        // 1. Non-greedy (temperature > 0) MUST return None unconditionally.
        assert!(
            extrapolate_pattern_tokens(&[7, 7, 7, 7], &[], 16, vocab, false, false, 64).is_none()
        );
        // 2. Grammar conflict MUST return None unconditionally.
        assert!(
            extrapolate_pattern_tokens(&[7, 7, 7, 7], &[], 16, vocab, true, true, 64).is_none()
        );
        // 3. Context boundary `rem_ctx == 1` (`max_ctx - 1`) MUST return None.
        assert!(
            extrapolate_pattern_tokens(&[7, 7, 7, 7], &[], 16, vocab, true, false, 1).is_none()
        );
        // `rem_ctx == 2` caps draft to 1 token (`1 + 1 == 2 <= rem_ctx`).
        let p_ctx2 =
            extrapolate_pattern_tokens(&[7, 7, 7], &[], 16, vocab, true, false, 2).unwrap();
        assert_eq!(p_ctx2.tokens, vec![7]);
        assert_eq!(p_ctx2.kind, PatternKind::Repeat);

        // 4. Repeat (p = 1)
        let p_rep =
            extrapolate_pattern_tokens(&[1, 9, 9, 9], &[], 10, vocab, true, false, 64).unwrap();
        assert_eq!(p_rep.tokens, vec![9; 10]);
        assert_eq!(p_rep.kind, PatternKind::Repeat);

        // 5. Periodic Cycle (p = 3: [10, 20, 30, 10, 20, 30])
        let p_cyc = extrapolate_pattern_tokens(
            &[99, 10, 20, 30, 10, 20, 30],
            &[],
            7,
            vocab,
            true,
            false,
            64,
        )
        .unwrap();
        assert_eq!(p_cyc.tokens, vec![10, 20, 30, 10, 20, 30, 10]);
        assert_eq!(p_cyc.kind, PatternKind::PeriodicCycle(3));

        // 6. Constant-Step (+1 and -2) + vocab upper/lower boundary stop!
        let p_step =
            extrapolate_pattern_tokens(&[500, 995, 996, 997], &[], 16, vocab, true, false, 64)
                .unwrap();
        assert_eq!(p_step.tokens, vec![998, 999]); // stops strictly before vocab=1000!
        assert_eq!(p_step.kind, PatternKind::ConstantStep(1));

        let p_neg =
            extrapolate_pattern_tokens(&[500, 7, 5, 3], &[], 16, vocab, true, false, 64).unwrap();
        assert_eq!(p_neg.tokens, vec![1]); // next would underflow `1 - 2` -> stops cleanly!
        assert_eq!(p_neg.kind, PatternKind::ConstantStep(-2));

        // 7. Strided Periodic-Step (JSON-like `{"id": 1}, {"id": 2}, {"id": 3}` -> 4, 5, 6!)
        let json_hist = [
            100, 200, 51, 300, // {"id": 1},
            100, 200, 52, 300, // {"id": 2},
            100, 200, 53, 300, // {"id": 3},
        ];
        let p_json =
            extrapolate_pattern_tokens(&json_hist, &[], 12, vocab, true, false, 64).unwrap();
        assert_eq!(
            p_json.tokens,
            vec![
                100, 200, 54, 300, // {"id": 4},
                100, 200, 55, 300, // {"id": 5},
                100, 200, 56, 300, // {"id": 6},
            ]
        );
        assert_eq!(p_json.kind, PatternKind::PeriodicStep(4));

        // 8. Normal non-patterned text returns None (zero false triggers).
        let prose = [12, 405, 88, 721, 19, 304, 650, 42, 901, 173, 55, 211];
        assert!(extrapolate_pattern_tokens(&prose, &[], 16, vocab, true, false, 64).is_none());
    }

    #[test]
    fn red_green_1662_hybrid_suffix_direct_gapped_and_var_subst() {
        // Simulated 2-record JSON where multi-digit BPE IDs (580 -> 974) are non-linear and
        // repeated inside `"id": <ID>, "name": "item_<ID>"` with identical delimiters around <ID>?
        // Note: when left/right context differs (e.g. `:` vs `_`), gapped re-sync still recovers
        // the invariant span right up to the variable slot; when left/right context matches
        // (e.g. `(` <ID> `)`), local bound-variable substitution replaces `old_v -> new_v`!
        let hist = vec![
            10, 20, 30, 40, 50,  // 5-tok prefix
            580, // old_var
            60, 70, 80, 90, 50, 580, 60, 100, 110, 120,
        ];
        // DFlash-2 drafts prefix `[10, 20, 30, 40, 50]`, new_var `974`, and re-sync delimiter `60`:
        let extra = [10u32, 20, 30, 40, 50, 974, 60];
        let ext = extrapolate_hybrid_suffix_1662(&hist, &extra, 9).expect("gapped hit");
        // Expects `[70, 80, 90, 50, 974 (substituted!), 60, 100, 110, 120]`!
        assert_eq!(ext, vec![70, 80, 90, 50, 974, 60, 100, 110, 120]);

        // Unpatterned prose returns None.
        let prose_h = [11u32, 22, 33, 44, 55, 66, 77, 88, 99, 101, 202, 303];
        let prose_e = [404u32, 505, 606, 707, 808];
        assert!(extrapolate_hybrid_suffix_1662(&prose_h, &prose_e, 16).is_none());
    }
}
