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
    mg_decimal_series_next_in_range_1675_ir, mg_decimal_series_next_val_1675_ir,
    mg_decimal_series_period_admissible_1675_ir, nc_wide_suffix_gapped_admit_1678_ir,
    pattern_cycle_min_match_1297_ir, pattern_extrap_enabled_1297_ir,
    pattern_next_step_token_1297_ir, pattern_next_step_valid_1297_ir,
    pattern_verify_window_len_1297_ir,
};
use crate::generated_spec::{
    MG_DECIMAL_SERIES_BLOCKS_1675_SSOT, MG_DECIMAL_SERIES_DRAFT_LEN_1675_SSOT,
    MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT, MG_DECIMAL_SERIES_MAX_CHANGING_1675_SSOT,
    MG_DECIMAL_SERIES_MAX_PERIOD_1675_SSOT, MG_DECIMAL_SERIES_MAX_VAL_1675_SSOT,
    MG_DECIMAL_SERIES_MIN_PERIOD_1675_SSOT, MG_HYBRID_DIRECT_MIN_MATCH_1662_SSOT,
    MG_HYBRID_GAPPED_MIN_MATCH_1662_SSOT, MG_HYBRID_SEARCH_WINDOW_1662_SSOT,
    PATTERN_CYCLE_MAX_PERIOD_SSOT, PATTERN_EXTRAP_MAX_LEN_SSOT,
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

/// Issue `#1678`: Multi-Occurrence Structured Template Synthesizer & Exact Unpredictable-Slot
/// Truncator for wide (`B <= 32`) speculative decode.
///
/// Aligns up to `8` historical occurrences of the matched direct suffix or gapped
/// `[prefix] + [var (1..=4)] + [delim (1..=4)]` template and walks synchronized cursors forward:
/// 1. **Bound Intra-Record Variable Substitution** (`"id": 137` -> `"name": "item_137"`).
/// 2. **Invariant Template Tokens** (including shared leading digits across consecutive records).
/// 3. **Variable-Length Periodic Value Cycles** (`p in 2..=6`, e.g. `"alpha"|"beta"|"gamma"` & `true|false`).
/// 4. **Constant-Step Progression** (`1 <= |delta| <= 16` across record boundaries, e.g. `137 -> 138`).
/// 5. **Exact Unpredictable-Slot Truncation** (stops right before non-linear variable fields such as
///    carry digits of `<id * 7>`, turning partial rejects into `100%` `O(1)` `DualSlotReplay` full accepts!).
pub fn extrapolate_gapped_or_min_suffix_1678(
    history: &[u32],
    extra: &[u32],
    streak: u64,
    min_direct_match: usize,
    max_ext: usize,
    vocab_size: usize,
) -> Option<(Vec<u32>, usize)> {
    extrapolate_gapped_or_min_suffix_with_decimal_1709(
        history,
        extra,
        streak,
        min_direct_match,
        max_ext,
        vocab_size,
        None,
    )
}

/// Issue `#1709`: Extends [`extrapolate_gapped_or_min_suffix_1678`] Rule 4 with optional
/// Lean-verified [`DecimalTokenTable1675`] (`0..=999` 1-token canonical BPE numbers, e.g. `tiktoken`
/// / `QwenBpe` multi-digit IDs and `id * 7` arithmetic series) plus record-boundary bound-key advance.
pub fn extrapolate_gapped_or_min_suffix_with_decimal_1709(
    history: &[u32],
    extra: &[u32],
    streak: u64,
    min_direct_match: usize,
    max_ext: usize,
    vocab_size: usize,
    decimal_table: Option<&DecimalTokenTable1675>,
) -> Option<(Vec<u32>, usize)> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct VarSlice4 {
        len: usize,
        toks: [u32; 4],
    }
    #[derive(Clone, Copy)]
    struct TemplateOcc {
        src: usize,
        old_var: Option<VarSlice4>,
        post_var_delim: u32,
    }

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
    let make_var = |start: usize, g_len: usize| -> VarSlice4 {
        let mut toks = [0u32; 4];
        for (s, dst) in toks.iter_mut().enumerate().take(g_len) {
            *dst = at(start + s);
        }
        VarSlice4 { len: g_len, toks }
    };
    let slice_matches = |pos: usize, v: VarSlice4| -> bool {
        if pos + v.len > n {
            return false;
        }
        for (s, &vt) in v.toks.iter().enumerate().take(v.len) {
            if at(pos + s) != vt {
                return false;
            }
        }
        true
    };
    let span_eq = |p0: usize, l0: usize, p1: usize, l1: usize| -> bool {
        if l0 != l1 || p0 + l0 > n || p1 + l1 > n {
            return false;
        }
        for k in 0..l0 {
            if at(p0 + k) != at(p1 + k) {
                return false;
            }
        }
        true
    };

    let lo = n.saturating_sub(MG_HYBRID_SEARCH_WINDOW_1662_SSOT).max(4);
    let mut occs: Vec<TemplateOcc> = Vec::with_capacity(8);
    let mut new_var: Option<VarSlice4> = None;
    let mut eff_match = 0usize;

    // 1. Direct suffix anchor (`>= min_direct_match`), collecting up to 8 aligned occurrences `>= 5`
    //    and recovering any immediately preceding `1..=4`-token bound variable (e.g. `", "name": "item_"`
    //    `6` tokens after `"id": 137`).
    let mut best_direct_m = 0usize;
    let mut direct_ends: Vec<(usize, usize)> = Vec::with_capacity(8);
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
            if m > best_direct_m {
                best_direct_m = m;
            }
            if m >= 5
                && direct_ends.len() < 8
                && direct_ends
                    .last()
                    .is_none_or(|&(prev_e, _)| prev_e >= end + 4)
            {
                direct_ends.push((end, m));
            }
        }
    }
    if best_direct_m >= min_direct_match.max(5) && !direct_ends.is_empty() {
        eff_match = best_direct_m;
        let m_common = direct_ends
            .iter()
            .map(|&(_, m)| m)
            .min()
            .unwrap_or(best_direct_m)
            .min(12);
        // Attempt upstream `1..=4`-token bound-variable recovery right before `n - m_common`.
        let mut recovered_nv: Option<VarSlice4> = None;
        let mut recovered_ov: Vec<Option<VarSlice4>> = vec![None; direct_ends.len()];
        if n > m_common + 5 {
            'recover: for g_new in 1usize..=4 {
                let Some(p_end) = n.checked_sub(m_common + g_new) else {
                    continue;
                };
                if p_end < 4 {
                    continue;
                }
                let q0 = at(p_end - 1);
                let q1 = at(p_end - 2);
                let q2 = at(p_end - 3);
                let q3 = at(p_end - 4);
                let mut temp_ov: Vec<Option<VarSlice4>> = vec![None; direct_ends.len()];
                let mut ok_prefix = 0usize;
                for ((idx_o, &(e_o, _)), slot_ov) in
                    direct_ends.iter().enumerate().zip(temp_ov.iter_mut())
                {
                    let mut found_g = None;
                    for g_old in 1usize..=4 {
                        if let Some(oe) = e_o.checked_sub(m_common + g_old) {
                            if oe >= 4
                                && at(oe - 1) == q0
                                && at(oe - 2) == q1
                                && at(oe - 3) == q2
                                && at(oe - 4) == q3
                            {
                                found_g = Some(make_var(oe, g_old));
                                break;
                            }
                        }
                    }
                    if let Some(ov) = found_g {
                        *slot_ov = Some(ov);
                        ok_prefix += 1;
                    } else if idx_o < 2 {
                        ok_prefix = 0;
                        break;
                    } else {
                        break;
                    }
                }
                let need = direct_ends.len().min(2);
                if ok_prefix >= need {
                    recovered_nv = Some(make_var(p_end, g_new));
                    recovered_ov = temp_ov;
                    break 'recover;
                }
            }
        }
        new_var = recovered_nv;
        let post_delim = at(n - m_common);
        for ((end_o, _), ov_o) in direct_ends.into_iter().zip(recovered_ov) {
            occs.push(TemplateOcc {
                src: end_o,
                old_var: ov_o,
                post_var_delim: post_delim,
            });
        }
    }

    // 2. Gapped variable-slot template anchor (`[>= 5..6-tok prefix] + [var 1..=4] + [delim 0..=4]`),
    //    gated by Lean 4 SSOT `nc_wide_suffix_gapped_admit_1678_ir(streak, m, a)`.
    //    - `a == 0` (`streak >= 1`, `g_new == 1 && g_old == 1`, `>= 2` occurrences sharing an invariant
    //      first continuation token) fires Stage A immediately after `bonus_tok` emits a 1-token BPE
    //      variable (`"15"` or `"105"`), skipping 1-layer native MTP completely (`0.00 ms` draft cost!).
    //    - Scores `(a, g_new)` by `(occ_cnt.min(6) * 16) + best_m + 2 * a` so shared leading variable
    //      digits never collapse `occs` from `5+` aligned records down to `1`!
    if occs.is_empty() {
        let mut best_score = 0usize;
        let mut best_occs: Vec<TemplateOcc> = Vec::new();
        let mut best_nv: Option<VarSlice4> = None;
        let mut best_eff_m = 0usize;
        for a in 0usize..=4 {
            if a == 0 && streak == 0 {
                continue;
            }
            let max_g_new = if a == 0 { 1usize } else { 4usize };
            for g_new in 1usize..=max_g_new {
                let Some(p_end) = n.checked_sub(a + g_new) else {
                    continue;
                };
                if p_end < 5 {
                    continue;
                }
                let p0 = at(p_end - 1);
                let p1 = at(p_end - 2);
                let p2 = at(p_end - 3);
                let p3 = at(p_end - 4);
                let p4 = at(p_end - 5);
                let scan_lo = lo.max(5).min(p_end);
                let mut cand_occs: Vec<TemplateOcc> = Vec::with_capacity(8);
                let mut max_m_here = 0usize;
                for end in (scan_lo..p_end).rev() {
                    if at(end - 1) != p0
                        || at(end - 2) != p1
                        || at(end - 3) != p2
                        || at(end - 4) != p3
                        || at(end - 5) != p4
                    {
                        continue;
                    }
                    let max_g_old = if a == 0 { 1usize } else { 4usize };
                    for g_old in 1usize..=max_g_old {
                        if a == 0 && at(end) == at(p_end) {
                            continue;
                        }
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
                        let mut m = 5usize;
                        while m < 128
                            && end > m
                            && p_end > m
                            && at(end - 1 - m) == at(p_end - 1 - m)
                        {
                            m += 1;
                        }
                        if !nc_wide_suffix_gapped_admit_1678_ir(streak, m as u64, a as u64) {
                            continue;
                        }
                        if m > max_m_here {
                            max_m_here = m;
                        }
                        if cand_occs.len() < 8
                            && cand_occs.last().is_none_or(|prev| prev.src >= src + 4)
                        {
                            let post_delim = if a > 0 { at(n - a) } else { at(src) };
                            cand_occs.push(TemplateOcc {
                                src,
                                old_var: Some(make_var(end, g_old)),
                                post_var_delim: post_delim,
                            });
                        }
                        break;
                    }
                }
                if a == 0 && (cand_occs.len() < 2 || at(cand_occs[0].src) != at(cand_occs[1].src)) {
                    continue;
                }
                if !cand_occs.is_empty() {
                    let score = cand_occs.len().min(6) * 16 + max_m_here + 2 * a;
                    if score > best_score {
                        best_score = score;
                        best_occs = cand_occs;
                        best_nv = Some(make_var(p_end, g_new));
                        best_eff_m = max_m_here + a;
                    }
                }
            }
        }
        if !best_occs.is_empty() {
            occs = best_occs;
            new_var = best_nv;
            eff_match = best_eff_m;
        }
    }

    // 2b. Compact numbered-row gapped anchor (`m >= 3` identical prefix tokens + 1-token decimal
    //     variable forming a verified >= 4-row non-zero arithmetic progression + `a`-token delimiter,
    //     e.g. `\n16: delta, 112, true`). Requiring `>= 3` prior rows in an exact arithmetic
    //     progression `(n_new, n0, n1, n2)` yields zero prose false positives while unlocking 31-token
    //     bursts on compact scratchpad / CSV / Markdown tables (`#1709`).
    if occs.is_empty() {
        if let Some(tbl) = decimal_table {
            let mut best_score = 0usize;
            let mut best_occs: Vec<TemplateOcc> = Vec::new();
            let mut best_nv: Option<VarSlice4> = None;
            let mut best_eff_m = 0usize;
            for a in 0usize..=4 {
                if a == 0 && streak == 0 {
                    continue;
                }
                let Some(p_end) = n.checked_sub(a + 1) else {
                    continue;
                };
                if p_end < 3 {
                    continue;
                }
                let Some(n_new) = tbl.num_for_id(at(p_end)) else {
                    continue;
                };
                let p0 = at(p_end - 1);
                let p1 = at(p_end - 2);
                let p2 = at(p_end - 3);
                let scan_lo = lo.max(3).min(p_end);
                let mut cand_occs: Vec<TemplateOcc> = Vec::with_capacity(8);
                let mut cand_nums: Vec<i32> = Vec::with_capacity(8);
                let mut max_m_here = 0usize;
                for end in (scan_lo..p_end).rev() {
                    if at(end - 1) != p0 || at(end - 2) != p1 || at(end - 3) != p2 {
                        continue;
                    }
                    let Some(n_old) = tbl.num_for_id(at(end)) else {
                        continue;
                    };
                    if a == 0 && n_old == n_new {
                        continue;
                    }
                    let src = end + 1 + a;
                    if src >= p_end {
                        continue;
                    }
                    let mut after_ok = true;
                    for off in 0..a {
                        if at(end + 1 + off) != at(n - a + off) {
                            after_ok = false;
                            break;
                        }
                    }
                    if !after_ok {
                        continue;
                    }
                    if cand_occs.last().is_some_and(|prev| prev.src < src + 4) {
                        continue;
                    }
                    // Enforce exact non-zero constant-step arithmetic progression `(n_new, n0, n1, ...)`.
                    let step_ok = if cand_nums.is_empty() {
                        (n_new as i32) != (n_old as i32)
                    } else {
                        let d = (n_new as i32) - cand_nums[0];
                        let prev = *cand_nums.last().unwrap();
                        d != 0 && (prev - (n_old as i32)) == d
                    };
                    if !step_ok {
                        continue;
                    }
                    let mut m = 3usize;
                    while m < 128 && end > m && p_end > m && at(end - 1 - m) == at(p_end - 1 - m) {
                        m += 1;
                    }
                    if m > max_m_here {
                        max_m_here = m;
                    }
                    let post_delim = if a > 0 { at(n - a) } else { at(src) };
                    cand_occs.push(TemplateOcc {
                        src,
                        old_var: Some(make_var(end, 1)),
                        post_var_delim: post_delim,
                    });
                    cand_nums.push(n_old as i32);
                    if cand_occs.len() >= 8 {
                        break;
                    }
                }
                if cand_occs.len() >= 3 && (a > 0 || at(cand_occs[0].src) == at(cand_occs[1].src)) {
                    let eff_m = (max_m_here + a + 4).max(8);
                    let score = cand_occs.len().min(6) * 16 + eff_m + 2 * a;
                    if score > best_score {
                        best_score = score;
                        best_occs = cand_occs;
                        best_nv = Some(make_var(p_end, 1));
                        best_eff_m = eff_m;
                    }
                }
            }
            if !best_occs.is_empty() {
                occs = best_occs;
                new_var = best_nv;
                eff_match = best_eff_m;
            }
        }
    }

    if occs.is_empty() {
        return None;
    }

    // 3a. Single earlier occurrence (`M == 1`, e.g. Object 2 copying from Object 1 or verbatim span):
    //     In cold mode (`streak == 0`), require `eff_match >= 12` so single 8-token prompt noun-phrase
    //     echoes in historical prose never fire false wide probes, and cap single-record copies to
    //     `<= 12` tokens so variable fields in Object 2 don't over-draft 31 tokens!
    if occs.len() == 1 {
        if streak == 0 && eff_match < 12 {
            return None;
        }
        let single_cap = max_ext.min(12);
        let o0 = occs[0];
        let avail = n.saturating_sub(o0.src);
        if avail == 0 {
            return None;
        }
        let mut out = Vec::with_capacity(single_cap);
        let mut k = 0usize;
        while out.len() < single_cap {
            let idx = o0.src + (k % avail);
            if let (Some(nv), Some(ov0)) = (new_var, o0.old_var) {
                if nv != ov0
                    && idx + ov0.len < n
                    && slice_matches(idx, ov0)
                    && (ov0.len >= 2 || at(idx + ov0.len) == o0.post_var_delim)
                {
                    for &vt in nv.toks.iter().take(nv.len) {
                        if out.len() < single_cap {
                            out.push(vt);
                        }
                    }
                    k += ov0.len;
                    continue;
                }
            }
            out.push(at(idx));
            k += 1;
        }
        return Some((out, eff_match));
    }

    // 3b. Multi-occurrence (`M >= 2`) 5-rule synthesis & unpredictable-slot exact truncation!
    let mut m_act = occs.len();
    let mut curs: [usize; 8] = [0; 8];
    let mut old_vars: [Option<VarSlice4>; 8] = [None; 8];
    for (j, o) in occs.iter().enumerate().take(m_act) {
        curs[j] = o.src;
        old_vars[j] = o.old_var;
    }
    let mut cur_nv = new_var;
    let table_upper = occs.last().map_or(0, |o| o.src.saturating_sub(12));
    let mut out = Vec::with_capacity(max_ext);

    while out.len() < max_ext {
        while m_act > 2 && curs[m_act - 1] >= n {
            m_act -= 1;
        }
        if curs[0] >= n || curs[1] >= n {
            break;
        }

        // Rule 1: Bound intra-record variable substitution (`"id": 137` -> `"name": "item_137"`).
        if let (Some(nv), Some(ov0), Some(ov1)) = (cur_nv, old_vars[0], old_vars[1]) {
            if ov0 != ov1 && slice_matches(curs[0], ov0) && slice_matches(curs[1], ov1) {
                for &vt in nv.toks.iter().take(nv.len) {
                    if out.len() < max_ext {
                        out.push(vt);
                    }
                }
                curs[0] += ov0.len;
                curs[1] += ov1.len;
                let sync_tok = if curs[0] < n { Some(at(curs[0])) } else { None };
                let mut next_m = m_act;
                for j in 2..m_act {
                    if let Some(ovj) = old_vars[j] {
                        if slice_matches(curs[j], ovj) {
                            curs[j] += ovj.len;
                            continue;
                        }
                    }
                    if let Some(st) = sync_tok {
                        let mut found = None;
                        for step in 1usize..=4 {
                            if curs[j] + step < n && at(curs[j] + step) == st {
                                found = Some(step);
                                break;
                            }
                        }
                        if let Some(step) = found {
                            curs[j] += step;
                        } else {
                            next_m = j;
                            break;
                        }
                    } else {
                        next_m = j;
                        break;
                    }
                }
                m_act = next_m;
                continue;
            }
        }

        // Rule 1b (`#1712`): Multi-digit integer arithmetic progression for `\p{N}` single-digit
        // BPE tokenizers (e.g. `Qwen3.8-Flash-Next`, where `'0'..'9'` are 1-token digits `15..=24`
        // and multi-digit integers like `"10"`, `"20"`, `"105"` are contiguous `1..=6`-digit runs).
        // Handles carry rollovers (`9 -> 10`, `19 -> 20`, `98 -> 105`), multi-digit products
        // (`value = id * 7`), and mid-number prefix continuations (`"value": 1` -> `"40"`).
        if m_act >= 3 {
            if let Some(tbl) = decimal_table.filter(|t| t.is_single_digit_bpe()) {
                let p_pre = if out.is_empty() {
                    let mut p = 0usize;
                    while p < 5 && p < n && tbl.num_for_id(at(n - 1 - p)).is_some() {
                        p += 1;
                    }
                    p
                } else {
                    0usize
                };
                if p_pre > 0 || tbl.num_for_id(at(curs[0])).is_some() {
                    let pre_boundary_ok = (!out.is_empty()
                        || n <= p_pre
                        || tbl.num_for_id(at(n - p_pre - 1)).is_none())
                        && (0..3).all(|j| {
                            curs[j] >= p_pre
                                && (curs[j] == p_pre
                                    || tbl.num_for_id(at(curs[j] - p_pre - 1)).is_none())
                                && (0..p_pre)
                                    .all(|off| at(curs[j] - p_pre + off) == at(n - p_pre + off))
                        });
                    if pre_boundary_ok {
                        let parse_run = |start: usize| -> Option<(i64, usize)> {
                            let lim = n.min(start + 6);
                            let mut end = start;
                            let mut val = 0i64;
                            let mut first_d = 0u16;
                            while end < lim {
                                let Some(d) = tbl.num_for_id(at(end)) else {
                                    break;
                                };
                                if end == start {
                                    first_d = d;
                                }
                                val = val * 10 + i64::from(d);
                                end += 1;
                            }
                            let len = end - start;
                            if len == 0 || (len > 1 && first_d == 0) || end >= n {
                                return None;
                            }
                            Some((val, end))
                        };
                        if let (Some((v0, end0)), Some((v1, end1)), Some((v2, end2))) = (
                            parse_run(curs[0] - p_pre),
                            parse_run(curs[1] - p_pre),
                            parse_run(curs[2] - p_pre),
                        ) {
                            let d_after = at(end0);
                            if end0 > curs[0] && at(end1) == d_after && at(end2) == d_after {
                                let d01 = v0 - v1;
                                let d12 = v1 - v2;
                                if d01 != 0 && d01 == d12 {
                                    let v_next = v0 + d01;
                                    if !(0..=999_999).contains(&v_next) {
                                        break;
                                    }
                                    let s_next = v_next.to_string();
                                    let sb = s_next.as_bytes();
                                    let mut next_tids = [0u32; 6];
                                    let mut all_valid = sb.len() <= 6;
                                    for (i, &ch) in sb.iter().enumerate().take(6) {
                                        if let Some(tid) = tbl.id_for_num((ch - b'0') as usize) {
                                            if (tid as usize) < vocab_size {
                                                next_tids[i] = tid;
                                            } else {
                                                all_valid = false;
                                            }
                                        } else {
                                            all_valid = false;
                                        }
                                    }
                                    if !all_valid
                                        || sb.len() <= p_pre
                                        || !(0..p_pre)
                                            .all(|off| next_tids[off] == at(n - p_pre + off))
                                    {
                                        break;
                                    }
                                    let rem_digs = &next_tids[p_pre..sb.len()];
                                    if out.len() + rem_digs.len() > max_ext {
                                        if out.len() >= 4 {
                                            out.pop();
                                        }
                                        break;
                                    }
                                    let start0 = curs[0] - p_pre;
                                    let len0 = end0 - start0;
                                    let is_key_advance = p_pre == 0
                                        && sb.len() <= 4
                                        && cur_nv.is_some_and(|nv| {
                                            nv.len == len0 && slice_matches(start0, nv)
                                        });
                                    out.extend_from_slice(rem_digs);
                                    if is_key_advance {
                                        let mut toks4 = [0u32; 4];
                                        for (i, &t) in next_tids.iter().enumerate().take(sb.len()) {
                                            toks4[i] = t;
                                        }
                                        let mut j_rev = (m_act - 1).min(7);
                                        while j_rev >= 1 {
                                            old_vars[j_rev] = old_vars[j_rev - 1];
                                            j_rev -= 1;
                                        }
                                        old_vars[0] = cur_nv;
                                        cur_nv = Some(VarSlice4 {
                                            len: sb.len(),
                                            toks: toks4,
                                        });
                                    }
                                    curs[0] = end0;
                                    curs[1] = end1;
                                    curs[2] = end2;
                                    let mut next_m = m_act;
                                    for (j_idx, c_j) in
                                        curs.iter_mut().enumerate().take(m_act).skip(3)
                                    {
                                        if *c_j >= p_pre {
                                            if let Some((_, ej)) = parse_run(*c_j - p_pre) {
                                                if at(ej) == d_after {
                                                    *c_j = ej;
                                                    continue;
                                                }
                                            }
                                        }
                                        next_m = j_idx;
                                        break;
                                    }
                                    m_act = next_m;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Rule 2: Invariant template token across recent occurrences.
        let t0 = at(curs[0]);
        if at(curs[1]) == t0 && (m_act < 3 || at(curs[2]) == t0) {
            out.push(t0);
            for c in curs.iter_mut().take(m_act) {
                *c += 1;
            }
            continue;
        }

        // Rule 3: Variable-length periodic value cycle (`p in 2..=6`, e.g. `alpha|beta|gamma`, `true|false`).
        let mut matched_periodic = false;
        'periodic: for l0 in 1usize..=4 {
            if curs[0] + l0 + 1 >= n {
                break;
            }
            let d0 = at(curs[0] + l0);
            let d1 = at(curs[0] + l0 + 1);
            let mut lens = [0usize; 8];
            lens[0] = l0;
            let mut aligned = 1usize;
            for j in 1..m_act {
                let mut found_l = None;
                for lj in 1usize..=4 {
                    if curs[j] + lj + 1 < n && at(curs[j] + lj) == d0 && at(curs[j] + lj + 1) == d1
                    {
                        found_l = Some(lj);
                        break;
                    }
                }
                if let Some(lj) = found_l {
                    lens[j] = lj;
                    aligned += 1;
                } else {
                    break;
                }
            }
            for p in 2usize..=6 {
                if p >= aligned {
                    break;
                }
                if span_eq(curs[0], lens[0], curs[p], lens[p])
                    && (aligned < p + 2 || span_eq(curs[1], lens[1], curs[p + 1], lens[p + 1]))
                {
                    let src_p = curs[p - 1];
                    let len_p = lens[p - 1];
                    for off in 0..len_p {
                        if out.len() < max_ext {
                            out.push(at(src_p + off));
                        }
                    }
                    for (c, &lj) in curs.iter_mut().zip(lens.iter()).take(aligned) {
                        *c += lj;
                    }
                    m_act = aligned;
                    matched_periodic = true;
                    break 'periodic;
                }
            }
        }
        if matched_periodic {
            continue;
        }

        // Rule 4: Constant-step token progression (`1 <= |delta| <= 16`, e.g. ones digit `'5'->'6'->'7'->'8'`),
        // including live-frontier wraparound when `curs[0] == n - 1`!
        let frontier_wrap = curs[0] + 1 == n
            && m_act >= 3
            && curs[1] + 1 < n
            && curs[2] + 1 < n
            && at(curs[1] + 1) == at(curs[2] + 1);
        if m_act >= 3
            && ((curs[0] + 1 < n
                && curs[1] + 1 < n
                && curs[2] + 1 < n
                && at(curs[0] + 1) == at(curs[1] + 1)
                && at(curs[1] + 1) == at(curs[2] + 1))
                || frontier_wrap)
        {
            let d_after = at(curs[1] + 1);
            let v0 = at(curs[0]) as i64;
            let v1 = at(curs[1]) as i64;
            let v2 = at(curs[2]) as i64;
            let delta = v0 - v1;
            let mut next_step_tok: Option<u32> = None;
            if delta != 0 && delta == (v1 - v2) && delta.abs() <= 16 {
                let vn = v0 + delta;
                if vn >= 0 && (vn as usize) < vocab_size {
                    let digit_escape = decimal_table.is_some_and(|t| {
                        t.num_for_id(at(curs[0])).is_some() && t.num_for_id(vn as u32).is_none()
                    });
                    if !digit_escape {
                        next_step_tok = Some(vn as u32);
                    }
                }
            }
            if next_step_tok.is_none() {
                if let Some(tbl) = decimal_table {
                    if let (Some(n0), Some(n1), Some(n2)) = (
                        tbl.num_for_id(at(curs[0])),
                        tbl.num_for_id(at(curs[1])),
                        tbl.num_for_id(at(curs[2])),
                    ) {
                        let d01 = (n0 as i32) - (n1 as i32);
                        let d12 = (n1 as i32) - (n2 as i32);
                        if d01 != 0 && d01 == d12 {
                            let abs_d = d01.unsigned_abs() as u64;
                            let is_neg = d01 < 0;
                            if mg_decimal_series_next_in_range_1675_ir(n0 as u64, abs_d, is_neg) {
                                let next_val =
                                    mg_decimal_series_next_val_1675_ir(n0 as u64, abs_d, is_neg)
                                        as usize;
                                if let Some(tid) = tbl.id_for_num(next_val) {
                                    if (tid as usize) < vocab_size {
                                        next_step_tok = Some(tid);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(next_tid) = next_step_tok {
                let is_key_advance =
                    cur_nv.is_some_and(|nv| nv.len == 1 && nv.toks[0] == at(curs[0]));
                out.push(next_tid);
                if frontier_wrap {
                    if is_key_advance {
                        cur_nv = Some(VarSlice4 {
                            len: 1,
                            toks: [next_tid, 0, 0, 0],
                        });
                    }
                    for j in 0..(m_act - 1) {
                        curs[j] = curs[j + 1] + 1;
                    }
                    m_act -= 1;
                } else {
                    if is_key_advance {
                        let mut j_rev = (m_act - 1).min(7);
                        while j_rev >= 1 {
                            old_vars[j_rev] = old_vars[j_rev - 1];
                            j_rev -= 1;
                        }
                        old_vars[0] = cur_nv;
                        cur_nv = Some(VarSlice4 {
                            len: 1,
                            toks: [next_tid, 0, 0, 0],
                        });
                    }
                    curs[0] += 1;
                    curs[1] += 1;
                    curs[2] += 1;
                    let mut next_m = m_act;
                    for c_j in curs.iter_mut().take(m_act).skip(3) {
                        if *c_j + 1 < n && at(*c_j + 1) == d_after {
                            *c_j += 1;
                        } else {
                            let mut found = None;
                            for step in 1usize..=4 {
                                if *c_j + step < n && at(*c_j + step) == d_after {
                                    found = Some(step);
                                    break;
                                }
                            }
                            if let Some(step) = found {
                                *c_j += step;
                            } else {
                                next_m = 3;
                                break;
                            }
                        }
                    }
                    m_act = next_m;
                }
                continue;
            }
        }

        // Rule 4b: 2-point verified relational key-join & strided table lookup over earlier
        // prompt / RAG / `[THINK]` scratchpad history (`0..table_upper`), resolving non-linear
        // BPE token IDs (e.g. `"14" (1806) -> "98" (9911)`, `"15" (2466) -> "105" (18302)`,
        // and next-row key `"16" (2251) -> "17" (1964)` with live-frontier wraparound!).
        let can_join_here =
            (curs[0] + 1 < n && curs[1] + 1 < n && at(curs[0] + 1) == at(curs[1] + 1))
                || frontier_wrap;
        if table_upper >= 16 && can_join_here {
            let d_after = at(curs[1] + 1);
            let k0 = at(curs[0]);
            let k1 = at(curs[1]);
            // Sub-case A (Next-row key progression): `curs[0]` holds current record's key (`nv`) and
            // `curs[1]` holds previous record's key (`ov0`), appearing at constant stride `step_h <= 24`
            // in `0..table_upper`!
            let mut joined_tok: Option<(u32, bool)> = None;
            let mut pos_k0 = None;
            for idx_h in (4..table_upper).rev() {
                if at(idx_h) == k0 {
                    pos_k0 = Some(idx_h);
                    break;
                }
            }
            if let Some(h0) = pos_k0 {
                for step_h in 2usize..=24 {
                    if h0 >= 2 * step_h
                        && h0 + step_h < table_upper
                        && at(h0 - step_h) == k1
                        && (m_act < 3 || curs[2] >= n || at(h0 - 2 * step_h) == at(curs[2]))
                    {
                        let is_key_advance =
                            cur_nv.is_some_and(|nv| nv.len == 1 && nv.toks[0] == k0);
                        joined_tok = Some((at(h0 + step_h), is_key_advance));
                        break;
                    }
                }
            }
            // Sub-case B (Column join from bound key `cur_nv` / `old_vars[0..1]`):
            if joined_tok.is_none() && !frontier_wrap {
                if let (Some(nv), Some(ov0), Some(ov1)) = (cur_nv, old_vars[0], old_vars[1]) {
                    if nv.len == 1 && ov0.len == 1 && ov1.len == 1 {
                        let (mut h_nv, mut h_ov0, mut h_ov1) = (None, None, None);
                        for idx_h in (0..table_upper).rev() {
                            let th = at(idx_h);
                            if h_nv.is_none() && th == nv.toks[0] {
                                h_nv = Some(idx_h);
                            } else if h_nv.is_some() && h_ov0.is_none() && th == ov0.toks[0] {
                                h_ov0 = Some(idx_h);
                            } else if h_ov0.is_some() && th == ov1.toks[0] {
                                h_ov1 = Some(idx_h);
                                break;
                            }
                        }
                        if let (Some(pn), Some(p0), Some(p1)) = (h_nv, h_ov0, h_ov1) {
                            if pn > p0 && p0 > p1 && (pn - p0) <= 24 && (p0 - p1) <= 24 {
                                for col_d in 1usize..=8 {
                                    if pn + col_d < table_upper
                                        && at(p0 + col_d) == k0
                                        && at(p1 + col_d) == k1
                                    {
                                        joined_tok = Some((at(pn + col_d), false));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some((jt, advance_key)) = joined_tok {
                out.push(jt);
                if frontier_wrap {
                    if advance_key {
                        cur_nv = Some(VarSlice4 {
                            len: 1,
                            toks: [jt, 0, 0, 0],
                        });
                    }
                    for j in 0..(m_act - 1) {
                        curs[j] = curs[j + 1] + 1;
                    }
                    m_act -= 1;
                } else {
                    if advance_key {
                        let mut j_rev = (m_act - 1).min(7);
                        while j_rev >= 1 {
                            old_vars[j_rev] = old_vars[j_rev - 1];
                            j_rev -= 1;
                        }
                        old_vars[0] = cur_nv;
                        cur_nv = Some(VarSlice4 {
                            len: 1,
                            toks: [jt, 0, 0, 0],
                        });
                    }
                    for c_j in curs.iter_mut().take(m_act) {
                        if *c_j + 1 < n && at(*c_j + 1) == d_after {
                            *c_j += 1;
                        }
                    }
                }
                continue;
            }
        }

        // Rule 5: Unpredictable variable slot -> exact truncation (`0` doomed draft rows!).
        break;
    }

    if out.is_empty() {
        None
    } else {
        Some((out, eff_match))
    }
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

    #[test]
    fn red_green_1678_gapped_template_multi_digit_and_prose_guard() {
        let vocab = 1000usize;
        // 1. Single-occurrence Tekken 3-digit JSON object (`"id": 1,3,6, ` -> `"id": 1,3,7, `),
        //    even when `"item_<id>"` has a DIFFERENT left token (`82` = `"item_"` vs `15` = `": "`):
        let hist = vec![
            10u32, 11, 12, 13, 14, 15, // 6-tok prefix (`...},{"id": `)
            1, 3, 6, // 3-tok old variable (`136`)
            60, 61, // 2-tok delimiter (`, "`)
            80, 81, 82, 1, 3, 6, 60, 70, 71, 72, 73,
        ];
        let extra = [10u32, 11, 12, 13, 14, 15, 1, 3, 7, 60, 61];
        let (ext, eff_m) = extrapolate_gapped_or_min_suffix_1678(&hist, &extra, 1, 5, 11, vocab)
            .expect("shared-prefix hit");
        assert_eq!(eff_m, 10);
        assert_eq!(ext, vec![80, 81, 82, 1, 3, 7, 60, 70, 71, 72, 73]);

        // 2. Multi-occurrence 5-rule synthesis across 5 JSON records with:
        //    - id: [1, 1]..[1, 5] -> next [1, 6] (Rule 2 + Rule 4)
        //    - item_<id>: [1, 1]..[1, 5] -> [1, 6] (Rule 2 + Rule 4)
        //    - category: period-3 cycle `301 (alpha), 302 (beta), 303 (gamma)` -> next `303` (Rule 3)
        //    - value: unpredictable non-linear `[9, 1], [7, 7], [8, 4], [9, 8], [6, 3]` -> Rule 5 truncates right before value!
        //    - active: period-2 cycle `401 (true), 402 (false)` -> next `402` (Rule 3)
        let mut multi = Vec::new();
        let cats = [301u32, 302, 303, 301, 302];
        let vals = [[9u32, 1], [7, 7], [8, 4], [9, 8], [6, 3]];
        let acts = [401u32, 402, 401, 402, 401];
        for r in 0..5usize {
            let d = (r + 1) as u32;
            multi.extend_from_slice(&[10, 11, 12, 13, 14, 15, 1, d, 60, 61]); // `{"id": 1<d>, "`
            multi.extend_from_slice(&[80, 81, 82, 1, d, 62, 60]); // `name": "item_1<d>",`
            multi.extend_from_slice(&[90, 91, 92, cats[r], 62, 60]); // `"category": "<cat>",`
            multi.extend_from_slice(&[95, 96, 97, vals[r][0], vals[r][1], 60]); // `"value": <val>,`
            multi.extend_from_slice(&[98, 99, acts[r], 60, 70, 71]); // `"active": <act>, ...`
        }
        // Right after `"value": 63,` of record 5 (`d=5`): predict `"active": 402`, next record `id: 16`,
        // `item_16`, `category: 303`, `"value": ` and STOP right before unpredictable `vals[5]`!
        let probe_after_val = [95u32, 96, 97, 7, 2, 60]; // wait: record 5 ended at `[..., 70, 71]`, so start next record `[10..15, 1, 6, 60, 61]`!
        let _ = probe_after_val;
        let rec6_head = [10u32, 11, 12, 13, 14, 15, 1, 6, 60, 61];
        let (syn, _) = extrapolate_gapped_or_min_suffix_1678(&multi, &rec6_head, 1, 5, 31, vocab)
            .expect("multi-occ synthesis");
        // Must synthesize `name="item_16"`, `category=303 (gamma)`, `"value": `[95, 96, 97] and TRUNCATE before `vals`!
        assert_eq!(
            syn,
            vec![80, 81, 82, 1, 6, 62, 60, 90, 91, 92, 303, 62, 60, 95, 96, 97]
        );

        // 2b. Shared-leading-digit gapped test (`value` = `[6, 9]` sharing `'6'` ONLY with record 5 `[6, 3]`!):
        //     Must still align all 5 records (`occ_cnt = 5`) instead of collapsing to `occ_cnt = 1`,
        //     synthesizing `active = 402` (period 2!), next record `id = 17` (+1!), `item_17`,
        //     `category = 301` (period 3!), and `"value": `[95, 96, 97] truncated right before `vals[6]`!
        let mut rec6_after_val = rec6_head.to_vec();
        rec6_after_val.extend_from_slice(&syn);
        rec6_after_val.extend_from_slice(&[6, 9, 60]); // `"value": 69,`
        let (syn_cross, _) =
            extrapolate_gapped_or_min_suffix_1678(&multi, &rec6_after_val, 1, 5, 31, vocab)
                .expect("cross-record synthesis without shared-digit collapse");
        assert_eq!(
            syn_cross,
            vec![
                98, 99, 402, 60, 70, 71, // `"active": false, ...`
                10, 11, 12, 13, 14, 15, 1, 7, 60, 61, // `{"id": 17, "`
                80, 81, 82, 1, 7, 62, 60, // `name": "item_17",`
                90, 91, 92, 301, 62, 60, // `"category": "alpha",`
                95, 96 // capped at max_ext = 31!
            ]
        );

        // 3. Cold (`streak = 0`) accidental 5-token repeat in prose MUST return None (`min_direct_match = 8`)!
        let prose_5gram = [
            100u32, 200, 300, 400, 500, 601, 602, 100, 200, 300, 400, 500,
        ];
        assert!(
            extrapolate_gapped_or_min_suffix_1678(&prose_5gram, &[], 0, 8, 16, vocab).is_none()
        );

        // 4. Insufficient gapped surrounding template (`streak = 0: m = 5, a = 2 -> m < 6`) MUST reject!
        let short_tpl = [
            10u32, 11, 12, 13, 14, 901, 60, 61, 70, 71, 10, 11, 12, 13, 14, 902, 60, 61,
        ];
        assert!(extrapolate_gapped_or_min_suffix_1678(&short_tpl, &[], 0, 8, 8, vocab).is_none());

        // 5. `a == 0` warm post-`bonus_tok` Stage-A synthesis + 2-point Relational Key-Join across
        //    non-linear frequency-ranked BPE integer IDs (`2023->"12"`, `2130->"13"`, `1806->"14"`,
        //    `2466->"15"`, `2251->"16"`, `1964->"17"` and values `15151->"84"`, `16832->"91"`,
        //    `9911->"98"`, `18302->"105"`, `19540->"112"`, `16468->"119"`):
        let mut hist_bpe = vec![
            // Earlier `[THINK]` / prompt scratchpad table (stride = 5, value at col_d = +2):
            2023u32, 49627, 15151, 2954, 1010, 2130, 30390, 16832, 2879, 1010, 1806, 32524, 9911,
            2954, 1010, 2466, 49627, 18302, 2879, 1010, 2251, 30390, 19540, 2954, 1010, 1964,
            49627, 16468, 2879, 1010, 35, 999, 998, 997, // `[/THINK]` + header padding
        ];
        let bpe_ids = [2023u32, 2130, 1806, 2466];
        let bpe_cats = [9677u32, 4060, 7396, 9677];
        let bpe_vals = [15151u32, 16832, 9911, 18302];
        let bpe_acts = [2954u32, 2879, 2954, 2879];
        for r in 0..4usize {
            hist_bpe.extend_from_slice(&[6048, 1032, 6333, 1328, 1557, 1032, bpe_ids[r]]); // `},{ "id": <id>`
            hist_bpe.extend_from_slice(&[1044, 1418, 2061, 1557, 3497, 1095, bpe_ids[r], 1588]); // `, "name": "item_<id>",`
            hist_bpe.extend_from_slice(&[12234, 1557, bpe_cats[r], 1588]); // `"category": "<cat>",`
            hist_bpe.extend_from_slice(&[3425, 1557, 1032, bpe_vals[r], 1044]); // `"value": <val>,`
            hist_bpe.extend_from_slice(&[6847, 1557, bpe_acts[r]]); // `"active": <act>`
        }
        // Suppose `bonus_tok` just emitted `2251` (`"16"`) right after `},{ "id": ` (`a == 0`!):
        hist_bpe.extend_from_slice(&[6048, 1032, 6333, 1328, 1557, 1032, 2251]);
        let (syn_bpe, _) = extrapolate_gapped_or_min_suffix_1678(&hist_bpe, &[], 1, 5, 31, 262144)
            .expect("a=0 + relational key-join BPE synthesis");
        // Must predict `, "name": "item_16" (2251)`, `category = 4060` (period 3), `"value": 112 (19540)`
        // via Relational Key-Join, `active = 2954` (period 2), AND next record `"id": 17 (1964)`!
        assert_eq!(
            syn_bpe,
            vec![
                1044, 1418, 2061, 1557, 3497, 1095, 2251, 1588, // `, "name": "item_16",`
                12234, 1557, 4060, 1588, // `"category": "alpha",`
                3425, 1557, 1032, 19540, 1044, // `"value": 112,` (joined from table!)
                6847, 1557, 2954, // `"active": false`
                6048, 1032, 6333, 1328, 1557, 1032,
                1964, // `},{ "id": 17` (next key from table!)
                1044, 1418, 2061, 1557 // `, "name":` (capped at 31!)
            ]
        );
    }

    #[test]
    fn red_green_1709_gapped_template_with_decimal_table_synthesizes_31_toks() {
        // Without a `[THINK]` scratchpad table (`effort=none`), scrambled 1-token BPE numbers
        // (`"12"..="18"`, `"84", "91", "98", "105", "112", "119"`) are resolved directly via
        // `DecimalTokenTable1675` inside Rule 4, including `cur_nv` key advance across records!
        let map_id = |v: usize| -> u32 { 20_000 + ((733 * v + 19) % 1000) as u32 };
        let mut rev = std::collections::HashMap::new();
        for v in 0..1000usize {
            rev.insert(map_id(v), v.to_string().into_bytes());
        }
        let tbl = super::DecimalTokenTable1675::from_roundtrip_callbacks(
            200_058,
            &[200_007],
            |s| {
                let v: usize = s.parse().ok()?;
                (v < 1000 && s == v.to_string()).then(|| vec![map_id(v)])
            },
            |id| rev.get(&id).cloned().unwrap_or_default(),
            |id| id >= 200_000,
        );
        let cats = [9101u32, 9102, 9103, 9104]; // period 4 (`alpha, beta, gamma, delta`)
        let acts = [8100u32, 8101]; // period 2 (`false, true`)
        let build_rec = |id: usize| -> Vec<u32> {
            vec![
                6048,
                1032,
                6333,
                1328,
                1557,
                1032,
                map_id(id), // `},{"id": <id>`
                1044,
                1418,
                2061,
                1557,
                3497,
                1095,
                map_id(id), // `, "name": "item_<id>"`
                1588,
                12234,
                1557,
                cats[(id - 1) % 4],
                1588, // `, "category": "<cat>",`
                3425,
                1557,
                1032,
                map_id(id * 7),
                1044, // `"value": <id*7>,`
                6847,
                1557,
                acts[id % 2], // `"active": <even>`
            ]
        };
        let mut hist = vec![900u32, 901, 902, 903];
        for id in 12..=15usize {
            hist.extend_from_slice(&build_rec(id));
        }
        // Start of record 16 right after `},{"id": 16`:
        let rec16 = build_rec(16);
        let rec17 = build_rec(17);
        hist.extend_from_slice(&rec16[..7]);
        assert!(
            extrapolate_gapped_or_min_suffix_1678(&hist, &[], 2, 5, 31, 200_058)
                .is_none_or(|(v, _)| v.len() < 20),
            "without decimal_table, scrambled BPE value=16*7 truncates before value"
        );
        let (syn, _) = extrapolate_gapped_or_min_suffix_with_decimal_1709(
            &hist,
            &[],
            2,
            5,
            31,
            200_058,
            Some(&tbl),
        )
        .expect("decimal table + template synthesis");
        let mut want: Vec<u32> = Vec::new();
        want.extend_from_slice(&rec16[7..]);
        want.extend_from_slice(&rec17);
        assert_eq!(syn.len(), 31);
        assert_eq!(&syn[..], &want[..31]);
    }

    #[test]
    fn decimal_series_1675_roundtrip_carry_gap_perm_and_random_guards() {
        let map_id = |v: usize| -> u32 {
            match v {
                10 => 580,
                11 => 825,
                12 => 738,
                13 => 974,
                _ => 10_000 + ((317 * v) % 1000) as u32,
            }
        };
        let mut rev = std::collections::HashMap::new();
        for v in 0..1000usize {
            rev.insert(map_id(v), v.to_string().into_bytes());
        }
        // Inject a fake leading-zero token and a special token to verify strict rejection.
        rev.insert(77_777, b"07".to_vec());
        let tbl = super::DecimalTokenTable1675::from_roundtrip_callbacks(
            202_048,
            &[106],
            |s| {
                let v: usize = s.parse().ok()?;
                if v < 1000 && s == v.to_string() {
                    Some(vec![map_id(v)])
                } else {
                    None
                }
            },
            |id| rev.get(&id).cloned().unwrap_or_default(),
            |id| id == 1 || id == 106,
        );
        assert_eq!(tbl.registered_count(), 1000);
        assert!(tbl.approx_heap_bytes() <= 65_536);
        assert_eq!(tbl.num_for_id(77_777), None);
        assert_eq!(tbl.num_for_id(580), Some(10));
        assert_eq!(tbl.id_for_num(13), Some(974));

        // Build 6 records of 30 tokens (`p = 120` over 4-cycle category + 2-cycle active + `+1, +1, +7` numbers).
        let build_row = |i: usize| -> Vec<u32> {
            let mut row: Vec<u32> = (50u32..80u32).collect();
            row[2] = map_id(i);
            row[8] = map_id(i);
            row[12] = 200 + ((i - 1) % 4) as u32;
            row[16] = map_id(7 * i);
            row[21] = 300 + (i % 2) as u32;
            row
        };
        let mut stream = Vec::new();
        for i in 1..=16usize {
            stream.extend_from_slice(&build_row(i));
        }
        let expected_row17 = build_row(17);
        let expected_row18 = build_row(18);
        let (p, prop) =
            super::extrapolate_decimal_series_1675(&stream, &tbl).expect("4-period p=120 match");
        assert_eq!(p, 120);
        let mut want31 = expected_row17.clone();
        want31.push(expected_row18[0]);
        assert_eq!(&prop[..], &want31[..31]);

        // Carry across 999 -> 1001 (`7 * i` exceeding 999): must fail-closed to `None`!
        let mut carry_stream = Vec::new();
        for i in 127..=142usize {
            carry_stream.extend_from_slice(&build_row(i));
        }
        assert!(
            super::extrapolate_decimal_series_1675(&carry_stream, &tbl).is_none(),
            "4-digit carry >= 1000 must fail closed"
        );

        // Missing number gap (`1..=15` then `17` instead of `16`): must reject!
        let mut gap_stream = Vec::new();
        for i in 1..=15usize {
            gap_stream.extend_from_slice(&build_row(i));
        }
        gap_stream.extend_from_slice(&build_row(17));
        assert!(super::extrapolate_decimal_series_1675(&gap_stream, &tbl).is_none());

        // Column permutation on last record: must reject!
        let mut perm_stream = stream.clone();
        let n = perm_stream.len();
        perm_stream.swap(n - 18, n - 14);
        assert!(super::extrapolate_decimal_series_1675(&perm_stream, &tbl).is_none());

        // Pseudo-random values (`0` false triggers across 512 offsets):
        let mut rng = 73u64;
        let mut rand_stream = Vec::with_capacity(640);
        for _ in 0..640 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            rand_stream.push(map_id(((rng >> 32) as usize) % 1000));
        }
        for end in 128..=rand_stream.len() {
            assert!(super::extrapolate_decimal_series_1675(&rand_stream[..end], &tbl).is_none());
        }
    }

    #[test]
    fn red_green_1712_qwen38_single_digit_bpe_multidigit_progression_and_rollover() {
        // Simulate Qwen3.8 `\p{N}` single-digit BPE where `'0'..'9'` -> tokens `15..=24`
        // (and token `25` is ASCII `':'`, NOT `'10'`!).
        let tbl = super::DecimalTokenTable1675::from_roundtrip_callbacks(
            248_044,
            &[],
            |s| {
                let b = s.as_bytes();
                if b.len() == 1 && b[0].is_ascii_digit() {
                    Some(vec![15 + u32::from(b[0] - b'0')])
                } else {
                    Some(b.iter().map(|&c| 15 + u32::from(c - b'0')).collect())
                }
            },
            |id| {
                if (15..=24).contains(&id) {
                    vec![b'0' + (id - 15) as u8]
                } else {
                    vec![b':']
                }
            },
            |_| false,
        );
        assert!(tbl.is_single_digit_bpe());

        let cats = [6918u32, 18549, 31151, 19639];
        let enc_num = |mut v: usize| -> Vec<u32> { s_digits(&mut v) };
        fn s_digits(v: &mut usize) -> Vec<u32> {
            v.to_string()
                .bytes()
                .map(|c| 15 + u32::from(c - b'0'))
                .collect()
        }
        let build_obj = |id: usize| -> Vec<u32> {
            let mut t = vec![35607u32, 306, 763];
            t.extend(enc_num(id));
            t.extend([1288, 591, 3147, 1163, 62]);
            t.extend(enc_num(id));
            t.extend([2129, 5298, 3147, cats[(id - 1) % 4], 2129, 927, 763]);
            t.extend(enc_num(id * 7));
            t.extend([
                1288,
                2932,
                763,
                if (id & 1) == 0 { 1802 } else { 3721 },
                1288,
                13679,
                35580,
                83,
                16,
                2129,
                83,
                17,
                1293,
            ]);
            t
        };

        let mut full = Vec::new();
        for id in 1..=25 {
            full.extend(build_obj(id));
        }
        // Test right across the `id = 19 -> 20` carry rollover (`'1','9' -> '2','0'`, NEVER `':' = 25`!)
        // and `value = 133 -> 140` (`3`-digit progression)!
        let mut prefix = Vec::new();
        for id in 1..=19 {
            prefix.extend(build_obj(id));
        }
        prefix.extend([35607, 306, 763]); // start of object 20 right before `"id": 20`!
        let expected_next = &full[prefix.len()..prefix.len() + 31];
        let (prop, _m) = super::extrapolate_gapped_or_min_suffix_with_decimal_1709(
            &prefix,
            &[],
            1,
            5,
            31,
            248_044,
            Some(&tbl),
        )
        .expect("must synthesize across 19 -> 20 rollover and 133 -> 140 value");
        assert_eq!(prop.as_slice(), expected_next);
    }
}

/// Issue `#1675`: Compact (`~16 KiB <= 64 KiB`, `+0 B` VRAM) host-only `0..=999` canonical
/// decimal 1-token roundtrip lookup table (`num <-> token_id`).
#[derive(Debug, Clone)]
pub struct DecimalTokenTable1675 {
    num_to_id: Box<[u32; MG_DECIMAL_SERIES_MAX_VAL_1675_SSOT]>,
    hash_keys: Box<[u32; MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT]>,
    hash_vals: Box<[u16; MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT]>,
    registered: u16,
}

impl DecimalTokenTable1675 {
    pub fn from_qwen_bpe(
        tok: &crate::qwen_bpe::QwenBpeTokenizer,
        vocab_limit: usize,
        stop_tokens: &[u32],
    ) -> Self {
        Self::from_roundtrip_callbacks(
            vocab_limit,
            stop_tokens,
            |s| Some(tok.encode_plain(s)),
            |id| tok.decode_token_bytes(id).to_vec(),
            |id| tok.is_special_token(id),
        )
    }

    pub fn from_tiktoken(
        tok: &crate::tiktoken::TiktokenBpe,
        vocab_limit: usize,
        stop_tokens: &[u32],
    ) -> Self {
        Self::from_roundtrip_callbacks(
            vocab_limit,
            stop_tokens,
            |s| Some(tok.encode_ordinary(s)),
            |id| tok.decode_token_bytes(id).to_vec(),
            |id| tok.is_special_token(id),
        )
    }

    pub fn from_roundtrip_callbacks<E, D, S>(
        vocab_limit: usize,
        stop_tokens: &[u32],
        mut encode_plain: E,
        mut decode_bytes: D,
        mut is_special: S,
    ) -> Self
    where
        E: FnMut(&str) -> Option<Vec<u32>>,
        D: FnMut(u32) -> Vec<u8>,
        S: FnMut(u32) -> bool,
    {
        let mut num_to_id = Box::new([u32::MAX; MG_DECIMAL_SERIES_MAX_VAL_1675_SSOT]);
        let mut hash_keys = Box::new([u32::MAX; MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT]);
        let mut hash_vals = Box::new([0u16; MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT]);
        let mut registered = 0u16;
        let mask = MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT - 1;

        for val in 0..MG_DECIMAL_SERIES_MAX_VAL_1675_SSOT {
            let s = val.to_string();
            let sb = s.as_bytes();
            if sb.is_empty()
                || (sb.len() > 1 && sb[0] == b'0')
                || !sb.iter().all(u8::is_ascii_digit)
            {
                continue;
            }
            let Some(enc) = encode_plain(&s) else {
                continue;
            };
            if enc.len() != 1 {
                continue;
            }
            let tid = enc[0];
            if tid == u32::MAX
                || (tid as usize) >= vocab_limit
                || is_special(tid)
                || stop_tokens.contains(&tid)
            {
                continue;
            }
            if decode_bytes(tid).as_slice() != sb {
                continue;
            }
            // Verify 1-to-1 uniqueness in the open-addressed reverse map.
            let mut slot = ((tid.wrapping_mul(0x9E37_79B9)) >> 21) as usize & mask;
            let mut duplicate_id = false;
            for _ in 0..MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT {
                let k = hash_keys[slot];
                if k == u32::MAX {
                    hash_keys[slot] = tid;
                    hash_vals[slot] = val as u16;
                    num_to_id[val] = tid;
                    registered = registered.saturating_add(1);
                    break;
                }
                if k == tid {
                    duplicate_id = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if duplicate_id {
                continue;
            }
        }

        Self {
            num_to_id,
            hash_keys,
            hash_vals,
            registered,
        }
    }

    #[inline]
    pub fn registered_count(&self) -> u16 {
        self.registered
    }

    /// True when the tokenizer splits numbers into single ASCII digits (`'0'..'9'` all 1-token,
    /// `'10'` multi-token, e.g. `\p{N}` pre-tokenized `Qwen3.8-Flash-Next`).
    #[inline]
    pub fn is_single_digit_bpe(&self) -> bool {
        self.registered == 10
            && self.id_for_num(10).is_none()
            && (0..10).all(|d| self.id_for_num(d).is_some())
    }

    #[inline]
    pub fn approx_heap_bytes(&self) -> usize {
        MG_DECIMAL_SERIES_MAX_VAL_1675_SSOT * core::mem::size_of::<u32>()
            + MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT
                * (core::mem::size_of::<u32>() + core::mem::size_of::<u16>())
    }

    #[inline]
    pub fn id_for_num(&self, val: usize) -> Option<u32> {
        let tid = *self.num_to_id.get(val)?;
        (tid != u32::MAX).then_some(tid)
    }

    #[inline]
    pub fn num_for_id(&self, tid: u32) -> Option<u16> {
        if tid == u32::MAX {
            return None;
        }
        let mask = MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT - 1;
        let mut slot = ((tid.wrapping_mul(0x9E37_79B9)) >> 21) as usize & mask;
        for _ in 0..MG_DECIMAL_SERIES_HASH_SLOTS_1675_SSOT {
            let k = self.hash_keys[slot];
            if k == tid {
                return Some(self.hash_vals[slot]);
            }
            if k == u32::MAX {
                return None;
            }
            slot = (slot + 1) & mask;
        }
        None
    }
}

/// Issue `#1675` (`Step4GpuAndSpecOpt1671_1696.lean`):
/// Scans ascending 4-block periods `p ∈ 32..=128` over the trailing committed output tokens of the
/// current turn (`<= 512` IDs, strictly excluding prompt, prior turns, and rejected drafts).
/// Returns `(period, 31 predicted token IDs)` on the first `p` where every column is either
/// 4-way invariant or a registered `0..=999` decimal sequence with constant non-zero signed step
/// (`1 <= changing_cols <= min(16, p / 4)`), and all `31` leading next values round-trip to 1 ID.
pub fn extrapolate_decimal_series_1675(
    committed_turn_tokens: &[u32],
    table: &DecimalTokenTable1675,
) -> Option<(usize, [u32; MG_DECIMAL_SERIES_DRAFT_LEN_1675_SSOT])> {
    if table.registered_count() == 0 {
        return None;
    }
    let n = committed_turn_tokens.len();
    if n < MG_DECIMAL_SERIES_BLOCKS_1675_SSOT * MG_DECIMAL_SERIES_MIN_PERIOD_1675_SSOT {
        return None;
    }
    let max_p =
        (n / MG_DECIMAL_SERIES_BLOCKS_1675_SSOT).min(MG_DECIMAL_SERIES_MAX_PERIOD_1675_SSOT);
    'period_loop: for p in MG_DECIMAL_SERIES_MIN_PERIOD_1675_SSOT..=max_p {
        let max_chg = MG_DECIMAL_SERIES_MAX_CHANGING_1675_SSOT.min(p / 4);
        let base = n - MG_DECIMAL_SERIES_BLOCKS_1675_SSOT * p;
        let b0 = &committed_turn_tokens[base..base + p];
        let b1 = &committed_turn_tokens[base + p..base + 2 * p];
        let b2 = &committed_turn_tokens[base + 2 * p..base + 3 * p];
        let b3 = &committed_turn_tokens[base + 3 * p..n];
        let mut changing_cols = 0usize;
        let mut out = [0u32; MG_DECIMAL_SERIES_DRAFT_LEN_1675_SSOT];

        for col in 0..p {
            let t0 = b0[col];
            let t1 = b1[col];
            let t2 = b2[col];
            let t3 = b3[col];
            if t0 == t1 && t1 == t2 && t2 == t3 {
                if col < MG_DECIMAL_SERIES_DRAFT_LEN_1675_SSOT {
                    out[col] = t3;
                }
                continue;
            }
            changing_cols += 1;
            if changing_cols > max_chg {
                continue 'period_loop;
            }
            let (Some(v0), Some(v1), Some(v2), Some(v3)) = (
                table.num_for_id(t0),
                table.num_for_id(t1),
                table.num_for_id(t2),
                table.num_for_id(t3),
            ) else {
                continue 'period_loop;
            };
            let d1 = (v1 as i32) - (v0 as i32);
            let d2 = (v2 as i32) - (v1 as i32);
            let d3 = (v3 as i32) - (v2 as i32);
            if d1 == 0 || d1 != d2 || d2 != d3 {
                continue 'period_loop;
            }
            if col < MG_DECIMAL_SERIES_DRAFT_LEN_1675_SSOT {
                let abs_d = d1.unsigned_abs() as u64;
                let is_neg = d1 < 0;
                if !mg_decimal_series_next_in_range_1675_ir(v3 as u64, abs_d, is_neg) {
                    continue 'period_loop;
                }
                let next_val =
                    mg_decimal_series_next_val_1675_ir(v3 as u64, abs_d, is_neg) as usize;
                let Some(next_id) = table.id_for_num(next_val) else {
                    continue 'period_loop;
                };
                out[col] = next_id;
            }
        }

        if mg_decimal_series_period_admissible_1675_ir(p as u64, n as u64, changing_cols as u64) {
            return Some((p, out));
        }
    }
    None
}
