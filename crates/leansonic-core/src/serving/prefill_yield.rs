//! Conditional 8192-row chunked prefill yielding for multi-slot serving (Issue #596).
//!
//! When a long prompt (`> 2 * chunk_rows`, default `> 16,384` tokens) arrives while one or more
//! other slots are actively decoding, executing the full prefill monolithically causes
//! Head-of-Line (HoL) blocking and severe ITL (Inter-Token Latency) spikes for streaming clients.
//!
//! This module implements a clean-room conditional chunked prefill policy:
//! - **Solo (`active_decode_slots == 0`) or short prompt (`<= 2 * chunk_rows`)**: executes the
//!   entire remaining prompt in one shot (`0%` Cold Prefill throughput regression).
//! - **Concurrent long prompt (`active_decode_slots > 0 && prompt_len > 2 * chunk_rows`)**:
//!   advances prefill in `chunk_rows` (default `8192`) slices and yields GPU control between
//!   chunks so active decode slots run `decode_windows_per_yield` decode rounds, slashing `p99`
//!   ITL while preserving `0-ULP` exact parity for GDN / QSA / PLE / DFlash 2 state.

use crate::generated_low_ir::{
    alone_prefill_slice_len_ir, can_fold_prefill_delta_ir, can_fold_short_within_budget_ir,
    can_pass_yielded_by_eff_rem_1338_ir, can_pass_yielded_long_ir, eff_rem_at_admission_1338_ir,
    next_prefill_slice_len_eff_rem_1338_ir, next_prefill_slice_len_ir,
    salt_overload_window_boost_ir, short_fold_round_budget_ir, should_fold_short_prompt_ir,
    should_prioritize_long_prefill_ir, should_yield_prefill_ir,
};
use crate::generated_spec::{
    DEFAULT_PREFILL_ALONE_CHUNK_ROWS_SSOT, DEFAULT_PREFILL_ALONE_MIN_TAIL_SSOT,
    DEFAULT_PREFILL_YIELD_CHUNK_SSOT, DEFAULT_PREFILL_YIELD_MIN_CHUNKS_SSOT,
    DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS_SSOT, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
    SHORT_PROMPT_FOLD_MAX_TOKS_SSOT,
};
use crate::serving::SaltAdmissionController;

/// Default chunk size (`8192` rows) for interleaved chunked prefill yielding (`#596`, `#1081` Lean SSOT).
pub const DEFAULT_PREFILL_YIELD_CHUNK: usize = DEFAULT_PREFILL_YIELD_CHUNK_SSOT;

/// Minimum prompt size in chunks (`2` chunks = `16,384` tokens at default `8192`) above which
/// conditional chunked prefill yielding activates when other slots are actively decoding (`#1081` Lean SSOT).
pub const DEFAULT_PREFILL_YIELD_MIN_CHUNKS: usize = DEFAULT_PREFILL_YIELD_MIN_CHUNKS_SSOT;

/// Default large-chunk preemption boundary (`65,536` rows) for a lone long prompt when no other
/// decode slot is active (`Issue #773`, `#1081` Lean SSOT).
pub const DEFAULT_PREFILL_ALONE_CHUNK_ROWS: usize = DEFAULT_PREFILL_ALONE_CHUNK_ROWS_SSOT;

/// Minimum preserved tail (`16,384` rows) for lone long-prompt chunked preemption (`Issue #773`, `#1081` Lean SSOT).
pub const DEFAULT_PREFILL_ALONE_MIN_TAIL: usize = DEFAULT_PREFILL_ALONE_MIN_TAIL_SSOT;

/// Configuration for conditional multi-slot chunked prefill yielding (`#596`, `#773`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillYieldConfig {
    /// Rows per prefill chunk when yielding is active (`0` disables yielding).
    pub chunk_rows: usize,
    /// Prompts with `prompt_len <= chunk_rows * min_prompt_chunks` run unchunked.
    pub min_prompt_chunks: usize,
    /// Number of decode rounds to run per yield boundary while a long prefill is in progress.
    pub decode_windows_per_yield: usize,
    /// Lone-prompt preemption chunk size (`65,536` default; `0` disables lone chunking).
    pub alone_chunk_rows: usize,
    /// Minimum tail preserved when splitting a lone long prompt (`16,384` default).
    pub alone_min_tail: usize,
}

impl Default for PrefillYieldConfig {
    fn default() -> Self {
        Self {
            chunk_rows: DEFAULT_PREFILL_YIELD_CHUNK,
            min_prompt_chunks: DEFAULT_PREFILL_YIELD_MIN_CHUNKS,
            decode_windows_per_yield: 1,
            alone_chunk_rows: DEFAULT_PREFILL_ALONE_CHUNK_ROWS,
            alone_min_tail: DEFAULT_PREFILL_ALONE_MIN_TAIL,
        }
    }
}

impl PrefillYieldConfig {
    /// Constructs a configuration with a custom `chunk_rows` (`0` disables yielding & lone split).
    pub fn with_chunk_rows(chunk_rows: usize) -> Self {
        Self {
            chunk_rows,
            alone_chunk_rows: if chunk_rows == 0 {
                0
            } else {
                DEFAULT_PREFILL_ALONE_CHUNK_ROWS
            },
            ..Self::default()
        }
    }

    /// Resolves configuration from CLI override or `LEANSONIC_PREFILL_YIELD_CHUNK` env var.
    pub fn from_env_or_cli(cli_chunk: Option<usize>) -> Self {
        let chunk_rows = cli_chunk
            .or_else(|| {
                std::env::var("LEANSONIC_PREFILL_YIELD_CHUNK")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .unwrap_or(DEFAULT_PREFILL_YIELD_CHUNK);
        let decode_windows_per_yield = std::env::var("LEANSONIC_PREFILL_YIELD_DECODE_WINDOWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&w| w >= 1)
            .unwrap_or(1);
        let alone_chunk_rows = if chunk_rows == 0 {
            0
        } else {
            DEFAULT_PREFILL_ALONE_CHUNK_ROWS
        };
        Self {
            chunk_rows,
            min_prompt_chunks: DEFAULT_PREFILL_YIELD_MIN_CHUNKS,
            decode_windows_per_yield,
            alone_chunk_rows,
            alone_min_tail: DEFAULT_PREFILL_ALONE_MIN_TAIL,
        }
    }

    /// Threshold token length above which conditional yielding activates.
    #[inline]
    pub const fn yield_threshold_tokens(&self) -> usize {
        self.chunk_rows.saturating_mul(self.min_prompt_chunks)
    }

    /// Whether yielding is enabled (`chunk_rows > 0`).
    #[inline]
    pub const fn is_enabled(&self) -> bool {
        self.chunk_rows > 0
    }
}

/// Returns `true` iff a prompt of `prompt_len` tokens should execute in `chunk_rows` slices and
/// yield between chunks given `active_decode_slots` currently decoding slots.
///
/// Matches Lean 4 `should_yield_prefill_ir` (`#1081`).
#[inline]
pub const fn should_yield_prefill(
    active_decode_slots: usize,
    prompt_len: usize,
    cfg: PrefillYieldConfig,
) -> bool {
    should_yield_prefill_ir(
        active_decode_slots as u64,
        prompt_len as u64,
        cfg.chunk_rows as u64,
        cfg.min_prompt_chunks as u64,
    )
}

/// Computes the next slice length for a lone prompt (`active_decode_slots == 0`) with `rem`
/// tokens remaining, preserving at least `min_tail` tokens in the final tail whenever split
/// (`Issue #773`, `#1081` Lean 4 `alone_prefill_slice_len_ir`).
#[inline]
pub const fn alone_prefill_slice_len(
    rem: usize,
    alone_chunk_rows: usize,
    min_tail: usize,
) -> usize {
    alone_prefill_slice_len_ir(rem as u64, alone_chunk_rows as u64, min_tail as u64) as usize
}

/// Computes the exact number of tokens to prefill in the next step for a prompt of `prompt_len`
/// tokens currently at `cursor` (`#1081` Lean 4 `next_prefill_slice_len_ir`).
#[inline]
pub const fn next_prefill_slice_len(
    active_decode_slots: usize,
    prompt_len: usize,
    cursor: usize,
    cfg: PrefillYieldConfig,
) -> usize {
    next_prefill_slice_len_ir(
        active_decode_slots as u64,
        prompt_len as u64,
        cursor as u64,
        cfg.chunk_rows as u64,
        cfg.min_prompt_chunks as u64,
        cfg.alone_chunk_rows as u64,
        cfg.alone_min_tail as u64,
    ) as usize
}

/// Computes fixed admission-time unprefilled remaining tokens `orig_len - initial_cursor`
/// (`#1338`, `basalt#3961` Lean 4 `eff_rem_at_admission_1338_ir`).
#[inline]
pub const fn eff_rem_at_admission(orig_len: usize, initial_cursor: usize) -> usize {
    eff_rem_at_admission_1338_ir(orig_len as u64, initial_cursor as u64) as usize
}

/// Computes the next prefill slice length using admission-time remaining tokens
/// `eff_rem = prompt_len - initial_cursor` for the yield threshold (`#1338`, `basalt#3961`),
/// so cached multi-turn deltas (`eff_rem <= 2 * chunk_rows`) are not unnecessarily split.
#[inline]
pub const fn next_prefill_slice_len_eff_rem(
    active_decode_slots: usize,
    prompt_len: usize,
    initial_cursor: usize,
    cursor: usize,
    cfg: PrefillYieldConfig,
) -> usize {
    next_prefill_slice_len_eff_rem_1338_ir(
        active_decode_slots as u64,
        prompt_len as u64,
        initial_cursor as u64,
        cursor as u64,
        cfg.chunk_rows as u64,
        cfg.min_prompt_chunks as u64,
        cfg.alone_chunk_rows as u64,
        cfg.alone_min_tail as u64,
    ) as usize
}

/// Overflow-free Half-Length Pass predicate (`Issue #773`, `#1081` Lean 4 `can_pass_yielded_long_ir`).
#[inline]
pub const fn can_pass_yielded_long(cand_orig_len: usize, yielded_orig_len: usize) -> bool {
    can_pass_yielded_long_ir(cand_orig_len as u64, yielded_orig_len as u64)
}

/// 2-tier acyclic yielded-pass predicate (`Issue #1338`, `basalt#3961`):
/// passes iff fixed admission `eff_rem` satisfies Half-Length Pass OR an unyielded 1-chunk
/// delta (`rem <= chunk_rows`) satisfies Half-Length Pass against the head's current remaining tokens.
#[inline]
pub const fn can_pass_yielded_by_eff_rem(
    cand_eff_rem: usize,
    head_eff_rem: usize,
    cand_rem: usize,
    head_rem: usize,
    chunk_rows: usize,
    cand_has_yielded: bool,
) -> bool {
    can_pass_yielded_by_eff_rem_1338_ir(
        cand_eff_rem as u64,
        head_eff_rem as u64,
        cand_rem as u64,
        head_rem as u64,
        chunk_rows as u64,
        cand_has_yielded,
    )
}

/// Lightweight scheduler metadata for a pending prefill entry (`Issue #773`, `#801`, `#1338`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingPrefillMeta {
    /// Original total prompt length (`prompt.len()`), fixed for the lifetime of the request.
    pub orig_len: usize,
    /// Fixed admission-time unprefilled remaining tokens (`prompt.len() - initial_cursor`),
    /// immutable across yielded chunks to preserve the acyclic half-length DAG (`#1338`).
    pub eff_rem: usize,
    /// Current prefill cursor (`0` if unstarted, `reuse_len > 0` if prefix-restored, or yielded pos).
    pub cursor: usize,
    /// `true` iff this prompt has already executed at least one prefill chunk and yielded
    /// (`Issue #801`). Strictly separated from `cursor > 0` so prefix-cache-restored short
    /// suffixes (`cursor = reuse_len > 0, has_yielded = false`) are never misclassified as
    /// yielded long prompts.
    pub has_yielded: bool,
    /// Number of consecutive scheduler rounds this non-short prompt was bypassed while waiting.
    pub wait_rounds: usize,
}

/// Selects the next pending prefill entry to execute (`Issue #773`, `#801`), returning
/// `Some((index, forced_starvation_guard))`:
///
/// 1. **Starvation Guard (`max_long_wait_rounds = 3`)**: if any non-short pending prompt has
///    reached `wait_rounds >= max_long_wait_rounds`, selects the most-waited starving prompt
///    (breaking ties by yielded `has_yielded == true` first, then earliest queue index) so its
///    `cursor` is guaranteed to advance within `<= max_long_wait_rounds + 1` rounds even under
///    infinite short/medium arrivals or cancellations.
/// 2. **Half-Length Pass Rule**: if `pending[0]` is a yielded prompt (`has_yielded == true`),
///    allows the earliest subsequent candidate `R` with
///    `can_pass_yielded_long(R.orig_len, pending[0].orig_len)` to pass `pending[0]`; same-scale
///    or longer prompts (`2 * len(R) >= len(A)`) wait for `A` to finish first (no ping-pong or
///    priority inversion).
/// 3. Otherwise picks `pending[0]` (FIFO).
pub fn select_next_pending_prefill(
    pending: &[PendingPrefillMeta],
    max_long_wait_rounds: usize,
) -> Option<(usize, bool)> {
    if pending.is_empty() {
        return None;
    }
    let head = pending[0];
    if head.has_yielded {
        // 1a. Head is a yielded prompt (`has_yielded == true`): enforce starvation ceiling ONLY
        //     among yielded prompts, so an unstarted same-scale prompt `B` (`!has_yielded`,
        //     `2 * len(B) >= len(A)`) can NEVER jump ahead of an in-progress yielded prompt `A`.
        let mut best_yielded: Option<(usize, usize)> = None; // (idx, wait_rounds)
        for (idx, p) in pending.iter().enumerate() {
            if p.has_yielded
                && p.wait_rounds >= max_long_wait_rounds
                && best_yielded.is_none_or(|(_, bw)| p.wait_rounds > bw)
            {
                best_yielded = Some((idx, p.wait_rounds));
            }
        }
        if let Some((idx, _)) = best_yielded {
            return Some((idx, true));
        }

        // 2. Allow the first candidate `R` satisfying `#1338` 2-tier acyclic pass
        //    (fixed admission `eff_rem` half-length DAG OR unyielded 1-chunk delta pass)
        //    to pass the yielded head prompt `A`.
        let head_rem = head.orig_len.saturating_sub(head.cursor);
        for (idx, cand) in pending.iter().enumerate().skip(1) {
            let cand_rem = cand.orig_len.saturating_sub(cand.cursor);
            if can_pass_yielded_by_eff_rem(
                cand.eff_rem,
                head.eff_rem,
                cand_rem,
                head_rem,
                DEFAULT_PREFILL_YIELD_CHUNK,
                cand.has_yielded,
            ) {
                return Some((idx, false));
            }
        }
        return Some((0, false));
    }

    // 1b. No yielded prompts at head (`!head.has_yielded`): force any starving unstarted non-short
    //     prompt that hit `max_long_wait_rounds` ahead of short-prompt folding.
    let mut best_starving: Option<(usize, usize)> = None;
    for (idx, p) in pending.iter().enumerate() {
        if !can_fold_prefill_delta(p.orig_len, p.cursor, p.has_yielded, None)
            && p.wait_rounds >= max_long_wait_rounds
            && best_starving.is_none_or(|(_, bw)| p.wait_rounds > bw)
        {
            best_starving = Some((idx, p.wait_rounds));
        }
    }
    if let Some((idx, _)) = best_starving {
        return Some((idx, true));
    }

    Some((0, false))
}

/// Computes the canonical re-insertion index for a yielded prompt (`has_yielded == true`) into
/// `pending` so all yielded prompts stay strictly ahead of unyielded prompts (including
/// prefix-cache-restored prompts with `cursor > 0 && !has_yielded`) and ordered
/// shortest-admission-`eff_rem`-first among yielded prompts (`Issue #773`, `#801`, `#1338`).
pub fn yielded_reinsert_index(pending: &[PendingPrefillMeta], yielded_eff_rem: usize) -> usize {
    pending
        .iter()
        .position(|p| !p.has_yielded || p.eff_rem >= yielded_eff_rem)
        .unwrap_or(pending.len())
}

/// Maximum prompt length (tokens) eligible for Short-Prompt Folding (`Issue #651`, `#1081` Lean SSOT).
pub const SHORT_PROMPT_FOLD_MAX_TOKS: usize = SHORT_PROMPT_FOLD_MAX_TOKS_SSOT;

/// Default per-round token budget (`B = 2048`) for Short-Prompt Folding during mixed workloads
/// (`active_decode_slots > 0` or a long prompt waiting in `pending`; Issue `#681`, `#1081` Lean SSOT).
pub const DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS: usize = DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS_SSOT;

/// Maximum consecutive short-prompt folding rounds allowed while a long prompt is waiting in
/// `pending` (`3` -> guaranteed long-prompt slice progress within `<= 4` rounds; Issue `#681`, `#1081` Lean SSOT).
pub const SHORT_FOLD_MAX_LONG_WAIT_ROUNDS: usize = SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT;

/// Returns `true` iff a fresh pending prefill (`cursor == 0`) qualifies for Short-Prompt Folding
/// (`#1081` Lean 4 `should_fold_short_prompt_ir`).
#[inline]
pub const fn should_fold_short_prompt(prompt_len: usize, cursor: usize) -> bool {
    should_fold_short_prompt_ir(prompt_len as u64, cursor as u64)
}

/// Returns `true` iff an unyielded pending prefill has a short remaining suffix `1 <= rem <= 512`
/// and no interior checkpoint strictly inside `(cursor, prompt_len)` (`Issue #801`, `#1081` Lean 4
/// `can_fold_prefill_delta_ir`).
#[inline]
pub const fn can_fold_prefill_delta(
    prompt_len: usize,
    cursor: usize,
    has_yielded: bool,
    interior_ckpt_pos: Option<usize>,
) -> bool {
    let (has_cp, cp) = match interior_ckpt_pos {
        Some(v) => (true, v as u64),
        None => (false, 0u64),
    };
    can_fold_prefill_delta_ir(prompt_len as u64, cursor as u64, has_yielded, has_cp, cp)
}

/// Returns `true` iff the scheduler must prioritize the oldest pending long prompt ahead of
/// queued short prompts (`#681`, `#1081` Lean 4 `should_prioritize_long_prefill_ir`).
#[inline]
pub const fn should_prioritize_long_prefill(
    has_long_pending: bool,
    long_wait_rounds: usize,
    max_long_wait_rounds: usize,
) -> bool {
    should_prioritize_long_prefill_ir(
        has_long_pending,
        long_wait_rounds as u64,
        max_long_wait_rounds as u64,
    )
}

/// Effective per-round short-prompt folding token budget (`Issue #681`, `#1081` Lean 4 `short_fold_round_budget_ir`).
#[inline]
pub const fn short_fold_round_budget(
    active_decode_slots: usize,
    has_long_pending: bool,
    mixed_budget_toks: usize,
) -> usize {
    short_fold_round_budget_ir(
        active_decode_slots as u64,
        has_long_pending,
        mixed_budget_toks as u64,
    ) as usize
}

/// Returns `true` iff a short prompt with `rem_tokens` remaining can be folded into the current
/// round given `folded_tokens` already processed and `round_budget` (`#681`, `#1081` overflow-free
/// Lean 4 `can_fold_short_within_budget_ir`).
#[inline]
pub const fn can_fold_short_within_budget(
    folded_tokens: usize,
    rem_tokens: usize,
    round_budget: usize,
) -> bool {
    can_fold_short_within_budget_ir(folded_tokens as u64, rem_tokens as u64, round_budget as u64)
}

/// Integrates with SALT (`#588`) to select how many decode windows to execute between prefill
/// chunks (`#1081` overflow-free Lean 4 `salt_overload_window_boost_ir`).
#[inline]
pub fn salt_recommended_decode_windows(
    salt: Option<&SaltAdmissionController>,
    active_decode_slots: usize,
    cfg: PrefillYieldConfig,
) -> usize {
    let base = cfg.decode_windows_per_yield.max(1);
    let Some(ctrl) = salt else {
        return base;
    };
    let st = ctrl.stats();
    if salt_overload_window_boost_ir(
        st.capacity_tokens as u64,
        active_decode_slots as u64,
        st.used_budget_tokens as u64,
    ) {
        base.max(2)
    } else {
        base
    }
}

/// Runtime telemetry for interleaved chunked prefill yielding (`#596`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefillYieldStats {
    /// Total number of chunked prefill slices executed.
    pub chunks_executed: u64,
    /// Total number of yield boundaries where GPU control was handed to active decode slots.
    pub yield_boundaries: u64,
    /// Total number of monolithic (unchunked) prefills executed (solo or short prompt).
    pub unchunked_prefills: u64,
}

/// Issue `#1739` (`basalt#5774`): Shared starvation-bounded multi-slot pending-queue admission
/// helper backed by Lean 4 `multislot_defer_long_bounded_1739_ir`.
///
/// Guarantees that a waiting long prompt (`prompt_len > long_tok_threshold`) at `pending[0]`
/// can be deferred or bypassed by later short prompts for at most `max_wait_rounds`
/// (`SHORT_FOLD_MAX_LONG_WAIT_ROUNDS = 3`) rounds, ageing `pending[0]` at most once per
/// scheduler admission tick (`aged_head_this_round`).
#[allow(clippy::too_many_arguments)]
pub fn pop_next_starvation_bounded_multislot_job_1739<T>(
    pending: &mut std::collections::VecDeque<T>,
    admitted_long: bool,
    defer_first_long: bool,
    active_nonempty: bool,
    long_tok_threshold: usize,
    max_wait_rounds: usize,
    aged_head_this_round: &mut bool,
    prompt_len_fn: impl Fn(&T) -> usize,
    wait_rounds_fn: impl Fn(&T) -> usize,
    wait_rounds_mut_fn: impl Fn(&mut T) -> &mut usize,
) -> Option<T> {
    let head = pending.front()?;
    let head_len = prompt_len_fn(head);
    let raw_wait = wait_rounds_fn(head);
    let head_wait = if *aged_head_this_round {
        raw_wait.saturating_sub(1)
    } else {
        raw_wait
    };
    if !crate::generated_low_ir::multislot_defer_long_bounded_1739_ir(
        admitted_long,
        defer_first_long,
        active_nonempty,
        head_len as u64,
        head_wait as u64,
        long_tok_threshold as u64,
        max_wait_rounds as u64,
    ) {
        return pending.pop_front();
    }
    if !*aged_head_this_round {
        if let Some(front_mut) = pending.front_mut() {
            let w = wait_rounds_mut_fn(front_mut);
            *w = w.saturating_add(1);
        }
        *aged_head_this_round = true;
    }
    if let Some(short_pos) = pending
        .iter()
        .position(|j| prompt_len_fn(j) <= long_tok_threshold)
    {
        return pending.remove(short_pos);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solo_and_short_prompts_never_yield() {
        let cfg = PrefillYieldConfig::default();
        assert_eq!(cfg.chunk_rows, 8192);
        assert_eq!(cfg.yield_threshold_tokens(), 16384);

        // Solo (active_decode_slots == 0): even 64K runs monolithically.
        assert!(!should_yield_prefill(0, 65536, cfg));
        assert_eq!(next_prefill_slice_len(0, 65536, 0, cfg), 65536);

        // Short prompt (<= 16,384 tokens): runs monolithically even with 4 active decode slots.
        assert!(!should_yield_prefill(4, 8192, cfg));
        assert!(!should_yield_prefill(4, 16384, cfg));
        assert_eq!(next_prefill_slice_len(4, 16384, 0, cfg), 16384);

        // Disabled (chunk_rows == 0): never yields.
        let disabled = PrefillYieldConfig::with_chunk_rows(0);
        assert!(!should_yield_prefill(4, 65536, disabled));
        assert_eq!(next_prefill_slice_len(4, 65536, 0, disabled), 65536);
    }

    #[test]
    fn concurrent_long_prompt_yields_in_8192_chunks_and_terminates() {
        let cfg = PrefillYieldConfig::default();
        let prompt_len = 65536 + 123;
        assert!(should_yield_prefill(4, prompt_len, cfg));

        let mut cursor = 0usize;
        let mut chunks = Vec::new();
        while cursor < prompt_len {
            let step = next_prefill_slice_len(4, prompt_len, cursor, cfg);
            assert!(step > 0 && step <= 8192);
            chunks.push(step);
            cursor += step;
        }
        assert_eq!(cursor, prompt_len);
        assert_eq!(
            chunks,
            vec![8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192, 123]
        );
        assert_eq!(next_prefill_slice_len(4, prompt_len, cursor, cfg), 0);
    }

    #[test]
    fn finishes_monolithically_once_all_decode_slots_drain() {
        let cfg = PrefillYieldConfig::default();
        let prompt_len = 65536;
        // First 2 chunks run with active_decode_slots == 4.
        let s0 = next_prefill_slice_len(4, prompt_len, 0, cfg);
        assert_eq!(s0, 8192);
        let s1 = next_prefill_slice_len(4, prompt_len, s0, cfg);
        assert_eq!(s1, 8192);
        // Now all decode slots finish -> active_decode_slots == 0 -> finish remaining 49152 in one shot!
        let s2 = next_prefill_slice_len(0, prompt_len, s0 + s1, cfg);
        assert_eq!(s2, 65536 - 16384);
    }

    #[test]
    fn short_prompt_folding_admits_short_fresh_only_and_preserves_long_yield() {
        assert!(!should_fold_short_prompt(0, 0));
        assert!(should_fold_short_prompt(1, 0));
        assert!(should_fold_short_prompt(98, 0));
        assert!(should_fold_short_prompt(SHORT_PROMPT_FOLD_MAX_TOKS, 0));
        assert!(!should_fold_short_prompt(SHORT_PROMPT_FOLD_MAX_TOKS + 1, 0));
        assert!(!should_fold_short_prompt(128, 64)); // mid-chunk prompt never re-folded
    }

    #[test]
    fn short_fold_mixed_budget_and_long_fairness_681() {
        // Short-only initial burst: uncapped (preserves C=32 simultaneous start)
        assert_eq!(
            short_fold_round_budget(0, false, DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS),
            usize::MAX
        );
        // Mixed workloads: capped to B = 2048
        assert_eq!(short_fold_round_budget(4, false, 2048), 2048);
        assert_eq!(short_fold_round_budget(0, true, 2048), 2048);
        assert_eq!(short_fold_round_budget(4, true, 2048), 2048);

        // Per-round token budget enforcement for 511-token short prompts with B=2048 (4 shorts = 2044 <= 2048)
        assert!(can_fold_short_within_budget(0, 511, 2048));
        assert!(can_fold_short_within_budget(1533, 511, 2048)); // 2044 <= 2048
        assert!(!can_fold_short_within_budget(2044, 511, 2048)); // 2555 > 2048 -> yield to decode!

        // Anti-starvation: long prompt MUST advance within <= 4 rounds even under continuous short flood
        let mut long_wait = 0usize;
        let mut long_slices = 0usize;
        for round in 0..12 {
            let force_long =
                should_prioritize_long_prefill(true, long_wait, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS);
            if force_long {
                long_slices += 1;
                long_wait = 0;
            } else {
                long_wait += 1;
            }
            assert!(
                long_wait <= SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
                "round {round}: long prompt waited more than 3 consecutive short rounds"
            );
        }
        assert_eq!(
            long_slices, 3,
            "12 rounds with max_wait=3 => 3 forced long slices"
        );
    }

    #[test]
    fn lone_prefill_65536_min_tail_and_half_length_boundaries_773() {
        let cfg = PrefillYieldConfig::default();
        assert_eq!(cfg.alone_chunk_rows, 65_536);
        assert_eq!(cfg.alone_min_tail, 16_384);

        // Exact boundary checks around 65,536 and 81,920 (= 65,536 + 16,384):
        for &len in &[
            1usize, 16_383, 16_384, 65_535, 65_536, 65_537, 81_919, 81_920,
        ] {
            assert_eq!(
                next_prefill_slice_len(0, len, 0, cfg),
                len,
                "lone prompt len={len} <= 81,920 must run monolithically (0% overhead)"
            );
        }

        // Above 81,920: every split chunk is >= min_tail (16,384) and sums exactly to prompt_len.
        for &len in &[
            81_921usize,
            98_304,
            131_072,
            147_456,
            147_457,
            262_144,
            300_000,
        ] {
            let mut cursor = 0usize;
            let mut chunks = Vec::new();
            while cursor < len {
                let step = next_prefill_slice_len(0, len, cursor, cfg);
                assert!(
                    step >= DEFAULT_PREFILL_ALONE_MIN_TAIL,
                    "len={len} produced tail {step} < 16384"
                );
                assert!(step <= len - cursor);
                chunks.push(step);
                cursor += step;
            }
            assert_eq!(cursor, len);
            assert_eq!(chunks.iter().sum::<usize>(), len);
            assert!(
                chunks.len() >= 2,
                "len={len} > 81,920 must expose preemption boundary"
            );
        }
        // Specific shape checks
        assert_eq!(next_prefill_slice_len(0, 81_921, 0, cfg), 65_536);
        assert_eq!(next_prefill_slice_len(0, 81_921, 65_536, cfg), 16_385);
        assert_eq!(next_prefill_slice_len(0, 147_456, 0, cfg), 65_536);
        assert_eq!(next_prefill_slice_len(0, 147_456, 65_536, cfg), 81_920);

        // Half-length exact & +/-1 boundary checks + overflow safety (usize::MAX):
        assert!(!can_pass_yielded_long(0, 200_000));
        assert!(can_pass_yielded_long(99_999, 200_000));
        assert!(!can_pass_yielded_long(100_000, 200_000)); // exact half: 2 * 100k == 200k -> false
        assert!(!can_pass_yielded_long(100_001, 200_000));
        assert!(can_pass_yielded_long(100_000, 200_001)); // 2 * 100k < 200,001 -> true
        assert!(!can_pass_yielded_long(100_001, 200_001)); // 2 * 100,001 > 200,001 -> false
                                                           // Overflow safety: no panic for huge usize values!
        assert!(!can_pass_yielded_long(usize::MAX, usize::MAX));
        assert!(can_pass_yielded_long(usize::MAX / 2, usize::MAX)); // usize::MAX is odd: 2*(MAX/2) = MAX-1 < MAX
        assert!(!can_pass_yielded_long(usize::MAX / 2 + 1, usize::MAX));
        assert!(!can_pass_yielded_long(usize::MAX / 2, usize::MAX - 1)); // MAX-1 is even: 2*(MAX/2) == MAX-1 -> false
    }

    #[test]
    fn yielded_half_pass_anti_starvation_with_same_scale_b_and_cancels_773() {
        // Fixed adversarial trace (Astra_Help):
        // - Long A (200K) starts alone, yields at 65,536.
        // - Same-scale B (180K) arrives behind A (`2 * 180K >= 200K` -> cannot pass A).
        // - Medium/short requests (2K each) keep arriving every round, with some cancelled mid-queue.
        // Verify:
        // 1. Medium requests pass A initially (`2 * 2K < 200K`) while B NEVER passes A.
        // 2. A's `wait_rounds` is NEVER reset by bypasses or cancellations, never exceeds 3, and
        //    A's cursor strictly advances whenever `wait_rounds == 3`.
        // 3. A strictly finishes BEFORE B even starts!
        #[derive(Clone)]
        struct Entry {
            id: &'static str,
            orig_len: usize,
            cursor: usize,
            has_yielded: bool,
            wait_rounds: usize,
        }
        let cfg = PrefillYieldConfig::default();
        let mut queue = vec![Entry {
            id: "A",
            orig_len: 200_000,
            cursor: 0,
            has_yielded: false,
            wait_rounds: 0,
        }];
        let mut active_slots = 0usize;
        let mut a_cursor_hist = Vec::new();
        let mut b_started = false;
        let mut a_finished = false;
        let mut completion_order: Vec<&'static str> = Vec::new();

        // Step 0: Lone A takes first 65,536-row preemption chunk.
        let step0 = next_prefill_slice_len(active_slots, queue[0].orig_len, queue[0].cursor, cfg);
        assert_eq!(step0, 65_536);
        queue[0].cursor += step0;
        queue[0].has_yielded = true;
        a_cursor_hist.push(queue[0].cursor);

        // Now same-scale B (180K) arrives, plus continuous 2K medium arrivals + cancels!
        queue.push(Entry {
            id: "B",
            orig_len: 180_000,
            cursor: 0,
            has_yielded: false,
            wait_rounds: 0,
        });
        let medium_names = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"];
        let mut next_m = 0usize;

        for round in 0..40 {
            if next_m < medium_names.len() {
                queue.push(Entry {
                    id: medium_names[next_m],
                    orig_len: 2_048,
                    cursor: 0,
                    has_yielded: false,
                    wait_rounds: 0,
                });
                next_m += 1;
            }
            // Simulate mid-queue cancellation of M2 and M5 before dispatch (must NOT reset A.wait_rounds)
            if round == 3 || round == 6 {
                queue.retain(|e| e.id != "M2" && e.id != "M5");
            }
            if queue.is_empty() {
                break;
            }
            let metas: Vec<PendingPrefillMeta> = queue
                .iter()
                .map(|e| PendingPrefillMeta {
                    orig_len: e.orig_len,
                    eff_rem: e.orig_len,
                    cursor: e.cursor,
                    has_yielded: e.has_yielded,
                    wait_rounds: e.wait_rounds,
                })
                .collect();
            let (pick_idx, _forced) =
                select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS).unwrap();
            let mut picked = queue.remove(pick_idx);

            // Any non-short entry bypassed (ahead of pick_idx or already yielded) increments wait_rounds!
            for (idx, e) in queue.iter_mut().enumerate() {
                if !can_fold_prefill_delta(e.orig_len, e.cursor, e.has_yielded, None)
                    && (idx < pick_idx || e.has_yielded)
                {
                    e.wait_rounds += 1;
                }
            }
            picked.wait_rounds = 0;

            if picked.id == "B" {
                assert!(
                    a_finished,
                    "same-scale B must NEVER start before yielded long A finishes (round {round})"
                );
                b_started = true;
            }

            let step = next_prefill_slice_len(active_slots, picked.orig_len, picked.cursor, cfg);
            picked.cursor += step;
            if picked.id == "A" {
                a_cursor_hist.push(picked.cursor);
            }
            if picked.cursor >= picked.orig_len {
                completion_order.push(picked.id);
                if picked.id == "A" {
                    a_finished = true;
                }
                active_slots = active_slots.saturating_add(1).min(4);
            } else {
                picked.has_yielded = true;
                let rem_metas: Vec<PendingPrefillMeta> = queue
                    .iter()
                    .map(|e| PendingPrefillMeta {
                        orig_len: e.orig_len,
                        eff_rem: e.orig_len,
                        cursor: e.cursor,
                        has_yielded: e.has_yielded,
                        wait_rounds: e.wait_rounds,
                    })
                    .collect();
                let ins = yielded_reinsert_index(&rem_metas, picked.orig_len);
                queue.insert(ins, picked);
            }

            if let Some(a_entry) = queue.iter().find(|e| e.id == "A") {
                assert!(
                    a_entry.wait_rounds <= SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
                    "round {round}: A.wait_rounds={} exceeded max 3",
                    a_entry.wait_rounds
                );
            }
        }

        assert!(a_finished, "A must complete within bounded rounds");
        assert!(b_started, "B must start once A finishes");
        // Medium prompts M0/M1 passed A before A finished (slashing Tail-TTFT!)
        let a_pos = completion_order.iter().position(|&id| id == "A").unwrap();
        let m0_pos = completion_order.iter().position(|&id| id == "M0").unwrap();
        assert!(
            m0_pos < a_pos,
            "M0 (2K) must pass yielded A (200K) and finish earlier"
        );
        // A's cursor strictly increased on every advance and reached 200,000
        assert!(a_cursor_hist.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(*a_cursor_hist.last().unwrap(), 200_000);
    }

    #[test]
    fn cached_prefix_short_suffix_folding_and_yielded_cursor_separation_801() {
        // 1. Fresh short prompts still fold identically.
        assert!(can_fold_prefill_delta(48, 0, false, None));
        assert!(can_fold_prefill_delta(
            SHORT_PROMPT_FOLD_MAX_TOKS,
            0,
            false,
            None
        ));
        assert!(!can_fold_prefill_delta(
            SHORT_PROMPT_FOLD_MAX_TOKS + 1,
            0,
            false,
            None
        ));
        assert!(!can_fold_prefill_delta(0, 0, false, None));

        // 2. Prefix-cache restored short suffixes (`cursor = reuse_len > 0, has_yielded = false`)
        //    NOW fold cleanly into a single ragged wave (`#801`, basalt#2429/#2434).
        assert!(can_fold_prefill_delta(4096 + 48, 4096, false, None));
        assert!(can_fold_prefill_delta(4096 + 512, 4096, false, None));
        assert!(!can_fold_prefill_delta(4096 + 513, 4096, false, None));
        assert!(!can_fold_prefill_delta(4096, 4096, false, None)); // rem == 0

        // 3. Interior checkpoint boundary guard: checkpoint strictly inside `(cursor, prompt_len)`
        //    disqualifies ragged folding; checkpoints `<= cursor` or `>= prompt_len` allow it.
        assert!(!can_fold_prefill_delta(
            4096 + 256,
            4096,
            false,
            Some(4096 + 128)
        ));
        assert!(can_fold_prefill_delta(4096 + 256, 4096, false, Some(4096)));
        assert!(can_fold_prefill_delta(
            4096 + 256,
            4096,
            false,
            Some(4096 + 256)
        ));

        // 4. Yielded prompts (`has_yielded == true`) NEVER fold even if remaining tail <= 512!
        assert!(!can_fold_prefill_delta(16_384, 16_000, true, None));
        assert!(!can_fold_prefill_delta(128, 64, true, None));

        // 5. `select_next_pending_prefill` & `yielded_reinsert_index` strictly distinguish
        //    prefix-restored (`cursor > 0, has_yielded = false`) from yielded (`has_yielded = true`).
        let q_restored_head = vec![
            PendingPrefillMeta {
                orig_len: 4_144,
                eff_rem: 48,
                cursor: 4_096,
                has_yielded: false,
                wait_rounds: 0,
            },
            PendingPrefillMeta {
                orig_len: 20_000,
                eff_rem: 20_000,
                cursor: 0,
                has_yielded: false,
                wait_rounds: SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
            },
        ];
        // Restored head is NOT yielded, so starving long prompt at index 1 is forced!
        assert_eq!(
            select_next_pending_prefill(&q_restored_head, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
            Some((1, true))
        );

        // Yielded prompt re-inserts strictly ahead of prefix-restored unyielded prompts (`ins == 0`)!
        assert_eq!(yielded_reinsert_index(&q_restored_head, 200_000), 0);

        // Yielded head at index 0 blocks same-scale prefix-restored prompt (`2 * 175.9K >= 200K`)
        // even if the restored prompt has `cursor > 0` and `wait_rounds >= 3`.
        let q_yielded_head = vec![
            PendingPrefillMeta {
                orig_len: 200_000,
                eff_rem: 200_000,
                cursor: 65_536,
                has_yielded: true,
                wait_rounds: 0,
            },
            PendingPrefillMeta {
                orig_len: 180_000,
                eff_rem: 180_000 - 4_096,
                cursor: 4_096,
                has_yielded: false,
                wait_rounds: 5,
            },
        ];
        assert_eq!(
            select_next_pending_prefill(&q_yielded_head, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
            Some((0, false))
        );
    }

    /// Issue `#1081` Red→Green differential & overflow boundary test for `prefill_yield.rs` Lean SSOT.
    #[test]
    fn red_green_1081_prefill_yield_lean_ssot_boundaries_and_overflow() {
        let cfg = PrefillYieldConfig::default();
        let boundary = cfg.alone_chunk_rows + cfg.alone_min_tail; // 81,920
                                                                  // Boundary around alone_chunk + min_tail ± 1:
        assert_eq!(
            alone_prefill_slice_len(boundary - 1, cfg.alone_chunk_rows, cfg.alone_min_tail),
            boundary - 1
        );
        assert_eq!(
            alone_prefill_slice_len(boundary, cfg.alone_chunk_rows, cfg.alone_min_tail),
            boundary
        );
        assert_eq!(
            alone_prefill_slice_len(boundary + 1, cfg.alone_chunk_rows, cfg.alone_min_tail),
            cfg.alone_chunk_rows
        );
        assert_eq!(
            alone_prefill_slice_len(0, cfg.alone_chunk_rows, cfg.alone_min_tail),
            0
        );

        // Overflow-free u64::MAX boundary for alone_prefill_slice_len, can_fold_short_within_budget,
        // can_pass_yielded_long, and 80% SALT overload boost:
        assert_eq!(
            alone_prefill_slice_len(usize::MAX, usize::MAX - 10, 20),
            usize::MAX
        );
        assert!(!can_fold_short_within_budget(usize::MAX, 1, usize::MAX));
        assert!(can_fold_short_within_budget(usize::MAX - 1, 1, usize::MAX));
        assert!(!can_pass_yielded_long(usize::MAX, usize::MAX));
        assert!(!can_pass_yielded_long(usize::MAX / 2 + 1, usize::MAX));
        assert!(can_pass_yielded_long(usize::MAX / 2, usize::MAX));

        // 80% overload boost at u64::MAX (old saturating_mul(10) >= saturating_mul(8) falsely returned true for 50%!):
        assert!(!salt_overload_window_boost_ir(u64::MAX, 1, u64::MAX / 2));
        assert!(!salt_overload_window_boost_ir(
            u64::MAX,
            1,
            u64::MAX - (u64::MAX / 5) - 1
        ));
        assert!(salt_overload_window_boost_ir(
            u64::MAX,
            1,
            u64::MAX - (u64::MAX / 5)
        ));
        for cap in 1u64..=200 {
            for used in 0u64..=cap {
                assert_eq!(
                    salt_overload_window_boost_ir(cap, 1, used),
                    used * 10 >= cap * 8,
                    "cap={cap} used={used}"
                );
            }
        }
    }

    /// Real Red->Green regression test for Issue `#1338` (`basalt#3961`):
    /// 1. Cached 121K multi-turn (`119K` cached, `eff_rem = 2,000`) arriving behind a yielded
    ///    185K cold prompt MUST immediately pass (pre-fix checked `2 * 121K < 185K == false`!).
    /// 2. Cached 121K turn (`111K` cached, `eff_rem = 10,000 <= 2 * 8192`) MUST NOT be split
    ///    into `8192 + 1808` (pre-fix checked `orig_len = 121K > 16384`!).
    /// 3. Two same-scale yielded prompts NEVER ping-pong because `eff_rem` stays fixed at admission.
    #[test]
    fn red_green_1338_eff_rem_priority_and_unsplit_cached_delta() {
        let cfg = PrefillYieldConfig::default();

        // Case 1: basalt#3961 exact scenario (185K cold yielded + 121K with 119K cached -> rem=2K)
        let q = vec![
            PendingPrefillMeta {
                orig_len: 185_000,
                eff_rem: eff_rem_at_admission(185_000, 0),
                cursor: 65_536,
                has_yielded: true,
                wait_rounds: 0,
            },
            PendingPrefillMeta {
                orig_len: 121_000,
                eff_rem: eff_rem_at_admission(121_000, 119_000),
                cursor: 119_000,
                has_yielded: false,
                wait_rounds: 0,
            },
        ];
        assert_eq!(q[1].eff_rem, 2_000);
        assert_eq!(
            select_next_pending_prefill(&q, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
            Some((1, false)),
            "#1338: cached 121K (rem=2K) must overtake yielded 185K cold prefill immediately"
        );
        // And it completes in a single unsplit 2K slice!
        assert_eq!(
            next_prefill_slice_len_eff_rem(4, 121_000, 119_000, 119_000, cfg),
            2_000
        );

        // Case 2: 121K with 111K cached (eff_rem = 10,000 <= 2 * 8,192 = 16,384) -> NO split!
        assert_eq!(
            next_prefill_slice_len_eff_rem(4, 121_000, 111_000, 111_000, cfg),
            10_000,
            "#1338: 10K cached delta must not split into 8192 + 1808"
        );
        // Contrast: cold 121K (initial_cursor = 0) still splits at 8,192 when decode slots active!
        assert_eq!(next_prefill_slice_len_eff_rem(4, 121_000, 0, 0, cfg), 8_192);

        // Case 3: Yielded re-insertion orders by fixed admission `eff_rem` (smaller eff_rem first)
        let q_yielded = vec![PendingPrefillMeta {
            orig_len: 185_000,
            eff_rem: 185_000,
            cursor: 65_536,
            has_yielded: true,
            wait_rounds: 0,
        }];
        assert_eq!(
            yielded_reinsert_index(&q_yielded, eff_rem_at_admission(200_000, 160_000)),
            0,
            "yielded prompt with eff_rem=40K inserts ahead of eff_rem=185K"
        );

        // Case 4: Anti-ping-pong — two yielded prompts with eff_rem=200K and eff_rem=180K
        // stay strictly ordered even after the 200K prompt advances past 150K (live rem=50K < 180K).
        let q_no_pingpong = vec![
            PendingPrefillMeta {
                orig_len: 200_000,
                eff_rem: 200_000,
                cursor: 150_000,
                has_yielded: true,
                wait_rounds: 0,
            },
            PendingPrefillMeta {
                orig_len: 180_000,
                eff_rem: 180_000,
                cursor: 8_192,
                has_yielded: true,
                wait_rounds: 0,
            },
        ];
        assert_eq!(
            select_next_pending_prefill(&q_no_pingpong, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS),
            Some((0, false)),
            "same-scale yielded prompts must not ping-pong"
        );
    }
}
