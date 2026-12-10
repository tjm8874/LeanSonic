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

use crate::serving::SaltAdmissionController;

/// Default chunk size (`8192` rows) for interleaved chunked prefill yielding (`#596`).
pub const DEFAULT_PREFILL_YIELD_CHUNK: usize = 8192;

/// Minimum prompt size in chunks (`2` chunks = `16,384` tokens at default `8192`) above which
/// conditional chunked prefill yielding activates when other slots are actively decoding.
pub const DEFAULT_PREFILL_YIELD_MIN_CHUNKS: usize = 2;

/// Configuration for conditional multi-slot chunked prefill yielding (`#596`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillYieldConfig {
    /// Rows per prefill chunk when yielding is active (`0` disables yielding).
    pub chunk_rows: usize,
    /// Prompts with `prompt_len <= chunk_rows * min_prompt_chunks` run unchunked.
    pub min_prompt_chunks: usize,
    /// Number of decode rounds to run per yield boundary while a long prefill is in progress.
    pub decode_windows_per_yield: usize,
}

impl Default for PrefillYieldConfig {
    fn default() -> Self {
        Self {
            chunk_rows: DEFAULT_PREFILL_YIELD_CHUNK,
            min_prompt_chunks: DEFAULT_PREFILL_YIELD_MIN_CHUNKS,
            decode_windows_per_yield: 1,
        }
    }
}

impl PrefillYieldConfig {
    /// Constructs a configuration with a custom `chunk_rows` (`0` disables yielding).
    pub fn with_chunk_rows(chunk_rows: usize) -> Self {
        Self {
            chunk_rows,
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
        Self {
            chunk_rows,
            min_prompt_chunks: DEFAULT_PREFILL_YIELD_MIN_CHUNKS,
            decode_windows_per_yield,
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
/// Matches Lean 4 theorem `prefill_yield_solo_or_short_unchunked`.
#[inline]
pub const fn should_yield_prefill(
    active_decode_slots: usize,
    prompt_len: usize,
    cfg: PrefillYieldConfig,
) -> bool {
    cfg.chunk_rows > 0
        && active_decode_slots > 0
        && prompt_len > cfg.chunk_rows.saturating_mul(cfg.min_prompt_chunks)
}

/// Computes the exact number of tokens to prefill in the next step for a prompt of `prompt_len`
/// tokens currently at `cursor`.
///
/// Guarantees (proven in Lean 4 `ServingAndPrompt.lean`):
/// - `cursor >= prompt_len` => `0`
/// - `cursor < prompt_len` => `1 <= step <= prompt_len - cursor` (strict progress & termination)
/// - `active_decode_slots == 0` or `prompt_len <= 2 * chunk_rows` or `chunk_rows == 0` =>
///   `step == prompt_len - cursor` (`0%` Cold Prefill overhead!)
#[inline]
pub const fn next_prefill_slice_len(
    active_decode_slots: usize,
    prompt_len: usize,
    cursor: usize,
    cfg: PrefillYieldConfig,
) -> usize {
    if cursor >= prompt_len {
        return 0;
    }
    let rem = prompt_len - cursor;
    if should_yield_prefill(active_decode_slots, prompt_len, cfg) {
        if cfg.chunk_rows < rem {
            cfg.chunk_rows
        } else {
            rem
        }
    } else {
        rem
    }
}

/// Maximum prompt length (tokens) eligible for Short-Prompt Folding (`Issue #651` Track 2):
/// queued short prompts `<= 512` tokens are admitted together before starting the decode wave so
/// `C = 16 / 32` short-generation waves immediately reach full slot occupancy (`>= 15.6/16`, `>= 31.2/32`).
pub const SHORT_PROMPT_FOLD_MAX_TOKS: usize = 512;

/// Default per-round token budget (`B = 2048`) for Short-Prompt Folding during mixed workloads
/// (`active_decode_slots > 0` or a long prompt waiting in `pending`; Issue `#681`).
/// Short-only simultaneous bursts (`active_decode_slots == 0 && !has_long_pending`) remain
/// uncapped so `C = 16 / 32` cold bursts preserve full slot occupancy.
pub const DEFAULT_SHORT_FOLD_MIXED_BUDGET_TOKS: usize = 2048;

/// Maximum consecutive short-prompt folding rounds allowed while a long prompt is waiting in
/// `pending` (`3` -> guaranteed long-prompt slice progress within `<= 4` rounds; Issue `#681`).
pub const SHORT_FOLD_MAX_LONG_WAIT_ROUNDS: usize = 3;

/// Returns `true` iff a fresh pending prefill (`cursor == 0`) qualifies for Short-Prompt Folding.
/// Matches Lean 4 theorem `q4_short_prompt_folding_slot_bounds`.
#[inline]
pub const fn should_fold_short_prompt(prompt_len: usize, cursor: usize) -> bool {
    cursor == 0 && prompt_len > 0 && prompt_len <= SHORT_PROMPT_FOLD_MAX_TOKS
}

/// Returns `true` iff the scheduler must prioritize the oldest pending long prompt ahead of
/// queued short prompts to prevent starvation (`<= max_long_wait_rounds + 1` rounds; Issue `#681`).
/// Matches Lean 4 theorem `short_fold_mixed_budget_and_long_fairness_681`.
#[inline]
pub const fn should_prioritize_long_prefill(
    has_long_pending: bool,
    long_wait_rounds: usize,
    max_long_wait_rounds: usize,
) -> bool {
    has_long_pending && long_wait_rounds >= max_long_wait_rounds
}

/// Effective per-round short-prompt folding token budget (`Issue #681`):
/// - Short-only simultaneous start (`active_decode_slots == 0 && !has_long_pending`): `usize::MAX`
///   (preserves `#651` `C = 16 / 32` burst throughput).
/// - Mixed workload (`active_decode_slots > 0 || has_long_pending`): capped to `mixed_budget_toks`.
#[inline]
pub const fn short_fold_round_budget(
    active_decode_slots: usize,
    has_long_pending: bool,
    mixed_budget_toks: usize,
) -> usize {
    if active_decode_slots == 0 && !has_long_pending {
        usize::MAX
    } else {
        mixed_budget_toks
    }
}

/// Returns `true` iff a short prompt with `rem_tokens` remaining can be folded into the current
/// round given `folded_tokens` already processed and `round_budget` (`Issue #681`).
/// Always admits the first short prompt (`folded_tokens == 0`) when `round_budget > 0`.
#[inline]
pub const fn can_fold_short_within_budget(
    folded_tokens: usize,
    rem_tokens: usize,
    round_budget: usize,
) -> bool {
    if round_budget == 0 || rem_tokens == 0 {
        return false;
    }
    folded_tokens == 0 || folded_tokens.saturating_add(rem_tokens) <= round_budget
}

/// Integrates with SALT (`#588`) to select how many decode windows to execute between prefill
/// chunks. Under high active session pressure, runs at least `cfg.decode_windows_per_yield`
/// windows (and up to 2 windows when SALT is actively enforcing budget under overload) so
/// admitted sessions preserve smooth streaming ITL.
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
    if st.capacity_tokens > 0
        && active_decode_slots > 0
        && st.used_budget_tokens.saturating_mul(10) >= st.capacity_tokens.saturating_mul(8)
    {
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
}
