//! Issue `#1527` Phase 2: Unified Serving Turn Lifecycle Pipeline (`ServingTurnPipeline<D>`).
//!
//! Consolidates the cross-model serving turn controls previously duplicated across
//! `serve_qwen4.rs`, `serve_batch.rs`, `serve_muse_glimmer.rs`, `serve_nemochonk.rs`, and
//! `serve_dory2.rs`:
//! - `ReasoningBudgetGuard` (`#348`, `#1210`, `#1275`)
//! - `ToolChoiceEnforcer` (`#447`, `#1502` thinking-before-tool order)
//! - Undeclared tool-name rejection (`#1483`)
//! - Client disconnect cancellation propagation (`#750`, `#809`)
//! - Shared deterministic UTF-8 streaming, NaN-immune `argmax_f32_det`, grammar-masked
//!   `masked_argmax_with_allow`, `common_prefix_len`, and unconstrained-greedy eligibility.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::generated_low_ir::{
    reasoning_watch_should_close_1739_ir, serving_live_reasoning_watch_active_1755_ir,
    serving_turn_pause_spec_1554_ir, serving_turn_step_decision_1554_ir,
    spec_effective_draft_cap_1210_ir,
};
use crate::generated_spec::{
    FNV1A_64_PRIME_1633_SSOT, REASONING_WATCH_RING_SLOTS_1739_SSOT,
    REASONING_WATCH_SHINGLE_K_1739_SSOT, REASONING_WATCH_WINDOW_LEN_1739_SSOT,
};
use crate::grammar::AllowBitset;
use crate::serving::{GenerationRequest, OpenAiToolDef, ReasoningBudgetGuard, ToolChoiceEnforcer};

/// Model-specific chat/channel framing contract plugged into [`ServingTurnPipeline`].
///
/// Each serving backend (`Qwen`, `Inkling`, `Muse-ATEM`, `Tekken`, `Dory2`) implements only
/// its token-ID-authoritative channel transitions; all budget/tool-choice/cancel/validation
/// invariants execute through one shared state machine.
pub trait ChannelDialect {
    /// Returns `true` if `token_id` terminates generation (EOS / EOT / `<|im_end|>`).
    fn is_stop_token(&self, token_id: u32) -> bool;

    /// Returns `true` if `token_id` opens a thinking/reasoning channel.
    fn is_think_open_token(&self, token_id: u32) -> bool;

    /// Returns `true` if `token_id` closes a thinking/reasoning channel.
    fn is_think_close_token(&self, token_id: u32) -> bool;

    /// Returns `true` if the channel decoder is currently inside thinking/reasoning output.
    fn in_thinking_channel(&self) -> bool;
}

/// Outcome of advancing [`ServingTurnPipeline`] by one emitted token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnStepDecision {
    /// Continue decoding normally.
    Continue,
    /// Thinking budget exhausted on this token: caller must inject the dialect's graceful close
    /// sequence and suppress thinking reopen for the remainder of the turn.
    ForceCloseThinking,
    /// Model emitted a dialect stop token (`finish_reason = "stop"`).
    StopEos,
    /// Token count reached `max_new_tokens` (`finish_reason = "length"`).
    StopLength,
    /// Client disconnected or request was cancelled (`#750`/`#809`).
    Cancelled,
}

impl TurnStepDecision {
    #[inline]
    pub const fn from_lean_ir(code: u64) -> Self {
        match code {
            1 => Self::ForceCloseThinking,
            2 => Self::StopEos,
            3 => Self::StopLength,
            4 => Self::Cancelled,
            _ => Self::Continue,
        }
    }
}

/// Issue `#1739` (`Strata#12932`): Bounded-memory `O(1)`-per-token 5-token shingle watch for
/// catching unspaced CJK (`> 64`-char) and shuffled short-phrase reasoning loops inside `<think>`
/// without per-step heap allocations or false triggers inside fenced code, JSON objects, or tables.
#[derive(Clone)]
pub struct ReasoningNgramWatch1739 {
    enabled: bool,
    think_toks: usize,
    tok_ring: [u32; REASONING_WATCH_SHINGLE_K_1739_SSOT],
    ring_fill: usize,
    ring_cursor: usize,
    table_keys: [u64; REASONING_WATCH_RING_SLOTS_1739_SSOT],
    table_counts: [u8; REASONING_WATCH_RING_SLOTS_1739_SSOT],
    recent_repeats: [bool; REASONING_WATCH_WINDOW_LEN_1739_SSOT],
    recent_cursor: usize,
    recent_repeat_sum: usize,
    in_code_fence: bool,
    backtick_run: u8,
    brace_depth: u16,
    line_is_table: bool,
}

impl ReasoningNgramWatch1739 {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            think_toks: 0,
            tok_ring: [0; REASONING_WATCH_SHINGLE_K_1739_SSOT],
            ring_fill: 0,
            ring_cursor: 0,
            table_keys: [0; REASONING_WATCH_RING_SLOTS_1739_SSOT],
            table_counts: [0; REASONING_WATCH_RING_SLOTS_1739_SSOT],
            recent_repeats: [false; REASONING_WATCH_WINDOW_LEN_1739_SSOT],
            recent_cursor: 0,
            recent_repeat_sum: 0,
            in_code_fence: false,
            backtick_run: 0,
            brace_depth: 0,
            line_is_table: false,
        }
    }

    pub fn from_env_default() -> Self {
        // Lean theorem: audit35_36_static_registry_contract_1738
        static ENV_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ENV_ON.get_or_init(|| {
            std::env::var("LEANSONIC_REASONING_LOOP_WATCH")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        });
        Self::new(on)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    fn observe_span_bytes(&mut self, raw_bytes: &[u8]) {
        for &b in raw_bytes {
            if b == b'`' {
                self.backtick_run = self.backtick_run.saturating_add(1);
                if self.backtick_run == 3 {
                    self.in_code_fence = !self.in_code_fence;
                    self.backtick_run = 0;
                }
            } else {
                self.backtick_run = 0;
                if !self.in_code_fence {
                    match b {
                        b'{' => self.brace_depth = self.brace_depth.saturating_add(1),
                        b'}' => self.brace_depth = self.brace_depth.saturating_sub(1),
                        b'\n' => self.line_is_table = false,
                        b'|' => self.line_is_table = true,
                        _ => {}
                    }
                }
            }
        }
    }

    #[inline]
    pub fn in_structured_span(&self) -> bool {
        self.in_code_fence || self.brace_depth > 0 || self.line_is_table
    }

    /// Observes one thinking token in `O(1)` time (`0` allocations) and returns `true` iff
    /// Lean 4 `reasoning_watch_should_close_1739_ir` triggers a graceful thinking close.
    pub fn observe_thinking_token(&mut self, token_id: u32, raw_bytes: &[u8]) -> bool {
        if !self.enabled {
            return false;
        }
        let was_structured = self.in_structured_span();
        self.observe_span_bytes(raw_bytes);
        let in_structured = was_structured || self.in_structured_span();
        self.think_toks = self.think_toks.saturating_add(1);
        if in_structured {
            self.ring_fill = 0;
            return reasoning_watch_should_close_1739_ir(
                self.enabled,
                true,
                true,
                self.think_toks as u64,
                0,
                self.recent_repeat_sum as u64,
            );
        }
        self.tok_ring[self.ring_cursor] = token_id;
        self.ring_cursor = (self.ring_cursor + 1) % REASONING_WATCH_SHINGLE_K_1739_SSOT;
        if self.ring_fill < REASONING_WATCH_SHINGLE_K_1739_SSOT {
            self.ring_fill += 1;
            if self.ring_fill < REASONING_WATCH_SHINGLE_K_1739_SSOT {
                return false;
            }
        }
        let mut h = FNV1A_64_PRIME_1633_SSOT;
        for off in 0..REASONING_WATCH_SHINGLE_K_1739_SSOT {
            let t = self.tok_ring[(self.ring_cursor + off) % REASONING_WATCH_SHINGLE_K_1739_SSOT];
            h ^= u64::from(t).wrapping_add(1);
            h = h.wrapping_mul(FNV1A_64_PRIME_1633_SSOT);
        }
        let key = if h == 0 { 1 } else { h };
        let mask = REASONING_WATCH_RING_SLOTS_1739_SSOT - 1;
        let s0 = (key as usize) & mask;
        let s1 = ((key >> 16) as usize) & mask;
        let slot = if self.table_keys[s0] == key || self.table_counts[s0] == 0 {
            s0
        } else if self.table_keys[s1] == key || self.table_counts[s1] == 0 {
            s1
        } else if self.table_counts[s0] <= self.table_counts[s1] {
            s0
        } else {
            s1
        };
        let hits = if self.table_keys[slot] == key {
            self.table_counts[slot] = self.table_counts[slot].saturating_add(1);
            self.table_counts[slot] as usize
        } else {
            self.table_keys[slot] = key;
            self.table_counts[slot] = 1;
            1
        };
        let is_repeat = hits >= 2;
        let old = self.recent_repeats[self.recent_cursor];
        if old {
            self.recent_repeat_sum = self.recent_repeat_sum.saturating_sub(1);
        }
        self.recent_repeats[self.recent_cursor] = is_repeat;
        if is_repeat {
            self.recent_repeat_sum += 1;
        }
        self.recent_cursor = (self.recent_cursor + 1) % REASONING_WATCH_WINDOW_LEN_1739_SSOT;

        reasoning_watch_should_close_1739_ir(
            self.enabled,
            true,
            self.in_structured_span(),
            self.think_toks as u64,
            hits as u64,
            self.recent_repeat_sum as u64,
        )
    }
}

/// Unified per-turn serving controller wiring [`ReasoningBudgetGuard`], optional
/// [`ToolChoiceEnforcer`], thinking lockout (`#897`), cancellation propagation (`#750`/`#809`),
/// runtime `ReasoningNgramWatch1739` (`#1739`), and dialect stop/channel transitions governed by
/// `Wave2AServingAndSpec1554.lean`.
pub struct ServingTurnPipeline<D: ChannelDialect> {
    pub dialect: D,
    pub budget_guard: ReasoningBudgetGuard,
    pub tool_enforcer: Option<ToolChoiceEnforcer>,
    pub forbid_thinking: bool,
    pub max_new_tokens: usize,
    pub generated_tokens: usize,
    pub reasoning_watch: ReasoningNgramWatch1739,
    cancel: Option<Arc<AtomicBool>>,
}

impl<D: ChannelDialect> ServingTurnPipeline<D> {
    pub fn new(
        dialect: D,
        budget_guard: ReasoningBudgetGuard,
        tool_enforcer: ToolChoiceEnforcer,
        max_new_tokens: usize,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            dialect,
            budget_guard,
            tool_enforcer: Some(tool_enforcer),
            forbid_thinking: false,
            max_new_tokens,
            generated_tokens: 0,
            reasoning_watch: ReasoningNgramWatch1739::from_env_default(),
            cancel,
        }
    }

    /// Constructs a turn pipeline with optional `reasoning_budget_tokens` and optional
    /// `ToolChoiceEnforcer` (`#1554` Wave 2A constructor for all 5 `serve_*.rs` backends).
    pub fn with_optional_controls(
        dialect: D,
        reasoning_budget_tokens: Option<usize>,
        tool_enforcer: Option<ToolChoiceEnforcer>,
        forbid_thinking: bool,
        max_new_tokens: usize,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            dialect,
            budget_guard: ReasoningBudgetGuard::new(reasoning_budget_tokens),
            tool_enforcer,
            forbid_thinking,
            max_new_tokens,
            generated_tokens: 0,
            reasoning_watch: ReasoningNgramWatch1739::from_env_default(),
            cancel,
        }
    }

    /// Explicitly enables or disables runtime `ReasoningNgramWatch1739` (`#1739`).
    #[inline]
    pub fn with_reasoning_loop_watch(mut self, enabled: bool) -> Self {
        self.reasoning_watch.set_enabled(enabled);
        self
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn tool_enforcer_ref(&self) -> Option<&ToolChoiceEnforcer> {
        self.tool_enforcer.as_ref()
    }

    #[inline]
    pub fn tool_enforcer_mut(&mut self) -> Option<&mut ToolChoiceEnforcer> {
        self.tool_enforcer.as_mut()
    }

    #[inline]
    pub fn is_tool_forcing_active(&self) -> bool {
        self.tool_enforcer
            .as_ref()
            .is_some_and(|enf| enf.is_forcing_active())
    }

    #[inline]
    pub fn tool_step_mode(&self) -> u64 {
        self.tool_enforcer.as_ref().map_or(0, |enf| enf.step_mode())
    }

    /// Applies active `ToolChoiceEnforcer` / `forbid_thinking` logit masking before sampling.
    #[inline]
    pub fn mask_logits(&self, logits: &mut [f32]) {
        if let Some(ref enf) = self.tool_enforcer {
            if let Some(bs) = enf.step_allow_bitset(logits.len()) {
                bs.apply_to_logits(logits);
            }
        }
    }

    /// Selects a forced tool token from `logits` if `ToolChoiceEnforcer::is_forcing_active()`.
    #[inline]
    pub fn select_forced_token_from_logits(
        &self,
        logits: &mut [f32],
        eos_id: usize,
    ) -> Option<u32> {
        let enf = self.tool_enforcer.as_ref()?;
        if enf.is_forcing_active() {
            Some(enf.select_token_from_logits(logits, eos_id) as u32)
        } else {
            None
        }
    }

    /// Returns `true` when speculative decoding must be paused for the current step (e.g.,
    /// forced tool-choice prefix or active `ToolChoice::Required` transition; `#1502`, `#1554`).
    #[inline]
    pub fn must_pause_speculation(&self) -> bool {
        serving_turn_pause_spec_1554_ir(self.tool_step_mode())
    }

    /// Computes Lean-governed speculative draft cap (`#1210`) respecting `ToolChoiceEnforcer`,
    /// remaining `max_new_tokens`, and `ReasoningBudgetGuard`.
    #[inline]
    pub fn spec_draft_cap(&self, max_draft: usize) -> usize {
        if self.is_tool_forcing_active() {
            return 0;
        }
        let rem_new = self.max_new_tokens.saturating_sub(self.generated_tokens) as u64;
        let rem_budget = self.budget_guard.remaining_thinking();
        spec_effective_draft_cap_1210_ir(
            max_draft as u64,
            rem_new,
            self.dialect.in_thinking_channel(),
            rem_budget.is_some(),
            rem_budget.unwrap_or(0) as u64,
        ) as usize
    }

    /// Consumes 1 thinking token from `budget_guard` and returns `(take, close_now)`.
    /// Automatically locks `forbid_thinking = true` when `close_now` triggers (`#897`).
    #[inline]
    pub fn accept_thinking_step(&mut self) -> (usize, bool) {
        let (take, close_now) = self.budget_guard.accept_thinking_batch(1);
        if close_now {
            self.forbid_thinking = true;
        }
        (take, close_now)
    }

    /// Advances `tool_enforcer` observation if present.
    #[inline]
    pub fn observe_tool_token(&mut self, token_id: u32) {
        if let Some(ref mut enf) = self.tool_enforcer {
            enf.observe_token(token_id as usize);
        }
    }

    /// Advances `ReasoningBudgetGuard` AND `ReasoningNgramWatch1739` (`#1739`, `#1755`) for a
    /// live thinking token, returning `(take_count, should_close_thinking)`.
    #[inline]
    pub fn accept_thinking_step_with_watch_1755(
        &mut self,
        token_id: u32,
        raw_bytes: &[u8],
    ) -> (usize, bool) {
        let (take, budget_close) = self.accept_thinking_step();
        let loop_close = if serving_live_reasoning_watch_active_1755_ir(
            true,
            self.dialect.is_stop_token(token_id) || self.dialect.is_think_close_token(token_id),
            budget_close,
        ) {
            self.reasoning_watch
                .observe_thinking_token(token_id, raw_bytes)
        } else {
            false
        };
        if loop_close {
            self.forbid_thinking = true;
        }
        (take, budget_close || loop_close)
    }

    /// Observes a committed token ID (without decoded byte inspection), delegating to
    /// [`Self::observe_token_with_bytes`].
    #[inline]
    pub fn observe_token(&mut self, token_id: u32) -> TurnStepDecision {
        self.observe_token_with_bytes(token_id, &[])
    }

    /// Observes a committed token ID and its decoded UTF-8 bytes, updating `ToolChoiceEnforcer`,
    /// `ReasoningBudgetGuard`, `ReasoningNgramWatch1739` (`#1739`), token counters, and
    /// cancellation status deterministically via `serving_turn_step_decision_1554_ir`.
    pub fn observe_token_with_bytes(
        &mut self,
        token_id: u32,
        raw_bytes: &[u8],
    ) -> TurnStepDecision {
        let cancelled = self.is_cancelled();
        if !cancelled {
            self.observe_tool_token(token_id);
        }
        let is_stop = self.dialect.is_stop_token(token_id);
        let in_think = self.dialect.in_thinking_channel();
        let is_think_close = self.dialect.is_think_close_token(token_id);
        let budget_close_now = if !cancelled
            && !is_stop
            && self.generated_tokens.saturating_add(1) < self.max_new_tokens
            && in_think
            && !is_think_close
        {
            let (_take, should_close) = self.accept_thinking_step();
            let loop_close = self
                .reasoning_watch
                .observe_thinking_token(token_id, raw_bytes);
            if loop_close {
                self.forbid_thinking = true;
            }
            should_close || loop_close
        } else {
            false
        };
        let dec = TurnStepDecision::from_lean_ir(serving_turn_step_decision_1554_ir(
            cancelled,
            is_stop,
            in_think,
            is_think_close,
            budget_close_now,
            self.generated_tokens as u64,
            self.max_new_tokens as u64,
        ));
        if !cancelled && !is_stop {
            self.generated_tokens = self.generated_tokens.saturating_add(1);
        }
        dec
    }
}

/// Returns the longest common prefix length of two token ID slices.
#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Incrementally flushes complete UTF-8 prefixes from `buf` into `emit`, holding back only
/// trailing incomplete multi-byte sequences (`1..=3` bytes) for the next token chunk.
pub fn flush_utf8_stream<F: FnMut(&str)>(buf: &mut Vec<u8>, mut emit: F) {
    loop {
        if buf.is_empty() {
            return;
        }
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                emit(valid);
                buf.clear();
                return;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    let valid = std::str::from_utf8(&buf[..valid_up_to]).unwrap_or("");
                    emit(valid);
                    buf.drain(..valid_up_to);
                    continue;
                }
                if let Some(error_len) = err.error_len() {
                    emit("\u{FFFD}");
                    buf.drain(..error_len);
                    continue;
                }
                // Incomplete multi-byte sequence at tail: keep buffered until next token arrives.
                return;
            }
        }
    }
}

/// Deterministic NaN-immune `argmax` over `logits` with strict lowest-ID tie-breaking,
/// falling back to `fallback_id` when all entries are `NaN` or `-inf`.
/// Matches Blackwell `common/argmax_rank_key.cuh` (`u64` lexicographic rank-key) bit-for-bit.
#[inline]
pub fn argmax_f32_det_or(logits: &[f32], fallback_id: u32) -> u32 {
    let mut best_id = fallback_id;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    best_id
}

/// Deterministic NaN-immune `argmax` over `logits` with strict lowest-ID tie-breaking (`0` fallback).
#[inline]
pub fn argmax_f32_det(logits: &[f32]) -> u32 {
    argmax_f32_det_or(logits, 0)
}

/// Zero-overhead token-`0` fail-closed guard (`#1765` Vuln 1, `basalt#5931`):
/// - When `tok != 0`, returns `Ok(())` immediately without scanning `logits`.
/// - When `tok == 0`, scans `logits` and fails closed if any entry is `NaN` or if all finite
///   entries are degenerate/identical (including empty or all-`±inf` rows).
#[inline]
pub fn validate_selected_token_logits_1765(tok: u32, logits: &[f32]) -> Result<(), String> {
    if tok != 0 {
        debug_assert!(crate::generated_low_ir::logits_row_usable_check_1765_ir(
            false, false, false
        ));
        return Ok(());
    }
    let mut has_nan = false;
    let mut first_finite: Option<f32> = None;
    let mut has_distinct_finite = false;
    for &v in logits {
        if v.is_nan() {
            has_nan = true;
            break;
        }
        if v.is_finite() {
            match first_finite {
                None => first_finite = Some(v),
                Some(f) if f != v => has_distinct_finite = true,
                Some(_) => {}
            }
        }
    }
    let all_equal = !has_distinct_finite;
    if !crate::generated_low_ir::logits_row_usable_check_1765_ir(has_nan, all_equal, true) {
        return Err(
            "GPU numeric fault: degenerate all-NaN or constant logits produced token 0 (#1765)"
                .into(),
        );
    }
    Ok(())
}

/// Deterministic `argmax` with `#1765` Vuln 1 fail-closed guard when selected token is `0`.
#[inline]
pub fn argmax_f32_det_checked_1765(logits: &[f32]) -> Result<u32, String> {
    let tok = argmax_f32_det(logits);
    validate_selected_token_logits_1765(tok, logits)?;
    Ok(tok)
}

/// Deterministic grammar-masked `argmax` over `logits` restricted to allowed token IDs in `allow`,
/// falling back to `fallback_id` when no allowed entry exceeds `-inf`.
#[inline]
pub fn masked_argmax_with_allow_or(logits: &[f32], allow: &AllowBitset, fallback_id: u32) -> u32 {
    let mut best_id = fallback_id;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if allow.is_allowed(i) && !v.is_nan() && v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    best_id
}

/// Deterministic grammar-masked `argmax` over `logits` restricted to allowed token IDs in `allow`.
#[inline]
pub fn masked_argmax_with_allow(logits: &[f32], allow: &AllowBitset) -> u32 {
    masked_argmax_with_allow_or(logits, allow, argmax_f32_det(logits))
}

/// Returns `true` when `req` is an unconstrained greedy request (`temperature == 0`, no
/// `response_format`, no `script_filter`, no `tools`/`tool_choice`, no reasoning budget).
#[inline]
pub fn is_unconstrained_greedy_request(req: &GenerationRequest) -> bool {
    req.response_format.is_none()
        && req.reasoning_budget_tokens.is_none()
        && req.tools.is_empty()
        && req.tool_choice.is_none()
        && req.temperature <= 0.0
        && req.script_filter.is_none()
}

/// Resolves a model-emitted tool name against declared OpenAI `tools` (`#1483`).
///
/// Rejects undeclared tool names (`None`) rather than silently forwarding hallucinated tool names
/// into structured `tool_calls`. Supports exact match first, then case-insensitive fallback.
pub fn resolve_declared_tool_name<'a>(
    raw_name: &str,
    tools: &'a [OpenAiToolDef],
) -> Option<&'a str> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() || tools.is_empty() {
        return None;
    }
    if let Some(t) = tools.iter().find(|t| t.name == trimmed) {
        return Some(t.name.as_str());
    }
    tools
        .iter()
        .find(|t| t.name.eq_ignore_ascii_case(trimmed))
        .map(|t| t.name.as_str())
}

/// Appends a JSON-escaped string payload (without surrounding quotes) onto `out`.
pub fn push_json_escaped(out: &mut String, s: &str) {
    out.push_str(&crate::serving::json_escape(s));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::ToolChoice;

    struct MockDialect {
        eos: u32,
        think_open: u32,
        think_close: u32,
        in_think: bool,
    }

    impl ChannelDialect for MockDialect {
        fn is_stop_token(&self, token_id: u32) -> bool {
            token_id == self.eos
        }
        fn is_think_open_token(&self, token_id: u32) -> bool {
            token_id == self.think_open
        }
        fn is_think_close_token(&self, token_id: u32) -> bool {
            token_id == self.think_close
        }
        fn in_thinking_channel(&self) -> bool {
            self.in_think
        }
    }

    #[test]
    fn red_green_1527_turn_pipeline_budget_cancel_and_tool_choice() {
        let cancel = Arc::new(AtomicBool::new(false));
        let dialect = MockDialect {
            eos: 2,
            think_open: 10,
            think_close: 11,
            in_think: true,
        };
        let enforcer = ToolChoiceEnforcer::new(
            Some(ToolChoice::Required),
            vec![20],
            true,
            Some(11),
            Vec::new(),
        );
        let mut pipe = ServingTurnPipeline::new(
            dialect,
            ReasoningBudgetGuard::new(Some(2)),
            enforcer,
            16,
            Some(Arc::clone(&cancel)),
        );

        // Inside thinking: budget allows 2 tokens, 2nd triggers ForceCloseThinking.
        assert_eq!(pipe.observe_token(50), TurnStepDecision::Continue);
        assert_eq!(pipe.observe_token(51), TurnStepDecision::ForceCloseThinking);

        // Close thinking -> tool enforcer becomes active for Required tool opener.
        pipe.dialect.in_think = false;
        assert_eq!(pipe.observe_token(11), TurnStepDecision::Continue);
        assert!(pipe.must_pause_speculation());

        // Client disconnect propagates immediately (#750/#809).
        cancel.store(true, Ordering::Relaxed);
        assert_eq!(pipe.observe_token(20), TurnStepDecision::Cancelled);
    }

    #[test]
    fn red_green_1527_utf8_stream_argmax_and_undeclared_tool_rejection() {
        let mut buf = Vec::new();
        let mut out = String::new();
        // Split 3-byte UTF-8 'あ' (E3 81 82) across chunks.
        buf.extend_from_slice(&[0xE3, 0x81]);
        flush_utf8_stream(&mut buf, |s| out.push_str(s));
        assert!(out.is_empty());
        buf.push(0x82);
        flush_utf8_stream(&mut buf, |s| out.push_str(s));
        assert_eq!(out, "あ");

        // NaN-immune deterministic min-id tie-break argmax.
        assert_eq!(argmax_f32_det(&[f32::NAN, 1.5, 1.5, 0.2]), 1);
        let mut allow = AllowBitset::new_empty(4);
        allow.allow(2);
        allow.allow(3);
        assert_eq!(masked_argmax_with_allow(&[10.0, 9.0, 1.5, 1.5], &allow), 2);

        // Undeclared tool rejected (#1483).
        let tools = vec![OpenAiToolDef {
            name: "get_weather".to_string(),
            description: String::new(),
            parameters_json: "{}".to_string(),
        }];
        assert_eq!(
            resolve_declared_tool_name("get_weather", &tools),
            Some("get_weather")
        );
        assert_eq!(
            resolve_declared_tool_name("GET_WEATHER", &tools),
            Some("get_weather")
        );
        assert_eq!(
            resolve_declared_tool_name("hallucinated_tool", &tools),
            None
        );
    }

    #[test]
    fn red_green_1554_all_five_channel_dialects_and_cancel_eos_precedence() {
        use crate::serving::channel_dialects::{
            Dory2Dialect, InklingDialect, MuseAtemDialect, QwenDialect, TekkenDialect,
        };

        let q = QwenDialect::new(true, 151667, 151668);
        assert!(q.is_think_open_token(151667));
        assert!(q.is_think_close_token(151668));
        assert!(q.in_thinking_channel());

        let ink = InklingDialect::new(false, 100001, 100010, 100011);
        assert!(ink.is_stop_token(100001));
        assert!(ink.is_think_open_token(100010));
        assert!(ink.is_think_close_token(100011));
        assert!(!ink.in_thinking_channel());

        let muse = MuseAtemDialect::new();
        assert!(!muse.in_thinking_channel());

        let tekken = TekkenDialect::new(true, 34, 35);
        assert!(tekken.is_think_open_token(34));
        assert!(tekken.is_think_close_token(35));
        assert!(tekken.in_thinking_channel());

        let dory = Dory2Dialect::new(false, 151667, 151668);
        assert!(dory.is_think_open_token(151667));
        assert!(dory.is_think_close_token(151668));
        assert!(!dory.in_thinking_channel());

        // EOS takes precedence over Length at the final step (`turn_eos_before_length_1554`).
        let mut pipe =
            ServingTurnPipeline::with_optional_controls(ink, Some(1), None, false, 1, None);
        assert_eq!(pipe.observe_token(100001), TurnStepDecision::StopEos);

        // Inside `<think>`, Required tool choice does not pause speculation (`#1523`), whereas once
        // outside `<think>`, `must_pause_speculation()` triggers and `spec_draft_cap` drops to 0.
        let enforcer_thinking =
            ToolChoiceEnforcer::new(Some(ToolChoice::Required), vec![77], true, Some(11), vec![]);
        let pipe_thinking = ServingTurnPipeline::with_optional_controls(
            QwenDialect::new(true, 10, 11),
            None,
            Some(enforcer_thinking),
            false,
            32,
            None,
        );
        assert!(!pipe_thinking.must_pause_speculation());

        let enforcer_active =
            ToolChoiceEnforcer::new(Some(ToolChoice::Required), vec![77], false, None, vec![]);
        let pipe_tool = ServingTurnPipeline::with_optional_controls(
            QwenDialect::new(false, 10, 11),
            None,
            Some(enforcer_active),
            false,
            32,
            None,
        );
        assert_eq!(pipe_tool.spec_draft_cap(8), 0);
        assert!(pipe_tool.must_pause_speculation());
    }
}
