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

/// Unified per-turn serving controller wiring [`ReasoningBudgetGuard`], [`ToolChoiceEnforcer`],
/// cancellation propagation (`#750`/`#809`), and dialect stop/channel transitions.
pub struct ServingTurnPipeline<D: ChannelDialect> {
    pub dialect: D,
    pub budget_guard: ReasoningBudgetGuard,
    pub tool_enforcer: ToolChoiceEnforcer,
    pub max_new_tokens: usize,
    pub generated_tokens: usize,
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
            tool_enforcer,
            max_new_tokens,
            generated_tokens: 0,
            cancel,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Applies active `ToolChoiceEnforcer` / `forbid_thinking` logit masking before sampling.
    #[inline]
    pub fn mask_logits(&self, logits: &mut [f32]) {
        if let Some(bs) = self.tool_enforcer.step_allow_bitset(logits.len()) {
            bs.apply_to_logits(logits);
        }
    }

    /// Returns `true` when speculative decoding must be paused for the current step (e.g.,
    /// forced tool-choice prefix or active `ToolChoice::Required` transition; `#1502`).
    #[inline]
    pub fn must_pause_speculation(&self) -> bool {
        self.tool_enforcer.step_mode() >= 2
    }

    /// Observes a committed token ID, updating `ToolChoiceEnforcer`, `ReasoningBudgetGuard`,
    /// token counters, and cancellation status deterministically.
    pub fn observe_token(&mut self, token_id: u32) -> TurnStepDecision {
        if self.is_cancelled() {
            return TurnStepDecision::Cancelled;
        }
        self.tool_enforcer.observe_token(token_id as usize);
        if self.dialect.is_stop_token(token_id) {
            return TurnStepDecision::StopEos;
        }
        self.generated_tokens = self.generated_tokens.saturating_add(1);
        if self.generated_tokens >= self.max_new_tokens {
            return TurnStepDecision::StopLength;
        }
        if self.dialect.in_thinking_channel() && !self.dialect.is_think_close_token(token_id) {
            let (_take, should_close) = self.budget_guard.accept_thinking_batch(1);
            if should_close {
                return TurnStepDecision::ForceCloseThinking;
            }
        }
        TurnStepDecision::Continue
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
}
