//! Unified Single-Prompt (`-p`) & OpenAI-Compatible HTTP/SSE Serving Engine (`serve`).
//!
//! Enforces the Lean 4 `LeanSonic.Proofs.ServingAndPrompt` formal guarantees at runtime:
//! 1. Bounded `64`-slot RAII lease admission (`SERVE_MAX_HTTP_STREAMS <= MAX_CONCURRENT_SLOTS`)
//!    with automatic leak-free slot reclamation on client disconnect.
//! 2. `2048`-token (`PREFILL_CHUNK_TOKENS`) chunked prefill strictly separated from decode
//!    GEMMs (`separatePrefillAndDecodeGemms = true`), guaranteeing `0-ULP` bitwise parity
//!    between `leansonic -p "..."` and `POST /v1/chat/completions` under concurrent load.
//! 3. Runtime `SseAutomaton` state-machine guard mirroring `LeanSonic.stepSseAutomaton`
//!    (`Init -> StreamingDeltas -> AwaitingDone -> Terminated`), guaranteeing exact
//!    `finish_reason` and terminal `data: [DONE]\n\n` framing.
//! 4. Exact OpenAI `usage` accounting (`prompt_tokens + completion_tokens == total_tokens`).

use std::sync::Mutex;
use std::time::Instant;

use crate::bytecode::VisitProgram;
use crate::engine::MinimalEngine;
use crate::generated_low_ir::{
    enable_thinking_forces_none_1129_ir, is_ascii_ws_byte_1566_ir, json_byte_eq_1129_ir,
    json_is_digit_1129_ir, json_is_exp_1129_ir, json_is_sign_1129_ir,
    logit_mask_should_suppress_non_forced_1129_ir, logit_mask_tid_in_bounds_1129_ir,
    msg_has_usable_payload_1129_ir, parallel_tool_group_bijective_1129_ir,
    parallel_tool_is_candidate_assistant_1129_ir, parallel_tool_run_matches_declared_1129_ir,
    parallel_tool_vecs_aligned_1129_ir, qwen_should_recover_reasoning_tool_calls_1172_ir,
    reasoning_budget_can_keep_thinking_1129_ir, reasoning_cache_apply_eligible_1129_ir,
    render_should_emit_no_think_1129_ir, request_exceeds_context_budget_1129_ir,
    serving_idx_in_bounds_1129_ir, serving_len_non_empty_1129_ir,
    serving_xml_param_gap_ws_only_1566_ir, should_run_parallel_tool_align_1129_ir,
    slot_decode_has_next_step_1129_ir, slot_decode_is_eos_1129_ir, slot_logit_mask_active_1129_ir,
    stream_include_usage_effective_1129_ir, tool_choice_is_satisfied_1502_ir,
    tool_choice_next_thinking_active_1502_ir, tool_choice_step_mode_1502_ir,
    written_cache_should_evict_1129_ir, written_cache_tc_eligible_1129_ir,
    written_cache_triple_valid_1129_ir, xml_closer_masked_by_open_param_1756_ir,
    xml_closer_scan_next_cursor_1756_ir,
};
use crate::generated_spec::{
    DECODE_ROUNDS_PER_PREFILL_CHUNK, MAX_CONCURRENT_SLOTS, PREFILL_CHUNK_TOKENS,
    SERVE_DEFAULT_MAX_NEW_TOKENS, SERVE_MAX_HTTP_BODY_BYTES, SERVE_MAX_HTTP_STREAMS,
    SYNTHETIC_ENGINE_HIDDEN_DIM_SSOT, SYNTHETIC_EOS_TOKEN_ID_SSOT,
    WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES_SSOT,
};

const VOCAB_TABLE: [&str; 32] = [
    " loop",
    "ed",
    " MoE",
    " Black",
    "well",
    " tensor",
    " core",
    " split",
    "-KV",
    " 0-ULP",
    " Lean",
    "4",
    " proof",
    " verified",
    " GDN",
    " QSA",
    " state",
    " ring",
    " async",
    " HtoD",
    " planar",
    " SoA",
    " warp",
    " tile",
    " fast",
    " decode",
    " prefill",
    " chunk",
    " exact",
    ".",
    "\n",
    "<|eos|>",
];

const EOS_TOKEN_ID: usize = SYNTHETIC_EOS_TOKEN_ID_SSOT;
const ENGINE_HIDDEN_DIM: usize = SYNTHETIC_ENGINE_HIDDEN_DIM_SSOT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

/// Mirrors `LeanSonic.SseAutomatonState` & `stepSseAutomaton`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseAutomatonState {
    Init,
    StreamingDeltas,
    AwaitingDone,
    Terminated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseFrameKind {
    RoleHeader,
    /// Thinking/reasoning delta chunk (`delta.reasoning_content`, Issue `#747`).
    ReasoningDelta,
    ContentDelta,
    /// Incremental OpenAI tool-call delta chunk (`delta.tool_calls`, Issue `#1583`).
    ToolCallDelta,
    FinishChunk(FinishReason),
    UsageChunk,
    DoneSentinel,
}

/// Structured streaming event emitted by `ServingBackend::generate_stream_cancellable` (`#747`, `#1583`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDelta<'a> {
    /// Visible assistant output (`delta.content` on chat, `text` on completions).
    Visible(&'a str),
    /// Thinking-channel output (`delta.reasoning_content` on chat, `: keepalive` on completions).
    Reasoning(&'a str),
    /// Incremental OpenAI tool-call start header (`delta.tool_calls[index]` with `id` + `name`, `#1583`).
    ToolCallStart { index: usize, name: &'a str },
    /// Incremental OpenAI tool-call JSON arguments fragment (`delta.tool_calls[index].function.arguments`, `#1583`).
    ToolCallArgs {
        index: usize,
        arguments_delta: &'a str,
    },
    /// Transport-level SSE comment heartbeat (`: keepalive\n\n`) during long prefill / stalls.
    Keepalive,
}

#[derive(Debug, Clone)]
pub struct SseProtocolGuard {
    state: SseAutomatonState,
}

impl Default for SseProtocolGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl SseProtocolGuard {
    pub fn new() -> Self {
        Self {
            state: SseAutomatonState::Init,
        }
    }

    pub fn transition(&mut self, frame: SseFrameKind) -> Result<SseAutomatonState, &'static str> {
        let next = match (self.state, frame) {
            (SseAutomatonState::Init, SseFrameKind::RoleHeader) => {
                SseAutomatonState::StreamingDeltas
            }
            (
                SseAutomatonState::StreamingDeltas,
                SseFrameKind::ContentDelta
                | SseFrameKind::ReasoningDelta
                | SseFrameKind::ToolCallDelta,
            ) => SseAutomatonState::StreamingDeltas,
            (SseAutomatonState::StreamingDeltas, SseFrameKind::FinishChunk(_)) => {
                SseAutomatonState::AwaitingDone
            }
            (SseAutomatonState::AwaitingDone, SseFrameKind::UsageChunk) => {
                SseAutomatonState::AwaitingDone
            }
            (SseAutomatonState::AwaitingDone, SseFrameKind::DoneSentinel) => {
                SseAutomatonState::Terminated
            }
            _ => return Err("illegal OpenAI SSE frame transition"),
        };
        self.state = next;
        Ok(next)
    }

    /// Validates that an SSE comment keepalive (`: keepalive\n\n`) is only emitted while in
    /// `StreamingDeltas` (never before headers or after `[DONE]`), leaving state unchanged (`#747`).
    pub fn validate_keepalive(&self) -> Result<(), &'static str> {
        if self.state == SseAutomatonState::StreamingDeltas {
            Ok(())
        } else {
            Err("illegal OpenAI SSE keepalive outside StreamingDeltas")
        }
    }

    pub fn is_terminated(&self) -> bool {
        self.state == SseAutomatonState::Terminated
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiPromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: Option<OpenAiPromptTokensDetails>,
}

impl OpenAiUsage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: None,
        }
    }

    /// Constructs OpenAI `usage` with verified `prompt_tokens_details.cached_tokens` (`#1031`).
    /// Enforces `0 <= cached_tokens <= prompt_tokens` and `total_tokens = prompt_tokens + completion_tokens`.
    pub fn with_cached_tokens(
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    ) -> Self {
        let clamped_cached = cached_tokens.min(prompt_tokens);
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(OpenAiPromptTokensDetails {
                cached_tokens: clamped_cached,
            }),
        }
    }

    /// Fail-closed Lean 4 SSOT finalizer for actually skipped prompt tokens (`#1031`):
    /// returns `reuse_len` iff `slot_pos == reuse_len && reuse_len <= prompt_len`, else `0`.
    #[inline]
    pub const fn finalize_cached_prompt_tokens(
        prompt_len: usize,
        reuse_len: usize,
        slot_pos: usize,
    ) -> usize {
        crate::generated_low_ir::serving_finalize_cached_tokens_1031_ir(
            prompt_len as u64,
            reuse_len as u64,
            slot_pos as u64,
        ) as usize
    }

    /// Formats the JSON object for the OpenAI `"usage"` field (shared by non-streaming JSON
    /// and `stream_options.include_usage=true` SSE frames so both stay byte-identical; `#1031`).
    pub fn to_json_object(&self) -> String {
        match self.prompt_tokens_details {
            Some(details) => format!(
                "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
                self.prompt_tokens,
                self.completion_tokens,
                self.total_tokens,
                details.cached_tokens
            ),
            None => format!(
                "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
                self.prompt_tokens, self.completion_tokens, self.total_tokens
            ),
        }
    }
}

/// OpenAI `tool_choice` directive (`Issue #348` & `Issue #447`):
/// - `Auto`: `0-ULP` no-op (model chooses freely).
/// - `None`: preserves the `tools` prompt prefix for 100% Sticky-Slot Prefix Cache retention
///   while masking tool-call opener token IDs to `-inf`.
/// - `Required`: masks all non-opener token IDs to `-inf` at the tool-entry boundary so a
///   tool call is guaranteed even when opener control tokens decode to empty bytes (`basalt#1210`).
/// - `NamedFunction(name)`: forces the exact `[opener, ...name_prefix]` token ID sequence
///   via Forced Prefix Decoding (`{"type":"function","function":{"name":"..."}}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    NamedFunction(String),
}

/// Deterministic `0-ULP` (`spec 0 == spec K`) reasoning-budget guard (`Issue #348`).
/// Tracks thinking tokens emitted and gracefully triggers closing transition at exact `budget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningBudgetGuard {
    budget: Option<usize>,
    emitted: usize,
    closed: bool,
}

impl ReasoningBudgetGuard {
    pub fn new(budget: Option<usize>) -> Self {
        Self {
            budget,
            emitted: 0,
            closed: false,
        }
    }

    /// Returns how many thinking tokens from a speculative batch of size `batch_len` may be
    /// accepted before hitting `budget`, and whether a graceful close must be injected immediately.
    pub fn accept_thinking_batch(&mut self, batch_len: usize) -> (usize, bool) {
        let Some(limit) = self.budget else {
            self.emitted = self.emitted.saturating_add(batch_len);
            return (batch_len, false);
        };
        if self.closed {
            return (0, false);
        }
        let rem = limit.saturating_sub(self.emitted);
        let take = batch_len.min(rem);
        self.emitted += take;
        if !reasoning_budget_can_keep_thinking_1129_ir(self.emitted as u64, limit as u64) {
            self.closed = true;
            (take, true)
        } else {
            (take, false)
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn emitted_thinking_tokens(&self) -> usize {
        self.emitted
    }

    /// Remaining thinking tokens before forced `</think>` close, or `None` if unbounded (`#1210`).
    pub fn remaining_thinking(&self) -> Option<usize> {
        let limit = self.budget?;
        if self.closed {
            Some(0)
        } else {
            Some(limit.saturating_sub(self.emitted))
        }
    }
}

/// Mask model-specific tool-call opener token IDs to `-inf` when `tool_choice == Some(&ToolChoice::None)`,
/// suppressing tool invocations without stripping `tools` from the cached prompt prefix (`Issue #348`).
pub fn mask_logits_for_tool_choice_none(
    logits: &mut [f32],
    tool_choice: Option<&ToolChoice>,
    opener_token_ids: &[usize],
) {
    if tool_choice != Some(&ToolChoice::None) {
        return;
    }
    for &tid in opener_token_ids {
        if logit_mask_tid_in_bounds_1129_ir(tid as u64, logits.len() as u64) {
            logits[tid] = f32::NEG_INFINITY;
        }
    }
}

/// Mask all token IDs EXCEPT `opener_token_ids` to `-inf` (`Issue #447`, `tool_choice: "required"`).
/// Operates directly on vocabulary token IDs (control-token safe: avoids empty-byte text regexes).
pub fn mask_logits_for_tool_choice_required(logits: &mut [f32], opener_token_ids: &[usize]) {
    if !serving_len_non_empty_1129_ir(opener_token_ids.len() as u64) {
        return;
    }
    for (tid, val) in logits.iter_mut().enumerate() {
        if !opener_token_ids.contains(&tid) {
            *val = f32::NEG_INFINITY;
        }
    }
}

/// Mask all token IDs EXCEPT `forced_token_id` to `-inf` (`Issue #447`, Forced Prefix Decoding
/// for `tool_choice: {"type":"function","function":{"name":"..."}}`).
pub fn mask_logits_for_forced_token(logits: &mut [f32], forced_token_id: usize) {
    if !logit_mask_tid_in_bounds_1129_ir(forced_token_id as u64, logits.len() as u64) {
        return;
    }
    for (tid, val) in logits.iter_mut().enumerate() {
        if logit_mask_should_suppress_non_forced_1129_ir(tid as u64, forced_token_id as u64) {
            *val = f32::NEG_INFINITY;
        }
    }
}

/// Mask model-specific thinking-opener control token IDs (`<|content_thinking|>` on Inkling-2-Mini,
/// `<think>` on Qwen3.8) to `-inf` when `enable_thinking == false` (`Issue #450`).
/// Prevents spontaneous thinking reopen when `tools` are also provided (`tessera#1774`).
/// `0-ULP` no-op when `enable_thinking == true`.
pub fn mask_logits_for_thinking_disabled(
    logits: &mut [f32],
    enable_thinking: bool,
    think_open_token_ids: &[usize],
) {
    if enable_thinking {
        return;
    }
    for &tid in think_open_token_ids {
        if logit_mask_tid_in_bounds_1129_ir(tid as u64, logits.len() as u64) {
            logits[tid] = f32::NEG_INFINITY;
        }
    }
}

/// Stateful, control-token-safe `tool_choice` logit enforcer (`Issue #447`).
///
/// Mirrors the formal Lean 4 predicate `toolChoiceTokenAllowed` in
/// `spec/LeanSonic/Proofs/ServingAndPrompt.lean`:
/// - `None`: masks `opener_token_ids` to `-inf` at every step.
/// - `Auto` / absent: `0-ULP` no-op at every step.
/// - `Required`: waits until thinking finishes (or step 0 when `thinking_active == false`), then
///   masks all non-opener token IDs to `-inf` for the tool-entry token.
/// - `NamedFunction`: waits until thinking finishes (or step 0 when `thinking_active == false`),
///   then forces each token ID in `forced_prefix_tokens` (`[opener_id, ...name_prefix_ids]`)
///   one step at a time, then releases control for argument generation.
#[derive(Debug, Clone)]
pub struct ToolChoiceEnforcer {
    choice: Option<ToolChoice>,
    opener_token_ids: Vec<usize>,
    thinking_active: bool,
    /// Issue `#1502` (`tessera#4504`): `true` at step 0 when `enable_thinking = true`
    /// (`forbid_thinking = false`), prompt has not already opened `<think>`, and `think_open` /
    /// `think_close` tokens are configured — permits `{think_open} ∪ forced_tool_entry` at step 0.
    think_pending: bool,
    think_close_token_id: Option<usize>,
    forced_prefix_tokens: Vec<usize>,
    prefix_cursor: usize,
    required_triggered: bool,
    /// When `true` (`enable_thinking: false` / `reasoning_effort: "none"`), suppresses
    /// `think_open_token_ids` to `-inf` at every generation step (`Issue #450`).
    forbid_thinking: bool,
    think_open_token_ids: Vec<usize>,
}

impl ToolChoiceEnforcer {
    pub fn new(
        choice: Option<ToolChoice>,
        opener_token_ids: Vec<usize>,
        thinking_active: bool,
        think_close_token_id: Option<usize>,
        forced_prefix_tokens: Vec<usize>,
    ) -> Self {
        Self {
            choice,
            opener_token_ids,
            thinking_active,
            think_pending: false,
            think_close_token_id,
            forced_prefix_tokens,
            prefix_cursor: 0,
            required_triggered: false,
            forbid_thinking: false,
            think_open_token_ids: Vec::new(),
        }
    }

    /// Attach the `enable_thinking` thinking-opener guard (`Issue #450`, `#1502`).
    /// - When `forbid_thinking == true`: suppresses `think_open_token_ids` to `-inf` and forces
    ///   `Required`/`NamedFunction` immediately from step 0.
    /// - When `forbid_thinking == false`: arms `think_pending` at step 0 if not already inside
    ///   `<think>` and both open/close tokens exist (`tessera#4504` thinking-before-tool order).
    pub fn with_thinking_guard(
        mut self,
        forbid_thinking: bool,
        think_open_token_ids: Vec<usize>,
    ) -> Self {
        self.forbid_thinking = forbid_thinking;
        if forbid_thinking {
            self.thinking_active = false;
            self.think_pending = false;
        } else if !self.thinking_active
            && !think_open_token_ids.is_empty()
            && self.think_close_token_id.is_some()
            && matches!(
                self.choice,
                Some(ToolChoice::Required | ToolChoice::NamedFunction(_))
            )
        {
            self.think_pending = true;
        }
        self.think_open_token_ids = think_open_token_ids;
        self
    }

    #[inline]
    fn choice_code(&self) -> u64 {
        match self.choice.as_ref() {
            None | Some(ToolChoice::Auto) => 0,
            Some(ToolChoice::None) => 1,
            Some(ToolChoice::Required) => 2,
            Some(ToolChoice::NamedFunction(_)) => 3,
        }
    }

    #[inline]
    pub fn step_mode(&self) -> u64 {
        tool_choice_step_mode_1502_ir(
            self.choice_code(),
            self.forbid_thinking,
            self.thinking_active,
            self.think_pending,
            !self.think_open_token_ids.is_empty(),
            self.required_triggered,
            self.prefix_cursor as u64,
            self.forced_prefix_tokens.len() as u64,
        )
    }

    /// Returns `true` when this enforcer enforces `Required` or `NamedFunction`.
    #[inline]
    pub fn is_forced_choice(&self) -> bool {
        matches!(
            self.choice,
            Some(ToolChoice::Required | ToolChoice::NamedFunction(_))
        )
    }

    /// Returns `true` while a `Required`/`NamedFunction` constraint (or pre-tool `<think>` phase)
    /// is still active and has not yet completed forced tool entry (`#1502`).
    #[inline]
    pub fn is_forcing_active(&self) -> bool {
        self.is_forced_choice() && !self.is_satisfied()
    }

    /// Returns `true` iff thinking-open tokens are currently forbidden (`#1513`).
    #[inline]
    pub fn is_thinking_forbidden(&self) -> bool {
        self.forbid_thinking
    }

    /// Returns `true` iff `tok_id` conflicts with `forbid_thinking` suppression (`#1513`).
    #[inline]
    pub fn conflicts_with_forbid_thinking(&self, tok_id: usize) -> bool {
        self.forbid_thinking && self.think_open_token_ids.contains(&tok_id)
    }

    /// Returns `Some(tok)` when the current step deterministically forces a single exact token ID
    /// (`step_mode == 4` or `step_mode == 2` with a single opener token).
    #[inline]
    pub fn forced_single_token(&self) -> Option<usize> {
        match self.step_mode() {
            2 if self.opener_token_ids.len() == 1 => Some(self.opener_token_ids[0]),
            4 => self.forced_prefix_tokens.get(self.prefix_cursor).copied(),
            _ => None,
        }
    }

    /// Build the exact per-step `AllowBitset` for GPU backends that support bitset masking
    /// (`0 B` extra VRAM, returns `None` when the current step needs no tool-choice mask).
    pub fn step_allow_bitset(&self, vocab_size: usize) -> Option<crate::grammar::AllowBitset> {
        let mode = self.step_mode();
        match mode {
            0 => {
                if self.forbid_thinking && !self.think_open_token_ids.is_empty() {
                    let mut bs = crate::grammar::AllowBitset::new_all(vocab_size);
                    for &id in &self.think_open_token_ids {
                        bs.disallow(id);
                    }
                    Some(bs)
                } else {
                    None
                }
            }
            1 => {
                let mut bs = crate::grammar::AllowBitset::new_all(vocab_size);
                for &id in &self.opener_token_ids {
                    bs.disallow(id);
                }
                if self.forbid_thinking {
                    for &id in &self.think_open_token_ids {
                        bs.disallow(id);
                    }
                }
                Some(bs)
            }
            2 => {
                let mut bs = crate::grammar::AllowBitset::new_empty(vocab_size);
                for &id in &self.opener_token_ids {
                    bs.allow(id);
                }
                Some(bs)
            }
            3 => {
                let mut bs = crate::grammar::AllowBitset::new_empty(vocab_size);
                for &id in &self.opener_token_ids {
                    bs.allow(id);
                }
                for &id in &self.think_open_token_ids {
                    bs.allow(id);
                }
                Some(bs)
            }
            4 => {
                let mut bs = crate::grammar::AllowBitset::new_empty(vocab_size);
                if let Some(&id) = self.forced_prefix_tokens.get(self.prefix_cursor) {
                    bs.allow(id);
                }
                Some(bs)
            }
            5 => {
                let mut bs = crate::grammar::AllowBitset::new_empty(vocab_size);
                if let Some(&id) = self.forced_prefix_tokens.first() {
                    bs.allow(id);
                }
                for &id in &self.think_open_token_ids {
                    bs.allow(id);
                }
                Some(bs)
            }
            _ => None,
        }
    }

    /// Apply token-ID-based logit masks (`tool_choice` + optional `enable_thinking` guard)
    /// before sampling/argmax for the current generation step (driven by `tool_choice_step_mode_1502_ir`).
    pub fn apply_logits_mask(&self, logits: &mut [f32]) {
        if self.forbid_thinking {
            mask_logits_for_thinking_disabled(logits, false, &self.think_open_token_ids);
        }
        match self.step_mode() {
            0 => {}
            1 => {
                mask_logits_for_tool_choice_none(
                    logits,
                    Some(&ToolChoice::None),
                    &self.opener_token_ids,
                );
            }
            2 => {
                mask_logits_for_tool_choice_required(logits, &self.opener_token_ids);
            }
            3 => {
                let mut allowed = Vec::with_capacity(
                    self.opener_token_ids.len() + self.think_open_token_ids.len(),
                );
                allowed.extend_from_slice(&self.opener_token_ids);
                allowed.extend_from_slice(&self.think_open_token_ids);
                mask_logits_for_tool_choice_required(logits, &allowed);
            }
            4 => {
                if let Some(&tok) = self.forced_prefix_tokens.get(self.prefix_cursor) {
                    mask_logits_for_forced_token(logits, tok);
                }
            }
            5 => {
                let mut allowed = Vec::with_capacity(1 + self.think_open_token_ids.len());
                if let Some(&tok) = self.forced_prefix_tokens.first() {
                    allowed.push(tok);
                }
                allowed.extend_from_slice(&self.think_open_token_ids);
                mask_logits_for_tool_choice_required(logits, &allowed);
            }
            _ => {}
        }
    }

    /// Apply `apply_logits_mask` and return deterministic lowest-ID-wins greedy argmax (`#1502`).
    pub fn select_token_from_logits(&self, logits: &mut [f32], fallback: usize) -> usize {
        self.apply_logits_mask(logits);
        let mut best_id = fallback;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_nan() && v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        best_id
    }

    /// Advance enforcer state after `emitted_token_id` is chosen (driven by Lean 4 `#1502` SSOT).
    pub fn observe_token(&mut self, emitted_token_id: usize) {
        let was_thinking = self.thinking_active;
        let was_pending = self.think_pending;
        let is_think_open = self.think_open_token_ids.contains(&emitted_token_id);
        let is_think_close = self.think_close_token_id == Some(emitted_token_id);
        let next_thinking = tool_choice_next_thinking_active_1502_ir(
            was_thinking,
            was_pending,
            is_think_open,
            is_think_close,
        );
        self.thinking_active = next_thinking;
        self.think_pending = false;
        if was_thinking || next_thinking {
            return;
        }
        match self.choice.as_ref() {
            Some(ToolChoice::Required) if self.opener_token_ids.contains(&emitted_token_id) => {
                self.required_triggered = true;
            }
            Some(ToolChoice::NamedFunction(_))
                if self.forced_prefix_tokens.get(self.prefix_cursor) == Some(&emitted_token_id) =>
            {
                self.prefix_cursor += 1;
            }
            _ => {}
        }
    }

    /// Returns `true` once a `Required` opener or full `NamedFunction` prefix has been emitted
    /// (or immediately for `Auto` / `None`).
    pub fn is_satisfied(&self) -> bool {
        tool_choice_is_satisfied_1502_ir(
            self.choice_code(),
            self.thinking_active,
            self.think_pending,
            self.required_triggered,
            self.prefix_cursor as u64,
            self.forced_prefix_tokens.len() as u64,
        )
    }

    /// Returns remaining unemitted `forced_prefix_tokens` (used by backends that inject deterministic
    /// prefix tokens directly after thinking completes).
    pub fn remaining_forced_prefix(&self) -> &[usize] {
        if self.prefix_cursor < self.forced_prefix_tokens.len() {
            &self.forced_prefix_tokens[self.prefix_cursor..]
        } else {
            &[]
        }
    }
}

/// Canonical multi-turn chat message for prefix byte invariance verification (`Issue #447`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Render a multi-turn `Inkling-2-Mini` chat transcript into canonical UTF-8 bytes
/// (matching `chat_template.jinja` for Thinking ON/OFF and Tools ON/OFF).
/// Guarantees `render(turns[..k])` is a strict byte prefix of `render(turns[..k+1])`
/// so `StickySlotTable` and `PromptParkPool` achieve 100% prefix-cache reuse across turns.
pub fn render_inkling2_multiturn_bytes(
    turns: &[ChatTurn<'_>],
    enable_thinking: bool,
    tools_json: Option<&str>,
) -> Vec<u8> {
    let effort_val = if enable_thinking { "0.9" } else { "0" };
    let mut out = String::with_capacity(256 + turns.len() * 64);
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    out.push_str(effort_val);
    if let Some(tools) = tools_json {
        out.push_str("\n# Tools\n");
        out.push_str(tools);
    }
    out.push_str("<|end_message|>");
    for t in turns {
        let role_tok = match t.role {
            "assistant" | "model" => "<|message_model|>",
            "tool" => "<|message_tool|>",
            "system" => "<|message_system|>",
            _ => "<|message_user|>",
        };
        out.push_str(role_tok);
        out.push_str("<|content_text|>");
        out.push_str(t.content);
        out.push_str("<|end_message|>");
    }
    out.into_bytes()
}

/// Render a multi-turn `Qwen3.8-Flash-Next` chat transcript into canonical UTF-8 bytes
/// (matching ChatML `<|im_start|>...<|im_end|>\n` for Thinking ON/OFF and Tools ON/OFF).
/// Guarantees `render(turns[..k])` is a strict byte prefix of `render(turns[..k+1])`.
pub fn render_qwen38_multiturn_bytes(
    turns: &[ChatTurn<'_>],
    enable_thinking: bool,
    tools_json: Option<&str>,
) -> Vec<u8> {
    let mut out = String::with_capacity(256 + turns.len() * 64);
    out.push_str("<|im_start|>system\nYou are a helpful assistant.");
    if render_should_emit_no_think_1129_ir(enable_thinking) {
        out.push_str(" /no_think");
    }
    if let Some(tools) = tools_json {
        out.push_str("\n<tools>\n");
        out.push_str(tools);
        out.push_str("\n</tools>");
    }
    out.push_str("<|im_end|>\n");
    for t in turns {
        out.push_str("<|im_start|>");
        out.push_str(t.role);
        out.push('\n');
        out.push_str(t.content);
        out.push_str("<|im_end|>\n");
    }
    out.into_bytes()
}

/// Maximum bounded capacity for `WrittenToolCallCache` (`#943`, proved in
/// `ServingAndPrompt.lean::written_call_cache_bounded_943`).
pub const WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES: usize = WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES_SSOT;

/// Structured OpenAI assistant `tool_calls[]` entry extracted from `"messages"` (`#802`, `#943`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    /// Original raw JSON string from `function.arguments`.
    pub arguments: String,
    /// Ordered `(key, value_text)` pairs parsed from `arguments` (or `[("_raw", raw)]`
    /// when a `{`-prefixed malformed JSON object is fail-safe recovered per `Tessera#3102`).
    pub parsed_params: Vec<(String, String)>,
    /// `true` iff `arguments` began with `{` but had syntax errors and was fail-safe recovered.
    pub recovered_malformed: bool,
    /// Optional per-parameter model-written raw spellings (`#943`, `Strata#9857`) restored by
    /// `WrittenToolCallCache` on exact `(call_id, fn_name, canonical_args)` match. Applied ONLY
    /// to XML `<parameter=...>` templates via `PromptSegment::UntrustedText`; empty (`0 B` heap)
    /// when all parameters are already canonical.
    pub written_params: Vec<(String, String)>,
}

impl ChatToolCall {
    /// Returns the cached model-written raw spelling for `key` if attached (`#943`), otherwise
    /// falls back to `canonical_val`.
    #[inline]
    pub fn resolved_param_text<'a>(&'a self, key: &str, canonical_val: &'a str) -> &'a str {
        if !serving_len_non_empty_1129_ir(self.written_params.len() as u64) {
            return canonical_val;
        }
        self.written_params
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, raw)| raw.as_str())
            .unwrap_or(canonical_val)
    }
}

/// Strip ASCII whitespace outside quoted JSON string literals for canonical JSON comparison (`#943`).
fn compact_json_ws(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut in_str = false;
    let mut escaped = false;
    for ch in src.chars() {
        if in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
            out.push(ch);
        } else if !ch.is_ascii_whitespace() {
            out.push(ch);
        }
    }
    out
}

/// Canonicalize a single parameter value for exact-match comparison between model-emitted Qwen4
/// XML `<parameter=...>` text and OpenAI JSON `function.arguments` (`#943`).
pub fn canonicalize_tool_param_value(raw: &str) -> String {
    let t = raw.trim();
    match t {
        "True" | "true" => return "true".to_string(),
        "False" | "false" => return "false".to_string(),
        "None" | "null" => return "null".to_string(),
        _ => {}
    }
    if ((t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')))
        && is_valid_rfc8259_json(t)
    {
        return compact_json_ws(t);
    }
    if !t.is_empty()
        && t.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        let unsigned = t.strip_prefix('+').unwrap_or(t);
        if let Ok(iv) = unsigned.parse::<i64>() {
            return iv.to_string();
        }
        if let Ok(fv) = unsigned.parse::<f64>() {
            if fv.is_finite() {
                if fv == 0.0 {
                    return "0".to_string();
                }
                return fv.to_string();
            }
        }
    }
    raw.to_string()
}

/// Deterministic canonical signature of ordered `(key, value)` tool parameters (`#943`).
pub fn canonicalize_tool_call_args(params: &[(String, String)]) -> String {
    let mut sorted: Vec<(&str, String)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), canonicalize_tool_param_value(v)))
        .collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
    let mut out = String::from("{");
    for (idx, (k, cv)) in sorted.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(k));
        out.push_str("\":\"");
        out.push_str(&json_escape(&cv));
        out.push('"');
    }
    out.push('}');
    out
}

#[inline]
fn schema_type_name_to_code_1669(raw_name: &str) -> u64 {
    use crate::generated_spec::{
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT, TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT,
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT, TOOL_SCHEMA_TYPE_NULL_1669_SSOT,
        TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT, TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT,
        TOOL_SCHEMA_TYPE_STRING_1669_SSOT, TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT,
    };
    if raw_name.eq_ignore_ascii_case("string") {
        TOOL_SCHEMA_TYPE_STRING_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("integer") {
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("number") {
        TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("boolean") {
        TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("array") {
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("object") {
        TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT
    } else if raw_name.eq_ignore_ascii_case("null") {
        TOOL_SCHEMA_TYPE_NULL_1669_SSOT
    } else {
        TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT
    }
}

#[inline]
fn schema_type_code_to_name_1669(code: u64) -> Option<&'static str> {
    use crate::generated_spec::{
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT, TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT,
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT, TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT,
        TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT, TOOL_SCHEMA_TYPE_STRING_1669_SSOT,
    };
    match code {
        TOOL_SCHEMA_TYPE_STRING_1669_SSOT => Some("string"),
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT => Some("integer"),
        TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT => Some("number"),
        TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT => Some("boolean"),
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT => Some("array"),
        TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT => Some("object"),
        _ => None,
    }
}

#[inline]
fn schema_json_literal_type_code_1669(v: &crate::config::JsonVal) -> u64 {
    use crate::config::JsonVal;
    use crate::generated_spec::{
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT, TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT,
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT, TOOL_SCHEMA_TYPE_NULL_1669_SSOT,
        TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT, TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT,
        TOOL_SCHEMA_TYPE_STRING_1669_SSOT,
    };
    match v {
        JsonVal::Null => TOOL_SCHEMA_TYPE_NULL_1669_SSOT,
        JsonVal::Bool(_) => TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT,
        JsonVal::Int(_) => TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT,
        JsonVal::Float(_) => TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT,
        JsonVal::Str(_) => TOOL_SCHEMA_TYPE_STRING_1669_SSOT,
        JsonVal::Array(_) => TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT,
        JsonVal::Object(_) => TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT,
    }
}

fn canonical_rfc6901_pointer_1669(segments: &[String]) -> String {
    if segments.is_empty() {
        return "#".to_string();
    }
    let mut out = String::from("#");
    for seg in segments {
        out.push('/');
        for ch in seg.chars() {
            match ch {
                '~' => out.push_str("~0"),
                '/' => out.push_str("~1"),
                _ => out.push(ch),
            }
        }
    }
    out
}

fn resolve_config_json_pointer_1669<'a>(
    root: &'a crate::config::JsonVal,
    segments: &[String],
) -> Option<&'a crate::config::JsonVal> {
    use crate::config::JsonVal;
    let mut cur = root;
    for seg in segments {
        match cur {
            JsonVal::Object(kvs) => {
                cur = kvs.iter().find(|(k, _)| k == seg).map(|(_, v)| v)?;
            }
            JsonVal::Array(elems) => {
                let idx = crate::grammar::parse_rfc6901_array_index(seg).ok()?;
                cur = elems.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

/// Cycle-safe, bounded iterative JSON Schema parameter-type resolver (`#1669`, `Tessera#5088`).
///
/// Resolves `properties.<param_name>` across direct `"type"`, `"type": [...]` arrays,
/// RFC 6901 local `"$ref"` pointers (`#/$defs/...`, `#/definitions/...`, `#/properties/...` with
/// percent & `~0`/`~1` unescaping), `"allOf"` (first concrete non-null branch), `"anyOf"` /
/// `"oneOf"` (unique non-null typed branch; `None` on ambiguous multi-type unions), and
/// `"enum"` / `"const"` literal arrays using a heap work-stack (zero thread-stack recursion)
/// bounded by `MAX_TOOL_SCHEMA_RESOLVE_STEPS_1669_SSOT`.
pub fn resolve_tool_param_schema_type_code_1669(tool: &OpenAiToolDef, param_name: &str) -> u64 {
    use crate::config::{parse_json, JsonVal};
    use crate::generated_low_ir::{
        tool_schema_combine_allof_1669_ir, tool_schema_finalize_union_1669_ir,
        tool_schema_fold_union_branch_1669_ir, tool_schema_step_budget_allows_1669_ir,
    };
    use crate::generated_spec::{
        TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT, TOOL_SCHEMA_UNION_CONFLICT_1669_SSOT,
        TOOL_SCHEMA_UNION_INIT_1669_SSOT,
    };

    let Ok(root) = parse_json(&tool.parameters_json) else {
        return TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
    };
    let JsonVal::Object(ref root_kvs) = root else {
        return TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
    };
    let Some((_, JsonVal::Object(ref props))) = root_kvs.iter().find(|(k, _)| k == "properties")
    else {
        return TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
    };
    let Some((_, ref start_node)) = props.iter().find(|(k, _)| k == param_name) else {
        return TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
    };

    enum Frame<'a> {
        Eval(&'a JsonVal),
        PopRef,
        CombineAllOf { acc: u64, rest: &'a [JsonVal] },
        CombineUnion { acc: u64, rest: &'a [JsonVal] },
    }

    let mut stack: Vec<Frame<'_>> = Vec::with_capacity(8);
    let mut active_refs: Vec<String> = Vec::new();
    let mut steps_used: u64 = 0;
    let mut last_ty: u64 = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
    stack.push(Frame::Eval(start_node));

    while let Some(frame) = stack.pop() {
        match frame {
            Frame::PopRef => {
                let _ = active_refs.pop();
            }
            Frame::CombineAllOf { acc, rest } => {
                let next_acc = tool_schema_combine_allof_1669_ir(acc, last_ty);
                if next_acc != TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT || rest.is_empty() {
                    last_ty = next_acc;
                } else {
                    stack.push(Frame::CombineAllOf {
                        acc: next_acc,
                        rest: &rest[1..],
                    });
                    stack.push(Frame::Eval(&rest[0]));
                }
            }
            Frame::CombineUnion { acc, rest } => {
                let next_acc = tool_schema_fold_union_branch_1669_ir(acc, last_ty);
                if next_acc == TOOL_SCHEMA_UNION_CONFLICT_1669_SSOT || rest.is_empty() {
                    last_ty = tool_schema_finalize_union_1669_ir(next_acc);
                } else {
                    stack.push(Frame::CombineUnion {
                        acc: next_acc,
                        rest: &rest[1..],
                    });
                    stack.push(Frame::Eval(&rest[0]));
                }
            }
            Frame::Eval(node) => {
                let JsonVal::Object(ref kvs) = node else {
                    last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                    continue;
                };
                if let Some((_, JsonVal::Str(ref ref_str))) = kvs.iter().find(|(k, _)| k == "$ref")
                {
                    let Ok(segs) = crate::grammar::parse_local_json_pointer(ref_str) else {
                        last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                        continue;
                    };
                    let canon = canonical_rfc6901_pointer_1669(&segs);
                    let already_visited = active_refs.iter().any(|p| p == &canon);
                    if !tool_schema_step_budget_allows_1669_ir(steps_used, already_visited) {
                        last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                        continue;
                    }
                    steps_used = steps_used.saturating_add(1);
                    let Some(target) = resolve_config_json_pointer_1669(&root, &segs) else {
                        last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                        continue;
                    };
                    active_refs.push(canon);
                    stack.push(Frame::PopRef);
                    stack.push(Frame::Eval(target));
                    continue;
                }
                if let Some((_, ref t_val)) = kvs.iter().find(|(k, _)| k == "type") {
                    match t_val {
                        JsonVal::Str(s) => {
                            last_ty = schema_type_name_to_code_1669(s);
                            continue;
                        }
                        JsonVal::Array(arr) => {
                            let mut acc = TOOL_SCHEMA_UNION_INIT_1669_SSOT;
                            for elem in arr {
                                let br = match elem {
                                    JsonVal::Str(s) => schema_type_name_to_code_1669(s),
                                    _ => TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT,
                                };
                                acc = tool_schema_fold_union_branch_1669_ir(acc, br);
                                if acc == TOOL_SCHEMA_UNION_CONFLICT_1669_SSOT {
                                    break;
                                }
                            }
                            last_ty = tool_schema_finalize_union_1669_ir(acc);
                            continue;
                        }
                        _ => {}
                    }
                }
                if let Some((_, JsonVal::Array(ref branches))) =
                    kvs.iter().find(|(k, _)| k == "allOf")
                {
                    if branches.is_empty()
                        || !tool_schema_step_budget_allows_1669_ir(steps_used, false)
                    {
                        last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                        continue;
                    }
                    steps_used = steps_used.saturating_add(1);
                    stack.push(Frame::CombineAllOf {
                        acc: TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT,
                        rest: &branches[1..],
                    });
                    stack.push(Frame::Eval(&branches[0]));
                    continue;
                }
                if let Some((_, JsonVal::Array(ref branches))) =
                    kvs.iter().find(|(k, _)| k == "anyOf" || k == "oneOf")
                {
                    if branches.is_empty()
                        || !tool_schema_step_budget_allows_1669_ir(steps_used, false)
                    {
                        last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
                        continue;
                    }
                    steps_used = steps_used.saturating_add(1);
                    stack.push(Frame::CombineUnion {
                        acc: TOOL_SCHEMA_UNION_INIT_1669_SSOT,
                        rest: &branches[1..],
                    });
                    stack.push(Frame::Eval(&branches[0]));
                    continue;
                }
                if let Some((_, JsonVal::Array(ref vals))) = kvs.iter().find(|(k, _)| k == "enum") {
                    let mut acc = TOOL_SCHEMA_UNION_INIT_1669_SSOT;
                    for v in vals {
                        acc = tool_schema_fold_union_branch_1669_ir(
                            acc,
                            schema_json_literal_type_code_1669(v),
                        );
                        if acc == TOOL_SCHEMA_UNION_CONFLICT_1669_SSOT {
                            break;
                        }
                    }
                    last_ty = tool_schema_finalize_union_1669_ir(acc);
                    continue;
                }
                if let Some((_, ref v)) = kvs.iter().find(|(k, _)| k == "const") {
                    last_ty = schema_json_literal_type_code_1669(v);
                    continue;
                }
                last_ty = TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;
            }
        }
    }
    tool_schema_finalize_union_1669_ir(last_ty)
}

/// Shared schema-type lookup (`"string"`, `"integer"`, `"number"`, `"boolean"`, `"array"`, `"object"`)
/// resolving `$ref`, `allOf`, `anyOf`/`oneOf`, `"type": [...]`, and `"enum"`/`"const"` (`#1669`).
#[inline]
pub fn resolve_tool_param_schema_type(
    tool: &OpenAiToolDef,
    param_name: &str,
) -> Option<&'static str> {
    schema_type_code_to_name_1669(resolve_tool_param_schema_type_code_1669(tool, param_name))
}

fn format_declared_tool_param_primitive_1669(raw: &str, schema_code: u64) -> Option<String> {
    use crate::generated_spec::{
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT, TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT,
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT, TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT,
        TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT,
    };
    let trimmed = raw.trim();
    match schema_code {
        TOOL_SCHEMA_TYPE_INTEGER_1669_SSOT => {
            if let Ok(iv) = trimmed.parse::<i64>() {
                return Some(iv.to_string());
            }
            if is_canonical_json_number_str(trimmed)
                && !trimmed.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'))
            {
                return Some(trimmed.to_string());
            }
            None
        }
        TOOL_SCHEMA_TYPE_NUMBER_1669_SSOT => {
            if is_canonical_json_number_str(trimmed) {
                return Some(trimmed.to_string());
            }
            let cv = canonicalize_tool_param_value(raw);
            let ct = cv.trim();
            is_canonical_json_number_str(ct).then(|| ct.to_string())
        }
        TOOL_SCHEMA_TYPE_BOOLEAN_1669_SSOT => {
            if trimmed.eq_ignore_ascii_case("true") {
                Some("true".to_string())
            } else if trimmed.eq_ignore_ascii_case("false") {
                Some("false".to_string())
            } else {
                None
            }
        }
        TOOL_SCHEMA_TYPE_ARRAY_1669_SSOT => {
            (trimmed.starts_with('[') && trimmed.ends_with(']') && is_valid_rfc8259_json(trimmed))
                .then(|| trimmed.to_string())
        }
        TOOL_SCHEMA_TYPE_OBJECT_1669_SSOT => {
            (trimmed.starts_with('{') && trimmed.ends_with('}') && is_valid_rfc8259_json(trimmed))
                .then(|| trimmed.to_string())
        }
        _ => None,
    }
}

/// Shared parameter value formatter backed by Lean 4 `tool_schema_should_coerce_primitive_1669_ir` (`#1669`).
/// When `allow_untyped_primitive == false` (ATEM), `None` defaults to quoted string to preserve
/// `AtemLiveStreamParser` `stream: true == stream: false` byte-exact parity.
pub fn coerce_tool_param_to_json_with_mode_1669(
    raw: &str,
    schema_code: u64,
    allow_untyped_primitive: bool,
) -> String {
    use crate::generated_low_ir::tool_schema_should_coerce_primitive_1669_ir;
    use crate::generated_spec::TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT;

    let declared_lit = format_declared_tool_param_primitive_1669(raw, schema_code);
    let untyped_cv = if schema_code == TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT && allow_untyped_primitive
    {
        Some(canonicalize_tool_param_value(raw))
    } else {
        None
    };
    let untyped_is_prim = untyped_cv.as_deref().is_some_and(|cv| {
        let t = cv.trim();
        matches!(t, "true" | "false" | "null")
            || is_canonical_json_number_str(t)
            || (((t.starts_with('{') && t.ends_with('}'))
                || (t.starts_with('[') && t.ends_with(']')))
                && is_valid_rfc8259_json(t))
    });
    if tool_schema_should_coerce_primitive_1669_ir(
        schema_code,
        declared_lit.is_some(),
        untyped_is_prim,
    ) {
        if let Some(lit) = declared_lit {
            return lit;
        }
        if let Some(ref cv) = untyped_cv {
            return cv.trim().to_string();
        }
    }
    if let Some(cv) = untyped_cv {
        format!("\"{}\"", json_escape(&cv))
    } else {
        format!("\"{}\"", json_escape(raw))
    }
}

/// Shared schema-aware parameter coercion for ATEM & explicit-type callers (`#1669`).
#[inline]
pub fn coerce_tool_param_to_json_1669(raw: &str, schema_type: Option<&str>) -> String {
    let code = schema_type.map_or(
        crate::generated_spec::TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT,
        schema_type_name_to_code_1669,
    );
    coerce_tool_param_to_json_with_mode_1669(raw, code, false)
}

/// Schema-aware formatter for XML `<tool_call>` parameters (`#1669`, `Tessera#5088`).
///
/// When `tool` resolves `<param>` to `"string"` (directly or via `$ref` / `allOf` / `anyOf` /
/// `oneOf` / `type: ["string", "null"]` / string `enum`), keeps raw text verbatim as a JSON string
/// (`"3.10"`, `"00123"`, `"200"`, `"true"`), preventing silent float/int/bool corruption.
pub fn format_openai_tool_call_json_args_with_tool(
    params: &[(String, String)],
    tool: Option<&OpenAiToolDef>,
) -> String {
    let mut out = String::from("{");
    for (idx, (k, raw)) in params.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let schema_code = tool.map_or(
            crate::generated_spec::TOOL_SCHEMA_TYPE_UNTYPED_1669_SSOT,
            |t| resolve_tool_param_schema_type_code_1669(t, k),
        );
        out.push('"');
        out.push_str(&json_escape(k));
        out.push_str("\":");
        out.push_str(&coerce_tool_param_to_json_with_mode_1669(
            raw,
            schema_code,
            true,
        ));
    }
    out.push('}');
    out
}

/// Format parsed Qwen4 tool-call parameters into a valid OpenAI `"arguments"` JSON object string
/// preserving parameter order and JSON primitive types (`true`/`false`/`null`/numbers/objects/arrays)
/// so OpenAI clients can directly parse and echo Turn 1 `tool_calls` back on Turn 2 (`#946`).
#[inline]
pub fn format_openai_tool_call_json_args(params: &[(String, String)]) -> String {
    format_openai_tool_call_json_args_with_tool(params, None)
}

/// Strict RFC 8259 JSON syntax validator for tool-call parameters (`Issue #964`).
/// Validates JSON grammar purely lexically/structurally without converting numbers to `i64`/`f64`,
/// so non-RFC numbers (`[01]`, `{"n":1.}`, `[-.5]`) are rejected while arbitrary-precision valid
/// JSON numbers (`[18446744073709551615]`, `[0.5]`) are accepted.
pub fn is_valid_rfc8259_json(s: &str) -> bool {
    struct Rfc8259<'a> {
        b: &'a [u8],
        pos: usize,
        depth: usize,
    }
    impl<'a> Rfc8259<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> bool {
            self.skip_ws();
            if self.pos >= self.b.len() || self.depth > 128 {
                return false;
            }
            match self.b[self.pos] {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string(),
                b't' => self.consume(b"true"),
                b'f' => self.consume(b"false"),
                b'n' => self.consume(b"null"),
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => false,
            }
        }
        fn consume(&mut self, lit: &[u8]) -> bool {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                true
            } else {
                false
            }
        }
        fn parse_string(&mut self) -> bool {
            if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
                return false;
            }
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' {
                    self.pos += 1;
                    return true;
                }
                if c < 0x20 {
                    return false;
                }
                if c == b'\\' {
                    self.pos += 1;
                    if self.pos >= self.b.len() {
                        return false;
                    }
                    match self.b[self.pos] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                        b'u' => {
                            if self.pos + 4 >= self.b.len() {
                                return false;
                            }
                            for k in 1..=4 {
                                if !self.b[self.pos + k].is_ascii_hexdigit() {
                                    return false;
                                }
                            }
                            self.pos += 5;
                        }
                        _ => return false,
                    }
                } else {
                    self.pos += 1;
                }
            }
            false
        }
        fn parse_number(&mut self) -> bool {
            // RFC 8259 Section 6: [ minus ] int [ frac ] [ exp ] (`#1717` Lean LowRustIR guards)
            if self.pos < self.b.len() && self.b[self.pos] == b'-' {
                self.pos += 1;
            }
            if self.pos >= self.b.len() {
                return false;
            }
            if self.b[self.pos] == b'0' {
                self.pos += 1;
            } else if crate::generated_low_ir::json_rfc8259_nonzero_digit_1717_ir(
                self.b[self.pos] as u64,
            ) {
                self.pos += 1;
                while self.pos < self.b.len()
                    && crate::generated_low_ir::json_rfc8259_digit_1717_ir(self.b[self.pos] as u64)
                {
                    self.pos += 1;
                }
            } else {
                return false;
            }
            if self.pos < self.b.len() && self.b[self.pos] == b'.' {
                self.pos += 1;
                if self.pos >= self.b.len()
                    || !crate::generated_low_ir::json_rfc8259_digit_1717_ir(self.b[self.pos] as u64)
                {
                    return false;
                }
                while self.pos < self.b.len()
                    && crate::generated_low_ir::json_rfc8259_digit_1717_ir(self.b[self.pos] as u64)
                {
                    self.pos += 1;
                }
            }
            if self.pos < self.b.len()
                && crate::generated_low_ir::json_rfc8259_exp_marker_1717_ir(self.b[self.pos] as u64)
            {
                self.pos += 1;
                if self.pos < self.b.len()
                    && crate::generated_low_ir::json_rfc8259_sign_byte_1717_ir(
                        self.b[self.pos] as u64,
                    )
                {
                    self.pos += 1;
                }
                if self.pos >= self.b.len()
                    || !crate::generated_low_ir::json_rfc8259_digit_1717_ir(self.b[self.pos] as u64)
                {
                    return false;
                }
                while self.pos < self.b.len()
                    && crate::generated_low_ir::json_rfc8259_digit_1717_ir(self.b[self.pos] as u64)
                {
                    self.pos += 1;
                }
            }
            true
        }
        fn parse_array(&mut self) -> bool {
            self.pos += 1;
            self.depth += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b']' {
                self.pos += 1;
                self.depth -= 1;
                return true;
            }
            loop {
                if !self.parse_value() {
                    return false;
                }
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return false;
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b']' => {
                        self.pos += 1;
                        self.depth -= 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
        fn parse_object(&mut self) -> bool {
            self.pos += 1;
            self.depth += 1;
            self.skip_ws();
            if self.pos < self.b.len() && self.b[self.pos] == b'}' {
                self.pos += 1;
                self.depth -= 1;
                return true;
            }
            loop {
                self.skip_ws();
                if !self.parse_string() {
                    return false;
                }
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                    return false;
                }
                self.pos += 1;
                if !self.parse_value() {
                    return false;
                }
                self.skip_ws();
                if self.pos >= self.b.len() {
                    return false;
                }
                match self.b[self.pos] {
                    b',' => self.pos += 1,
                    b'}' => {
                        self.pos += 1;
                        self.depth -= 1;
                        return true;
                    }
                    _ => return false,
                }
            }
        }
    }
    let mut p = Rfc8259 {
        b: s.as_bytes(),
        pos: 0,
        depth: 0,
    };
    if !p.parse_value() {
        return false;
    }
    p.skip_ws();
    p.pos == p.b.len()
}

fn is_canonical_json_number_str(s: &str) -> bool {
    if !serving_len_non_empty_1129_ir(s.len() as u64) {
        return false;
    }
    let b = s.as_bytes();
    let mut i = 0usize;
    if json_byte_eq_1129_ir(b[i] as u64, b'-' as u64) {
        i += 1;
        if !serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64) {
            return false;
        }
    }
    if json_byte_eq_1129_ir(b[i] as u64, b'0' as u64) {
        i += 1;
    } else if json_is_digit_1129_ir(b[i] as u64) {
        while serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            && json_is_digit_1129_ir(b[i] as u64)
        {
            i += 1;
        }
    } else {
        return false;
    }
    if serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
        && json_byte_eq_1129_ir(b[i] as u64, b'.' as u64)
    {
        i += 1;
        if !serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            || !json_is_digit_1129_ir(b[i] as u64)
        {
            return false;
        }
        while serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            && json_is_digit_1129_ir(b[i] as u64)
        {
            i += 1;
        }
    }
    if serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64) && json_is_exp_1129_ir(b[i] as u64) {
        i += 1;
        if serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            && json_is_sign_1129_ir(b[i] as u64)
        {
            i += 1;
        }
        if !serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            || !json_is_digit_1129_ir(b[i] as u64)
        {
            return false;
        }
        while serving_idx_in_bounds_1129_ir(i as u64, b.len() as u64)
            && json_is_digit_1129_ir(b[i] as u64)
        {
            i += 1;
        }
    }
    i == b.len()
}

/// Parsed Qwen4 XML `<tool_call>` block extracted from model-generated assistant output (`#943`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedQwenToolCall {
    pub name: String,
    pub canonical_args: String,
    pub raw_params: Vec<(String, String)>,
    /// Subset of `(key, raw_value)` whose raw model text differs from canonical JSON rendering.
    pub non_canonical_params: Vec<(String, String)>,
}

/// Find the earliest byte offset of `close_call_tag` in `text` that lies strictly OUTSIDE any
/// closed `<parameter=...>` / `</parameter>` span (`#1756`, `tessera#5377`).
///
/// Governed by Lean 4 `xml_closer_masked_by_open_param_1756_ir` and
/// `xml_closer_scan_next_cursor_1756_ir` (`Wave8AuditHardeningPerf1755_1757.lean`):
/// - When `open_param_tag` opens strictly before a candidate `close_call_tag`, and a matching
///   `close_param_tag` exists after the parameter tag header `'>'`, any closer inside that
///   parameter value is treated strictly as literal parameter payload and skipped past
///   `close_param_tag`.
/// - When no matching `close_param_tag` exists (unclosed parameter at true end-of-call), returns
///   the candidate closer fail-closed so omitted-tag recovery (`#1467`) remains intact.
pub fn find_xml_closer_outside_params_1756(
    text: &str,
    open_param_tag: &str,
    close_param_tag: &str,
    close_call_tag: &str,
) -> Option<usize> {
    let mut cursor = 0usize;
    let text_len = text.len();
    while cursor < text_len {
        let closer = text[cursor..].find(close_call_tag).map(|i| cursor + i)?;
        let param_open = text[cursor..].find(open_param_tag).map(|i| cursor + i);
        if xml_closer_masked_by_open_param_1756_ir(
            param_open.is_some(),
            param_open.unwrap_or(0) as u64,
            closer as u64,
        ) {
            let p_after_open = param_open.unwrap() + open_param_tag.len();
            if let Some(gt_rel) = text[p_after_open..].find('>') {
                let val_start = p_after_open + gt_rel + 1;
                if let Some(pc_rel) = text[val_start..].find(close_param_tag) {
                    let param_close_end = val_start + pc_rel + close_param_tag.len();
                    cursor = xml_closer_scan_next_cursor_1756_ir(
                        cursor as u64,
                        param_close_end as u64,
                        text_len as u64,
                    ) as usize;
                    continue;
                }
            }
        }
        return Some(closer);
    }
    None
}

/// ASCII case-insensitive variant of [`find_xml_closer_outside_params_1756`] for ATEM tags
/// (`<atem:parameter ...>` / `</atem:parameter>` / `</atem:invoke>` / `</atem:function_calls>`).
pub fn find_tag_closer_outside_params_ci_1756(
    text: &str,
    open_param_tag: &str,
    close_param_tag: &str,
    close_call_tag: &str,
    start: usize,
) -> Option<usize> {
    fn find_ci(haystack: &str, needle: &str, from: usize) -> Option<usize> {
        let h = haystack.as_bytes();
        let n = needle.as_bytes();
        if n.is_empty() || from >= h.len() || h.len() - from < n.len() {
            return None;
        }
        for i in from..=(h.len() - n.len()) {
            if h[i..i + n.len()].eq_ignore_ascii_case(n) {
                return Some(i);
            }
        }
        None
    }
    let mut cursor = start;
    let text_len = text.len();
    while cursor < text_len {
        let closer = find_ci(text, close_call_tag, cursor)?;
        let param_open = find_ci(text, open_param_tag, cursor);
        if xml_closer_masked_by_open_param_1756_ir(
            param_open.is_some(),
            param_open.unwrap_or(0) as u64,
            closer as u64,
        ) {
            let p_after_open = param_open.unwrap() + open_param_tag.len();
            if let Some(gt_rel) = text[p_after_open..].find('>') {
                let val_start = p_after_open + gt_rel + 1;
                if let Some(pc_abs) = find_ci(text, close_param_tag, val_start) {
                    let param_close_end = pc_abs + close_param_tag.len();
                    cursor = xml_closer_scan_next_cursor_1756_ir(
                        cursor as u64,
                        param_close_end as u64,
                        text_len as u64,
                    ) as usize;
                    continue;
                }
            }
        }
        return Some(closer);
    }
    None
}

/// Locate the closing boundary of a Qwen4/Dory2 `<tool_call>` block starting at `after_open`
/// (immediately after `<tool_call>`), returning `(block_end, advance_len)` (`#1765` Vuln 3,
/// `basalt#5999`).
///
/// Outside `<parameter=...>...</parameter>` spans:
/// - If a matching `</function>` appears before any explicit `</tool_call>` AND either:
///   (a) the next non-whitespace token is another `<tool_call>` opener before any `</tool_call>`, OR
///   (b) `allow_unclosed_eof` is true with no `</tool_call>` and only whitespace / partial
///   `</tool_call>` prefix remaining at EOF,
///   terminates the current call cleanly right after `</function>` without dropping sibling calls
///   or leaking raw XML into `content`.
/// - Otherwise uses the explicit `</tool_call>` closer outside `<parameter=...>` spans.
pub fn find_xml_tool_call_end_1765(
    after_open: &str,
    allow_unclosed_eof: bool,
) -> Option<(usize, usize)> {
    let explicit_close = find_xml_closer_outside_params_1756(
        after_open,
        "<parameter=",
        "</parameter>",
        "</tool_call>",
    );
    let fn_close = find_xml_closer_outside_params_1756(
        after_open,
        "<parameter=",
        "</parameter>",
        "</function>",
    );
    let next_open = find_xml_closer_outside_params_1756(
        after_open,
        "<parameter=",
        "</parameter>",
        "<tool_call>",
    );
    if let Some(fc) = fn_close {
        let fc_end = fc + "</function>".len();
        let next_open_before_close = next_open.filter(|&no| {
            fc_end <= no
                && explicit_close.is_none_or(|ec| no < ec)
                && after_open[fc_end..no]
                    .bytes()
                    .all(|b| is_ascii_ws_byte_1566_ir(b as u64))
        });
        let has_next_open = next_open_before_close.is_some();
        let tail_ws_or_partial_closer = explicit_close.is_none() && next_open.is_none() && {
            let tail = after_open[fc_end..].trim();
            tail.is_empty() || "</tool_call>".starts_with(tail)
        };
        if crate::generated_low_ir::xml_missing_closer_recover_1765_ir(
            true,
            fc_end as u64,
            next_open_before_close.unwrap_or(0) as u64,
            has_next_open,
            tail_ws_or_partial_closer,
            allow_unclosed_eof,
        ) {
            if let Some(no) = next_open_before_close {
                return Some((fc_end, no));
            }
            return Some((fc_end, after_open.len()));
        }
    }
    explicit_close.map(|ec| (ec, ec + "</tool_call>".len()))
}

/// Extract `<tool_call>\n<function=NAME>\n<parameter=K>\nRAW\n</parameter>\n</function>\n</tool_call>`
/// blocks from Qwen4 model output and identify any parameters whose written spelling differs from
/// canonical JSON (`#943`, `Strata#9857`, `#1756` parameter-aware closer scan, `#1765` missing-closer recovery).
pub fn parse_qwen4_xml_tool_calls(text: &str) -> Vec<ParsedQwenToolCall> {
    let mut out = Vec::new();
    let mut search = text;
    while let Some(open_idx) = search.find("<tool_call>") {
        let after_open = &search[open_idx + "<tool_call>".len()..];
        let Some((close_idx, advance_len)) = find_xml_tool_call_end_1765(after_open, true) else {
            break;
        };
        let block = &after_open[..close_idx];
        search = &after_open[advance_len..];

        let Some(fn_idx) = block.find("<function=") else {
            continue;
        };
        let after_fn = &block[fn_idx + "<function=".len()..];
        let Some(fn_end) = after_fn.find('>') else {
            continue;
        };
        let fn_name = after_fn[..fn_end].trim();
        if !serving_len_non_empty_1129_ir(fn_name.len() as u64) {
            continue;
        }
        let body_after_fn = &after_fn[fn_end + 1..];
        let body = find_xml_closer_outside_params_1756(
            body_after_fn,
            "<parameter=",
            "</parameter>",
            "</function>",
        )
        .map(|end| &body_after_fn[..end])
        .unwrap_or(body_after_fn);

        let mut raw_params = Vec::new();
        let mut p_cursor = body;
        let mut saw_param = false;
        let mut malformed_param = false;
        let count_non_ws = |s: &str| -> u64 {
            s.bytes()
                .filter(|&b| !is_ascii_ws_byte_1566_ir(b as u64))
                .count() as u64
        };
        while let Some(p_idx) = p_cursor.find("<parameter=") {
            // Issue `#1566`: reject non-whitespace stray text before/between `<parameter=...>`
            // tags (e.g., literal `</parameter>` inside a string value followed by remaining text).
            if !serving_xml_param_gap_ws_only_1566_ir(count_non_ws(&p_cursor[..p_idx])) {
                malformed_param = true;
                break;
            }
            let after_p = &p_cursor[p_idx + "<parameter=".len()..];
            let Some(p_name_end) = after_p.find('>') else {
                malformed_param = true;
                break;
            };
            let p_name = after_p[..p_name_end].trim();
            let after_tag = &after_p[p_name_end + 1..];
            let Some(p_close) = after_tag.find("</parameter>") else {
                malformed_param = true;
                break;
            };
            let mut raw_val = &after_tag[..p_close];
            if let Some(stripped) = raw_val.strip_prefix('\n') {
                raw_val = stripped;
            }
            if let Some(stripped) = raw_val.strip_suffix('\n') {
                raw_val = stripped;
            }
            if serving_len_non_empty_1129_ir(p_name.len() as u64) {
                raw_params.push((p_name.to_string(), raw_val.to_string()));
            }
            saw_param = true;
            p_cursor = &after_tag[p_close + "</parameter>".len()..];
        }
        if malformed_param
            || (saw_param && !serving_xml_param_gap_ws_only_1566_ir(count_non_ws(p_cursor)))
            || (!saw_param && p_cursor.contains("</parameter>"))
        {
            continue;
        }

        let canonical_args = canonicalize_tool_call_args(&raw_params);
        let non_canonical_params: Vec<(String, String)> = raw_params
            .iter()
            .filter(|(_, raw)| canonicalize_tool_param_value(raw) != *raw)
            .cloned()
            .collect();
        out.push(ParsedQwenToolCall {
            name: fn_name.to_string(),
            canonical_args,
            raw_params,
            non_canonical_params,
        });
    }
    out
}

/// Fail-closed recovery of complete trailing `<tool_call>...<function=...>...</tool_call>` blocks
/// inside Qwen4 `reasoning_content` when the model omitted `</think>` (`#1172`, `Strata#10174`).
///
/// Strictly requires:
/// 1. `text` contains no `<tool_call>` and is blank (so normal closed-`</think>` replies are never touched).
/// 2. `reasoning.trim_end()` ends with `"</tool_call>"` (rejecting unclosed tags and mid-thought examples).
/// 3. `parse_qwen4_xml_tool_calls(reasoning)` yields `>= 1` valid `<function=...>` call.
///
/// Decision is guarded by Lean-generated `qwen_should_recover_reasoning_tool_calls_1172_ir`.
pub fn recover_qwen4_reasoning_tool_calls_1172(
    text: &str,
    reasoning: &str,
) -> Vec<ParsedQwenToolCall> {
    let text_has_tool_call = text.contains("<tool_call>");
    let text_is_blank = text.trim().is_empty();
    let reasoning_ends_with_close = reasoning.trim_end().ends_with("</tool_call>");
    if !qwen_should_recover_reasoning_tool_calls_1172_ir(
        text_has_tool_call,
        text_is_blank,
        reasoning_ends_with_close,
        1,
    ) {
        return Vec::new();
    }
    let parsed = parse_qwen4_xml_tool_calls(reasoning);
    if qwen_should_recover_reasoning_tool_calls_1172_ir(
        text_has_tool_call,
        text_is_blank,
        reasoning_ends_with_close,
        parsed.len() as u64,
    ) {
        parsed
    } else {
        Vec::new()
    }
}

/// Structured OpenAI tool call parsed from an Inkling-2-Mini `<|content_invoke_tool_json|>`
/// (`200_005`) payload block (`#1172`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedInklingToolCall {
    pub name: String,
    pub arguments_json: String,
}

fn render_json_val_compact(val: &crate::config::JsonVal) -> String {
    use crate::config::JsonVal;
    match val {
        JsonVal::Null => "null".to_string(),
        JsonVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JsonVal::Int(n) => n.to_string(),
        JsonVal::Float(f) => {
            if f.is_finite() {
                format!("{f}")
            } else {
                "null".to_string()
            }
        }
        JsonVal::Str(s) => format!("\"{}\"", json_escape(s)),
        JsonVal::Array(items) => {
            let parts: Vec<String> = items.iter().map(render_json_val_compact).collect();
            format!("[{}]", parts.join(","))
        }
        JsonVal::Object(entries) => {
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, v)| format!("\"{}\":{}", json_escape(k), render_json_val_compact(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn parse_inkling_tool_call_obj(
    entries: &[(String, crate::config::JsonVal)],
) -> Option<ParsedInklingToolCall> {
    use crate::config::JsonVal;
    let target = entries
        .iter()
        .find(|(k, _)| k == "function")
        .and_then(|(_, v)| match v {
            JsonVal::Object(inner) => Some(inner.as_slice()),
            _ => None,
        })
        .unwrap_or(entries);
    let name = target.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("name", JsonVal::Str(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    })?;
    let args_val = target
        .iter()
        .find(|(k, _)| k == "arguments" || k == "parameters")
        .map(|(_, v)| v);
    let arguments_json = match args_val {
        None | Some(JsonVal::Null) => "{}".to_string(),
        Some(JsonVal::Str(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if crate::config::parse_json(trimmed).is_ok() {
                trimmed.to_string()
            } else {
                return None;
            }
        }
        Some(obj @ JsonVal::Object(_)) => render_json_val_compact(obj),
        _ => return None,
    };
    Some(ParsedInklingToolCall {
        name,
        arguments_json,
    })
}

/// Check whether a parsed tool call function name matches a tool declared in `req.tools` (`#1483`).
/// Exact match after trimming whitespace; empty names and empty `tools` always fail closed (`false`).
#[inline]
pub fn is_declared_openai_tool_name(name: &str, tools: &[OpenAiToolDef]) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return false;
    }
    tools.iter().any(|t| t.name == trimmed)
}

/// Fail-closed parser converting raw `<|content_invoke_tool_json|>` (`200_005`) JSON payloads
/// from `InklingChannelDecoder` into OpenAI-compatible `tool_calls` entries (`#1172`).
pub fn parse_inkling_json_tool_calls(blocks: &[String]) -> Vec<ParsedInklingToolCall> {
    use crate::config::{parse_json, JsonVal};
    let mut out = Vec::new();
    for block in blocks {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = parse_json(trimmed) else {
            continue;
        };
        match val {
            JsonVal::Object(entries) => {
                if let Some(call) = parse_inkling_tool_call_obj(&entries) {
                    out.push(call);
                }
            }
            JsonVal::Array(items) => {
                for item in items {
                    if let JsonVal::Object(entries) = item {
                        if let Some(call) = parse_inkling_tool_call_obj(&entries) {
                            out.push(call);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Variant of `parse_inkling_json_tool_calls` that rejects any unoffered tool name not declared in
/// `tools`, governed by Lean 4 `LowRustIR` `serving_tool_call_name_allowed_1483_ir` (`#1483`).
pub fn parse_inkling_json_tool_calls_filtered(
    blocks: &[String],
    tools: &[OpenAiToolDef],
) -> Vec<ParsedInklingToolCall> {
    let tools_active = !tools.is_empty();
    parse_inkling_json_tool_calls(blocks)
        .into_iter()
        .filter(|call| {
            crate::generated_low_ir::serving_tool_call_name_allowed_1483_ir(
                tools_active,
                is_declared_openai_tool_name(&call.name, tools),
            )
        })
        .collect()
}

/// Exact lookup key `(call_id, fn_name, canonical_args)` for `WrittenToolCallCache` (`#943`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenCallKey {
    pub call_id: String,
    pub fn_name: String,
    pub canonical_args: String,
}

/// Bounded LRU cache preserving model-written Qwen4 `<parameter=...>` spellings (`#943`,
/// `Strata#9857`) so Turn 2+ re-encoding reproduces the exact token IDs held in Hybrid KV/GDN
/// prefix cache. Exact-match only (`(call_id, fn_name, canonical_args)`); client-edited arguments
/// fail closed to canonical JSON rendering. `0 B` heap overhead when no respelled parameters exist.
#[derive(Debug, Clone)]
pub struct WrittenToolCallCache {
    max_entries: usize,
    entries: Vec<(WrittenCallKey, Vec<(String, String)>)>,
    hits: u64,
    misses: u64,
}

impl Default for WrittenToolCallCache {
    fn default() -> Self {
        Self::new(WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES)
    }
}

impl WrittenToolCallCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.clamp(1, WRITTEN_TOOL_CALL_CACHE_MAX_ENTRIES),
            entries: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Record exact-match raw parameter overrides. No-op (`false`, `0 B` allocated) when
    /// `call_id`, `fn_name`, or `written_params` is empty.
    pub fn record(
        &mut self,
        call_id: &str,
        fn_name: &str,
        canonical_args: &str,
        written_params: Vec<(String, String)>,
    ) -> bool {
        if !written_cache_triple_valid_1129_ir(
            call_id.len() as u64,
            fn_name.len() as u64,
            written_params.len() as u64,
        ) {
            return false;
        }
        let key = WrittenCallKey {
            call_id: call_id.to_string(),
            fn_name: fn_name.to_string(),
            canonical_args: canonical_args.to_string(),
        };
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        if written_cache_should_evict_1129_ir(self.entries.len() as u64, self.max_entries as u64) {
            self.entries.remove(0);
        }
        self.entries.push((key, written_params));
        true
    }

    /// Parse model-generated Qwen4 `<tool_call>` blocks and record any blocks that contain
    /// non-canonical parameter spellings, paired positionally with `call_ids`.
    pub fn record_from_qwen4_output(&mut self, call_ids: &[&str], raw_output: &str) -> usize {
        if !raw_output.contains("<tool_call>") {
            return 0;
        }
        let parsed = parse_qwen4_xml_tool_calls(raw_output);
        let mut recorded = 0usize;
        for (call, &cid) in parsed.into_iter().zip(call_ids.iter()) {
            if self.record(
                cid,
                &call.name,
                &call.canonical_args,
                call.non_canonical_params,
            ) {
                recorded += 1;
            }
        }
        recorded
    }

    /// Exact-match lookup on `(call_id, fn_name, canonical_args)`, promoting matched entries to MRU.
    pub fn lookup(
        &mut self,
        call_id: &str,
        fn_name: &str,
        canonical_args: &str,
    ) -> Option<&[(String, String)]> {
        if !written_cache_triple_valid_1129_ir(
            self.entries.len() as u64,
            call_id.len() as u64,
            fn_name.len() as u64,
        ) {
            return None;
        }
        if let Some(pos) = self.entries.iter().rposition(|(k, _)| {
            k.call_id == call_id && k.fn_name == fn_name && k.canonical_args == canonical_args
        }) {
            let last = self.entries.len() - 1;
            if serving_idx_in_bounds_1129_ir(pos as u64, last as u64) {
                let entry = self.entries.remove(pos);
                self.entries.push(entry);
            }
            self.hits += 1;
            return Some(self.entries[last].1.as_slice());
        }
        self.misses += 1;
        None
    }

    /// Attach exact-match written parameter overrides to a slice of `ChatToolCall`s.
    /// Skips malformed recovered calls (`recovered_malformed == true`) and leaves unmatched calls
    /// fail-closed with canonical JSON rendering.
    pub fn apply_to_tool_calls(&mut self, calls: &mut [ChatToolCall]) -> usize {
        if !serving_len_non_empty_1129_ir(self.entries.len() as u64) {
            return 0;
        }
        let mut applied = 0usize;
        for tc in calls.iter_mut() {
            if !written_cache_tc_eligible_1129_ir(
                tc.recovered_malformed,
                tc.id.len() as u64,
                tc.parsed_params.len() as u64,
            ) {
                continue;
            }
            let canon = canonicalize_tool_call_args(&tc.parsed_params);
            if let Some(overrides) = self.lookup(&tc.id, &tc.name, &canon) {
                tc.written_params = overrides.to_vec();
                applied += 1;
            }
        }
        applied
    }

    /// Attach exact-match written parameter overrides across all turns of a `ChatToolCall` matrix.
    pub fn apply_to_tool_calls_matrix(&mut self, matrix: &mut [Vec<ChatToolCall>]) -> usize {
        if !serving_len_non_empty_1129_ir(self.entries.len() as u64) {
            return 0;
        }
        let mut applied = 0usize;
        for calls in matrix.iter_mut() {
            applied += self.apply_to_tool_calls(calls);
        }
        applied
    }

    /// Attach exact-match written parameter overrides across all turns of a `GenerationRequest`.
    pub fn apply_to_request(&mut self, req: &mut GenerationRequest) -> usize {
        if self.entries.is_empty() || req.message_tool_calls.is_empty() {
            return 0;
        }
        self.apply_to_tool_calls_matrix(&mut req.message_tool_calls)
    }
}

/// Request-level opt-out flags for server-side `ReasoningHistoryCache` restoration (`#1130`).
/// When any explicit discard flag is set (`preserve_thinking: false`, `clear_thinking: true`,
/// or `drop_thinking: true`), `ReasoningHistoryCache` strictly leaves historical turns untouched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReasoningOptOutFlags {
    pub preserve_thinking: Option<bool>,
    pub clear_thinking: Option<bool>,
    pub drop_thinking: Option<bool>,
}

impl ReasoningOptOutFlags {
    /// Returns `true` iff the request explicitly opted out of preserving historical reasoning.
    #[inline]
    pub const fn is_discard_requested(&self) -> bool {
        matches!(self.preserve_thinking, Some(false))
            || matches!(self.clear_thinking, Some(true))
            || matches!(self.drop_thinking, Some(true))
    }
}

/// Parse top-level and `chat_template_kwargs` OpenAI request opt-out flags
/// (`preserve_thinking`, `clear_thinking`, `drop_thinking`) structurally via `config::parse_json`
/// (`#1130`, hardened in `#1599` against false matches inside `messages[*].content`).
pub fn parse_reasoning_opt_out_flags(body: &str) -> ReasoningOptOutFlags {
    let Ok(crate::config::JsonVal::Object(root)) = crate::config::parse_json(body) else {
        return ReasoningOptOutFlags::default();
    };
    let lookup_bool = |obj: &[(String, crate::config::JsonVal)], key: &str| -> Option<bool> {
        obj.iter().find_map(|(k, v)| {
            if k == key {
                match v {
                    crate::config::JsonVal::Bool(b) => Some(*b),
                    _ => None,
                }
            } else {
                None
            }
        })
    };
    let kwargs_obj = root.iter().find_map(|(k, v)| {
        if k == "chat_template_kwargs" {
            match v {
                crate::config::JsonVal::Object(inner) => Some(inner.as_slice()),
                _ => None,
            }
        } else {
            None
        }
    });
    let resolve = |key: &str| -> Option<bool> {
        lookup_bool(&root, key).or_else(|| kwargs_obj.and_then(|kw| lookup_bool(kw, key)))
    };
    ReasoningOptOutFlags {
        preserve_thinking: resolve("preserve_thinking"),
        clear_thinking: resolve("clear_thinking"),
        drop_thinking: resolve("drop_thinking"),
    }
}

/// Issue `#1599` (`basalt#5130`/`#5155`): strip client-replayed `reasoning_content` from all
/// completed historical assistant turns (any assistant turn followed by a later `user` or `tool`
/// turn) when explicit opt-out is set, governed by Lean 4 `LowRustIR`
/// `serving_should_strip_historical_reasoning_1599_ir`.
pub fn strip_historical_reasoning_on_opt_out(
    req: &mut GenerationRequest,
    opt_out: &ReasoningOptOutFlags,
) -> usize {
    let opt_out_discard = opt_out.is_discard_requested();
    if !opt_out_discard || req.messages.is_empty() || req.message_reasoning.is_empty() {
        return 0;
    }
    let last_user_or_tool_idx = req.messages.iter().rposition(|(role, _)| {
        let r = role.trim();
        r.eq_ignore_ascii_case("user") || r.eq_ignore_ascii_case("tool")
    });
    let mut stripped = 0usize;
    let limit = req.messages.len().min(req.message_reasoning.len());
    for idx in 0..limit {
        let is_assistant = req.messages[idx].0.trim().eq_ignore_ascii_case("assistant");
        let has_later_user_or_tool = last_user_or_tool_idx.is_some_and(|last| idx < last);
        if crate::generated_low_ir::serving_should_strip_historical_reasoning_1599_ir(
            opt_out_discard,
            is_assistant,
            has_later_user_or_tool,
        ) && !req.message_reasoning[idx].is_empty()
        {
            req.message_reasoning[idx].clear();
            stripped += 1;
        }
    }
    stripped
}

/// Shared entry point for all 6 models (`#1599`): applies explicit reasoning opt-out stripping
/// (independent of whether `ReasoningHistoryCache` has entries) and otherwise restores omitted
/// historical assistant reasoning from `reasoning_cache`.
pub fn apply_reasoning_history_and_opt_out(
    req: &mut GenerationRequest,
    opt_out: &ReasoningOptOutFlags,
    reasoning_cache: &mut ReasoningHistoryCache,
) -> (usize, usize) {
    let stripped = strip_historical_reasoning_on_opt_out(req, opt_out);
    let restored = reasoning_cache.apply_to_request(req, opt_out);
    (stripped, restored)
}

/// Strip inline Qwen4 `<tool_call>...</tool_call>` XML blocks from assistant text so Turn 1 raw
/// model outputs match Turn 2 OpenAI client echoes (where `tool_calls` are moved to a JSON array).
fn strip_qwen4_tool_call_xml(text: &str) -> String {
    if !text.contains("<tool_call>") {
        return text.trim().to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some((_end, advance_len)) = find_xml_tool_call_end_1765(after, true) {
            rest = &after[advance_len..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Canonicalize a slice of `(fn_name, canonical_args)` pairs independently of `tool_call.id`
/// and JSON argument key ordering (`#1130`).
fn canonical_sorted_tool_calls_sig(pairs: &[(String, String)]) -> String {
    if !serving_len_non_empty_1129_ir(pairs.len() as u64) {
        return String::new();
    }
    let mut norm: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(n, a)| (n.as_str(), a.as_str()))
        .collect();
    norm.sort_unstable();
    let mut buf = String::new();
    for (i, (n, a)) in norm.into_iter().enumerate() {
        if serving_len_non_empty_1129_ir(i as u64) {
            buf.push('\x1e');
        }
        buf.push_str(n);
        buf.push('\x1f');
        buf.push_str(a);
    }
    buf
}

fn canonical_chat_tool_calls_sig(tool_calls: &[ChatToolCall], raw_content: &str) -> String {
    let mut pairs: Vec<(String, String)> = Vec::new();
    if !tool_calls.is_empty() {
        for tc in tool_calls {
            let canon_args = if !tc.parsed_params.is_empty() {
                canonicalize_tool_call_args(&tc.parsed_params)
            } else {
                tc.arguments.trim().to_string()
            };
            pairs.push((tc.name.clone(), canon_args));
        }
    } else if raw_content.contains("<tool_call>") {
        for call in parse_qwen4_xml_tool_calls(raw_content) {
            pairs.push((call.name, call.canonical_args));
        }
    }
    canonical_sorted_tool_calls_sig(&pairs)
}

/// Root sentinel seeding the cumulative normalized conversation history chain (`#1147`).
pub const REASONING_HISTORY_ROOT_SIG: &str =
    crate::generated_spec::REASONING_HISTORY_ROOT_SIG_1650_SSOT;

/// Advance a cumulative normalized conversation-history SHA-256 signature by one turn (`#1147`).
/// Uses the exact same normalized `(role, stripped_content, canonical_sorted_tool_calls)` rule
/// at both recording and restoration time so repeated identical exchanges in later turns of the
/// same conversation produce distinct history signatures.
pub fn canonical_history_step_sig(
    prior_history_sig: &str,
    role: &str,
    content: &str,
    tool_calls: &[ChatToolCall],
) -> String {
    let role_lc = role.trim().to_ascii_lowercase();
    let stripped = strip_qwen4_tool_call_xml(content);
    let tc_sig = canonical_chat_tool_calls_sig(tool_calls, content);
    let payload = format!("hist1147\x1d{prior_history_sig}\x1d{role_lc}\x1d{stripped}\x1d{tc_sig}");
    crate::sha256::sha256_hex(payload.as_bytes())
}

/// Canonical cumulative SHA-256 signature for a single leading chat turn (`#1130`, `#1147`).
/// Equivalent to folding a 1-turn history `[msg]` starting from `REASONING_HISTORY_ROOT_SIG`.
/// Returns an empty string if `role` is blank (unidentifiable history).
pub fn canonical_prev_msg_sig(role: &str, content: &str, tool_calls: &[ChatToolCall]) -> String {
    if role.trim().is_empty() {
        return String::new();
    }
    canonical_history_step_sig(REASONING_HISTORY_ROOT_SIG, role, content, tool_calls)
}

/// Cumulative normalized conversation-history SHA-256 signature across all messages in `req`
/// (`0..req.messages.len()`, `#1147`). Returns `None` if `req.messages` is empty or any message
/// lacks an identifiable non-empty role so neither recording nor restoration fabricates a key.
pub fn request_history_sig(req: &GenerationRequest) -> Option<String> {
    if req.messages.is_empty() {
        return None;
    }
    let mut chain = REASONING_HISTORY_ROOT_SIG.to_string();
    for (idx, (role, content)) in req.messages.iter().enumerate() {
        if role.trim().is_empty() {
            return None;
        }
        let tc = req
            .message_tool_calls
            .get(idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        chain = canonical_history_step_sig(&chain, role, content, tc);
    }
    Some(chain)
}

/// Canonical cumulative history signature for `req` (the full normalized conversation prefix
/// immediately preceding the newly generated assistant turn, `#1130`, `#1147`).
/// Returns `""` when the conversation history cannot be identified.
pub fn request_last_msg_sig(req: &GenerationRequest) -> String {
    request_history_sig(req).unwrap_or_default()
}

/// Bounded server-side LRU cache restoring omitted OpenAI history `reasoning_content` (`#1130`,
/// `basalt#3044` clean-room design) so Qwen4 multi-turn requests recover 100% bit-exact Hybrid
/// KV/GDN prefix cache hits even when clients strip `reasoning_content` from assistant turns.
///
/// Controlled by Lean 4 `LowRustIR` (`apply_restored_reasoning_1130_ir`,
/// `record_reasoning_allowed_1130_ir`, `reasoning_cache_cap_clamp_1130_ir`) and
/// `REASONING_HISTORY_CACHE_MAX_ENTRIES_SSOT` (`512`).
#[derive(Debug, Clone)]
pub struct ReasoningHistoryCache {
    max_entries: usize,
    entries: Vec<(String, String)>,
    hits: u64,
    misses: u64,
}

impl Default for ReasoningHistoryCache {
    fn default() -> Self {
        Self::new(crate::generated_spec::REASONING_HISTORY_CACHE_MAX_ENTRIES_SSOT)
    }
}

impl ReasoningHistoryCache {
    pub fn new(max_entries: usize) -> Self {
        let clamped =
            crate::generated_low_ir::reasoning_cache_cap_clamp_1130_ir(max_entries as u64) as usize;
        Self {
            max_entries: clamped,
            entries: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    fn compute_key(
        prev_msg_sig: &str,
        assistant_content: &str,
        tool_calls: &[ChatToolCall],
    ) -> String {
        let stripped = strip_qwen4_tool_call_xml(assistant_content);
        let tc_sig = canonical_chat_tool_calls_sig(tool_calls, assistant_content);
        let payload = format!("rc1130\x1d{prev_msg_sig}\x1d{stripped}\x1d{tc_sig}");
        crate::sha256::sha256_hex(payload.as_bytes())
    }

    /// Record a completed assistant turn's `reasoning_content` (`#1130`).
    /// Guarded by Lean 4 `record_reasoning_allowed_1130_ir`: no-op unless `is_chat`,
    /// `finish_completed`, and `!reasoning_content.trim().is_empty()`.
    pub fn record_turn(
        &mut self,
        prev_msg_sig: &str,
        assistant_content: &str,
        tool_calls: &[ChatToolCall],
        reasoning_content: &str,
        finish_completed: bool,
        is_chat: bool,
    ) -> bool {
        let trimmed = reasoning_content.trim();
        let history_identifiable = !prev_msg_sig.trim().is_empty();
        if !history_identifiable
            || !crate::generated_low_ir::record_reasoning_allowed_1130_ir(
                is_chat,
                finish_completed,
                !trimmed.is_empty(),
            )
        {
            return false;
        }
        let key = Self::compute_key(prev_msg_sig, assistant_content, tool_calls);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        if written_cache_should_evict_1129_ir(self.entries.len() as u64, self.max_entries as u64) {
            self.entries.remove(0);
        }
        self.entries.push((key, trimmed.to_string()));
        true
    }

    /// Record a non-cancelled `GenerationOutput` into the reasoning history cache (`#1130`).
    pub fn record_from_generation_output(
        &mut self,
        prev_msg_sig: &str,
        out: &GenerationOutput,
        is_chat: bool,
    ) -> bool {
        let finish_ok = matches!(
            out.finish_reason,
            FinishReason::Stop | FinishReason::Length | FinishReason::ToolCalls
        );
        self.record_turn(
            prev_msg_sig,
            &out.text,
            &[],
            &out.reasoning_content,
            finish_ok,
            is_chat,
        )
    }

    /// Restore omitted historical assistant `reasoning_content` on `req` (`#1130`).
    /// Respects client-supplied non-empty reasoning, `req.thinking_disabled()`, and explicit
    /// opt-out flags via Lean 4 `apply_restored_reasoning_1130_ir`.
    pub fn apply_to_request(
        &mut self,
        req: &mut GenerationRequest,
        opt_out: &ReasoningOptOutFlags,
    ) -> usize {
        if !reasoning_cache_apply_eligible_1129_ir(
            self.entries.len() as u64,
            req.messages.len() as u64,
        ) {
            return 0;
        }
        let thinking_disabled = req.thinking_disabled();
        let opt_out_discard = opt_out.is_discard_requested();
        let mut restored_count = 0usize;
        // Cumulative normalized history signature of `messages[0..idx]` (`#1147`).
        // `None` at `idx == 0` (no preceding turn) or after any message with a blank role
        // so restoration is withheld whenever history cannot be uniquely identified.
        let mut history_sig: Option<String> = None;
        let mut history_broken = false;

        for idx in 0..req.messages.len() {
            let (role, content) = (&req.messages[idx].0, &req.messages[idx].1);
            let tc = req
                .message_tool_calls
                .get(idx)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let is_assistant = role.trim().eq_ignore_ascii_case("assistant");
            let client_has = req
                .message_reasoning
                .get(idx)
                .is_some_and(|r| !r.trim().is_empty());

            // Pre-check guard with `cache_hit = true` before touching cache/LRU so opt-out,
            // client-supplied turns, or unidentifiable history incur zero cache mutation.
            if let Some(ref prior_sig) = history_sig {
                if crate::generated_low_ir::apply_restored_reasoning_1130_ir(
                    is_assistant,
                    client_has,
                    thinking_disabled,
                    opt_out_discard,
                    true,
                ) {
                    let key = Self::compute_key(prior_sig, content, tc);
                    if let Some(pos) = self.entries.iter().rposition(|(k, _)| *k == key) {
                        let last = self.entries.len() - 1;
                        if serving_idx_in_bounds_1129_ir(pos as u64, last as u64) {
                            let entry = self.entries.remove(pos);
                            self.entries.push(entry);
                        }
                        let restored = self.entries[last].1.clone();
                        self.hits += 1;
                        if serving_idx_in_bounds_1129_ir(
                            req.message_reasoning.len() as u64,
                            req.messages.len() as u64,
                        ) {
                            req.message_reasoning
                                .resize(req.messages.len(), String::new());
                        }
                        req.message_reasoning[idx] = restored;
                        restored_count += 1;
                    } else {
                        self.misses += 1;
                    }
                }
            }
            if !history_broken && !role.trim().is_empty() {
                let prior = history_sig.as_deref().unwrap_or(REASONING_HISTORY_ROOT_SIG);
                history_sig = Some(canonical_history_step_sig(prior, role, content, tc));
            } else {
                history_broken = true;
                history_sig = None;
            }
        }
        restored_count
    }
}

/// Borrowed multi-turn chat entry carrying optional structured `tool_calls` (`#802`) and
/// optional historical assistant `reasoning_content` (`#1032`, official `encoding_qwen4.py#L427`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTurnRef<'a> {
    pub role: &'a str,
    pub content: &'a str,
    pub tool_calls: &'a [ChatToolCall],
    pub reasoning_content: &'a str,
}

/// Declared OpenAI function tool definition parsed from request `"tools": [...]` (`#1310`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiToolDef {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub model: String,
    pub prompt: String,
    /// Structured `(role, content)` turns extracted from OpenAI `"messages"` (`Issue #497`).
    /// Tokenizers render each turn through `PromptSegment::UntrustedText` so untrusted content
    /// can never forge ChatML / Inkling control tokens.
    pub messages: Vec<(String, String)>,
    /// Parallel per-message structured OpenAI `tool_calls` arrays (`#802`).
    /// When non-empty, `message_tool_calls.len() == messages.len()`.
    pub message_tool_calls: Vec<Vec<ChatToolCall>>,
    /// Parallel per-message optional OpenAI `"tool_call_id"` strings (`#930`).
    /// When non-empty, `message_tool_call_ids.len() == messages.len()`.
    pub message_tool_call_ids: Vec<Option<String>>,
    /// Parallel per-message optional `"reasoning_content"` / `"reasoning"` strings on assistant
    /// history turns (`#1032`). When non-empty, `message_reasoning.len() == messages.len()`.
    pub message_reasoning: Vec<String>,
    /// Declared OpenAI `"tools"` definitions for tool-calling backends (`#1310`).
    pub tools: Vec<OpenAiToolDef>,
    pub max_tokens: usize,
    pub stream: bool,
    pub reasoning_effort: Option<String>,
    pub include_usage: bool,
    pub continuous_usage_stats: bool,
    pub reasoning_budget_tokens: Option<usize>,
    pub tool_choice: Option<ToolChoice>,
    pub response_format: Option<crate::grammar::ResponseFormat>,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Optional per-request `ScriptGuard` override (`"off" | "auto" | "ja" | "ja-strict" | "zh-hans" | "zh-hans-strict" | "zh-hant" | "zh-hant-strict"`, `#614` / `#1685`).
    pub script_filter: Option<ScriptFilterMode>,
    /// Optional per-request Dory2.0 loop count (`1..=4`, accepts `"num_loops"` or `"vllm_xargs.num_loops"`, `#1423`).
    pub num_loops: Option<usize>,
    /// Optional per-request tenant isolation salt (`1..=256` non-control bytes, `#1616`).
    /// Scopes all shared prefix-KV, GDN prompt-end, token-prefix, and NVMe/RAM park caches.
    /// Never logged in plain text; runtime cache keys use only [`Self::cache_salt_tag`].
    pub cache_salt: Option<String>,
}

/// Maximum byte length allowed for per-request `"cache_salt"` (`256` bytes, `#1616`).
pub const MAX_CACHE_SALT_BYTES: usize = crate::generated_spec::CACHE_SALT_MAX_BYTES_1633_SSOT;

/// Validates a per-request `cache_salt` string against Lean 4 `CacheSaltIsolation1616`:
/// byte length must be in `1..=256` and every byte must exclude NUL (`0x00`), C0 controls
/// (`0x01..=0x1F`), and DEL (`0x7F`).
pub fn validate_cache_salt(raw: &str) -> Result<(), &'static str> {
    if !crate::generated_low_ir::cache_salt_len_valid_1616_ir(raw.len() as u64) {
        return Err("invalid `cache_salt`: length must be 1..=256 bytes");
    }
    for &b in raw.as_bytes() {
        if !crate::generated_low_ir::cache_salt_byte_valid_1616_ir(b as u64) {
            return Err("invalid `cache_salt`: control characters and NUL bytes are forbidden");
        }
    }
    Ok(())
}

/// Computes the canonical 64-bit domain-separated `cache_salt_tag` for `salt` (`#1616`):
/// - `None` -> `0` (default unsalted namespace)
/// - `Some(s)` -> non-zero (`>= 1`) first 64 bits of `SHA-256("ls.cache_salt.v1\0" || len_le64 || s)`
///   normalized via Lean 4 `cache_salt_normalize_nonzero_1616_ir` so a salted request can NEVER
///   collide with unsalted tag `0`.
pub fn compute_cache_salt_tag(salt: Option<&str>) -> u64 {
    let Some(s) = salt else {
        return 0;
    };
    let mut payload = Vec::with_capacity(17 + 8 + s.len());
    payload.extend_from_slice(b"ls.cache_salt.v1\0");
    payload.extend_from_slice(&(s.len() as u64).to_le_bytes());
    payload.extend_from_slice(s.as_bytes());
    let hex = crate::sha256::sha256_hex(&payload);
    let raw = u64::from_str_radix(&hex[..16], 16).unwrap_or(1);
    crate::generated_low_ir::cache_salt_normalize_nonzero_1616_ir(raw)
}

impl GenerationRequest {
    /// Returns the canonical 64-bit tenant isolation tag (`0` when unsalted, `>= 1` when salted; `#1616`).
    #[inline]
    pub fn cache_salt_tag(&self) -> u64 {
        compute_cache_salt_tag(self.cache_salt.as_deref())
    }
    /// Pre-stream context-length admission check backed by Lean 4
    /// `request_exceeds_context_budget_1129_ir` (`#654` / `#1129`).
    /// Returns `Err(PreStreamError::context_length_exceeded(..))` BEFORE HTTP 200 SSE headers
    /// whenever `prompt_tokens + self.max_tokens > max_ctx` (including overflow saturation).
    pub fn validate_context_budget(
        &self,
        prompt_tokens: usize,
        max_ctx: usize,
    ) -> Result<(), PreStreamError> {
        if request_exceeds_context_budget_1129_ir(
            prompt_tokens as u64,
            self.max_tokens as u64,
            max_ctx as u64,
        ) {
            return Err(PreStreamError::context_length_exceeded(
                prompt_tokens,
                self.max_tokens,
                max_ctx,
            ));
        }
        Ok(())
    }

    /// Returns `true` when the request explicitly disabled thinking (`enable_thinking: false`
    /// or `reasoning_effort: "none" | "off" | "false" | "0" | "0.0"`), activating `#450` / `#497`
    /// thinking-opener token-ID suppression.
    pub fn thinking_disabled(&self) -> bool {
        self.reasoning_effort
            .as_deref()
            .is_some_and(crate::qwen_bpe::is_qwen_thinking_disabled_effort)
    }

    /// Returns structured chat turns preserving assistant `tool_calls` (`#802`) and optional
    /// historical `reasoning_content` (`#1032`).
    pub fn structured_turns(&self) -> Vec<ChatTurnRef<'_>> {
        if !serving_len_non_empty_1129_ir(self.messages.len() as u64) {
            return vec![ChatTurnRef {
                role: "user",
                content: self.prompt.as_str(),
                tool_calls: &[],
                reasoning_content: "",
            }];
        }
        self.messages
            .iter()
            .enumerate()
            .map(|(idx, (role, content))| {
                let tc = self
                    .message_tool_calls
                    .get(idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let rc = self
                    .message_reasoning
                    .get(idx)
                    .map(String::as_str)
                    .unwrap_or("");
                ChatTurnRef {
                    role: role.as_str(),
                    content: content.as_str(),
                    tool_calls: tc,
                    reasoning_content: rc,
                }
            })
            .collect()
    }

    /// Issue `#1352`: Returns structured chat turns with OpenAI `req.tools` declarations injected
    /// into the system turn when `serving_tools_inject_active_1352_ir` is true (`0-ULP` no-op
    /// when `req.tools` is empty or `tool_choice == "none"`).
    pub fn structured_turns_with_tools<'a>(
        &'a self,
        merged_system_buf: &'a mut String,
    ) -> Vec<ChatTurnRef<'a>> {
        let mut turns = self.structured_turns();
        let Some(tools_block) =
            format_openai_tools_system_block(&self.tools, self.tool_choice.as_ref())
        else {
            return turns;
        };
        if let Some(first) = turns.first_mut() {
            if first.role.eq_ignore_ascii_case("system")
                || first.role.eq_ignore_ascii_case("developer")
            {
                merged_system_buf.clear();
                if !first.content.trim().is_empty() {
                    merged_system_buf.push_str(first.content);
                    merged_system_buf.push_str("\n\n");
                }
                merged_system_buf.push_str(&tools_block);
                first.content = merged_system_buf.as_str();
                return turns;
            }
        }
        merged_system_buf.clear();
        merged_system_buf.push_str(&tools_block);
        turns.insert(
            0,
            ChatTurnRef {
                role: "system",
                content: merged_system_buf.as_str(),
                tool_calls: &[],
                reasoning_content: "",
            },
        );
        turns
    }
}

/// Issue `#1352` / `#1443`: Canonical OpenAI `req.tools` system-prompt block shared across Qwen4,
/// Qwen3.8, and Inkling-2 backends. Gated by Lean 4 `serving_tools_inject_prompt_1443_ir` so
/// `tool_choice: "none"` preserves the exact `<tools>` declaration prefix (`auto` == `none`) for
/// multi-turn KV/prefix reuse while tool execution is suppressed at decode/extraction time.
pub fn format_openai_tools_system_block(
    tools: &[OpenAiToolDef],
    tool_choice: Option<&ToolChoice>,
) -> Option<String> {
    let active = crate::generated_low_ir::serving_tools_inject_prompt_1443_ir(!tools.is_empty());
    if !active {
        return None;
    }
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let params = if t.parameters_json.trim().is_empty() {
            "{}"
        } else {
            t.parameters_json.trim()
        };
        out.push_str(&format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}\n",
            json_escape(&t.name),
            json_escape(&t.description),
            params,
        ));
    }
    out.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    if let Some(ToolChoice::NamedFunction(name)) = tool_choice {
        out.push_str(&format!(
            "\n\nYou MUST call the function `{}`.",
            json_escape(name)
        ));
    } else if matches!(tool_choice, Some(ToolChoice::Required)) {
        out.push_str("\n\nYou MUST call at least one of the provided functions.");
    }
    Some(out)
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub model: String,
    pub text: String,
    pub reasoning_content: String,
    /// Raw JSON payloads captured from `Inkling-2-Mini` `<|content_invoke_tool_json|>` (`200_005`)
    /// blocks (`#1172`); empty for Qwen models and plain-text replies.
    pub tool_calls_json: Vec<String>,
    pub token_ids: Vec<usize>,
    /// Exact IEEE-754 `f32::to_bits()` hidden-state digest proving `0-ULP` `-p == serve` parity.
    pub step_logit_bits: Vec<u32>,
    pub prefill_chunks_executed: usize,
    pub finish_reason: FinishReason,
    pub usage: OpenAiUsage,
    pub elapsed_ms: f64,
}

/// Structured pre-stream request validation error returned BEFORE HTTP 200 SSE headers are sent
/// (`#654`, ensuring OpenAI-compatible clients receive `HTTP 400` + `"code":"context_length_exceeded"`
/// even when `stream: true`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreStreamError {
    pub code: &'static str,
    pub error_type: &'static str,
    pub message: String,
}

impl PreStreamError {
    pub fn context_length_exceeded(
        prompt_tokens: usize,
        max_tokens: usize,
        max_ctx: usize,
    ) -> Self {
        Self {
            code: "context_length_exceeded",
            error_type: "invalid_request_error",
            message: format!(
                "prompt_tokens ({prompt_tokens}) + max_tokens ({max_tokens}) exceeds server max_ctx ({max_ctx})"
            ),
        }
    }

    pub fn invalid_request(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            error_type: "invalid_request_error",
            message: message.into(),
        }
    }

    pub fn unsupported_response_format(backend_label: &str) -> Self {
        Self::invalid_request(
            "unsupported_response_format",
            format!(
                "backend `{backend_label}` does not support grammar-constrained `response_format`; failing closed instead of returning unconstrained text"
            ),
        )
    }
}

/// Pluggable execution backend for `leansonic serve` (`SyntheticServingBackend` for CPU `0-ULP`
/// verification, or Blackwell GPU `Inkling2GpuEngine` / `Qwen38GpuEngine` when `--weights` is given).
pub trait ServingBackend: Send + Sync {
    fn backend_label(&self) -> String;
    fn model_ids(&self) -> Vec<String>;
    /// Issue `#1352`: Whether this backend actually compiles & applies `CompiledGrammar` for
    /// `req.response_format`. Defaults to `false` so un-wired backends fail closed (`HTTP 400`)
    /// via Lean 4 `serving_response_format_admit_1352_ir` instead of silently returning free text.
    fn supports_response_format_grammar(&self) -> bool {
        false
    }
    /// Lightweight pre-stream request admission check executed BEFORE `HTTP/1.1 200 OK` SSE headers
    /// are written (`#654`). Backends enforcing `max_ctx` override this so `stream: true` requests
    /// exceeding context length fail fast with `HTTP 400` + `"code":"context_length_exceeded"`.
    fn validate_request(&self, _req: &GenerationRequest) -> Result<(), PreStreamError> {
        Ok(())
    }
    /// Pre-stream validation that may return pre-encoded `prompt_ids` so the immediately following
    /// generation step consumes them by move without re-running BPE tokenization (`#752`).
    fn prepare_request(&self, req: &GenerationRequest) -> Result<Option<Vec<u32>>, PreStreamError> {
        self.validate_request(req).map(|()| None)
    }
    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String>;
    /// Cancellable generation entry point (`Issue #714`, `basalt#2219` audit): HTTP SSE handlers
    /// pass a shared `cancel` flag that flips to `true` on client disconnect / socket write error
    /// so GPU batch schedulers can immediately abort pending prefills and release active slots.
    fn generate_cancellable(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        _cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate(req, slot_id, on_delta)
    }
    /// Channel-aware cancellable streaming entry point (`Issue #747`, `TensorFold#7533` audit):
    /// delivers `StreamDelta::Reasoning`, `StreamDelta::Visible`, and `StreamDelta::Keepalive`
    /// events so thinking-phase clients never stall at 0 bytes and client disconnects cancel
    /// GPU decoding immediately even before the first visible token arrives.
    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.generate_cancellable(req, slot_id, cancel, &mut |piece| {
            on_event(StreamDelta::Visible(piece));
        })
    }
    /// Ownership-moving entry point consuming `prepared_prompt_ids` returned by `prepare_request`
    /// so accepted HTTP requests run full BPE tokenization once and avoid cloning `prompt_ids`
    /// into scheduler jobs (`#752`). Direct non-HTTP callers passing `None` fall back identically.
    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        _prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(req, slot_id, cancel, on_event)
    }
}

pub struct SyntheticServingBackend;

impl ServingBackend for SyntheticServingBackend {
    fn backend_label(&self) -> String {
        "synthetic-0ulp-cpu".to_string()
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            "inkling-2-mini".to_string(),
            "qwen3.8-flash-next".to_string(),
        ]
    }

    fn supports_response_format_grammar(&self) -> bool {
        true
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        Ok(execute_generation_on_slot(req, slot_id, |_, piece| {
            on_delta(piece);
        }))
    }
}

pub fn resolve_program(model_id: &str) -> (String, VisitProgram) {
    let lower = model_id.trim().to_ascii_lowercase();
    if lower.contains("qwen4") {
        (
            "qwen4-35b-a3b".to_string(),
            VisitProgram::qwen38_flash_next(),
        )
    } else if lower.contains("qwen") {
        (
            "qwen3.8-flash-next".to_string(),
            VisitProgram::qwen38_flash_next(),
        )
    } else {
        ("inkling-2-mini".to_string(), VisitProgram::inkling2_mini())
    }
}

/// Deterministic reversible UTF-8 chunk tokenizer (`4` bytes -> 1 token ID).
pub fn tokenize_prompt(prompt: &str) -> Vec<u32> {
    if prompt.is_empty() {
        return vec![1];
    }
    prompt
        .as_bytes()
        .chunks(4)
        .map(|chunk| {
            let mut acc = 0u32;
            for (i, &b) in chunk.iter().enumerate() {
                acc |= (b as u32) << (i * 8);
            }
            acc
        })
        .collect()
}

/// Deterministic token embedding (`hidden_dim = 64`) used identically by `-p` and `serve`.
pub fn embed_token(token_id: u32, pos: usize) -> Vec<f32> {
    (0..ENGINE_HIDDEN_DIM)
        .map(|d| {
            let phase = (token_id.wrapping_mul(31).wrapping_add(pos as u32 * 17) as f32) * 0.013
                + (d as f32) * 0.19;
            phase.cos() * 0.75
        })
        .collect()
}

/// Project full vocabulary logits over `VOCAB_TABLE` for `LogitMaskPipeline` (`#458` / `#478`).
fn project_vocab_logits(hidden: &[f32]) -> Vec<f32> {
    let mut logits = vec![f32::NEG_INFINITY; VOCAB_TABLE.len()];
    for (vid, slot) in logits.iter_mut().enumerate().take(VOCAB_TABLE.len() - 1) {
        let mut score = 0.0f32;
        for (d, &h) in hidden.iter().enumerate() {
            let w = (((vid * 13 + d * 7 + 5) % 29) as f32 - 14.0) * 0.0625;
            score = std::hint::black_box(score + std::hint::black_box(h * w));
        }
        *slot = score;
    }
    logits
}

/// Greedy head projection over `VOCAB_TABLE` returning `(next_token_id, representative_logit_bits)`.
fn greedy_project_vocab(hidden: &[f32]) -> (usize, u32) {
    let mut best_id = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for vid in 0..(VOCAB_TABLE.len() - 1) {
        let mut score = 0.0f32;
        for (d, &h) in hidden.iter().enumerate() {
            let w = (((vid * 13 + d * 7 + 5) % 29) as f32 - 14.0) * 0.0625;
            score = std::hint::black_box(score + std::hint::black_box(h * w));
        }
        if score > best_score {
            best_score = score;
            best_id = vid;
        }
    }
    (best_id, best_score.to_bits())
}

/// Core execution kernel shared identically by `leansonic -p` and `leansonic serve`.
/// Assigns `slot_id < MAX_CONCURRENT_SLOTS`, slices prompt prefill into `<= PREFILL_CHUNK_TOKENS`
/// (`2048`) chunks without mixing decode GEMMs, and streams each generated token to `on_token`.
pub fn execute_generation_on_slot<F>(
    req: &GenerationRequest,
    slot_id: usize,
    mut on_token: F,
) -> GenerationOutput
where
    F: FnMut(usize, &str),
{
    assert!(slot_id < MAX_CONCURRENT_SLOTS);
    let t0 = Instant::now();
    let mut stage = GlueStageCursor::new();
    stage.enter(GlueStage::RequestParse);
    let (canonical_model, program) = resolve_program(&req.model);
    let mut engine = MinimalEngine::new_synthetic(program, ENGINE_HIDDEN_DIM, 20261125);

    stage.enter(GlueStage::PrefixRestore);
    let prompt_tokens = tokenize_prompt(&req.prompt);
    let max_new = req.max_tokens.clamp(1, 4096);

    stage.enter(GlueStage::VramAdmission);
    stage.enter(GlueStage::LoopSchedule);

    // Optional stateful logit masks wired through canonical `LogitMaskPipeline` (#478).
    let mut tool_enforcer =
        if slot_logit_mask_active_1129_ir(req.tool_choice.is_some(), req.thinking_disabled()) {
            Some(ToolChoiceEnforcer::new(
                req.tool_choice.clone(),
                Vec::new(),
                req.thinking_disabled(),
                None,
                Vec::new(),
            ))
        } else {
            None
        };
    let mut compiled_grammar = match &req.response_format {
        Some(crate::grammar::ResponseFormat::JsonSchema { schema, .. }) => {
            let vocab_bytes: Vec<Vec<u8>> =
                VOCAB_TABLE.iter().map(|s| s.as_bytes().to_vec()).collect();
            Some(crate::grammar::CompiledGrammar::new(
                crate::grammar::GrammarState::from_json_schema(schema.clone()),
                vocab_bytes,
                vec![EOS_TOKEN_ID as u32],
                32,
            ))
        }
        Some(crate::grammar::ResponseFormat::JsonObject) => {
            let vocab_bytes: Vec<Vec<u8>> =
                VOCAB_TABLE.iter().map(|s| s.as_bytes().to_vec()).collect();
            Some(crate::grammar::CompiledGrammar::new(
                crate::grammar::GrammarState::from_json_schema(
                    crate::grammar::JsonSchema::AnyJsonObject,
                ),
                vocab_bytes,
                vec![EOS_TOKEN_ID as u32],
                32,
            ))
        }
        _ => None,
    };

    // Phase A: Chunked Prefill (`<= PREFILL_CHUNK_TOKENS = 2048` per chunk, separated from Decode!)
    let mut prefill_chunks_executed = 0usize;
    let mut last_hidden = embed_token(prompt_tokens[0], 0);
    for (chunk_idx, chunk) in prompt_tokens.chunks(PREFILL_CHUNK_TOKENS).enumerate() {
        prefill_chunks_executed += 1;
        // Fold chunk tokens deterministically into the slot's prefill tip
        let base_pos = chunk_idx * PREFILL_CHUNK_TOKENS;
        let mut chunk_tip = vec![0.0f32; ENGINE_HIDDEN_DIM];
        for (offset, &tok) in chunk.iter().enumerate() {
            let emb = embed_token(tok, base_pos + offset);
            for d in 0..ENGINE_HIDDEN_DIM {
                chunk_tip[d] = std::hint::black_box(chunk_tip[d] * 0.875 + emb[d]);
            }
        }
        let step = engine.forward_step(&[(slot_id, chunk_tip)]);
        last_hidden = step.final_hidden[0].clone();
        // Interleave budget marker (`DECODE_ROUNDS_PER_PREFILL_CHUNK >= 1`)
        let _ = DECODE_ROUNDS_PER_PREFILL_CHUNK;
    }

    stage.enter(GlueStage::SpecVerify);
    stage.enter(GlueStage::LogitMask);

    // Phase B: Auto-regressive Decode Steps (`0-ULP` slot-isolated forward passes)
    let mut generated_ids = Vec::with_capacity(max_new);
    let mut step_logit_bits = Vec::with_capacity(max_new);
    let mut text = String::new();
    let mut finish_reason = FinishReason::Length;

    let mut cur_hidden = last_hidden;
    static SYNTHETIC_SCRIPT_CACHE: std::sync::OnceLock<CjkScriptBitsetCache> =
        std::sync::OnceLock::new();
    let script_cache = SYNTHETIC_SCRIPT_CACHE.get_or_init(CjkScriptBitsetCache::new);
    let mut turn_script_filter = TurnScriptFilter::for_request(
        ScriptFilterMode::Off,
        req,
        script_cache,
        VOCAB_TABLE.len(),
        |id| id as usize == EOS_TOKEN_ID,
        |id| VOCAB_TABLE[id as usize].as_bytes(),
    );
    for step_idx in 0..max_new {
        let (tok_id, logit_bits) = if slot_logit_mask_active_1129_ir(
            tool_enforcer.is_some(),
            compiled_grammar.is_some() || turn_script_filter.is_mask_active(),
        ) {
            let mut logits = project_vocab_logits(&cur_hidden);
            let mut pipe = LogitMaskPipeline {
                tool_enforcer: tool_enforcer.as_ref(),
                grammar: compiled_grammar.as_mut(),
            };
            pipe.apply(&mut logits);
            if let Some(sf_bs) = turn_script_filter.active_bitset() {
                sf_bs.apply_to_logits(&mut logits);
            }
            let mut best_id = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (vid, &sc) in logits.iter().enumerate() {
                if sc > best_score {
                    best_score = sc;
                    best_id = vid;
                }
            }
            if best_score.is_infinite() && best_score.is_sign_negative() {
                greedy_project_vocab(&cur_hidden)
            } else {
                (best_id, best_score.to_bits())
            }
        } else {
            greedy_project_vocab(&cur_hidden)
        };
        LogitMaskPipeline::on_token_emitted(
            tool_enforcer.as_mut(),
            compiled_grammar.as_mut(),
            tok_id,
        );
        let _ = turn_script_filter.observe_emitted_token(
            tok_id as u32,
            |id| id as usize == EOS_TOKEN_ID,
            |id| VOCAB_TABLE[id as usize].as_bytes(),
        );
        step_logit_bits.push(logit_bits);
        if slot_decode_is_eos_1129_ir(tok_id as u64, EOS_TOKEN_ID as u64) {
            finish_reason = FinishReason::Stop;
            break;
        }
        let piece = VOCAB_TABLE[tok_id];
        generated_ids.push(tok_id);
        text.push_str(piece);
        on_token(tok_id, piece);

        if slot_decode_has_next_step_1129_ir(step_idx as u64, max_new as u64) {
            let next_in = embed_token(tok_id as u32 + 1000, prompt_tokens.len() + step_idx);
            let mut blended = vec![0.0f32; ENGINE_HIDDEN_DIM];
            for d in 0..ENGINE_HIDDEN_DIM {
                blended[d] = std::hint::black_box(cur_hidden[d] * 0.5 + next_in[d] * 0.5);
            }
            let out = engine.forward_step(&[(slot_id, blended)]);
            cur_hidden = out.final_hidden[0].clone();
        }
    }

    let usage = OpenAiUsage::new(prompt_tokens.len(), generated_ids.len());
    GenerationOutput {
        model: canonical_model,
        text,
        reasoning_content: String::new(),
        tool_calls_json: Vec::new(),
        token_ids: generated_ids,
        step_logit_bits,
        prefill_chunks_executed,
        finish_reason,
        usage,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Run single-shot CLI prompt (`leansonic -p "..."`) on slot `0`.
pub fn run_single_prompt<F>(req: &GenerationRequest, on_token: F) -> GenerationOutput
where
    F: FnMut(usize, &str),
{
    execute_generation_on_slot(req, 0, on_token)
}

// ============================================================================
//Bounded Multi-Slot Lease Pool (RAII Disconnect-Safe Slot Reclamation)
// ============================================================================

pub struct SlotLeaseManager {
    in_use: Mutex<Vec<bool>>,
}

pub struct SlotLeaseGuard<'a> {
    mgr: &'a SlotLeaseManager,
    pub slot_id: usize,
}

impl Drop for SlotLeaseGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut slots) = self.mgr.in_use.lock() {
            slots[self.slot_id] = false;
        }
    }
}

impl Default for SlotLeaseManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotLeaseManager {
    pub fn new() -> Self {
        const {
            assert!(SERVE_MAX_HTTP_STREAMS <= MAX_CONCURRENT_SLOTS);
        }
        Self {
            in_use: Mutex::new(vec![false; SERVE_MAX_HTTP_STREAMS]),
        }
    }

    pub fn try_acquire(&self) -> Option<SlotLeaseGuard<'_>> {
        let mut slots = self.in_use.lock().ok()?;
        let idx = slots.iter().position(|&busy| !busy)?;
        slots[idx] = true;
        Some(SlotLeaseGuard {
            mgr: self,
            slot_id: idx,
        })
    }

    pub fn active_count(&self) -> usize {
        self.in_use
            .lock()
            .map(|s| s.iter().filter(|&&b| b).count())
            .unwrap_or(0)
    }
}

// ============================================================================
// Zero-Dependency RFC 8259 Minimal JSON Helpers & OpenAI Payload Parser
// ============================================================================

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn parse_json_quoted_at(src: &str, quote_pos: usize) -> Option<(String, usize)> {
    crate::json_string::quoted(src.as_bytes(), quote_pos).ok()
}

fn find_json_key_value_start(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = body[search_from..].find(&pat) {
        let after_key = search_from + rel + pat.len();
        let rest = body[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let trimmed = after_colon.trim_start();
            let offset = body.len() - trimmed.len();
            return Some(offset);
        }
        search_from = after_key;
    }
    None
}

pub fn extract_json_string(body: &str, key: &str) -> Option<String> {
    let val_pos = find_json_key_value_start(body, key)?;
    parse_json_quoted_at(body, val_pos).map(|(s, _)| s)
}

/// Advance `pos` past a single JSON value (string, balanced object/array, or scalar token).
fn skip_json_value(src: &str, start: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let &b0 = bytes.get(start)?;
    match b0 {
        b'"' => parse_json_quoted_at(src, start).map(|(_, next)| next),
        b'{' => extract_balanced_json_object(src, start).map(|obj| start + obj.len()),
        b'[' => extract_balanced_json_array(src, start).map(|arr| start + arr.len()),
        _ => {
            let mut pos = start;
            while pos < bytes.len()
                && !matches!(bytes[pos], b',' | b'}' | b']')
                && !bytes[pos].is_ascii_whitespace()
            {
                pos += 1;
            }
            if pos > start {
                Some(pos)
            } else {
                None
            }
        }
    }
}

/// Depth-aware top-level JSON object key lookup (`#939`): matches ONLY keys at depth 1 of
/// `obj`, skipping nested `{...}` / `[...]` values and quoted strings so nested fields
/// (e.g. `function.arguments.id` or `meta.tool_call_id`) never shadow or substitute for
/// top-level `tool_calls[].id` or `messages[].tool_call_id`.
fn find_top_level_json_key_value_start(obj: &str, key: &str) -> Option<usize> {
    let bytes = obj.as_bytes();
    let mut pos = 0usize;
    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };
    skip_ws(&mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;
    loop {
        skip_ws(&mut pos);
        if pos >= bytes.len() || bytes[pos] == b'}' {
            return None;
        }
        if bytes[pos] != b'"' {
            return None;
        }
        let (parsed_key, after_key) = parse_json_quoted_at(obj, pos)?;
        pos = after_key;
        skip_ws(&mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        skip_ws(&mut pos);
        if pos >= bytes.len() {
            return None;
        }
        if parsed_key == key {
            return Some(pos);
        }
        pos = skip_json_value(obj, pos)?;
        skip_ws(&mut pos);
        if bytes.get(pos) == Some(&b',') {
            pos += 1;
        } else {
            return None;
        }
    }
}

fn extract_top_level_json_string(obj: &str, key: &str) -> Option<String> {
    let val_pos = find_top_level_json_key_value_start(obj, key)?;
    parse_json_quoted_at(obj, val_pos).map(|(s, _)| s)
}

pub fn extract_json_usize(body: &str, key: &str) -> Option<usize> {
    let val_pos = find_json_key_value_start(body, key)?;
    let digits: String = body[val_pos..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

pub fn extract_json_u64(body: &str, key: &str) -> Option<u64> {
    let val_pos = find_json_key_value_start(body, key)?;
    let digits: String = body[val_pos..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

pub fn extract_json_f32(body: &str, key: &str) -> Option<f32> {
    let val_pos = find_json_key_value_start(body, key)?;
    let tok: String = body[val_pos..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    if tok.is_empty() {
        None
    } else {
        tok.parse::<f32>().ok().filter(|v| {
            crate::generated_low_ir::json_float_admissible_1718_ir(v.is_finite(), false)
        })
    }
}

fn extract_validated_top_level_json_f32_1718(
    body: &str,
    key: &str,
    default_val: f32,
    err_msg: &'static str,
) -> Result<f32, &'static str> {
    let Some(val_pos) = find_top_level_json_key_value_start(body, key) else {
        return Ok(default_val);
    };
    let rest = &body[val_pos..];
    let is_delim = |b: Option<u8>| match b {
        None => true,
        Some(c) => c.is_ascii_whitespace() || c == b',' || c == b'}',
    };
    if let Some(after_null) = rest.strip_prefix("null") {
        if is_delim(after_null.as_bytes().first().copied()) {
            return Ok(default_val);
        }
        return Err(err_msg);
    }
    let tok_len = rest
        .as_bytes()
        .iter()
        .take_while(|&&b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E'))
        .count();
    if tok_len == 0 || !is_delim(rest.as_bytes().get(tok_len).copied()) {
        return Err(err_msg);
    }
    let val = rest[..tok_len].parse::<f32>().map_err(|_| err_msg)?;
    if !crate::generated_low_ir::json_float_admissible_1718_ir(val.is_finite(), false) {
        return Err(err_msg);
    }
    Ok(val)
}

pub fn extract_json_bool(body: &str, key: &str) -> Option<bool> {
    let val_pos = find_json_key_value_start(body, key)?;
    let rest = &body[val_pos..];
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

/// Extract a balanced `[ ... ]` JSON array slice starting at `start` (respecting quoted strings).
fn extract_balanced_json_array(s: &str, start: usize) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Strictly parses a flat/nested JSON object string into ordered `(key, value_text)` pairs.
/// Returns `Err(())` on any RFC 8259 syntax violation (trailing comma, unclosed brace,
/// unquoted key, etc.) so `#802` fail-safe recovery can preserve `{...` malformed arguments.
fn parse_json_object_kv_pairs(raw: &str) -> Result<Vec<(String, String)>, ()> {
    let bytes = raw.as_bytes();
    let mut pos = 0usize;
    let skip_ws = |p: &mut usize| {
        while *p < bytes.len() && bytes[*p].is_ascii_whitespace() {
            *p += 1;
        }
    };
    skip_ws(&mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return Err(());
    }
    pos += 1;
    skip_ws(&mut pos);
    let mut out = Vec::new();
    if bytes.get(pos) == Some(&b'}') {
        pos += 1;
        skip_ws(&mut pos);
        return if pos == bytes.len() { Ok(out) } else { Err(()) };
    }
    loop {
        skip_ws(&mut pos);
        if bytes.get(pos) != Some(&b'"') {
            return Err(());
        }
        let (key, next_pos) = parse_json_quoted_at(raw, pos).ok_or(())?;
        if key.is_empty() {
            return Err(());
        }
        pos = next_pos;
        skip_ws(&mut pos);
        if bytes.get(pos) != Some(&b':') {
            return Err(());
        }
        pos += 1;
        skip_ws(&mut pos);
        if pos >= bytes.len() {
            return Err(());
        }
        let val_str = match bytes[pos] {
            b'"' => {
                let (s, end) = parse_json_quoted_at(raw, pos).ok_or(())?;
                pos = end;
                s
            }
            b'{' => {
                let obj = extract_balanced_json_object(raw, pos).ok_or(())?;
                pos += obj.len();
                obj.to_string()
            }
            b'[' => {
                let arr = extract_balanced_json_array(raw, pos).ok_or(())?;
                pos += arr.len();
                arr.to_string()
            }
            _ => {
                let start = pos;
                while pos < bytes.len()
                    && !matches!(bytes[pos], b',' | b'}')
                    && !bytes[pos].is_ascii_whitespace()
                {
                    pos += 1;
                }
                let tok = &raw[start..pos];
                let valid_scalar = matches!(tok, "true" | "false" | "null")
                    || (!tok.is_empty() && tok.parse::<f64>().is_ok());
                if !valid_scalar {
                    return Err(());
                }
                tok.to_string()
            }
        };
        out.push((key, val_str));
        skip_ws(&mut pos);
        match bytes.get(pos) {
            Some(&b',') => {
                pos += 1;
            }
            Some(&b'}') => {
                pos += 1;
                skip_ws(&mut pos);
                return if pos == bytes.len() { Ok(out) } else { Err(()) };
            }
            _ => return Err(()),
        }
    }
}

/// Extract structured OpenAI `tool_calls: [...]` from a single message JSON object (`#802`).
///
/// Malformed `{`-prefixed `function.arguments` strings (e.g., trailing commas, extra braces,
/// unquoted keys) are fail-safe recovered (`recovered_malformed = true`, `("_raw", raw)`) per
/// `Tessera#3102` so multi-turn agent error-recovery sessions stay alive. Explicit non-object
/// JSON arguments (e.g., `[1,2]` or primitive values) are rejected cleanly.
fn parse_message_tool_calls(msg_obj: &str) -> Result<Vec<ChatToolCall>, &'static str> {
    let Some(arr_start) = find_top_level_json_key_value_start(msg_obj, "tool_calls") else {
        return Ok(Vec::new());
    };
    let rest = msg_obj[arr_start..].trim_start();
    if rest.starts_with("null") {
        return Ok(Vec::new());
    }
    let arr_offset = msg_obj.len() - rest.len();
    let arr_slice = extract_balanced_json_array(msg_obj, arr_offset)
        .ok_or("malformed `tool_calls` array in message")?;
    let mut cursor = 1usize;
    let mut calls = Vec::new();
    while serving_idx_in_bounds_1129_ir(cursor as u64, arr_slice.len() as u64) {
        let rem = &arr_slice[cursor..];
        let trimmed = rem.trim_start();
        cursor += rem.len() - trimmed.len();
        if !serving_idx_in_bounds_1129_ir(cursor as u64, arr_slice.len() as u64)
            || json_byte_eq_1129_ir(arr_slice.as_bytes()[cursor] as u64, b']' as u64)
        {
            break;
        }
        if json_byte_eq_1129_ir(arr_slice.as_bytes()[cursor] as u64, b'{' as u64) {
            let tc_obj = extract_balanced_json_object(arr_slice, cursor)
                .ok_or("malformed object inside `tool_calls`")?;
            let id = extract_top_level_json_string(tc_obj, "id").unwrap_or_default();
            let fn_start = find_top_level_json_key_value_start(tc_obj, "function")
                .ok_or("missing `function` object in `tool_calls` entry")?;
            let fn_rest = tc_obj[fn_start..].trim_start();
            let fn_offset = tc_obj.len() - fn_rest.len();
            let fn_obj = extract_balanced_json_object(tc_obj, fn_offset)
                .ok_or("malformed `function` object in `tool_calls` entry")?;
            let name = extract_top_level_json_string(fn_obj, "name")
                .ok_or("missing `function.name` in `tool_calls` entry")?;
            let trimmed_name = name.trim();
            if !serving_len_non_empty_1129_ir(trimmed_name.len() as u64) {
                return Err("empty `function.name` in `tool_calls` entry");
            }
            let raw_args =
                if let Some(arg_start) = find_top_level_json_key_value_start(fn_obj, "arguments") {
                    let arg_rest = fn_obj[arg_start..].trim_start();
                    let arg_b0 = arg_rest.as_bytes().first().copied().unwrap_or(0) as u64;
                    if arg_rest.starts_with("null") {
                        String::new()
                    } else if json_byte_eq_1129_ir(arg_b0, b'"' as u64) {
                        let q_idx = fn_obj.len() - arg_rest.len();
                        let (s, _) = parse_json_quoted_at(fn_obj, q_idx)
                            .ok_or("malformed string in `tool_calls.function.arguments`")?;
                        s
                    } else if json_byte_eq_1129_ir(arg_b0, b'{' as u64) {
                        let o_idx = fn_obj.len() - arg_rest.len();
                        extract_balanced_json_object(fn_obj, o_idx)
                            .ok_or("malformed object in `tool_calls.function.arguments`")?
                            .to_string()
                    } else {
                        return Err(
                        "invalid `tool_calls.function.arguments` (expected JSON string or object)",
                    );
                    }
                } else {
                    String::new()
                };
            let trimmed_args = raw_args.trim();
            let trimmed_args_b0 = trimmed_args.as_bytes().first().copied().unwrap_or(0) as u64;
            let (parsed_params, recovered_malformed) =
                if !serving_len_non_empty_1129_ir(trimmed_args.len() as u64) {
                    (Vec::new(), false)
                } else if json_byte_eq_1129_ir(trimmed_args_b0, b'{' as u64) {
                    match parse_json_object_kv_pairs(trimmed_args) {
                        Ok(pairs) => (pairs, false),
                        Err(()) => (vec![("_raw".to_string(), trimmed_args.to_string())], true),
                    }
                } else {
                    return Err("`tool_calls.function.arguments` must be a JSON object");
                };
            calls.push(ChatToolCall {
                id,
                name: trimmed_name.to_string(),
                arguments: raw_args,
                parsed_params,
                recovered_malformed,
                written_params: Vec::new(),
            });
            cursor += tc_obj.len();
            continue;
        }
        cursor += 1;
    }
    Ok(calls)
}

/// Extract a balanced `{ ... }` JSON object slice starting at `start` (respecting quoted strings).
fn extract_balanced_json_object(s: &str, start: usize) -> Option<&str> {
    let bytes = s.as_bytes();
    if !serving_idx_in_bounds_1129_ir(start as u64, bytes.len() as u64)
        || !json_byte_eq_1129_ir(bytes[start] as u64, b'{' as u64)
    {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Strictly parse OpenAI `tool_choice` (`"none" | "auto" | "required" | {"type":"function","function":{"name":"..."}}`).
/// Rejects unknown string values or malformed function objects instead of silently ignoring them (`Issue #447`).
pub fn parse_tool_choice_field(body: &str) -> Result<Option<ToolChoice>, &'static str> {
    let Some(val_start) = find_json_key_value_start(body, "tool_choice") else {
        return Ok(None);
    };
    let rest = body[val_start..].trim_start();
    if rest.starts_with("null") {
        return Ok(None);
    }
    let rest_b0 = rest.as_bytes().first().copied().unwrap_or(0) as u64;
    if json_byte_eq_1129_ir(rest_b0, b'"' as u64) {
        let q_idx = body.len() - rest.len();
        let Some((s, _)) = parse_json_quoted_at(body, q_idx) else {
            return Err("malformed string in `tool_choice`");
        };
        return match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Some(ToolChoice::None)),
            "auto" => Ok(Some(ToolChoice::Auto)),
            "required" => Ok(Some(ToolChoice::Required)),
            _ => Err("invalid `tool_choice` string (expected \"none\", \"auto\", or \"required\")"),
        };
    }
    if json_byte_eq_1129_ir(rest_b0, b'{' as u64) {
        let obj_start = body.len() - rest.len();
        let Some(obj) = extract_balanced_json_object(body, obj_start) else {
            return Err("unterminated object in `tool_choice`");
        };
        let ty = extract_top_level_json_string(obj, "type")
            .ok_or("missing `type` in `tool_choice` object (expected \"function\")")?;
        if !ty.trim().eq_ignore_ascii_case("function") {
            return Err("invalid `tool_choice.type` (expected \"function\")");
        }
        let fn_start = find_top_level_json_key_value_start(obj, "function")
            .ok_or("missing `function` object in `tool_choice`")?;
        let fn_rest = obj[fn_start..].trim_start();
        let fn_obj_start = obj.len() - fn_rest.len();
        let fn_obj = extract_balanced_json_object(obj, fn_obj_start)
            .ok_or("malformed `tool_choice.function` object")?;
        let name = extract_top_level_json_string(fn_obj, "name")
            .ok_or("missing `tool_choice.function.name`")?;
        let trimmed = name.trim();
        if !serving_len_non_empty_1129_ir(trimmed.len() as u64) {
            return Err("empty `tool_choice.function.name`");
        }
        return Ok(Some(ToolChoice::NamedFunction(trimmed.to_string())));
    }
    Err("invalid `tool_choice` value (expected string or {\"type\":\"function\",\"function\":{\"name\":\"...\"}})")
}

/// Checks whether all string slices in `ids` are non-empty and pairwise distinct
/// (exact mirror of Lean 4 `LeanSonic.Proofs.allNonEmptyDistinct930`, Issue `#930`).
fn all_non_empty_distinct_930<'a, I>(ids: I) -> bool
where
    I: IntoIterator<Item = &'a str>,
{
    let mut seen: Vec<&'a str> = Vec::new();
    for id in ids {
        if !serving_len_non_empty_1129_ir(id.len() as u64) || seen.contains(&id) {
            return false;
        }
        seen.push(id);
    }
    true
}

/// Extract canonical LeanSonic response-step prefix `<resp_prefix>` from `<resp_prefix>-tc<digits>` (`#1634`).
/// Returns `None` for any external, unmarked, or malformed tool-call ID (fail-closed).
#[inline]
pub fn extract_leansonic_tool_resp_prefix_1634(id: &str) -> Option<&str> {
    let (prefix, suffix) = id.rsplit_once("-tc")?;
    if !crate::generated_low_ir::serving_tc_tag_parts_valid_1634_ir(
        prefix.len() as u64,
        suffix.len() as u64,
    ) {
        return None;
    }
    if suffix.bytes().all(|b| b.is_ascii_digit()) {
        Some(prefix)
    } else {
        None
    }
}

/// Issue `#1634` (`basalt#5291` clean-room): Split client-merged multi-step assistant `tool_calls`
/// back into stepwise `[assistant(step_0), tools(step_0)..., assistant(step_1), tools(step_1)...]`
/// order so rendered prompts match the native history generated by the model for `0-ULP` prefix reuse.
///
/// Strict fail-closed invariants (proven in `spec/LeanSonic/Proofs/ServingToolStepSplit1634.lean`):
/// - Genuine single-step parallel calls (1 `resp_prefix`) are never split.
/// - Any unmarked/external ID, duplicate declared ID, interleaved prefix run (`A, B, A`), or
///   unmatched/missing trailing `role: "tool"` `tool_call_id` leaves the block bit-for-bit untouched.
/// - Non-empty `content` and `reasoning_content` attach strictly once on the final split step.
pub fn split_merged_tool_steps_with_parts(
    messages: &mut Vec<(String, String)>,
    message_tool_calls: &mut Vec<Vec<ChatToolCall>>,
    message_tool_call_ids: &mut Vec<Option<String>>,
    message_reasoning: &mut Vec<String>,
    mut parts: Option<&mut Vec<String>>,
) -> usize {
    let n = messages.len();
    let has_parts = parts.is_some();
    let parts_len = parts.as_ref().map_or(0, |p| p.len());
    if !parallel_tool_vecs_aligned_1129_ir(
        n as u64,
        message_tool_calls.len() as u64,
        message_tool_call_ids.len() as u64,
        has_parts,
        parts_len as u64,
    ) || message_reasoning.len() != n
    {
        return 0;
    }

    let mut out_msgs: Vec<(String, String)> = Vec::with_capacity(n);
    let mut out_tcs: Vec<Vec<ChatToolCall>> = Vec::with_capacity(n);
    let mut out_ids: Vec<Option<String>> = Vec::with_capacity(n);
    let mut out_reas: Vec<String> = Vec::with_capacity(n);
    let mut out_parts: Option<Vec<String>> = if has_parts {
        Some(Vec::with_capacity(n))
    } else {
        None
    };

    let mut split_blocks = 0usize;
    let mut i = 0usize;
    while serving_idx_in_bounds_1129_ir(i as u64, n as u64) {
        let is_assistant = messages[i].0.trim().eq_ignore_ascii_case("assistant");
        let declared = &message_tool_calls[i];
        if !parallel_tool_is_candidate_assistant_1129_ir(is_assistant, declared.len() as u64) {
            out_msgs.push(messages[i].clone());
            out_tcs.push(message_tool_calls[i].clone());
            out_ids.push(message_tool_call_ids[i].clone());
            out_reas.push(message_reasoning[i].clone());
            if let (Some(ref mut op), Some(ref ip)) = (&mut out_parts, &parts) {
                op.push(ip[i].clone());
            }
            i += 1;
            continue;
        }

        let run_start = i + 1;
        let mut run_end = run_start;
        while serving_idx_in_bounds_1129_ir(run_end as u64, n as u64)
            && messages[run_end].0.trim().eq_ignore_ascii_case("tool")
        {
            run_end += 1;
        }

        // Validate canonical LeanSonic IDs, distinctness, and contiguous response-prefix runs.
        let declared_distinct =
            all_non_empty_distinct_930(declared.iter().map(|tc| tc.id.as_str()));
        let mut all_tagged = declared_distinct;
        let mut contiguous_runs = true;
        let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
        if all_tagged {
            for (ci, tc) in declared.iter().enumerate() {
                let Some(prefix) = extract_leansonic_tool_resp_prefix_1634(&tc.id) else {
                    all_tagged = false;
                    break;
                };
                if let Some((last_p, ref mut idxs)) = groups.last_mut() {
                    if *last_p == prefix {
                        idxs.push(ci);
                        continue;
                    }
                }
                if groups.iter().any(|(p, _)| *p == prefix) {
                    contiguous_runs = false;
                    break;
                }
                groups.push((prefix, vec![ci]));
            }
        }

        // Map each trailing `role: "tool"` message to its owning step group (fail-closed if any unmatched).
        let mut tool_group_of_msg: Vec<usize> = Vec::with_capacity(run_end - run_start);
        let mut all_tools_matched = all_tagged && contiguous_runs;
        if all_tools_matched {
            for tid_opt in &message_tool_call_ids[run_start..run_end] {
                let Some(tid) = tid_opt.as_deref() else {
                    all_tools_matched = false;
                    break;
                };
                if tid.is_empty() {
                    all_tools_matched = false;
                    break;
                }
                let matched_group = groups
                    .iter()
                    .position(|(_, call_idxs)| call_idxs.iter().any(|&ci| declared[ci].id == tid));
                match matched_group {
                    Some(gi) => tool_group_of_msg.push(gi),
                    None => {
                        all_tools_matched = false;
                        break;
                    }
                }
            }
        }

        if !crate::generated_low_ir::serving_should_split_merged_tool_turn_1634_ir(
            all_tagged,
            groups.len() as u64,
            contiguous_runs,
            all_tools_matched,
        ) {
            for k in i..run_end {
                out_msgs.push(messages[k].clone());
                out_tcs.push(message_tool_calls[k].clone());
                out_ids.push(message_tool_call_ids[k].clone());
                out_reas.push(message_reasoning[k].clone());
                if let (Some(ref mut op), Some(ref ip)) = (&mut out_parts, &parts) {
                    op.push(ip[k].clone());
                }
            }
            i = run_end;
            continue;
        }

        let orig_role = &messages[i].0;
        let orig_content = &messages[i].1;
        let orig_reasoning = &message_reasoning[i];
        let g_count = groups.len();
        for (gi, (_, call_idxs)) in groups.iter().enumerate() {
            let is_final = crate::generated_low_ir::serving_split_group_is_final_1634_ir(
                gi as u64,
                g_count as u64,
            );
            let step_calls: Vec<ChatToolCall> =
                call_idxs.iter().map(|&ci| declared[ci].clone()).collect();
            let step_content = if is_final {
                orig_content.clone()
            } else {
                String::new()
            };
            let step_reasoning = if is_final {
                orig_reasoning.clone()
            } else {
                String::new()
            };
            if let Some(ref mut op) = out_parts {
                if serving_len_non_empty_1129_ir(step_content.len() as u64) {
                    op.push(step_content.clone());
                } else {
                    let summary = step_calls
                        .iter()
                        .map(|tc| format!("{}({})", tc.name, tc.arguments))
                        .collect::<Vec<_>>()
                        .join("\n");
                    op.push(summary);
                }
            }
            out_msgs.push((orig_role.clone(), step_content));
            out_tcs.push(step_calls);
            out_ids.push(None);
            out_reas.push(step_reasoning);

            for (off, &owner_gi) in tool_group_of_msg.iter().enumerate() {
                if owner_gi == gi {
                    let k = run_start + off;
                    out_msgs.push(messages[k].clone());
                    out_tcs.push(message_tool_calls[k].clone());
                    out_ids.push(message_tool_call_ids[k].clone());
                    out_reas.push(message_reasoning[k].clone());
                    if let (Some(ref mut op), Some(ref ip)) = (&mut out_parts, &parts) {
                        op.push(ip[k].clone());
                    }
                }
            }
        }
        split_blocks += 1;
        i = run_end;
    }

    if split_blocks > 0 {
        *messages = out_msgs;
        *message_tool_calls = out_tcs;
        *message_tool_call_ids = out_ids;
        *message_reasoning = out_reas;
        if let (Some(op), Some(ref mut ip)) = (out_parts, &mut parts) {
            **ip = op;
        }
    }
    split_blocks
}

fn align_parallel_tool_results_with_parts(
    messages: &mut [(String, String)],
    message_tool_calls: &mut [Vec<ChatToolCall>],
    message_tool_call_ids: &mut [Option<String>],
    mut parts: Option<&mut [String]>,
) -> usize {
    let n = messages.len();
    let has_parts = parts.is_some();
    let parts_len = parts.as_ref().map_or(0, |p| p.len());
    if !parallel_tool_vecs_aligned_1129_ir(
        n as u64,
        message_tool_calls.len() as u64,
        message_tool_call_ids.len() as u64,
        has_parts,
        parts_len as u64,
    ) {
        return 0;
    }

    let mut aligned_groups = 0usize;
    let mut i = 0usize;
    while serving_idx_in_bounds_1129_ir(i as u64, n as u64) {
        let is_assistant = messages[i].0.trim().eq_ignore_ascii_case("assistant");
        let declared = &message_tool_calls[i];
        if !parallel_tool_is_candidate_assistant_1129_ir(is_assistant, declared.len() as u64) {
            i += 1;
            continue;
        }

        let run_start = i + 1;
        let mut run_end = run_start;
        while serving_idx_in_bounds_1129_ir(run_end as u64, n as u64)
            && messages[run_end].0.trim().eq_ignore_ascii_case("tool")
        {
            run_end += 1;
        }
        let run_len = run_end - run_start;
        if !parallel_tool_run_matches_declared_1129_ir(run_len as u64, declared.len() as u64) {
            i = run_end;
            continue;
        }

        let declared_ids: Vec<&str> = declared.iter().map(|tc| tc.id.as_str()).collect();
        let declared_distinct = all_non_empty_distinct_930(declared_ids.iter().copied());
        let mut resp_ids: Vec<&str> = Vec::with_capacity(run_len);
        let mut all_present = true;
        for id_opt in &message_tool_call_ids[run_start..run_end] {
            match id_opt.as_deref() {
                Some(id) => resp_ids.push(id),
                None => {
                    all_present = false;
                    break;
                }
            }
        }
        let resp_distinct = all_present && all_non_empty_distinct_930(resp_ids.iter().copied());
        let mut perm: Vec<usize> = Vec::with_capacity(run_len);
        let mut bijective = declared_distinct && resp_distinct;
        if bijective {
            for &decl_id in &declared_ids {
                match resp_ids.iter().position(|&rid| rid == decl_id) {
                    Some(pos) => perm.push(pos),
                    None => {
                        bijective = false;
                        break;
                    }
                }
            }
        }
        if !parallel_tool_group_bijective_1129_ir(
            all_present,
            declared_distinct,
            resp_distinct,
            bijective,
        ) {
            i = run_end;
            continue;
        }

        let needs_reorder = perm.iter().enumerate().any(|(dst, &src)| dst != src);
        if needs_reorder {
            let orig_msgs: Vec<(String, String)> = messages[run_start..run_end].to_vec();
            let orig_tcs: Vec<Vec<ChatToolCall>> = message_tool_calls[run_start..run_end].to_vec();
            let orig_ids: Vec<Option<String>> = message_tool_call_ids[run_start..run_end].to_vec();
            for (dst, &src) in perm.iter().enumerate() {
                messages[run_start + dst] = orig_msgs[src].clone();
                message_tool_calls[run_start + dst] = orig_tcs[src].clone();
                message_tool_call_ids[run_start + dst] = orig_ids[src].clone();
            }
            if let Some(ref mut p_slice) = parts {
                let orig_parts: Vec<String> = p_slice[run_start..run_end].to_vec();
                for (dst, &src) in perm.iter().enumerate() {
                    p_slice[run_start + dst] = orig_parts[src].clone();
                }
            }
            aligned_groups += 1;
        }

        i = run_end;
    }
    aligned_groups
}

/// Parses top-level OpenAI `"tools": [{"type":"function","function":{"name":...}}]` (`#1310`).
fn parse_request_tools(body: &str) -> Result<Vec<OpenAiToolDef>, &'static str> {
    let Some(arr_start) = find_top_level_json_key_value_start(body, "tools") else {
        return Ok(Vec::new());
    };
    let rest = body[arr_start..].trim_start();
    if rest.starts_with("null") {
        return Ok(Vec::new());
    }
    let arr_offset = body.len() - rest.len();
    let arr_slice =
        extract_balanced_json_array(body, arr_offset).ok_or("malformed `tools` array")?;
    let mut cursor = 1usize;
    let mut defs = Vec::new();
    while serving_idx_in_bounds_1129_ir(cursor as u64, arr_slice.len() as u64) {
        let rem = &arr_slice[cursor..];
        let trimmed = rem.trim_start();
        cursor += rem.len() - trimmed.len();
        if !serving_idx_in_bounds_1129_ir(cursor as u64, arr_slice.len() as u64)
            || json_byte_eq_1129_ir(arr_slice.as_bytes()[cursor] as u64, b']' as u64)
        {
            break;
        }
        if json_byte_eq_1129_ir(arr_slice.as_bytes()[cursor] as u64, b'{' as u64) {
            let tool_obj = extract_balanced_json_object(arr_slice, cursor)
                .ok_or("malformed object inside `tools`")?;
            let fn_obj =
                if let Some(fn_start) = find_top_level_json_key_value_start(tool_obj, "function") {
                    let fn_rest = tool_obj[fn_start..].trim_start();
                    let fn_offset = tool_obj.len() - fn_rest.len();
                    extract_balanced_json_object(tool_obj, fn_offset)
                        .ok_or("malformed `function` object inside `tools`")?
                } else {
                    tool_obj
                };
            let name = extract_top_level_json_string(fn_obj, "name")
                .ok_or("missing `function.name` in `tools` entry")?;
            let trimmed_name = name.trim();
            if !serving_len_non_empty_1129_ir(trimmed_name.len() as u64) {
                return Err("empty `function.name` in `tools` entry");
            }
            let description =
                extract_top_level_json_string(fn_obj, "description").unwrap_or_default();
            let parameters_json =
                if let Some(p_start) = find_top_level_json_key_value_start(fn_obj, "parameters") {
                    let p_rest = fn_obj[p_start..].trim_start();
                    if p_rest.starts_with("null") {
                        "{}".to_string()
                    } else {
                        let p_offset = fn_obj.len() - p_rest.len();
                        extract_balanced_json_object(fn_obj, p_offset)
                            .ok_or("malformed `function.parameters` object in `tools`")?
                            .to_string()
                    }
                } else {
                    "{}".to_string()
                };
            defs.push(OpenAiToolDef {
                name: trimmed_name.to_string(),
                description,
                parameters_json,
            });
            cursor += tool_obj.len();
            continue;
        }
        cursor += 1;
    }
    Ok(defs)
}

/// Canonically aligns contiguous `role: "tool"` response runs following parallel assistant
/// `tool_calls` (`len >= 2`) into declaration order (`#930`).
///
/// Exact runtime counterpart of Lean 4 `LeanSonic.Proofs.alignParallelToolGroup`:
/// reorders ONLY when `declared_ids` and response `tool_call_id`s form a non-empty distinct
/// bijection of equal length; otherwise fail-closed (preserves original order verbatim).
pub fn align_parallel_tool_results(
    messages: &mut [(String, String)],
    message_tool_calls: &mut [Vec<ChatToolCall>],
    message_tool_call_ids: &mut [Option<String>],
) -> usize {
    align_parallel_tool_results_with_parts(
        messages,
        message_tool_calls,
        message_tool_call_ids,
        None,
    )
}

/// Extract concatenated prompt from OpenAI Chat Completions `"messages": [{"role":..,"content":..}]`
/// or raw Completions `"prompt": "..."`.
pub fn parse_openai_generation_request(
    body: &str,
    default_model: &str,
) -> Result<GenerationRequest, &'static str> {
    let model = extract_json_string(body, "model").unwrap_or_else(|| default_model.to_string());
    let max_tokens = extract_json_usize(body, "max_completion_tokens")
        .or_else(|| extract_json_usize(body, "max_tokens"))
        .unwrap_or(SERVE_DEFAULT_MAX_NEW_TOKENS);
    let stream = extract_json_bool(body, "stream").unwrap_or(false);
    let enable_thinking = extract_json_bool(body, "enable_thinking");
    let reasoning_effort = if enable_thinking_forces_none_1129_ir(
        enable_thinking.is_some(),
        enable_thinking.unwrap_or(true),
    ) {
        Some("none".to_string())
    } else {
        extract_json_string(body, "reasoning_effort")
    };
    let (include_usage, continuous_usage_stats) =
        if let Some(so_pos) = find_json_key_value_start(body, "stream_options") {
            let so_slice = &body[so_pos..];
            let inc = extract_json_bool(so_slice, "include_usage").unwrap_or(false);
            let cont = extract_json_bool(so_slice, "continuous_usage_stats").unwrap_or(false);
            (stream_include_usage_effective_1129_ir(inc, cont), cont)
        } else {
            (false, false)
        };
    let reasoning_budget_tokens = extract_json_usize(body, "reasoning_budget_tokens");
    let tool_choice = parse_tool_choice_field(body)?;
    let tools = parse_request_tools(body)?;
    let response_format = if let Some(rf_start) = find_json_key_value_start(body, "response_format")
    {
        let rf_rest = body[rf_start..].trim_start();
        let rf_obj_start = body.len() - rf_rest.len();
        let rf_obj = extract_balanced_json_object(body, rf_obj_start)
            .ok_or("malformed object in `response_format`")?;
        Some(
            crate::grammar::parse_response_format_str(rf_obj)
                .map_err(|_| "invalid `response_format` schema")?,
        )
    } else {
        None
    };

    let temperature = extract_validated_top_level_json_f32_1718(
        body,
        "temperature",
        0.0,
        "invalid or non-finite `temperature` in OpenAI JSON request",
    )?;
    let top_p = extract_validated_top_level_json_f32_1718(
        body,
        "top_p",
        1.0,
        "invalid or non-finite `top_p` in OpenAI JSON request",
    )?;
    let _min_p = extract_validated_top_level_json_f32_1718(
        body,
        "min_p",
        0.0,
        "invalid or non-finite `min_p` in OpenAI JSON request",
    )?;
    let seed = extract_json_u64(body, "seed").unwrap_or(42);
    let script_filter = if let Some(raw_sf) = extract_json_string(body, "script_filter") {
        Some(ScriptFilterMode::parse(&raw_sf).map_err(|_| "invalid `script_filter` mode")?)
    } else if extract_json_bool(body, "script_filter") == Some(false) {
        Some(ScriptFilterMode::Off)
    } else {
        None
    };
    let num_loops = extract_json_usize(body, "num_loops").or_else(|| {
        find_json_key_value_start(body, "vllm_xargs")
            .and_then(|pos| extract_json_usize(&body[pos..], "num_loops"))
    });
    // Issue `#1616`: Optional per-request `"cache_salt"` tenant isolation key (`1..=256` bytes,
    // no NUL/control characters; explicit `null` treated as unsalted `None`; non-string rejected).
    let cache_salt = if let Some(cs_pos) = find_json_key_value_start(body, "cache_salt") {
        let rest = body[cs_pos..].trim_start();
        if rest.starts_with("null") {
            None
        } else if rest.starts_with('"') {
            let s = extract_json_string(body, "cache_salt")
                .ok_or("malformed string in `cache_salt`")?;
            validate_cache_salt(&s)?;
            Some(s)
        } else {
            return Err("invalid `cache_salt`: expected string or null");
        }
    } else {
        None
    };

    if let Some(raw_prompt) = extract_json_string(body, "prompt") {
        return Ok(GenerationRequest {
            model,
            prompt: raw_prompt,
            messages: Vec::new(),
            message_tool_calls: Vec::new(),
            message_tool_call_ids: Vec::new(),
            message_reasoning: Vec::new(),
            tools,
            max_tokens,
            stream,
            reasoning_effort,
            include_usage,
            continuous_usage_stats,
            reasoning_budget_tokens,
            tool_choice,
            response_format,
            temperature,
            top_p,
            seed,
            script_filter,
            num_loops,
            cache_salt,
        });
    }

    // Extract structured `(role, content, tool_calls)` objects inside `"messages": [...]` (`#497`, `#802`)
    let msgs_pos = find_json_key_value_start(body, "messages")
        .ok_or("missing `messages` or `prompt` in OpenAI JSON request")?;
    let msgs_slice = &body[msgs_pos..];
    let mut cursor = 0usize;
    let mut parts = Vec::new();
    let mut messages = Vec::new();
    let mut message_tool_calls = Vec::new();
    let mut message_tool_call_ids = Vec::new();
    let mut message_reasoning = Vec::new();
    let mut any_tool_calls = false;
    let mut any_tool_call_ids = false;
    let mut any_reasoning = false;
    while serving_idx_in_bounds_1129_ir(cursor as u64, msgs_slice.len() as u64) {
        let rest = &msgs_slice[cursor..];
        let trimmed = rest.trim_start();
        let ws = rest.len() - trimmed.len();
        cursor += ws;
        if !serving_idx_in_bounds_1129_ir(cursor as u64, msgs_slice.len() as u64) {
            break;
        }
        let b0 = msgs_slice.as_bytes()[cursor];
        if json_byte_eq_1129_ir(b0 as u64, b']' as u64) {
            break;
        }
        if json_byte_eq_1129_ir(b0 as u64, b'{' as u64) {
            if let Some(obj) = extract_balanced_json_object(msgs_slice, cursor) {
                let role = extract_top_level_json_string(obj, "role")
                    .unwrap_or_else(|| "user".to_string());
                let content_opt = extract_top_level_json_string(obj, "content");
                let tool_calls = parse_message_tool_calls(obj)?;
                let tool_call_id = extract_top_level_json_string(obj, "tool_call_id");
                let reasoning_opt = if role.trim().eq_ignore_ascii_case("assistant") {
                    extract_top_level_json_string(obj, "reasoning_content")
                        .or_else(|| extract_top_level_json_string(obj, "reasoning"))
                } else {
                    None
                };
                if msg_has_usable_payload_1129_ir(
                    content_opt.is_some(),
                    !tool_calls.is_empty(),
                    reasoning_opt.is_some(),
                ) {
                    let content = content_opt.unwrap_or_default();
                    let reasoning = reasoning_opt.unwrap_or_default();
                    if serving_len_non_empty_1129_ir(content.len() as u64) {
                        parts.push(content.clone());
                    } else if serving_len_non_empty_1129_ir(tool_calls.len() as u64) {
                        let summary = tool_calls
                            .iter()
                            .map(|tc| format!("{}({})", tc.name, tc.arguments))
                            .collect::<Vec<_>>()
                            .join("\n");
                        parts.push(summary);
                    } else {
                        parts.push(String::new());
                    }
                    if serving_len_non_empty_1129_ir(tool_calls.len() as u64) {
                        any_tool_calls = true;
                    }
                    if tool_call_id.is_some() {
                        any_tool_call_ids = true;
                    }
                    if serving_len_non_empty_1129_ir(reasoning.trim().len() as u64) {
                        any_reasoning = true;
                    }
                    messages.push((role, content));
                    message_tool_calls.push(tool_calls);
                    message_tool_call_ids.push(tool_call_id);
                    message_reasoning.push(reasoning);
                }
                cursor += obj.len();
                continue;
            }
        }
        cursor += 1;
    }

    if !serving_len_non_empty_1129_ir(messages.len() as u64) {
        return Err("no string `content` or `tool_calls` entries found in `messages`");
    }
    if should_run_parallel_tool_align_1129_ir(any_tool_calls, any_tool_call_ids) {
        split_merged_tool_steps_with_parts(
            &mut messages,
            &mut message_tool_calls,
            &mut message_tool_call_ids,
            &mut message_reasoning,
            Some(&mut parts),
        );
        align_parallel_tool_results_with_parts(
            &mut messages,
            &mut message_tool_calls,
            &mut message_tool_call_ids,
            Some(&mut parts),
        );
    }
    if !serving_len_non_empty_1129_ir(u64::from(any_tool_calls)) {
        message_tool_calls.clear();
    }
    if !serving_len_non_empty_1129_ir(u64::from(any_tool_call_ids)) {
        message_tool_call_ids.clear();
    }
    if !serving_len_non_empty_1129_ir(u64::from(any_reasoning)) {
        message_reasoning.clear();
    }

    Ok(GenerationRequest {
        model,
        prompt: parts.join("\n"),
        messages,
        message_tool_calls,
        message_tool_call_ids,
        message_reasoning,
        tools,
        max_tokens,
        stream,
        reasoning_effort,
        include_usage,
        continuous_usage_stats,
        reasoning_budget_tokens,
        tool_choice,
        response_format,
        temperature,
        top_p,
        seed,
        script_filter,
        num_loops,
        cache_salt,
    })
}

pub mod channel_dialects;
pub use channel_dialects::{
    ActiveChannel, InklingChannelDecoder, JsonLiveToolStreamer, QwenChannelDecoder,
};
pub mod cjk_script_tables_1685;
pub mod http_server;
pub mod pipeline;
pub mod prefill_yield;
pub mod salt_admission;
pub mod turn_pipeline;

pub use http_server::*;
pub use pipeline::*;
pub use prefill_yield::*;
pub use salt_admission::*;
pub use turn_pipeline::*;

/// Issue `#1730` (`TensorFold#12837`): Maps `Option<&ToolChoice>` to its Lean 4 SSOT code
/// (`0 = None`, `1 = Auto`, `2 = Required`, `3 = NamedFunction`).
#[inline]
pub fn tool_choice_code_1730(tc: Option<&ToolChoice>) -> u64 {
    match tc {
        Some(ToolChoice::None) => crate::generated_spec::TOOL_CHOICE_NONE_1730_SSOT,
        None | Some(ToolChoice::Auto) => crate::generated_spec::TOOL_CHOICE_AUTO_1730_SSOT,
        Some(ToolChoice::Required) => crate::generated_spec::TOOL_CHOICE_REQUIRED_1730_SSOT,
        Some(ToolChoice::NamedFunction(_)) => crate::generated_spec::TOOL_CHOICE_NAMED_1730_SSOT,
    }
}

/// Issue `#1730` (`TensorFold#12837`): Lean 4 SSOT-governed 5-phase turn arbiter coordinating
/// `tools` x `tool_choice` x `response_format` JSON grammar across all serving backends.
///
/// - When `!req.tools.is_empty()` and `tool_choice` is forced (`Required` / `NamedFunction`),
///   top-level `response_format` JSON grammar is NOT compiled (`phase = Disabled`) and
///   `ToolChoiceEnforcer` unconditionally takes precedence.
/// - When `!req.tools.is_empty()` and `tool_choice` is `Auto`, `phase` starts in `AutoDecide` (`2`):
///   the initial visible allow-bitset unions `grammar.allow_bitset()` with the dialect's
///   `tool_openers` (`<tool_call>`, `[TOOL_CALLS]`, `<|call:`). Emitting a tool opener transitions
///   to `AutoToolActive` (`3`) and suspends `response_format` grammar for the tool call; emitting
///   a JSON starter locks `AutoJsonLocked` (`4`) for strict `response_format` compliance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponseFormatToolArbiter1730 {
    phase: u64,
}

impl ResponseFormatToolArbiter1730 {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            phase: crate::generated_spec::RF_TOOL_PHASE_DISABLED_1730_SSOT,
        }
    }

    #[inline]
    pub const fn strict_json() -> Self {
        Self {
            phase: crate::generated_spec::RF_TOOL_PHASE_STRICT_JSON_1730_SSOT,
        }
    }

    pub fn for_request(req: &GenerationRequest, has_grammar: bool) -> Self {
        let tc_code = tool_choice_code_1730(req.tool_choice.as_ref());
        let phase = crate::generated_low_ir::serving_rf_tool_init_phase_1730_ir(
            has_grammar,
            !req.tools.is_empty(),
            tc_code,
        );
        Self { phase }
    }

    #[inline]
    pub const fn phase(&self) -> u64 {
        self.phase
    }

    #[inline]
    pub const fn grammar_masks_step(&self, in_thinking: bool, tool_forcing_active: bool) -> bool {
        crate::generated_low_ir::serving_grammar_masks_step_1730_ir(
            self.phase,
            in_thinking,
            tool_forcing_active,
        )
    }

    #[inline]
    pub const fn unions_tool_opener(&self, in_thinking: bool, tool_forcing_active: bool) -> bool {
        crate::generated_low_ir::serving_grammar_union_tool_opener_1730_ir(
            self.phase,
            in_thinking,
            tool_forcing_active,
        )
    }

    /// Computes the effective `AllowBitset` when `grammar_masks_step` is `true`, unioning
    /// `tool_openers` on the initial `AutoDecide` visible step (`#1730`).
    pub fn effective_allow_bitset(
        &self,
        cg: &mut crate::grammar::CompiledGrammar,
        in_thinking: bool,
        tool_forcing_active: bool,
        tool_openers: &[u32],
    ) -> Option<crate::grammar::AllowBitset> {
        if !self.grammar_masks_step(in_thinking, tool_forcing_active) {
            return None;
        }
        let mut bs = cg.allow_bitset().clone();
        if self.unions_tool_opener(in_thinking, tool_forcing_active) {
            for &op in tool_openers {
                bs.allow(op as usize);
            }
        }
        Some(bs)
    }

    /// Advances the phase on committed `tok` and either drops `grammar` (if `AutoDecide` chose a
    /// tool opener) or advances `cg.advance_token(tok)` (if in an active visible JSON phase).
    pub fn observe_committed_token(
        &mut self,
        grammar: &mut Option<crate::grammar::CompiledGrammar>,
        tok: u32,
        in_thinking: bool,
        tool_openers: &[u32],
    ) {
        let is_opener = tool_openers.contains(&tok);
        let next_phase = crate::generated_low_ir::serving_rf_tool_next_phase_1730_ir(
            self.phase,
            in_thinking,
            is_opener,
        );
        if self.phase == crate::generated_spec::RF_TOOL_PHASE_AUTO_DECIDE_1730_SSOT
            && next_phase == crate::generated_spec::RF_TOOL_PHASE_AUTO_TOOL_ACTIVE_1730_SSOT
        {
            *grammar = None;
            self.phase = next_phase;
            return;
        }
        self.phase = next_phase;
        if !in_thinking
            && (self.phase == crate::generated_spec::RF_TOOL_PHASE_STRICT_JSON_1730_SSOT
                || self.phase == crate::generated_spec::RF_TOOL_PHASE_AUTO_JSON_LOCKED_1730_SSOT)
        {
            if let Some(ref mut cg) = grammar {
                let _ = cg.advance_token(tok);
            }
        }
    }
}

/// Issue `#1730`: Canonical shared helper compiling `req.response_format` into
/// `(Option<CompiledGrammar>, ResponseFormatToolArbiter1730)` under Lean 4 SSOT
/// `serving_compile_response_format_1730_ir`.
pub fn compile_request_response_format_1730(
    req: &GenerationRequest,
    grammar_vocab: &crate::grammar::SharedGrammarVocab,
    stop_tokens: Vec<u32>,
    max_cache_entries: usize,
) -> (
    Option<crate::grammar::CompiledGrammar>,
    ResponseFormatToolArbiter1730,
) {
    let tc_code = tool_choice_code_1730(req.tool_choice.as_ref());
    let should_compile = crate::generated_low_ir::serving_compile_response_format_1730_ir(
        req.response_format.is_some(),
        !req.tools.is_empty(),
        tc_code,
    );
    let grammar = if should_compile {
        req.response_format.as_ref().and_then(|rf| {
            crate::grammar::CompiledGrammar::from_response_format_shared(
                rf,
                grammar_vocab,
                stop_tokens,
                max_cache_entries,
            )
        })
    } else {
        None
    };
    let arbiter = ResponseFormatToolArbiter1730::for_request(req, grammar.is_some());
    (grammar, arbiter)
}

#[cfg(test)]
mod tests;
