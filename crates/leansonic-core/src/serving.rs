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

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bytecode::VisitProgram;
use crate::engine::MinimalEngine;
use crate::generated_spec::{
    DECODE_ROUNDS_PER_PREFILL_CHUNK, MAX_CONCURRENT_SLOTS, PREFILL_CHUNK_TOKENS,
    SERVE_DEFAULT_MAX_NEW_TOKENS, SERVE_MAX_HTTP_BODY_BYTES, SERVE_MAX_HTTP_STREAMS,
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

const EOS_TOKEN_ID: usize = 31;
const ENGINE_HIDDEN_DIM: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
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
    ContentDelta,
    FinishChunk(FinishReason),
    UsageChunk,
    DoneSentinel,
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
            (SseAutomatonState::StreamingDeltas, SseFrameKind::ContentDelta) => {
                SseAutomatonState::StreamingDeltas
            }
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

    pub fn is_terminated(&self) -> bool {
        self.state == SseAutomatonState::Terminated
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl OpenAiUsage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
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
        if self.emitted >= limit {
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
        if tid < logits.len() {
            logits[tid] = f32::NEG_INFINITY;
        }
    }
}

/// Mask all token IDs EXCEPT `opener_token_ids` to `-inf` (`Issue #447`, `tool_choice: "required"`).
/// Operates directly on vocabulary token IDs (control-token safe: avoids empty-byte text regexes).
pub fn mask_logits_for_tool_choice_required(logits: &mut [f32], opener_token_ids: &[usize]) {
    if opener_token_ids.is_empty() {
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
    if forced_token_id >= logits.len() {
        return;
    }
    for (tid, val) in logits.iter_mut().enumerate() {
        if tid != forced_token_id {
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
        if tid < logits.len() {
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
            think_close_token_id,
            forced_prefix_tokens,
            prefix_cursor: 0,
            required_triggered: false,
            forbid_thinking: false,
            think_open_token_ids: Vec::new(),
        }
    }

    /// Attach the `enable_thinking: false` thinking-opener token-ID suppression guard (`Issue #450`).
    /// When `forbid_thinking == false`, this is a `0-ULP` no-op.
    pub fn with_thinking_guard(
        mut self,
        forbid_thinking: bool,
        think_open_token_ids: Vec<usize>,
    ) -> Self {
        self.forbid_thinking = forbid_thinking;
        if forbid_thinking {
            self.thinking_active = false;
        }
        self.think_open_token_ids = think_open_token_ids;
        self
    }

    /// Apply token-ID-based logit masks (`tool_choice` + optional `enable_thinking: false` guard)
    /// before sampling/argmax for the current generation step.
    pub fn apply_logits_mask(&self, logits: &mut [f32]) {
        if self.forbid_thinking {
            mask_logits_for_thinking_disabled(logits, false, &self.think_open_token_ids);
        }
        match self.choice.as_ref() {
            None | Some(ToolChoice::Auto) => {}
            Some(ToolChoice::None) => {
                mask_logits_for_tool_choice_none(
                    logits,
                    Some(&ToolChoice::None),
                    &self.opener_token_ids,
                );
            }
            Some(ToolChoice::Required) => {
                if !self.thinking_active && !self.required_triggered {
                    mask_logits_for_tool_choice_required(logits, &self.opener_token_ids);
                }
            }
            Some(ToolChoice::NamedFunction(_)) => {
                if !self.thinking_active {
                    if let Some(&forced_tid) = self.forced_prefix_tokens.get(self.prefix_cursor) {
                        mask_logits_for_forced_token(logits, forced_tid);
                    }
                }
            }
        }
    }

    /// Advance enforcer state after `emitted_token_id` is chosen.
    pub fn observe_token(&mut self, emitted_token_id: usize) {
        if self.thinking_active {
            if self.think_close_token_id == Some(emitted_token_id) {
                self.thinking_active = false;
            }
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

    /// Returns `true` once a `Required` opener or full `NamedFunction` prefix has been emitted.
    pub fn is_satisfied(&self) -> bool {
        match self.choice.as_ref() {
            None | Some(ToolChoice::Auto) | Some(ToolChoice::None) => true,
            Some(ToolChoice::Required) => self.required_triggered,
            Some(ToolChoice::NamedFunction(_)) => {
                self.prefix_cursor >= self.forced_prefix_tokens.len()
            }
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
    if !enable_thinking {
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

#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub model: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub stream: bool,
    pub reasoning_effort: Option<String>,
    pub include_usage: bool,
    pub continuous_usage_stats: bool,
    pub reasoning_budget_tokens: Option<usize>,
    pub tool_choice: Option<ToolChoice>,
    pub response_format: Option<crate::grammar::ResponseFormat>,
}

impl GenerationRequest {
    /// Returns `true` when the request explicitly disabled thinking (`enable_thinking: false`
    /// or `reasoning_effort: "none"` / `"0"`), activating the `#450` thinking-opener token-ID guard.
    pub fn thinking_disabled(&self) -> bool {
        self.reasoning_effort
            .as_deref()
            .map(|e| {
                let t = e.trim();
                t.eq_ignore_ascii_case("none") || t == "0" || t == "0.0"
            })
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub model: String,
    pub text: String,
    pub reasoning_content: String,
    pub token_ids: Vec<usize>,
    /// Exact IEEE-754 `f32::to_bits()` hidden-state digest proving `0-ULP` `-p == serve` parity.
    pub step_logit_bits: Vec<u32>,
    pub prefill_chunks_executed: usize,
    pub finish_reason: FinishReason,
    pub usage: OpenAiUsage,
    pub elapsed_ms: f64,
}

/// Pluggable execution backend for `leansonic serve` (`SyntheticServingBackend` for CPU `0-ULP`
/// verification, or Blackwell GPU `Inkling2GpuEngine` / `Qwen38GpuEngine` when `--weights` is given).
pub trait ServingBackend: Send + Sync {
    fn backend_label(&self) -> String;
    fn model_ids(&self) -> Vec<String>;
    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String>;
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
    if lower.contains("qwen") {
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
    let (canonical_model, program) = resolve_program(&req.model);
    let mut engine = MinimalEngine::new_synthetic(program, ENGINE_HIDDEN_DIM, 20261125);

    let prompt_tokens = tokenize_prompt(&req.prompt);
    let max_new = req.max_tokens.clamp(1, 4096);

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

    // Phase B: Auto-regressive Decode Steps (`0-ULP` slot-isolated forward passes)
    let mut generated_ids = Vec::with_capacity(max_new);
    let mut step_logit_bits = Vec::with_capacity(max_new);
    let mut text = String::new();
    let mut finish_reason = FinishReason::Length;

    let mut cur_hidden = last_hidden;
    for step_idx in 0..max_new {
        let (tok_id, logit_bits) = greedy_project_vocab(&cur_hidden);
        step_logit_bits.push(logit_bits);
        if tok_id == EOS_TOKEN_ID {
            finish_reason = FinishReason::Stop;
            break;
        }
        let piece = VOCAB_TABLE[tok_id];
        generated_ids.push(tok_id);
        text.push_str(piece);
        on_token(tok_id, piece);

        if step_idx + 1 < max_new {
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

/// Extract a balanced `{ ... }` JSON object slice starting at `start` (respecting quoted strings).
fn extract_balanced_json_object(s: &str, start: usize) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'{') {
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
    if rest.starts_with('"') {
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
    if rest.starts_with('{') {
        let obj_start = body.len() - rest.len();
        let Some(obj) = extract_balanced_json_object(body, obj_start) else {
            return Err("unterminated object in `tool_choice`");
        };
        let ty = extract_json_string(obj, "type")
            .ok_or("missing `type` in `tool_choice` object (expected \"function\")")?;
        if !ty.trim().eq_ignore_ascii_case("function") {
            return Err("invalid `tool_choice.type` (expected \"function\")");
        }
        let fn_start = find_json_key_value_start(obj, "function")
            .ok_or("missing `function` object in `tool_choice`")?;
        let fn_rest = obj[fn_start..].trim_start();
        let fn_obj_start = obj.len() - fn_rest.len();
        let fn_obj = extract_balanced_json_object(obj, fn_obj_start)
            .ok_or("malformed `tool_choice.function` object")?;
        let name =
            extract_json_string(fn_obj, "name").ok_or("missing `tool_choice.function.name`")?;
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("empty `tool_choice.function.name`");
        }
        return Ok(Some(ToolChoice::NamedFunction(trimmed.to_string())));
    }
    Err("invalid `tool_choice` value (expected string or {\"type\":\"function\",\"function\":{\"name\":\"...\"}})")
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
    let reasoning_effort = match enable_thinking {
        Some(false) => Some("none".to_string()),
        _ => extract_json_string(body, "reasoning_effort"),
    };
    let (include_usage, continuous_usage_stats) =
        if let Some(so_pos) = find_json_key_value_start(body, "stream_options") {
            let so_slice = &body[so_pos..];
            let inc = extract_json_bool(so_slice, "include_usage").unwrap_or(false);
            let cont = extract_json_bool(so_slice, "continuous_usage_stats").unwrap_or(false);
            (inc || cont, cont)
        } else {
            (false, false)
        };
    let reasoning_budget_tokens = extract_json_usize(body, "reasoning_budget_tokens");
    let tool_choice = parse_tool_choice_field(body)?;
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

    if let Some(raw_prompt) = extract_json_string(body, "prompt") {
        return Ok(GenerationRequest {
            model,
            prompt: raw_prompt,
            max_tokens,
            stream,
            reasoning_effort,
            include_usage,
            continuous_usage_stats,
            reasoning_budget_tokens,
            tool_choice,
            response_format,
        });
    }

    // Extract all `"content": "..."` fields inside `"messages": [...]`
    let msgs_pos = find_json_key_value_start(body, "messages")
        .ok_or("missing `messages` or `prompt` in OpenAI JSON request")?;
    let msgs_slice = &body[msgs_pos..];
    let mut cursor = 0usize;
    let mut parts = Vec::new();
    while let Some(rel) = msgs_slice[cursor..].find("\"content\"") {
        let after = cursor + rel + "\"content\"".len();
        let rest = msgs_slice[after..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val_trimmed = after_colon.trim_start();
            let q_idx = msgs_slice.len() - val_trimmed.len();
            if let Some((content, next_pos)) = parse_json_quoted_at(msgs_slice, q_idx) {
                parts.push(content);
                cursor = next_pos;
                continue;
            }
        }
        cursor = after;
    }

    if parts.is_empty() {
        return Err("no string `content` entries found in `messages`");
    }

    Ok(GenerationRequest {
        model,
        prompt: parts.join("\n"),
        max_tokens,
        stream,
        reasoning_effort,
        include_usage,
        continuous_usage_stats,
        reasoning_budget_tokens,
        tool_choice,
        response_format,
    })
}

// ============================================================================
// Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE Server (`leansonic serve`)
// ============================================================================

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_response(stream: &mut TcpStream, status_line: &str, json_body: &str) {
    let header = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        json_body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(10);
const HTTP_MAX_HEADER_BYTES: usize = 16 * 1024;

fn read_bounded_http_line(
    reader: &mut BufReader<impl Read>,
    line: &mut String,
    remaining_budget: &mut usize,
) -> Result<usize, bool> {
    // Returns `Ok(n_bytes)` when within `remaining_budget`, `Ok(0)` on EOF/I/O error,
    // or `Err(true)` if the header budget (`16 KiB`) was exceeded.
    line.clear();
    loop {
        let available = match reader.fill_buf() {
            Ok([]) => return Ok(line.len()),
            Ok(buf) => buf,
            Err(_) => return Ok(0),
        };
        let nl_pos = available.iter().position(|&b| b == b'\n');
        let take_len = nl_pos.map_or(available.len(), |p| p + 1);
        if take_len > *remaining_budget {
            reader.consume(take_len);
            return Err(true);
        }
        *remaining_budget -= take_len;
        line.push_str(&String::from_utf8_lossy(&available[..take_len]));
        let done = nl_pos.is_some();
        reader.consume(take_len);
        if done {
            return Ok(line.len());
        }
    }
}

fn parse_reserve_mib(body: &str) -> Result<usize, &'static str> {
    let key = "\"reserve_mib\"";
    let Some(pos) = body.find(key) else {
        return Err("missing `reserve_mib` integer field");
    };
    let rest = body[pos + key.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':') else {
        return Err("malformed JSON around `reserve_mib`");
    };
    let rest = rest.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return Err("`reserve_mib` must be a non-negative integer");
    }
    digits
        .parse::<usize>()
        .map_err(|_| "`reserve_mib` integer overflow")
}

fn handle_http_connection(
    mut stream: TcpStream,
    leases: &SlotLeaseManager,
    vram_ctrl: &crate::elastic_slot_pool::BPauseController,
    default_model: &str,
    backend: &dyn ServingBackend,
) {
    let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut header_budget = HTTP_MAX_HEADER_BYTES;
    let mut request_line = String::new();
    match read_bounded_http_line(&mut reader, &mut request_line, &mut header_budget) {
        Ok(0) => return,
        Ok(_) => {}
        Err(_) => {
            write_json_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
            );
            return;
        }
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_json_response(
            &mut stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"malformed HTTP request line\"}}",
        );
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    let mut line = String::new();
    loop {
        match read_bounded_http_line(&mut reader, &mut line, &mut header_budget) {
            Ok(0) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {}
            Err(_) => {
                write_json_response(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
                );
                return;
            }
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(len) => content_length = len,
                    Err(_) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            "{\"error\":{\"message\":\"invalid Content-Length header\"}}",
                        );
                        return;
                    }
                }
            }
        }
    }

    if content_length > SERVE_MAX_HTTP_BODY_BYTES {
        write_json_response(
            &mut stream,
            "413 Payload Too Large",
            "{\"error\":{\"message\":\"HTTP payload exceeds SERVE_MAX_HTTP_BODY_BYTES\"}}",
        );
        return;
    }

    if method.eq_ignore_ascii_case("OPTIONS") {
        write_json_response(&mut stream, "204 No Content", "");
        return;
    }

    // Fail-closed loopback guard for privileged `POST /v1/vram` control route BEFORE reading
    // the request body (Issue #421): trusts only TCP `peer_addr()`, never spoofable headers.
    if method == "POST" && path == "/v1/vram" {
        let peer_ip = stream.peer_addr().ok().map(|a| a.ip());
        if !authorize_admin_vram_peer(peer_ip, false) {
            write_json_response(
                &mut stream,
                "403 Forbidden",
                "{\"error\":{\"message\":\"POST /v1/vram is restricted to loopback callers\"}}",
            );
            return;
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_json_response(
            &mut stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"incomplete HTTP request body\"}}",
        );
        return;
    }
    let body = String::from_utf8_lossy(&body_bytes);

    match (method, path) {
        ("GET", "/health") => {
            let active = leases.active_count();
            let backend_lbl = json_escape(&backend.backend_label());
            let payload = format!(
                "{{\"status\":\"ok\",\"engine\":\"LeanSonic\",\"backend\":\"{backend_lbl}\",\"active_slots\":{active},\"max_slots\":{SERVE_MAX_HTTP_STREAMS}}}"
            );
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("GET", "/v1/models") => {
            let created = unix_timestamp_secs();
            let models: Vec<String> = backend
                .model_ids()
                .into_iter()
                .map(|id| {
                    format!(
                        "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{created},\"owned_by\":\"leansonic\"}}",
                        json_escape(&id)
                    )
                })
                .collect();
            let payload = format!("{{\"object\":\"list\",\"data\":[{}]}}", models.join(","));
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let is_chat = path == "/v1/chat/completions";
            let req = match parse_openai_generation_request(&body, default_model) {
                Ok(r) => r,
                Err(msg) => {
                    let err = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                        json_escape(msg)
                    );
                    write_json_response(&mut stream, "400 Bad Request", &err);
                    return;
                }
            };

            let Some(lease) = leases.try_acquire() else {
                write_json_response(
                    &mut stream,
                    "429 Too Many Requests",
                    "{\"error\":{\"message\":\"all 64 Blackwell serving slots are busy\"}}",
                );
                return;
            };

            let created = unix_timestamp_secs();
            let req_id = format!("chatcmpl-leansonic-s{}", lease.slot_id);

            if req.stream {
                // OpenAI SSE (`text/event-stream`) guarded by `SseProtocolGuard`!
                let sse_headers = "HTTP/1.1 200 OK\r\n\
                    Content-Type: text/event-stream; charset=utf-8\r\n\
                    Cache-Control: no-cache\r\n\
                    Access-Control-Allow-Origin: *\r\n\
                    Connection: close\r\n\r\n";
                if stream.write_all(sse_headers.as_bytes()).is_err() {
                    return;
                }

                let mut guard = SseProtocolGuard::new();
                guard
                    .transition(SseFrameKind::RoleHeader)
                    .expect("valid initial SSE role frame");
                let (model_name, _) = resolve_program(&req.model);

                if is_chat {
                    let role_frame = format!(
                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
                    );
                    if stream.write_all(role_frame.as_bytes()).is_err() {
                        return;
                    }
                }
                let _ = stream.flush();

                let mut write_failed = false;
                let prompt_tokens_est = tokenize_prompt(&req.prompt).len();
                let mut streamed_chunks = 0usize;
                let gen_res = backend.generate(&req, lease.slot_id, &mut |piece| {
                    if write_failed || piece.is_empty() {
                        return;
                    }
                    guard
                        .transition(SseFrameKind::ContentDelta)
                        .expect("valid SSE content delta transition");
                    streamed_chunks += 1;
                    let escaped = json_escape(piece);
                    let cont_usage = if req.continuous_usage_stats {
                        let tot = prompt_tokens_est + streamed_chunks;
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{prompt_tokens_est},\"completion_tokens\":{streamed_chunks},\"total_tokens\":{tot}}}"
                        )
                    } else {
                        String::new()
                    };
                    let chunk = if is_chat {
                        format!(
                            "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{escaped}\"}},\"finish_reason\":null}}]{cont_usage}}}\n\n"
                        )
                    } else {
                        format!(
                            "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"text\":\"{escaped}\",\"finish_reason\":null}}]{cont_usage}}}\n\n"
                        )
                    };
                    if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                        write_failed = true;
                    }
                });

                match gen_res {
                    Ok(out) if !write_failed => {
                        guard
                            .transition(SseFrameKind::FinishChunk(out.finish_reason))
                            .expect("valid SSE finish chunk transition");
                        let fin_str = out.finish_reason.as_openai_str();
                        let finish_frame = if is_chat {
                            format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
                                out.model
                            )
                        } else {
                            format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
                                out.model
                            )
                        };
                        let _ = stream.write_all(finish_frame.as_bytes());

                        if req.include_usage {
                            guard
                                .transition(SseFrameKind::UsageChunk)
                                .expect("valid SSE usage chunk transition");
                            let obj = if is_chat {
                                "chat.completion.chunk"
                            } else {
                                "text_completion"
                            };
                            let usage_frame = format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"{obj}\",\"created\":{created},\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                                out.model,
                                out.usage.prompt_tokens,
                                out.usage.completion_tokens,
                                out.usage.total_tokens
                            );
                            let _ = stream.write_all(usage_frame.as_bytes());
                        }

                        guard
                            .transition(SseFrameKind::DoneSentinel)
                            .expect("valid SSE [DONE] sentinel transition");
                        debug_assert!(guard.is_terminated());
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                    }
                    Err(err_msg) if !write_failed => {
                        let err_frame = format!(
                            "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                            json_escape(&err_msg)
                        );
                        let _ = stream.write_all(err_frame.as_bytes());
                        let _ = stream.flush();
                    }
                    _ => {}
                }
            } else {
                let out = match backend.generate(&req, lease.slot_id, &mut |_| {}) {
                    Ok(o) => o,
                    Err(err_msg) => {
                        let status = if err_msg.contains("exceed") || err_msg.contains("empty") {
                            "400 Bad Request"
                        } else {
                            "500 Internal Server Error"
                        };
                        let err = format!(
                            "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}",
                            json_escape(&err_msg)
                        );
                        write_json_response(&mut stream, status, &err);
                        return;
                    }
                };
                let escaped_text = json_escape(&out.text);
                let reasoning_kv = if out.reasoning_content.is_empty() {
                    String::new()
                } else {
                    format!(
                        ",\"reasoning_content\":\"{}\"",
                        json_escape(&out.reasoning_content)
                    )
                };
                let fin_str = out.finish_reason.as_openai_str();
                let resp = if is_chat {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{escaped_text}\"{reasoning_kv}}},\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        out.model,
                        out.usage.prompt_tokens,
                        out.usage.completion_tokens,
                        out.usage.total_tokens
                    )
                } else {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"text\":\"{escaped_text}\",\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        out.model,
                        out.usage.prompt_tokens,
                        out.usage.completion_tokens,
                        out.usage.total_tokens
                    )
                };
                write_json_response(&mut stream, "200 OK", &resp);
            }
        }
        ("GET", "/v1/vram") => {
            let (st, reserved_mib, expert_cache_mib, resize_count) = vram_ctrl.status();
            let state_str = match st {
                crate::elastic_slot_pool::BPauseState::Running => "running",
                crate::elastic_slot_pool::BPauseState::Pausing => "pausing",
                crate::elastic_slot_pool::BPauseState::Resizing => "resizing",
            };
            let payload = format!(
                "{{\"state\":\"{state_str}\",\"reserved_mib\":{reserved_mib},\"expert_cache_mib\":{expert_cache_mib},\"resize_count\":{resize_count}}}"
            );
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("POST", "/v1/vram") => match parse_reserve_mib(&body) {
            Ok(reserve_mib) => match vram_ctrl.request_reserve_mib(reserve_mib) {
                Ok(r) => {
                    let payload = format!(
                        "{{\"status\":\"ok\",\"reserved_mib\":{},\"expert_cache_mib\":{},\"pause_latency_us\":{},\"resize_count\":{}}}",
                        r.reserved_mib, r.expert_cache_mib, r.pause_latency_us, r.resize_count
                    );
                    write_json_response(&mut stream, "200 OK", &payload);
                }
                Err(msg) => {
                    let err = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"vram_floor_exceeded\"}}}}",
                        json_escape(&msg)
                    );
                    write_json_response(&mut stream, "409 Conflict", &err);
                }
            },
            Err(msg) => {
                let err = format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                    json_escape(msg)
                );
                write_json_response(&mut stream, "400 Bad Request", &err);
            }
        },
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                "{\"error\":{\"message\":\"unknown endpoint; supported: GET /health, GET /v1/models, GET/POST /v1/vram, POST /v1/chat/completions, POST /v1/completions\"}}",
            );
        }
    }
}

/// Bind and run the OpenAI-compatible HTTP/SSE server with a custom `ServingBackend` until `shutdown` is set.
pub fn serve_openai_http_with_listener_and_backend(
    listener: TcpListener,
    default_model: String,
    backend: Arc<dyn ServingBackend>,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    let leases = Arc::new(SlotLeaseManager::new());
    let mib = 1024 * 1024;
    let default_pool = crate::elastic_slot_pool::ElasticSlotPool::new(
        16 * 1024 * mib,
        10 * 1024 * mib,
        512 * mib,
        2 * 1024 * mib,
        64 * mib,
        12,
    )
    .expect("default elastic slot pool invariants");
    let vram_ctrl = Arc::new(crate::elastic_slot_pool::BPauseController::new(
        default_pool,
    ));
    for incoming in listener.incoming() {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        if let Ok(stream) = incoming {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let leases_ref = Arc::clone(&leases);
            let vram_ref = Arc::clone(&vram_ctrl);
            let model_ref = default_model.clone();
            let backend_ref = Arc::clone(&backend);
            thread::spawn(move || {
                handle_http_connection(
                    stream,
                    &leases_ref,
                    &vram_ref,
                    &model_ref,
                    backend_ref.as_ref(),
                );
            });
        }
    }
    Ok(())
}

/// Bind and run the OpenAI-compatible HTTP/SSE server until `shutdown` is set.
pub fn serve_openai_http_with_listener(
    listener: TcpListener,
    default_model: String,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    serve_openai_http_with_listener_and_backend(
        listener,
        default_model,
        Arc::new(SyntheticServingBackend),
        shutdown,
    )
}

pub fn serve_openai_http_with_backend(
    host: &str,
    port: u16,
    default_model: &str,
    backend: Arc<dyn ServingBackend>,
) -> std::io::Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("=== LeanSonic OpenAI-Compatible Server Listening on http://{addr} ===");
    println!("  Default Model      : {default_model}");
    println!("  Execution Backend  : {}", backend.backend_label());
    println!(
        "  Max Concurrent Slots: {SERVE_MAX_HTTP_STREAMS} (Lean 4 DisjointSlotStateBands verified)"
    );
    println!("  Prefill Chunk Size : {PREFILL_CHUNK_TOKENS} tokens (0-ULP -p == serve parity)");
    println!("  Endpoints          : GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");
    serve_openai_http_with_listener_and_backend(
        listener,
        default_model.to_string(),
        backend,
        Arc::new(AtomicBool::new(false)),
    )
}

pub fn serve_openai_http(host: &str, port: u16, default_model: &str) -> std::io::Result<()> {
    serve_openai_http_with_backend(host, port, default_model, Arc::new(SyntheticServingBackend))
}

/// Lean-verified (`authorizeAdminVramRoute`, Issue #421) fail-closed authorization check for
/// privileged `POST /v1/vram` control routes. Trusts only TCP `peer_addr().ip().is_loopback()`.
pub(crate) fn authorize_admin_vram_peer(peer_ip: Option<std::net::IpAddr>, has_auth: bool) -> bool {
    peer_ip.is_some_and(|ip| ip.is_loopback()) || has_auth
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equivalent_json_encodings_preserve_the_prompt() {
        for (json, expected) in [
            (
                r#"{"messages":[{"role":"user","content":"𠮷野家🍵"}]}"#,
                "𠮷野家🍵",
            ),
            (
                r#"{"messages":[{"role":"user","content":"\ud842\udfb7\u91ce\u5bb6\ud83c\udf75"}]}"#,
                "𠮷野家🍵",
            ),
            (
                r#"{"prompt":"\ud842\udfb7\u91ce\u5bb6\ud83c\udf75"}"#,
                "𠮷野家🍵",
            ),
            (r#"{"prompt":"\b\f"}"#, "\u{8}\u{c}"),
        ] {
            assert_eq!(
                parse_openai_generation_request(json, "inkling-2-mini")
                    .unwrap()
                    .prompt,
                expected
            );
        }
    }

    #[test]
    fn enable_thinking_false_normalizes_effort_to_none() {
        let req1 = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert_eq!(req1.reasoning_effort.as_deref(), Some("none"));

        let req2 = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#,
            "qwen3.8-flash-next",
        )
        .unwrap();
        assert_eq!(req2.reasoning_effort.as_deref(), Some("none"));

        let req3 = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","enable_thinking":false}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert_eq!(req3.reasoning_effort.as_deref(), Some("none"));
    }

    #[test]
    fn sse_protocol_guard_enforces_lean_automaton_laws() {
        let mut g = SseProtocolGuard::new();
        assert!(g.transition(SseFrameKind::ContentDelta).is_err());
        assert!(g.transition(SseFrameKind::RoleHeader).is_ok());
        assert!(g.transition(SseFrameKind::ContentDelta).is_ok());
        assert!(g
            .transition(SseFrameKind::FinishChunk(FinishReason::Length))
            .is_ok());
        assert!(!g.is_terminated());
        assert!(g.transition(SseFrameKind::DoneSentinel).is_ok());
        assert!(g.is_terminated());
        // Extra frame after [DONE] must be rejected (`sse_frame_after_done_is_rejected`)
        assert!(g.transition(SseFrameKind::ContentDelta).is_err());
    }

    #[test]
    fn reasoning_budget_and_tool_choice_none_invariants() {
        // Issue #348 Track 1: `spec = 0` (batch=1) and `spec = 4` (batch=4) stop at exact budget=5!
        let mut g_solo = ReasoningBudgetGuard::new(Some(5));
        let mut solo_total = 0;
        let mut solo_closed = false;
        while !solo_closed {
            let (take, close) = g_solo.accept_thinking_batch(1);
            solo_total += take;
            solo_closed = close;
        }
        assert_eq!(solo_total, 5);
        assert!(g_solo.is_closed());

        let mut g_spec = ReasoningBudgetGuard::new(Some(5));
        let (t1, c1) = g_spec.accept_thinking_batch(4);
        assert_eq!((t1, c1), (4, false));
        let (t2, c2) = g_spec.accept_thinking_batch(4);
        assert_eq!((t2, c2), (1, true));
        assert_eq!(g_spec.emitted_thinking_tokens(), solo_total);

        // Issue #348 Track 2: `tool_choice: "none"` parses cleanly & masks opener logits to -inf
        let req = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"call tool?"}],"tool_choice":"none","reasoning_budget_tokens":64}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert_eq!(req.tool_choice, Some(ToolChoice::None));
        assert_eq!(req.reasoning_budget_tokens, Some(64));

        let mut logits = [1.0_f32, 9.5, 2.0, 8.0];
        mask_logits_for_tool_choice_none(&mut logits, req.tool_choice.as_ref(), &[1, 3]);
        assert!(logits[1].is_infinite() && logits[1].is_sign_negative());
        assert!(logits[3].is_infinite() && logits[3].is_sign_negative());
        assert_eq!(logits[2], 2.0);
    }

    #[test]
    fn tool_choice_required_and_named_function_strict_parse_and_token_id_masking() {
        // 1. String `tool_choice: "required"` parses and masks all non-opener token IDs to -inf
        let req_req = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"get weather"}],"tool_choice":"required"}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert_eq!(req_req.tool_choice, Some(ToolChoice::Required));

        // Control-token safe: opener ID 200_005 (e.g. <|content_invoke_tool_json|>) has empty bytes
        // in text decoding, yet token-ID masking enforces it cleanly without regexes (basalt#1210).
        let mut enforcer = ToolChoiceEnforcer::new(
            req_req.tool_choice.clone(),
            vec![5, 7],
            true,
            Some(2), // think_close
            vec![],
        );
        // While thinking is active, non-opener tokens are NOT masked (reasoning preserved).
        let mut logits_think = [3.0_f32, 4.0, 9.0, 1.0, 2.0, 0.5, 0.1, 0.2];
        enforcer.apply_logits_mask(&mut logits_think);
        assert_eq!(logits_think[2], 9.0);
        assert!(!enforcer.is_satisfied());
        enforcer.observe_token(2); // </think> emitted

        // Immediately after thinking closes, every token except {5, 7} MUST be -inf!
        let mut logits_entry = [10.0_f32, 8.0, 7.0, 6.0, 5.0, 1.2, 4.0, 2.5];
        enforcer.apply_logits_mask(&mut logits_entry);
        for (tid, &v) in logits_entry.iter().enumerate() {
            if tid == 5 || tid == 7 {
                assert!(v.is_finite(), "opener {tid} must remain finite");
            } else {
                assert!(
                    v.is_infinite() && v.is_sign_negative(),
                    "non-opener {tid} must be -inf, got {v}"
                );
            }
        }
        let argmax = logits_entry
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(argmax, 7);
        enforcer.observe_token(7);
        assert!(enforcer.is_satisfied());

        // 2. Object `tool_choice: {"type":"function","function":{"name":"read_file"}}`
        let req_named = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"open Cargo.toml"}],"tool_choice":{"type":"function","function":{"name":"read_file"}}}"#,
            "qwen3.8-flash-next",
        )
        .unwrap();
        assert_eq!(
            req_named.tool_choice,
            Some(ToolChoice::NamedFunction("read_file".to_string()))
        );

        // Forced Prefix Decoding: opener=4, name tokens=[1, 3] with enable_thinking=false
        let mut named_enf = ToolChoiceEnforcer::new(
            req_named.tool_choice.clone(),
            vec![4],
            false,
            None,
            vec![4, 1, 3],
        );
        for expected_tid in [4usize, 1, 3] {
            let mut l = [5.0_f32; 8];
            l[expected_tid] = -0.25; // even if lowest raw logit, forced prefix MUST win
            named_enf.apply_logits_mask(&mut l);
            let picked = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(picked, expected_tid);
            named_enf.observe_token(picked);
        }
        assert!(named_enf.is_satisfied());
        // After prefix completes, logits are completely untouched (free argument generation)
        let mut l_free = [1.0_f32, 2.0, 3.0, 4.0];
        let orig = l_free;
        named_enf.apply_logits_mask(&mut l_free);
        assert_eq!(l_free, orig);

        // 3. `Auto` and `None` (absent) are 0-ULP bit-identical no-ops
        let mut l_auto = [1.25_f32, -0.5, 3.75, 0.0];
        let bits_before: Vec<u32> = l_auto.iter().map(|x| x.to_bits()).collect();
        let auto_enf =
            ToolChoiceEnforcer::new(Some(ToolChoice::Auto), vec![1], false, None, vec![]);
        auto_enf.apply_logits_mask(&mut l_auto);
        let bits_after: Vec<u32> = l_auto.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits_before, bits_after);

        // 4. Strict validation rejects invalid strings or malformed function objects
        assert!(parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"bogus"}"#,
            "inkling-2-mini"
        )
        .is_err());
        assert!(parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":""}}}"#,
            "inkling-2-mini"
        )
        .is_err());
        assert!(parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":{"type":"unknown","function":{"name":"foo"}}}"#,
            "inkling-2-mini"
        )
        .is_err());
    }

    #[test]
    fn multiturn_chat_template_prefix_byte_invariance_inkling2_and_qwen38() {
        let turns = [
            ChatTurn {
                role: "user",
                content: "List files in crates/leansonic-core/src",
            },
            ChatTurn {
                role: "assistant",
                content: "Calling list_dir on crates/leansonic-core/src.",
            },
            ChatTurn {
                role: "tool",
                content: r#"{"files":["serving.rs","inkling2_gpu.rs"]}"#,
            },
            ChatTurn {
                role: "user",
                content: "Now summarize serving.rs.",
            },
        ];
        let tools_spec = r#"[{"type":"function","function":{"name":"list_dir"}}]"#;

        for enable_thinking in [false, true] {
            for tools_json in [None, Some(tools_spec)] {
                // Inkling-2-Mini: render(turns[..k]) is a strict byte prefix of render(turns[..k+1])
                let mut prev_ink =
                    render_inkling2_multiturn_bytes(&turns[..1], enable_thinking, tools_json);
                for k in 2..=turns.len() {
                    let cur =
                        render_inkling2_multiturn_bytes(&turns[..k], enable_thinking, tools_json);
                    assert!(
                        cur.len() > prev_ink.len() && cur.starts_with(&prev_ink),
                        "Inkling-2-Mini prefix byte invariance violated at turn k={k} (thinking={enable_thinking}, tools={})",
                        tools_json.is_some()
                    );
                    prev_ink = cur;
                }

                // Qwen3.8-Flash-Next: render(turns[..k]) is a strict byte prefix of render(turns[..k+1])
                let mut prev_q38 =
                    render_qwen38_multiturn_bytes(&turns[..1], enable_thinking, tools_json);
                for k in 2..=turns.len() {
                    let cur =
                        render_qwen38_multiturn_bytes(&turns[..k], enable_thinking, tools_json);
                    assert!(
                        cur.len() > prev_q38.len() && cur.starts_with(&prev_q38),
                        "Qwen3.8 prefix byte invariance violated at turn k={k} (thinking={enable_thinking}, tools={})",
                        tools_json.is_some()
                    );
                    prev_q38 = cur;
                }
            }
        }

        // Negative guard (TensorFold#6179): stripping `tools` between turns MUST break prefix invariance
        let with_tools = render_qwen38_multiturn_bytes(&turns[..1], true, Some(tools_spec));
        let stripped_tools = render_qwen38_multiturn_bytes(&turns[..2], true, None);
        assert!(
            !stripped_tools.starts_with(&with_tools),
            "stripping tools mid-conversation breaks prefix invariance and invalidates StickySlotTable"
        );
    }

    #[test]
    fn enable_thinking_false_suppresses_think_open_tokens_even_with_tools() {
        // Issue #450 (tessera#1774): `enable_thinking: false` + `tools` must mask
        // `<|content_thinking|>` (Inkling-2-Mini) and `<think>` (Qwen3.8) to `-inf`
        // across all `tool_choice` modes without contradicting tool-call openers.
        let req_off = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"check status"}],"enable_thinking":false,"tools":[{"type":"function","function":{"name":"ping"}}],"tool_choice":"auto"}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert!(req_off.thinking_disabled());

        const THINK_OPEN: usize = 3; // stands for TOK_CONTENT_THINKING / QWEN_TOK_THINK_OPEN
        const TOOL_OPEN: usize = 5;

        for tc in [
            None,
            Some(ToolChoice::Auto),
            Some(ToolChoice::None),
            Some(ToolChoice::Required),
            Some(ToolChoice::NamedFunction("ping".to_string())),
        ] {
            let enf = ToolChoiceEnforcer::new(
                tc.clone(),
                vec![TOOL_OPEN],
                false,
                None,
                vec![TOOL_OPEN, 6],
            )
            .with_thinking_guard(true, vec![THINK_OPEN]);

            let mut logits = [1.0_f32, 2.0, 3.0, 99.0, 4.0, 5.0, 1.5, 0.5];
            enf.apply_logits_mask(&mut logits);
            assert!(
                logits[THINK_OPEN].is_infinite() && logits[THINK_OPEN].is_sign_negative(),
                "think_open must be -inf under enable_thinking=false for tool_choice={tc:?}"
            );
            let argmax = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_ne!(argmax, THINK_OPEN);
            if matches!(
                tc,
                Some(ToolChoice::Required) | Some(ToolChoice::NamedFunction(_))
            ) {
                assert_eq!(argmax, TOOL_OPEN);
            }
        }

        // `enable_thinking: true` (default) MUST be a 0-ULP bit-identical no-op!
        let req_on = parse_openai_generation_request(
            r#"{"messages":[{"role":"user","content":"check status"}],"enable_thinking":true}"#,
            "inkling-2-mini",
        )
        .unwrap();
        assert!(!req_on.thinking_disabled());
        let mut logits_on = [1.0_f32, 2.0, 3.0, 99.0, 4.0];
        let bits_before: Vec<u32> = logits_on.iter().map(|x| x.to_bits()).collect();
        mask_logits_for_thinking_disabled(&mut logits_on, true, &[THINK_OPEN]);
        let bits_after: Vec<u32> = logits_on.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits_before, bits_after);
    }

    #[test]
    fn single_prompt_minus_p_and_openai_serve_http_sse_are_0ulp_identical() {
        let prompt_text = "Explain Looped MoE on Blackwell sm_120";
        let solo_out = run_single_prompt(
            &GenerationRequest {
                model: "inkling-2-mini".to_string(),
                prompt: prompt_text.to_string(),
                max_tokens: 6,
                stream: false,
                reasoning_effort: None,
                include_usage: false,
                continuous_usage_stats: false,
                reasoning_budget_tokens: None,
                tool_choice: None,
                response_format: None,
            },
            |_, _| {},
        );
        assert_eq!(solo_out.token_ids.len(), 6);
        assert_eq!(
            solo_out.usage.total_tokens,
            solo_out.usage.prompt_tokens + solo_out.usage.completion_tokens
        );

        // Also verify Slot 37 produces bit-identical (`0-ULP`) logits & tokens to `-p` Slot 0!
        let slot37_out = execute_generation_on_slot(
            &GenerationRequest {
                model: "inkling-2-mini".to_string(),
                prompt: prompt_text.to_string(),
                max_tokens: 6,
                stream: false,
                reasoning_effort: None,
                include_usage: false,
                continuous_usage_stats: false,
                reasoning_budget_tokens: None,
                tool_choice: None,
                response_format: None,
            },
            37,
            |_, _| {},
        );
        assert_eq!(solo_out.text, slot37_out.text);
        assert_eq!(solo_out.step_logit_bits, slot37_out.step_logit_bits);

        // Spin up live ephemeral HTTP server on `127.0.0.1:0` and test real HTTP + SSE!
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let server_handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener(listener, "inkling-2-mini".into(), shutdown_bg);
        });

        // 1. Non-streaming `POST /v1/chat/completions`
        let json_body = format!(
            "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":\"{prompt_text}\"}}],\"max_tokens\":6,\"stream\":false}}"
        );
        let raw_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{json_body}",
            json_body.len()
        );
        let mut client = TcpStream::connect(("127.0.0.1", port)).unwrap();
        client.write_all(raw_req.as_bytes()).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        let (_, resp_body) = resp.split_once("\r\n\r\n").unwrap();
        let content = extract_json_string(resp_body, "content").unwrap();
        assert_eq!(
            content, solo_out.text,
            "`-p` and `serve` output text must match!"
        );

        // 2. Streaming SSE `POST /v1/chat/completions` (`"stream": true`)
        let sse_body = format!(
            "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":\"{prompt_text}\"}}],\"max_tokens\":6,\"stream\":true}}"
        );
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{sse_body}",
            sse_body.len()
        );
        let mut sse_client = TcpStream::connect(("127.0.0.1", port)).unwrap();
        sse_client.write_all(sse_req.as_bytes()).unwrap();
        let mut sse_resp = String::new();
        sse_client.read_to_string(&mut sse_resp).unwrap();
        assert!(sse_resp.contains("Content-Type: text/event-stream"));
        assert!(sse_resp.contains("\"finish_reason\":\"length\""));
        assert!(sse_resp.ends_with("data: [DONE]\n\n"));

        // 2b. Streaming SSE with `stream_options: {"include_usage": true, "continuous_usage_stats": true}` (#352)
        let sse_usage_body = format!(
            "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":\"{prompt_text}\"}}],\"max_tokens\":6,\"stream\":true,\"stream_options\":{{\"include_usage\":true,\"continuous_usage_stats\":true}}}}"
        );
        let sse_usage_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{sse_usage_body}",
            sse_usage_body.len()
        );
        let mut sse_u_client = TcpStream::connect(("127.0.0.1", port)).unwrap();
        sse_u_client.write_all(sse_usage_req.as_bytes()).unwrap();
        let mut sse_u_resp = String::new();
        sse_u_client.read_to_string(&mut sse_u_resp).unwrap();
        assert!(sse_u_resp.contains("\"choices\":[],\"usage\":{"));
        assert!(sse_u_resp.contains(&format!(
            "\"completion_tokens\":{}",
            solo_out.usage.completion_tokens
        )));
        assert!(sse_u_resp.ends_with("data: [DONE]\n\n"));

        // Reconstruct streamed SSE `content` deltas and assert exact match with `-p`!
        let mut streamed_text = String::new();
        for line in sse_resp.lines() {
            if let Some(json_line) = line.strip_prefix("data: ") {
                if json_line != "[DONE]" {
                    if let Some(piece) = extract_json_string(json_line, "content") {
                        streamed_text.push_str(&piece);
                    }
                }
            }
        }
        assert_eq!(streamed_text, solo_out.text);

        // 3. Malformed `Content-Length` must return `400 Bad Request` (Issue #15)
        {
            let bad_cl_req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: not-a-number\r\n\r\n{{}}"
            );
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(bad_cl_req.as_bytes()).unwrap();
            let mut r = String::new();
            c.read_to_string(&mut r).unwrap();
            assert!(r.starts_with("HTTP/1.1 400 Bad Request"), "got: {r}");
        }

        // 4. Cooperative VRAM resize endpoint `GET/POST /v1/vram` (Issue #391)
        {
            let body = r#"{"reserve_mib": 1024}"#;
            let req = format!(
                "POST /v1/vram HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c.write_all(req.as_bytes()).unwrap();
            let mut r = String::new();
            c.read_to_string(&mut r).unwrap();
            assert!(r.starts_with("HTTP/1.1 200 OK"), "got: {r}");
            assert!(r.contains("\"reserved_mib\":1024"), "got: {r}");

            // Exceeding V_min floor returns 409 Conflict cleanly (no OOM)
            let oob_body = r#"{"reserve_mib": 12000}"#;
            let oob_req = format!(
                "POST /v1/vram HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n{oob_body}",
                oob_body.len()
            );
            let mut c2 = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c2.write_all(oob_req.as_bytes()).unwrap();
            let mut r2 = String::new();
            c2.read_to_string(&mut r2).unwrap();
            assert!(r2.starts_with("HTTP/1.1 409 Conflict"), "got: {r2}");

            // Release reservation back to 0 MiB
            let rel_body = r#"{"reserve_mib": 0}"#;
            let rel_req = format!(
                "POST /v1/vram HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n{rel_body}",
                rel_body.len()
            );
            let mut c3 = TcpStream::connect(("127.0.0.1", port)).unwrap();
            c3.write_all(rel_req.as_bytes()).unwrap();
            let mut r3 = String::new();
            c3.read_to_string(&mut r3).unwrap();
            assert!(r3.starts_with("HTTP/1.1 200 OK"), "got: {r3}");
            assert!(r3.contains("\"reserved_mib\":0"), "got: {r3}");
        }

        // 4. Oversized headers (`> 16 KiB`) must return `431 Request Header Fields Too Large` (Issue #15)
        {
            let huge_val = "x".repeat(17 * 1024);
            let big_hdr_req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Junk: {huge_val}\r\n\r\n"
            );
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let _ = c.write_all(big_hdr_req.as_bytes());
            let mut r = String::new();
            c.read_to_string(&mut r).unwrap();
            assert!(
                r.starts_with("HTTP/1.1 431 Request Header Fields Too Large"),
                "got: {r}"
            );
        }

        // Shut down ephemeral test server cleanly
        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(("127.0.0.1", port));
        let _ = server_handle.join();
    }

    #[test]
    fn post_v1_vram_loopback_guard_is_fail_closed() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
        // Loopback IPv4 & IPv6 are allowed without extra auth
        assert!(authorize_admin_vram_peer(
            Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            false
        ));
        assert!(authorize_admin_vram_peer(
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST)),
            false
        ));
        // Non-loopback LAN/WAN IPv4 & IPv6 are denied when unauthenticated
        assert!(!authorize_admin_vram_peer(
            Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))),
            false
        ));
        assert!(!authorize_admin_vram_peer(
            Some(IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1))),
            false
        ));
        // Missing peer_addr fails closed
        assert!(!authorize_admin_vram_peer(None, false));
        // Explicit authentication allows remote caller
        assert!(authorize_admin_vram_peer(
            Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5))),
            true
        ));
    }
}
