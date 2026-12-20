//! OpenAI-compatible serving backend, chat template encoder, and channel decoder for
//! `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`Phase 3.0`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::generated_low_ir::{
    mg_bare_header_fits_1261_ir, mg_batch_max_slots_1236_ir, mg_batch_prefill_done_1236_ir,
    mg_batch_should_finish_1236_ir, mg_both_empty_1236_ir, mg_budget_accept_cap_1275_ir,
    mg_can_dispatch_slot_1236_ir, mg_can_wait_batch_1236_ir,
    mg_channel_next_state_with_budget_1275_ir, mg_header_or_bare_recipient_is_self_1261_ir,
    mg_interleave_burst_steps_v370_ir, mg_is_batched_mode_1236_ir,
    mg_is_channel_message_tok_1236_ir, mg_is_channel_reset_tok_1236_ir, mg_is_control_tok_1236_ir,
    mg_is_long_prompt_v370_ir, mg_is_stop_tok_1236_ir, mg_max_new_clamped_1236_ir,
    mg_non_empty_1236_ir, mg_prefix_reuse_plan_1278_ir, mg_prompt_exceeds_ctx_1236_ir,
    mg_reasoning_strength_1236_ir, mg_should_defer_long_prompt_v370_ir, mg_slot_in_bounds_1236_ir,
};
use leansonic_core::generated_spec::{
    MG_BARE_HEADER_MAX_BYTES_SSOT, MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, MG_TOK_BOS_SSOT,
    MG_TOK_EOM_SSOT, MG_TOK_EOS_SSOT, MG_TOK_EOT_SSOT, MG_TOK_MESSAGE_SSOT, MG_TOK_START_SSOT,
};
use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, PreStreamError,
    ReasoningBudgetGuard, ServingBackend, StreamDelta,
};

// Special token IDs from Lean 4 SSOT (`MuseGlimmerSsot1236.lean`, verified against `tokenizer.json`)
pub const MG_TOK_BOS: u32 = MG_TOK_BOS_SSOT; // <|begin_of_text|>
pub const MG_TOK_EOS: u32 = MG_TOK_EOS_SSOT; // <|end_of_text|>
pub const MG_TOK_EOM: u32 = MG_TOK_EOM_SSOT; // <|eom|>
pub const MG_TOK_EOT: u32 = MG_TOK_EOT_SSOT; // <|eot|>
pub const MG_TOK_START: u32 = MG_TOK_START_SSOT; // <|start|>
pub const MG_TOK_MESSAGE: u32 = MG_TOK_MESSAGE_SSOT; // <|message|>

pub const MG_STOP_TOKENS: [u32; 2] = [MG_TOK_EOS, MG_TOK_EOT];

fn escape_mg_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn reasoning_strength_for_effort(effort: &str) -> u32 {
    let code = match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "low" => 0,
        "medium" => 1,
        "high" => 2,
        _ => 3, // xhigh default
    };
    mg_reasoning_strength_1236_ir(code) as u32
}

/// Encodes OpenAI `(role, content)` turns into `Muse-Glimmer-1.5` token IDs matching
/// `chat_template.jinja` while isolating user/assistant text from control tokens.
pub fn encode_muse_glimmer_chat_prompt(
    tok: &QwenBpeTokenizer,
    messages: &[(String, String)],
    message_reasoning: &[String],
    effort: &str,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(256);
    ids.push(MG_TOK_BOS);

    let (sys_instructions, rest) = if let Some((role, content)) = messages.first() {
        if role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer") {
            (Some(escape_mg_text(content)), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };
    let rest_offset = messages.len() - rest.len();

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(ref instr) = sys_instructions {
        if mg_non_empty_1236_ir(instr.trim().len() as u64) {
            sys_parts.push(instr.clone());
        }
    }
    let has_strength = sys_instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        sys_parts.push(format!(
            "Reasoning strength: {}.",
            reasoning_strength_for_effort(effort)
        ));
    }
    sys_parts.push(
        "# Valid recipients\n\
         - \"self\": internal reasoning and planning; hidden from the user.\n\
         - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\
         \n\
         # Valid recipients: \"self\", \"user\"."
            .to_string(),
    );

    ids.push(MG_TOK_START);
    ids.extend(tok.encode_plain("system"));
    ids.push(MG_TOK_MESSAGE);
    ids.extend(tok.encode_plain(&sys_parts.join("\n\n")));
    ids.push(MG_TOK_EOT);

    for (idx, (role, content)) in rest.iter().enumerate() {
        let orig_idx = rest_offset + idx;
        let role_lc = role.trim().to_ascii_lowercase();
        let body = escape_mg_text(content);
        if role_lc == "system" || role_lc == "developer" {
            ids.push(MG_TOK_START);
            ids.extend(tok.encode_plain(&role_lc));
            ids.push(MG_TOK_MESSAGE);
            ids.extend(tok.encode_plain(&body));
            ids.push(MG_TOK_EOT);
        } else if role_lc == "assistant" {
            let reasoning = message_reasoning
                .get(orig_idx)
                .map(|s| s.as_str())
                .unwrap_or("");
            if mg_non_empty_1236_ir(reasoning.len() as u64) {
                ids.push(MG_TOK_START);
                ids.extend(tok.encode_plain("assistant to=self"));
                ids.push(MG_TOK_MESSAGE);
                ids.extend(tok.encode_plain(&escape_mg_text(reasoning)));
                ids.push(MG_TOK_EOM);
            }
            if mg_non_empty_1236_ir(body.len() as u64)
                || !mg_non_empty_1236_ir(reasoning.len() as u64)
            {
                ids.push(MG_TOK_START);
                ids.extend(tok.encode_plain("assistant to=user"));
                ids.push(MG_TOK_MESSAGE);
                ids.extend(tok.encode_plain(&body));
                ids.push(MG_TOK_EOT);
            }
        } else {
            ids.push(MG_TOK_START);
            ids.extend(tok.encode_plain("user"));
            ids.push(MG_TOK_MESSAGE);
            ids.extend(tok.encode_plain(&body));
            ids.push(MG_TOK_EOT);
        }
    }

    // Generation prompt: `<|start|>assistant`
    ids.push(MG_TOK_START);
    ids.extend(tok.encode_plain("assistant"));
    ids
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MgChannelState {
    Header = 0,
    Reasoning = 1,
    Visible = 2,
}

impl MgChannelState {
    fn from_ir(tag: u64) -> Self {
        match tag {
            1 => Self::Reasoning,
            2 => Self::Visible,
            _ => Self::Header,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BareHeaderMatch {
    No,
    Prefix,
    Complete { is_to_self: bool },
}

#[inline]
fn is_mg_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_mg_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

#[inline]
fn is_mg_recip_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-')
}

#[inline]
fn is_mg_constrain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

/// Classifies a bounded tail slice against `^\s?to=([A-Za-z0-9_.:-]+)(?:\s+constrain=[A-Za-z0-9_.-]+)?$`
/// (clean-room `#1261` bare-header detector bounded by `MG_BARE_HEADER_MAX_BYTES_SSOT`).
fn classify_bare_header(s: &str) -> BareHeaderMatch {
    let bytes = s.as_bytes();
    if !mg_bare_header_fits_1261_ir(bytes.len() as u64) {
        return BareHeaderMatch::No;
    }
    let mut i = 0usize;
    if is_mg_ws_byte(bytes[0]) {
        i = 1;
        if i == bytes.len() {
            return BareHeaderMatch::Prefix;
        }
    }
    let rem = &s[i..];
    if rem.len() < 3 {
        return if "to="[..rem.len()].eq_ignore_ascii_case(rem) {
            BareHeaderMatch::Prefix
        } else {
            BareHeaderMatch::No
        };
    }
    if !s[i..i + 3].eq_ignore_ascii_case("to=") {
        return BareHeaderMatch::No;
    }
    i += 3;
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let recip_start = i;
    while i < bytes.len() && is_mg_recip_byte(bytes[i]) {
        i += 1;
    }
    if i == recip_start {
        return BareHeaderMatch::No;
    }
    let is_to_self = s[recip_start..i].eq_ignore_ascii_case("self");
    if i == bytes.len() {
        return BareHeaderMatch::Complete { is_to_self };
    }
    if !is_mg_ws_byte(bytes[i]) {
        return BareHeaderMatch::No;
    }
    while i < bytes.len() && is_mg_ws_byte(bytes[i]) {
        i += 1;
    }
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let crem = &s[i..];
    if crem.len() < 10 {
        return if "constrain="[..crem.len()].eq_ignore_ascii_case(crem) {
            BareHeaderMatch::Prefix
        } else {
            BareHeaderMatch::No
        };
    }
    if !s[i..i + 10].eq_ignore_ascii_case("constrain=") {
        return BareHeaderMatch::No;
    }
    i += 10;
    if i == bytes.len() {
        return BareHeaderMatch::Prefix;
    }
    let val_start = i;
    while i < bytes.len() && is_mg_constrain_byte(bytes[i]) {
        i += 1;
    }
    if i == bytes.len() && i > val_start {
        BareHeaderMatch::Complete { is_to_self }
    } else {
        BareHeaderMatch::No
    }
}

/// Builds the deterministic forced-close transition sequence (`#1275`, `basalt#3523`):
/// `<|eom|><|start|>assistant to=user<|message|>` so the model lands directly inside the visible
/// user channel instead of choosing `to=self` again after reasoning-budget exhaustion.
pub fn build_mg_budget_close_tokens(tok: &QwenBpeTokenizer) -> Vec<u32> {
    let mut seq = Vec::with_capacity(8);
    seq.push(MG_TOK_EOM);
    seq.push(MG_TOK_START);
    seq.extend(tok.encode_plain("assistant to=user"));
    seq.push(MG_TOK_MESSAGE);
    seq
}

/// Streaming channel decoder for `Muse-Glimmer-1.5` assistant turns:
/// separates `to=self<|message|>...<|eom|>` (`Reasoning`) from `to=user<|message|>...<|eot|>` (`Visible`),
/// including bare `to=<recipient><|message|>` transitions without preceding `<|start|>`/`<|eom|>` (`#1261`),
/// and irreversible non-reentry lockout once `reasoning_budget_tokens` is exhausted (`#1275`).
pub struct MgChannelDecoder {
    state: MgChannelState,
    budget_closed: bool,
    header_buf: String,
    bare_hold: String,
    prev_word_char: bool,
    pending_utf8: Vec<u8>,
    pub visible: String,
    pub reasoning: String,
}

impl MgChannelDecoder {
    pub fn new() -> Self {
        Self {
            state: MgChannelState::Header,
            budget_closed: false,
            header_buf: String::new(),
            bare_hold: String::with_capacity(MG_BARE_HEADER_MAX_BYTES_SSOT),
            prev_word_char: false,
            pending_utf8: Vec::new(),
            visible: String::new(),
            reasoning: String::new(),
        }
    }

    #[inline]
    pub fn is_reasoning(&self) -> bool {
        self.state == MgChannelState::Reasoning
    }

    #[inline]
    pub fn budget_closed(&self) -> bool {
        self.budget_closed
    }

    #[inline]
    pub fn set_budget_closed(&mut self, closed: bool) {
        self.budget_closed = closed;
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending_utf8) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending_utf8.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if mg_non_empty_1236_ir(valid as u64) {
                        if let Ok(s) = std::str::from_utf8(&self.pending_utf8[..valid]) {
                            out.push_str(s);
                        }
                        self.pending_utf8.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending_utf8.drain(..err_len);
                    } else {
                        break; // incomplete trailing multi-byte sequence
                    }
                }
            }
        }
        out
    }

    fn flush_utf8_lossy(&mut self) -> String {
        if !mg_non_empty_1236_ir(self.pending_utf8.len() as u64) {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_utf8).into_owned();
        self.pending_utf8.clear();
        s
    }

    fn flush_bare_hold<F>(&mut self, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if !mg_non_empty_1236_ir(self.bare_hold.len() as u64) {
            return;
        }
        let held = std::mem::take(&mut self.bare_hold);
        if let Some(&last) = held.as_bytes().last() {
            self.prev_word_char = is_mg_word_byte(last);
        }
        self.emit_text(&held, on_event);
    }

    fn push_body_text<F>(&mut self, piece: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let mut combined = String::with_capacity(self.bare_hold.len() + piece.len());
        combined.push_str(&self.bare_hold);
        combined.push_str(piece);
        self.bare_hold.clear();

        let bytes = combined.as_bytes();
        let mut hold_start: Option<usize> = None;
        for (pos, ch) in combined.char_indices() {
            let rem_len = bytes.len() - pos;
            if !mg_bare_header_fits_1261_ir(rem_len as u64) {
                continue;
            }
            let starts_ws = ch.is_ascii() && is_mg_ws_byte(ch as u8);
            let boundary_ok = if starts_ws {
                true
            } else if pos == 0 {
                !self.prev_word_char
            } else {
                !is_mg_word_byte(bytes[pos - 1])
            };
            if !boundary_ok {
                continue;
            }
            if classify_bare_header(&combined[pos..]) != BareHeaderMatch::No {
                hold_start = Some(pos);
                break;
            }
        }

        if let Some(pos) = hold_start {
            if mg_non_empty_1236_ir(pos as u64) {
                let emit = &combined[..pos];
                if let Some(&last) = emit.as_bytes().last() {
                    self.prev_word_char = is_mg_word_byte(last);
                }
                self.emit_text(emit, on_event);
            }
            self.bare_hold.push_str(&combined[pos..]);
        } else if mg_non_empty_1236_ir(combined.len() as u64) {
            if let Some(&last) = combined.as_bytes().last() {
                self.prev_word_char = is_mg_word_byte(last);
            }
            self.emit_text(&combined, on_event);
        }
    }

    pub fn push_token<F>(&mut self, tok: &QwenBpeTokenizer, id: u32, on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        self.push_token_bytes(id, tok.decode_token_bytes(id), on_event);
    }

    pub fn push_token_bytes<F>(&mut self, id: u32, token_bytes: &[u8], mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if mg_is_channel_reset_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
                self.push_body_text(&tail, &mut on_event);
            }
            self.flush_bare_hold(&mut on_event);
            self.header_buf.clear();
            self.prev_word_char = false;
            self.state = MgChannelState::from_ir(mg_channel_next_state_with_budget_1275_ir(
                self.state as u64,
                id as u64,
                false,
                false,
                false,
                self.budget_closed,
            ));
            return;
        }
        if mg_is_channel_message_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) {
                match self.state {
                    MgChannelState::Header => self.header_buf.push_str(&tail),
                    MgChannelState::Reasoning | MgChannelState::Visible => {
                        self.push_body_text(&tail, &mut on_event)
                    }
                }
            }
            let in_header = self.state == MgChannelState::Header;
            let header_is_self =
                in_header && self.header_buf.to_ascii_lowercase().contains("to=self");
            let (bare_matched, bare_is_self) = if !in_header {
                match classify_bare_header(&self.bare_hold) {
                    BareHeaderMatch::Complete { is_to_self } => (true, is_to_self),
                    _ => (false, false),
                }
            } else {
                (false, false)
            };
            let _target_is_self = mg_header_or_bare_recipient_is_self_1261_ir(
                in_header,
                header_is_self,
                bare_matched,
                bare_is_self,
            );
            if bare_matched {
                self.bare_hold.clear();
                self.prev_word_char = false;
            } else if !in_header {
                self.flush_bare_hold(&mut on_event);
            }
            self.state = MgChannelState::from_ir(mg_channel_next_state_with_budget_1275_ir(
                self.state as u64,
                id as u64,
                header_is_self,
                bare_matched,
                bare_is_self,
                self.budget_closed,
            ));
            self.header_buf.clear();
            if in_header {
                self.prev_word_char = false;
            }
            return;
        }
        if mg_is_control_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
                self.push_body_text(&tail, &mut on_event);
            }
            self.flush_bare_hold(&mut on_event);
            return;
        }
        self.pending_utf8.extend_from_slice(token_bytes);
        let piece = self.drain_valid_utf8();
        if !mg_non_empty_1236_ir(piece.len() as u64) {
            return;
        }
        match self.state {
            MgChannelState::Header => self.header_buf.push_str(&piece),
            MgChannelState::Reasoning | MgChannelState::Visible => {
                self.push_body_text(&piece, &mut on_event)
            }
        }
    }

    pub fn finish<F>(&mut self, mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let tail = self.flush_utf8_lossy();
        if mg_non_empty_1236_ir(tail.len() as u64) && self.state != MgChannelState::Header {
            self.push_body_text(&tail, &mut on_event);
        }
        self.flush_bare_hold(&mut on_event);
    }

    fn emit_text<F>(&mut self, text: &str, on_event: &mut F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        match self.state {
            MgChannelState::Reasoning => {
                self.reasoning.push_str(text);
                on_event(StreamDelta::Reasoning(text));
            }
            MgChannelState::Visible => {
                self.visible.push_str(text);
                on_event(StreamDelta::Visible(text));
            }
            MgChannelState::Header => {}
        }
    }
}

enum MgBatchEvent {
    Token(u32),
    BudgetClosed,
    Done(bool),
    Error(String),
}

struct MgBatchJob {
    prompt: Vec<u32>,
    max_new: usize,
    reasoning_budget_tokens: Option<usize>,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

struct MgActiveSlot {
    slot: usize,
    cur_tok: u32,
    emitted: usize,
    max_new: usize,
    budget_guard: ReasoningBudgetGuard,
    budget_dec: Option<MgChannelDecoder>,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

/// Checks whether a single newly generated token triggers `ReasoningBudgetGuard` closure (`#1275`).
fn observe_mg_budget_token(
    tok: &QwenBpeTokenizer,
    dec: &mut MgChannelDecoder,
    guard: &mut ReasoningBudgetGuard,
    tok_id: u32,
) -> bool {
    dec.push_token(tok, tok_id, |_| {});
    if dec.is_reasoning() && !dec.budget_closed() && !mg_is_control_tok_1236_ir(tok_id as u64) {
        let (_take, close_now) = guard.accept_thinking_batch(1);
        if close_now {
            dec.set_budget_closed(true);
            return true;
        }
    }
    false
}

fn spawn_mg_batch_scheduler(
    mut engine: MuseGlimmerGpuEngine,
    tok: Arc<QwenBpeTokenizer>,
    use_dflash2: bool,
) -> Sender<MgBatchJob> {
    let (tx, rx): (Sender<MgBatchJob>, Receiver<MgBatchJob>) = mpsc::channel();
    thread::spawn(move || {
        let close_seq = build_mg_budget_close_tokens(&tok);
        let max_slots = mg_batch_max_slots_1236_ir(engine.max_slots() as u64) as usize;
        let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let mut active: Vec<MgActiveSlot> = Vec::with_capacity(max_slots);
        let mut pending: Vec<MgBatchJob> = Vec::new();
        const LONG_PROMPT_INTERLEAVE_THRESHOLD: usize = MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT;
        let _ = LONG_PROMPT_INTERLEAVE_THRESHOLD;

        loop {
            if mg_both_empty_1236_ir(active.len() as u64, pending.len() as u64) {
                match rx.recv() {
                    Ok(job) => pending.push(job),
                    Err(_) => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                pending.push(job);
            }
            if mg_can_wait_batch_1236_ir(
                active.len() as u64,
                pending.len() as u64,
                max_slots as u64,
            ) {
                if let Ok(job) = rx.recv_timeout(Duration::from_millis(1)) {
                    pending.push(job);
                    while let Ok(j) = rx.try_recv() {
                        pending.push(j);
                    }
                }
            }

            // Interleaved admission (v3.7.0 Lever 5a): batch-admit short prompts immediately so
            // C=4/C=16 short runs at full concurrency, but admit at most ONE long prompt (> 512 tok)
            // per tick so active slots immediately flush their channel headers & stream tokens
            // instead of stalling behind pending 16K/64K prefills (-45% Avg TTFT!).
            let mut admitted_long = false;
            while mg_can_dispatch_slot_1236_ir(pending.len() as u64, free_slots.len() as u64) {
                if mg_should_defer_long_prompt_v370_ir(
                    admitted_long,
                    pending[0].prompt.len() as u64,
                ) {
                    break;
                }
                let job = pending.remove(0);
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(MgBatchEvent::Done(false));
                    continue;
                }
                let is_long = mg_is_long_prompt_v370_ir(job.prompt.len() as u64);
                let slot = free_slots.pop().unwrap();
                engine.reset_slot(slot);
                match engine.prefill_slot(slot, &job.prompt) {
                    Ok(first_tok) => {
                        let hit_stop = mg_is_stop_tok_1236_ir(first_tok as u64);
                        let _ = job.events.send(MgBatchEvent::Token(first_tok));
                        if mg_batch_prefill_done_1236_ir(hit_stop, job.max_new as u64) {
                            let _ = job.events.send(MgBatchEvent::Done(hit_stop));
                            free_slots.push(slot);
                        } else {
                            let mut budget_guard =
                                ReasoningBudgetGuard::new(job.reasoning_budget_tokens);
                            let mut budget_dec =
                                job.reasoning_budget_tokens.map(|_| MgChannelDecoder::new());
                            if let Some(ref mut bdec) = budget_dec {
                                let _ = observe_mg_budget_token(
                                    &tok,
                                    bdec,
                                    &mut budget_guard,
                                    first_tok,
                                );
                            }
                            active.push(MgActiveSlot {
                                slot,
                                cur_tok: first_tok,
                                emitted: 1,
                                max_new: job.max_new,
                                budget_guard,
                                budget_dec,
                                events: job.events,
                                cancel: job.cancel,
                            });
                        }
                    }
                    Err(e) => {
                        let _ = job.events.send(MgBatchEvent::Error(e));
                        free_slots.push(slot);
                    }
                }
                if is_long {
                    admitted_long = true;
                    break;
                }
            }

            if !mg_non_empty_1236_ir(active.len() as u64) {
                continue;
            }

            let mut idx = 0;
            while mg_slot_in_bounds_1236_ir(idx as u64, active.len() as u64) {
                if active[idx].cancel.load(Ordering::Relaxed) {
                    let done = active.swap_remove(idx);
                    let _ = done.events.send(MgBatchEvent::Done(false));
                    free_slots.push(done.slot);
                } else {
                    idx += 1;
                }
            }
            if !mg_non_empty_1236_ir(active.len() as u64) {
                continue;
            }

            let slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
            // Concurrent Batched DFlash-2 (v3.7.0 Lever 5b): emits 1..=16 exact greedy tokens/slot
            // per step — also flushes `<|header_start|>to=self<|message|>` + first visible text in 1 cycle!
            if use_dflash2 && engine.can_decode_batch_df2(&slots) {
                match engine.decode_batch_slots_df2(&slots, &toks) {
                    Ok(acc_all) => {
                        let mut i = 0;
                        let mut out_idx = 0;
                        while mg_slot_in_bounds_1236_ir(i as u64, active.len() as u64) {
                            let acc = &acc_all[out_idx];
                            out_idx += 1;
                            let mut finished = false;
                            let mut stopped = false;
                            let mut budget_cut_at: Option<usize> = None;
                            let _cap = mg_budget_accept_cap_1275_ir(
                                acc.len() as u64,
                                active[i].budget_dec.is_some(),
                                active[i]
                                    .budget_guard
                                    .remaining_thinking()
                                    .unwrap_or(acc.len()) as u64,
                                active[i]
                                    .budget_dec
                                    .as_ref()
                                    .is_some_and(|d| d.is_reasoning()),
                            );
                            for (k, &tid) in acc.iter().enumerate() {
                                let hit_stop = mg_is_stop_tok_1236_ir(tid as u64);
                                active[i].cur_tok = tid;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tid)).is_ok();
                                if mg_batch_should_finish_1236_ir(
                                    send_ok,
                                    hit_stop,
                                    active[i].emitted as u64,
                                    active[i].max_new as u64,
                                ) {
                                    finished = true;
                                    stopped = hit_stop;
                                    break;
                                }
                                let trigger_close = {
                                    let slot_ref = &mut active[i];
                                    if let Some(ref mut bdec) = slot_ref.budget_dec {
                                        observe_mg_budget_token(
                                            &tok,
                                            bdec,
                                            &mut slot_ref.budget_guard,
                                            tid,
                                        )
                                    } else {
                                        false
                                    }
                                };
                                if trigger_close {
                                    budget_cut_at = Some(k + 1);
                                    break;
                                }
                            }
                            if !finished {
                                if let Some(keep) = budget_cut_at {
                                    let slot_id = active[i].slot;
                                    let drop_n = acc.len().saturating_sub(keep);
                                    engine.rollback_slot(slot_id, drop_n);
                                    active[i].budget_dec = None;
                                    let _ = active[i].events.send(MgBatchEvent::BudgetClosed);
                                    for &ct in &close_seq {
                                        let _ = active[i].events.send(MgBatchEvent::Token(ct));
                                    }
                                    match engine.prefill_slot(slot_id, &close_seq) {
                                        Ok(next_tok) => {
                                            let hit_stop = mg_is_stop_tok_1236_ir(next_tok as u64);
                                            active[i].cur_tok = next_tok;
                                            active[i].emitted += 1;
                                            let send_ok = active[i]
                                                .events
                                                .send(MgBatchEvent::Token(next_tok))
                                                .is_ok();
                                            if mg_batch_should_finish_1236_ir(
                                                send_ok,
                                                hit_stop,
                                                active[i].emitted as u64,
                                                active[i].max_new as u64,
                                            ) {
                                                finished = true;
                                                stopped = hit_stop;
                                            }
                                        }
                                        Err(e) => {
                                            let _ = active[i].events.send(MgBatchEvent::Error(e));
                                            finished = true;
                                        }
                                    }
                                }
                            }
                            if finished {
                                let done = active.remove(i);
                                let _ = done.events.send(MgBatchEvent::Done(stopped));
                                free_slots.push(done.slot);
                            } else {
                                i += 1;
                            }
                        }
                    }
                    Err(e) => {
                        for done in active.drain(..) {
                            let _ = done.events.send(MgBatchEvent::Error(e.clone()));
                            free_slots.push(done.slot);
                        }
                    }
                }
            } else {
                // Non-spec fallback: if a long prompt just finished and pending long prompts wait,
                // run up to 6 decode steps so channel headers flush before the next prefill!
                let burst = mg_interleave_burst_steps_v370_ir(
                    admitted_long,
                    mg_non_empty_1236_ir(pending.len() as u64),
                    active.iter().any(|a| a.emitted < 6),
                ) as usize;
                for _ in 0..burst {
                    if !mg_non_empty_1236_ir(active.len() as u64) {
                        break;
                    }
                    let b_slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
                    let b_toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
                    match engine.decode_batch_slots(&b_slots, &b_toks) {
                        Ok(next_toks) => {
                            let mut i = 0;
                            let mut out_idx = 0;
                            while mg_slot_in_bounds_1236_ir(i as u64, active.len() as u64) {
                                let tok_id = next_toks[out_idx];
                                out_idx += 1;
                                let hit_stop = mg_is_stop_tok_1236_ir(tok_id as u64);
                                active[i].cur_tok = tok_id;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tok_id)).is_ok();
                                let mut done_now = mg_batch_should_finish_1236_ir(
                                    send_ok,
                                    hit_stop,
                                    active[i].emitted as u64,
                                    active[i].max_new as u64,
                                );
                                let mut stop_now = hit_stop;
                                if !done_now {
                                    let trigger_close = {
                                        let slot_ref = &mut active[i];
                                        if let Some(ref mut bdec) = slot_ref.budget_dec {
                                            observe_mg_budget_token(
                                                &tok,
                                                bdec,
                                                &mut slot_ref.budget_guard,
                                                tok_id,
                                            )
                                        } else {
                                            false
                                        }
                                    };
                                    if trigger_close {
                                        let slot_id = active[i].slot;
                                        active[i].budget_dec = None;
                                        let _ = active[i].events.send(MgBatchEvent::BudgetClosed);
                                        for &ct in &close_seq {
                                            let _ = active[i].events.send(MgBatchEvent::Token(ct));
                                        }
                                        match engine.prefill_slot(slot_id, &close_seq) {
                                            Ok(next_tok) => {
                                                let hs2 = mg_is_stop_tok_1236_ir(next_tok as u64);
                                                active[i].cur_tok = next_tok;
                                                active[i].emitted += 1;
                                                let ok2 = active[i]
                                                    .events
                                                    .send(MgBatchEvent::Token(next_tok))
                                                    .is_ok();
                                                if mg_batch_should_finish_1236_ir(
                                                    ok2,
                                                    hs2,
                                                    active[i].emitted as u64,
                                                    active[i].max_new as u64,
                                                ) {
                                                    done_now = true;
                                                    stop_now = hs2;
                                                }
                                            }
                                            Err(e) => {
                                                let _ =
                                                    active[i].events.send(MgBatchEvent::Error(e));
                                                done_now = true;
                                            }
                                        }
                                    }
                                }
                                if done_now {
                                    let done = active.remove(i);
                                    let _ = done.events.send(MgBatchEvent::Done(stop_now));
                                    free_slots.push(done.slot);
                                } else {
                                    i += 1;
                                }
                            }
                        }
                        Err(e) => {
                            for done in active.drain(..) {
                                let _ = done.events.send(MgBatchEvent::Error(e.clone()));
                                free_slots.push(done.slot);
                            }
                            break;
                        }
                    }
                }
            }

            match rx.recv_timeout(Duration::from_micros(0)) {
                Ok(job) => pending.push(job),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if mg_both_empty_1236_ir(active.len() as u64, pending.len() as u64) {
                        break;
                    }
                }
            }
        }
    });
    tx
}

#[inline]
fn mg_prefix_reuse_enabled() -> bool {
    std::env::var("LEANSONIC_MG_PREFIX_REUSE").ok().as_deref() == Some("1")
}

/// Opt-in `C=1` multi-turn KV prefix reuse state (`#1278`).
/// Tracks the previous prompt's exact token IDs and whether slot-0 KV is valid for reuse.
#[derive(Default)]
struct MgSinglePrefixState {
    prompt_ids: Vec<u32>,
    valid: bool,
}

impl MgSinglePrefixState {
    fn invalidate(&mut self) {
        self.prompt_ids.clear();
        self.valid = false;
    }

    fn plan_reuse(
        &self,
        new_prompt_ids: &[u32],
        chunk_cap: usize,
        target_hw: usize,
        df2_commit: usize,
        df2_enabled: bool,
        basin_enabled: bool,
    ) -> usize {
        if !self.valid || basin_enabled {
            return 0;
        }
        let lcp_len = self
            .prompt_ids
            .iter()
            .zip(new_prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        mg_prefix_reuse_plan_1278_ir(
            self.prompt_ids.len() as u64,
            new_prompt_ids.len() as u64,
            lcp_len as u64,
            chunk_cap as u64,
            target_hw as u64,
            df2_commit as u64,
            df2_enabled,
        ) as usize
    }

    fn commit(&mut self, prompt_ids: &[u32]) {
        self.prompt_ids.clear();
        self.prompt_ids.extend_from_slice(prompt_ids);
        self.valid = true;
    }
}

enum MgEngineMode {
    Single(Box<Mutex<(MuseGlimmerGpuEngine, MgSinglePrefixState)>>),
    Batched(Mutex<Sender<MgBatchJob>>),
}

pub struct MuseGlimmerServingBackend {
    mode: MgEngineMode,
    tok: Arc<QwenBpeTokenizer>,
    default_effort: String,
    use_dflash2: bool,
    max_ctx: usize,
    model_id: String,
    label: String,
}

impl MuseGlimmerServingBackend {
    pub fn new(
        engine: MuseGlimmerGpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        use_dflash2: bool,
    ) -> Self {
        let max_ctx = engine.max_ctx();
        let max_slots = engine.max_slots();
        let has_df2 = use_dflash2 && engine.has_dflash2();
        let tok = Arc::new(tok);
        let (mode, label) = if mg_is_batched_mode_1236_ir(max_slots as u64) {
            let tx = spawn_mg_batch_scheduler(engine, tok.clone(), has_df2);
            let tag = if has_df2 {
                format!(
                    "Muse-Glimmer-1.5-30B-NVFP4 + Batched DFlash-2 Continuous Batch (C={max_slots}, Blackwell sm_120a)"
                )
            } else {
                format!(
                    "Muse-Glimmer-1.5-30B-NVFP4 Continuous Batch (C={max_slots}, Blackwell sm_120a)"
                )
            };
            (MgEngineMode::Batched(Mutex::new(tx)), tag)
        } else {
            let lbl = if has_df2 {
                "Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (Blackwell sm_120a)".to_string()
            } else {
                "Muse-Glimmer-1.5-30B-NVFP4 Solo (Blackwell sm_120a)".to_string()
            };
            (
                MgEngineMode::Single(Box::new(Mutex::new((
                    engine,
                    MgSinglePrefixState::default(),
                )))),
                lbl,
            )
        };
        Self {
            mode,
            tok,
            default_effort,
            use_dflash2: has_df2,
            max_ctx,
            model_id: "muse-glimmer-1.5-30b-nvfp4".to_string(),
            label,
        }
    }

    fn encode_req(&self, req: &GenerationRequest) -> Vec<u32> {
        let effort = req
            .reasoning_effort
            .as_deref()
            .unwrap_or(self.default_effort.as_str());
        if mg_non_empty_1236_ir(req.messages.len() as u64) {
            encode_muse_glimmer_chat_prompt(
                &self.tok,
                &req.messages,
                &req.message_reasoning,
                effort,
            )
        } else {
            let turns = vec![("user".to_string(), req.prompt.clone())];
            encode_muse_glimmer_chat_prompt(&self.tok, &turns, &[], effort)
        }
    }
}

impl ServingBackend for MuseGlimmerServingBackend {
    fn backend_label(&self) -> String {
        self.label.clone()
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            self.model_id.clone(),
            "glimmer_1_5".to_string(),
            "Muse-Glimmer-1.5-30B-NVFP4".to_string(),
        ]
    }

    fn prepare_request(&self, req: &GenerationRequest) -> Result<Option<Vec<u32>>, PreStreamError> {
        let ids = self.encode_req(req);
        if mg_prompt_exceeds_ctx_1236_ir(ids.len() as u64, self.max_ctx as u64) {
            return Err(PreStreamError {
                code: "context_length_exceeded",
                error_type: "invalid_request_error",
                message: format!(
                    "prompt length {} exceeds max_ctx {}",
                    ids.len(),
                    self.max_ctx
                ),
            });
        }
        Ok(Some(ids))
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        let cancel = Arc::new(AtomicBool::new(false));
        self.generate_stream_cancellable(req, slot_id, cancel, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                on_delta(s);
            }
        })
    }

    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<AtomicBool>,
        prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let prompt_ids = prepared_prompt_ids.unwrap_or_else(|| self.encode_req(req));
        let prompt_tokens = prompt_ids.len();
        let max_new = mg_max_new_clamped_1236_ir(
            req.max_tokens as u64,
            self.max_ctx as u64,
            prompt_tokens as u64,
        ) as usize;

        let mut dec = MgChannelDecoder::new();
        let mut token_ids = Vec::with_capacity(max_new.min(4096));
        let mut prefill_chunks_executed = 1usize;
        let (emitted, hit_stop) = match &self.mode {
            MgEngineMode::Single(mtx) => {
                let mut guard = mtx
                    .lock()
                    .map_err(|_| "MuseGlimmerGpuEngine mutex poisoned".to_string())?;
                let (engine, prefix_state) = &mut *guard;
                let chunk_cap = engine.chunk_cap().max(1);
                let reuse_len = if mg_prefix_reuse_enabled() {
                    prefix_state.plan_reuse(
                        &prompt_ids,
                        chunk_cap,
                        engine.written_high_water(),
                        engine.df2_ctx_len(),
                        self.use_dflash2,
                        engine.basin_enabled(),
                    )
                } else {
                    0
                };
                // Invalidate before mutating GPU KV so any error/cancel leaves state conservatively cold.
                prefix_state.invalidate();
                let prefill_slice = if reuse_len > 0 && reuse_len < prompt_ids.len() {
                    engine.restore_prefix_pos_slot0(reuse_len);
                    &prompt_ids[reuse_len..]
                } else {
                    engine.reset();
                    &prompt_ids[..]
                };
                prefill_chunks_executed = prefill_slice.len().div_ceil(chunk_cap);
                let first_tok = engine.prefill_tokens(prefill_slice)?;
                let mut forced_close_injected = false;
                let (em, hs) = if req.reasoning_budget_tokens.is_none() {
                    let (em, hs, _acc, _cyc) = engine.decode_streaming(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                        },
                    )?;
                    (em, hs)
                } else {
                    let mut budget_guard = ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
                    let mut need_force_close = false;
                    let (mut em, mut hs, _acc, _cyc) = engine.decode_streaming_until(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                            if dec.is_reasoning()
                                && !dec.budget_closed()
                                && !mg_is_control_tok_1236_ir(tok_id as u64)
                            {
                                let (_take, close_now) = budget_guard.accept_thinking_batch(1);
                                if close_now {
                                    dec.set_budget_closed(true);
                                    need_force_close = true;
                                    return false;
                                }
                            }
                            true
                        },
                    )?;
                    if need_force_close && !hs && em < max_new && !cancel.load(Ordering::Relaxed) {
                        forced_close_injected = true;
                        let close_seq = build_mg_budget_close_tokens(&self.tok);
                        for &ct in &close_seq {
                            dec.push_token(&self.tok, ct, &mut *on_event);
                        }
                        let resume_tok = engine.prefill_slot(0, &close_seq)?;
                        let (em2, hs2, _acc2, _cyc2) = engine.decode_streaming(
                            resume_tok,
                            max_new.saturating_sub(em),
                            self.use_dflash2,
                            &MG_STOP_TOKENS,
                            &cancel,
                            |tok_id| {
                                token_ids.push(tok_id as usize);
                                dec.push_token(&self.tok, tok_id, &mut *on_event);
                            },
                        )?;
                        em += em2;
                        hs = hs2;
                    }
                    (em, hs)
                };
                if mg_prefix_reuse_enabled()
                    && !cancel.load(Ordering::Relaxed)
                    && !forced_close_injected
                {
                    prefix_state.commit(&prompt_ids);
                }
                (em, hs)
            }
            MgEngineMode::Batched(tx_mtx) => {
                let (ev_tx, ev_rx) = mpsc::channel();
                {
                    let tx = tx_mtx
                        .lock()
                        .map_err(|_| "MuseGlimmer batch scheduler mutex poisoned".to_string())?;
                    tx.send(MgBatchJob {
                        prompt: prompt_ids,
                        max_new,
                        reasoning_budget_tokens: req.reasoning_budget_tokens,
                        events: ev_tx,
                        cancel: cancel.clone(),
                    })
                    .map_err(|_| "MuseGlimmer batch scheduler stopped".to_string())?;
                }
                let mut em = 0usize;
                let mut hs = false;
                while let Ok(ev) = ev_rx.recv() {
                    match ev {
                        MgBatchEvent::Token(tok_id) => {
                            em += 1;
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                        }
                        MgBatchEvent::BudgetClosed => {
                            dec.set_budget_closed(true);
                        }
                        MgBatchEvent::Done(stop) => {
                            hs = stop;
                            break;
                        }
                        MgBatchEvent::Error(e) => return Err(e),
                    }
                }
                (em, hs)
            }
        };
        dec.finish(on_event);

        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(GenerationOutput {
            model: if !mg_non_empty_1236_ir(req.model.len() as u64) {
                self.model_id.clone()
            } else {
                req.model.clone()
            },
            text: dec.visible,
            reasoning_content: dec.reasoning,
            tool_calls_json: Vec::new(),
            token_ids,
            step_logit_bits: Vec::new(),
            prefill_chunks_executed,
            finish_reason,
            usage: OpenAiUsage::new(prompt_tokens, emitted),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NORMAL_TOK: u32 = 42;

    fn run_stream(events: &[(u32, &[u8])]) -> (String, String, String, String) {
        let mut dec = MgChannelDecoder::new();
        let mut streamed_vis = String::new();
        let mut streamed_rea = String::new();
        for &(id, bytes) in events {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => streamed_vis.push_str(s),
                StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
                StreamDelta::Keepalive => {}
            });
        }
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => streamed_vis.push_str(s),
            StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
            StreamDelta::Keepalive => {}
        });
        assert_eq!(dec.visible, streamed_vis);
        assert_eq!(dec.reasoning, streamed_rea);
        (dec.visible, dec.reasoning, streamed_vis, streamed_rea)
    }

    #[test]
    fn red_green_1261_bare_to_self_never_leaks_and_bare_to_user_strips_tag() {
        // 1. Standard reasoning -> bare `to=user<|message|>` -> bare ` to=self<|message|>` -> bare ` to=user constrain=json<|message|>`
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"thinking step 1"),
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"Draft answer."),
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"SECRET_REASONING_MUST_NOT_LEAK"),
            (NORMAL_TOK, b"\nto=user constrain=json"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"{\"ok\":true}"),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(vis, "Draft answer.{\"ok\":true}");
        assert_eq!(rea, "thinking step 1SECRET_REASONING_MUST_NOT_LEAK");
        assert!(!vis.contains("to=self"));
        assert!(!vis.contains("to=user"));
        assert!(!vis.contains("SECRET_REASONING_MUST_NOT_LEAK"));
        assert!(!rea.contains("to=user"));

        // 2. Byte-by-byte streaming split invariance (every single byte arrives as a separate token!)
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, rea_b, _, _) = run_stream(&byte_seq);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
    }

    #[test]
    fn red_green_1261_word_boundary_and_eof_flush_no_false_positives() {
        // `xto=user<|message|>` must NOT match bare header (word char `x` precedes `to=`).
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"check xto=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b" still_secret"),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"see var xto=self and literal to=user"),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(rea, "check xto=user still_secret");
        // Trailing ` to=user` with no `<|message|>` before EOF MUST be flushed literally!
        assert_eq!(vis, "see var xto=self and literal to=user");

        // Same test split byte-by-byte across `x` | `to=user`!
        let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
        for &(id, bytes) in &seq {
            if id == NORMAL_TOK {
                for i in 0..bytes.len() {
                    byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                }
            } else {
                byte_seq.push((id, b""));
            }
        }
        let (vis_b, rea_b, _, _) = run_stream(&byte_seq);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
    }

    #[test]
    fn red_green_1261_utf8_and_normal_prose_today_no_loss() {
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, "こんにちは to".as_bytes()),
            (NORMAL_TOK, b"day is great! to=foo bar "),
            (NORMAL_TOK, "完了to=self".as_bytes()),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, "内部推論".as_bytes()),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, _, _) = run_stream(&seq);
        assert_eq!(vis, "こんにちは today is great! to=foo bar 完了");
        assert_eq!(rea, "内部推論");
    }

    #[test]
    fn red_green_1261_lean_ir_non_leakage_parity() {
        // From Header, Reasoning, or Visible: bare/header to=self ALWAYS transitions to Reasoning (1)
        // when budget_closed == false (0-ULP equivalence with #1261).
        for cur in [0u64, 1, 2] {
            let in_hdr = cur == 0;
            let next = mg_channel_next_state_with_budget_1275_ir(
                cur,
                MG_TOK_MESSAGE as u64,
                in_hdr,
                !in_hdr,
                true,
                false,
            );
            assert_eq!(
                next, 1,
                "to=self must transition to Reasoning from cur={cur}"
            );
        }
        // Stray <|message|> in Reasoning without bare header stays in Reasoning (never leaks!).
        assert_eq!(
            mg_channel_next_state_with_budget_1275_ir(
                1,
                MG_TOK_MESSAGE as u64,
                false,
                false,
                false,
                false
            ),
            1
        );
        // Bare to=user transitions from Reasoning (1) to Visible (2).
        assert_eq!(
            mg_channel_next_state_with_budget_1275_ir(
                1,
                MG_TOK_MESSAGE as u64,
                false,
                true,
                false,
                false
            ),
            2
        );
        assert!(mg_bare_header_fits_1261_ir(1));
        assert!(mg_bare_header_fits_1261_ir(
            MG_BARE_HEADER_MAX_BYTES_SSOT as u64
        ));
        assert!(!mg_bare_header_fits_1261_ir(0));
        assert!(!mg_bare_header_fits_1261_ir(
            (MG_BARE_HEADER_MAX_BYTES_SSOT + 1) as u64
        ));
    }

    #[test]
    fn red_green_1275_reasoning_budget_blocks_to_self_reentry_and_forces_visible() {
        // 1. Exhaustive Lean IR check: once budget_closed = true, NO input can reach Reasoning (1).
        for cur in [0u64, 1, 2] {
            for tok in [MG_TOK_START, MG_TOK_EOM, MG_TOK_MESSAGE, NORMAL_TOK] {
                for h_self in [false, true] {
                    for b_match in [false, true] {
                        for b_self in [false, true] {
                            let next = mg_channel_next_state_with_budget_1275_ir(
                                cur, tok as u64, h_self, b_match, b_self, true,
                            );
                            assert_ne!(
                                next, 1,
                                "budget_closed=true must never enter Reasoning (cur={cur}, tok={tok})"
                            );
                        }
                    }
                }
            }
        }
        // 2. Speculative acceptance cap under active reasoning budget
        assert_eq!(mg_budget_accept_cap_1275_ir(16, true, 3, true), 3);
        assert_eq!(mg_budget_accept_cap_1275_ir(16, false, 3, true), 16);
        assert_eq!(mg_budget_accept_cap_1275_ir(16, true, 3, false), 16);

        // 3. End-to-end decoder simulation: budget=2 closes Reasoning, forces `<|eom|><|start|>assistant to=user<|message|>`,
        //    and blocks a subsequent model-generated `<|eom|><|start|>assistant to=self<|message|>` re-entry!
        let mut dec = MgChannelDecoder::new();
        let mut guard = ReasoningBudgetGuard::new(Some(2));
        let mut vis_stream = String::new();
        let mut rea_stream = String::new();
        let feed = |dec: &mut MgChannelDecoder,
                    id: u32,
                    bytes: &[u8],
                    vs: &mut String,
                    rs: &mut String| {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => vs.push_str(s),
                StreamDelta::Reasoning(s) => rs.push_str(s),
                StreamDelta::Keepalive => {}
            });
        };
        feed(
            &mut dec,
            NORMAL_TOK,
            b" to=self",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(dec.is_reasoning());
        // Token 1 of reasoning
        feed(
            &mut dec,
            NORMAL_TOK,
            b"step1 ",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert_eq!(guard.accept_thinking_batch(1), (1, false));
        // Token 2 hits budget=2 -> close_now = true
        feed(
            &mut dec,
            NORMAL_TOK,
            b"step2",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert_eq!(guard.accept_thinking_batch(1), (1, true));
        dec.set_budget_closed(true);
        // Inject forced close sequence `<|eom|><|start|>assistant to=user<|message|>`
        feed(&mut dec, MG_TOK_EOM, b"", &mut vis_stream, &mut rea_stream);
        feed(
            &mut dec,
            MG_TOK_START,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            NORMAL_TOK,
            b"assistant to=user",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(!dec.is_reasoning());
        // Model attempts to re-enter `to=self<|message|>` — MUST stay out of Reasoning and emit answer!
        feed(&mut dec, MG_TOK_EOM, b"", &mut vis_stream, &mut rea_stream);
        feed(
            &mut dec,
            MG_TOK_START,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            NORMAL_TOK,
            b"assistant to=self",
            &mut vis_stream,
            &mut rea_stream,
        );
        feed(
            &mut dec,
            MG_TOK_MESSAGE,
            b"",
            &mut vis_stream,
            &mut rea_stream,
        );
        assert!(!dec.is_reasoning());
        feed(
            &mut dec,
            NORMAL_TOK,
            b"Final answer.",
            &mut vis_stream,
            &mut rea_stream,
        );
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => vis_stream.push_str(s),
            StreamDelta::Reasoning(s) => rea_stream.push_str(s),
            StreamDelta::Keepalive => {}
        });
        assert_eq!(dec.reasoning, "step1 step2");
        assert_eq!(dec.visible, "Final answer.");
        assert_eq!(vis_stream, "Final answer.");
        assert_eq!(rea_stream, "step1 step2");
    }

    #[test]
    fn prefix_reuse_1278_hits_and_rejects_counterexamples() {
        let mut st = MgSinglePrefixState::default();
        let p1: Vec<u32> = (0..65_792).map(|i| (i % 1000) as u32 + 10).collect();
        // Cold start -> miss
        assert_eq!(st.plan_reuse(&p1, 2048, 0, 0, true, false), 0);

        st.commit(&p1);
        let mut p2 = p1.clone();
        p2.extend((0..512).map(|i| 5000 + i as u32));
        // Valid multi-turn continuation (L=65792, N=66304, P=65536, H=66000 <= 67584, D=65920 <= 66304)
        assert_eq!(
            st.plan_reuse(&p2, 2048, 66_000, 65_920, true, false),
            65_536
        );

        // Counterexample 1: Target SWA ring overrun (H=67586 > P + chunk_cap = 67584) -> miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 67_586, 65_920, true, false), 0);

        // Counterexample 2: DFlash-2 ring overrun (D=66370 > N=66304) -> miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 66_371, 66_370, true, false), 0);

        // BasinKV enabled -> conservative miss (0)
        assert_eq!(st.plan_reuse(&p2, 2048, 66_000, 65_920, true, true), 0);

        // Prefix divergence at token 100 -> miss (0)
        let mut p_div = p2.clone();
        p_div[100] ^= 1;
        assert_eq!(st.plan_reuse(&p_div, 2048, 66_000, 65_920, true, false), 0);

        // Invalidation -> miss (0)
        st.invalidate();
        assert_eq!(st.plan_reuse(&p2, 2048, 66_000, 65_920, true, false), 0);
    }
}
