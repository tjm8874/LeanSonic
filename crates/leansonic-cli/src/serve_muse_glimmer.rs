//! OpenAI-compatible serving backend, chat template encoder, and channel decoder for
//! `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`Phase 3.0`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::generated_low_ir::{
    mg_batch_max_slots_1236_ir, mg_batch_prefill_done_1236_ir, mg_batch_should_finish_1236_ir,
    mg_both_empty_1236_ir, mg_can_dispatch_slot_1236_ir, mg_can_wait_batch_1236_ir,
    mg_channel_next_state_1236_ir, mg_interleave_burst_steps_v370_ir, mg_is_batched_mode_1236_ir,
    mg_is_channel_message_tok_1236_ir, mg_is_channel_reset_tok_1236_ir, mg_is_control_tok_1236_ir,
    mg_is_long_prompt_v370_ir, mg_is_stop_tok_1236_ir, mg_max_new_clamped_1236_ir,
    mg_non_empty_1236_ir, mg_prompt_exceeds_ctx_1236_ir, mg_reasoning_strength_1236_ir,
    mg_should_defer_long_prompt_v370_ir, mg_slot_in_bounds_1236_ir,
};
use leansonic_core::generated_spec::{
    MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, MG_TOK_BOS_SSOT, MG_TOK_EOM_SSOT, MG_TOK_EOS_SSOT,
    MG_TOK_EOT_SSOT, MG_TOK_MESSAGE_SSOT, MG_TOK_START_SSOT,
};
use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, PreStreamError, ServingBackend,
    StreamDelta,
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

/// Streaming channel decoder for `Muse-Glimmer-1.5` assistant turns:
/// separates `to=self<|message|>...<|eom|>` (`Reasoning`) from `to=user<|message|>...<|eot|>` (`Visible`).
pub struct MgChannelDecoder {
    state: MgChannelState,
    header_buf: String,
    pending_utf8: Vec<u8>,
    pub visible: String,
    pub reasoning: String,
}

impl MgChannelDecoder {
    pub fn new() -> Self {
        Self {
            state: MgChannelState::Header,
            header_buf: String::new(),
            pending_utf8: Vec::new(),
            visible: String::new(),
            reasoning: String::new(),
        }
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

    pub fn push_token<F>(&mut self, tok: &QwenBpeTokenizer, id: u32, mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        if mg_is_channel_reset_tok_1236_ir(id as u64) {
            let tail = self.flush_utf8_lossy();
            if mg_non_empty_1236_ir(tail.len() as u64) {
                self.emit_text(&tail, &mut on_event);
            }
            self.header_buf.clear();
            self.state = MgChannelState::from_ir(mg_channel_next_state_1236_ir(
                self.state as u64,
                id as u64,
                false,
            ));
            return;
        }
        if mg_is_channel_message_tok_1236_ir(id as u64) {
            let hdr = self.header_buf.to_ascii_lowercase();
            self.state = MgChannelState::from_ir(mg_channel_next_state_1236_ir(
                self.state as u64,
                id as u64,
                hdr.contains("to=self"),
            ));
            self.header_buf.clear();
            let _ = self.flush_utf8_lossy();
            return;
        }
        if mg_is_control_tok_1236_ir(id as u64) {
            return;
        }
        self.pending_utf8
            .extend_from_slice(tok.decode_token_bytes(id));
        let piece = self.drain_valid_utf8();
        if !mg_non_empty_1236_ir(piece.len() as u64) {
            return;
        }
        match self.state {
            MgChannelState::Header => self.header_buf.push_str(&piece),
            MgChannelState::Reasoning | MgChannelState::Visible => {
                self.emit_text(&piece, &mut on_event)
            }
        }
    }

    pub fn finish<F>(&mut self, mut on_event: F)
    where
        F: FnMut(StreamDelta<'_>),
    {
        let tail = self.flush_utf8_lossy();
        if mg_non_empty_1236_ir(tail.len() as u64) {
            self.emit_text(&tail, &mut on_event);
        }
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
    Done(bool),
    Error(String),
}

struct MgBatchJob {
    prompt: Vec<u32>,
    max_new: usize,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

struct MgActiveSlot {
    slot: usize,
    cur_tok: u32,
    emitted: usize,
    max_new: usize,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

fn spawn_mg_batch_scheduler(
    mut engine: MuseGlimmerGpuEngine,
    use_dflash2: bool,
) -> Sender<MgBatchJob> {
    let (tx, rx): (Sender<MgBatchJob>, Receiver<MgBatchJob>) = mpsc::channel();
    thread::spawn(move || {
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
                            active.push(MgActiveSlot {
                                slot,
                                cur_tok: first_tok,
                                emitted: 1,
                                max_new: job.max_new,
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
                            for &tok in acc {
                                let hit_stop = mg_is_stop_tok_1236_ir(tok as u64);
                                active[i].cur_tok = tok;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tok)).is_ok();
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
                                let tok = next_toks[out_idx];
                                out_idx += 1;
                                let hit_stop = mg_is_stop_tok_1236_ir(tok as u64);
                                active[i].cur_tok = tok;
                                active[i].emitted += 1;
                                let send_ok =
                                    active[i].events.send(MgBatchEvent::Token(tok)).is_ok();
                                if mg_batch_should_finish_1236_ir(
                                    send_ok,
                                    hit_stop,
                                    active[i].emitted as u64,
                                    active[i].max_new as u64,
                                ) {
                                    let done = active.remove(i);
                                    let _ = done.events.send(MgBatchEvent::Done(hit_stop));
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

enum MgEngineMode {
    Single(Box<Mutex<MuseGlimmerGpuEngine>>),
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
        let (mode, label) = if mg_is_batched_mode_1236_ir(max_slots as u64) {
            let tx = spawn_mg_batch_scheduler(engine, has_df2);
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
            (MgEngineMode::Single(Box::new(Mutex::new(engine))), lbl)
        };
        Self {
            mode,
            tok: Arc::new(tok),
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
        let (emitted, hit_stop) = match &self.mode {
            MgEngineMode::Single(mtx) => {
                let mut engine = mtx
                    .lock()
                    .map_err(|_| "MuseGlimmerGpuEngine mutex poisoned".to_string())?;
                engine.reset();
                let first_tok = engine.prefill_tokens(&prompt_ids)?;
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
            prefill_chunks_executed: 1,
            finish_reason,
            usage: OpenAiUsage::new(prompt_tokens, emitted),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
