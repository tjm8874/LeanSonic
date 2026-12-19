//! OpenAI-compatible serving backend, chat template encoder, and channel decoder for
//! `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`Phase 3.0`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, PreStreamError, ServingBackend,
    StreamDelta,
};

// Special token IDs verified from `Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json`
pub const MG_TOK_BOS: u32 = 200_000; // <|begin_of_text|>
pub const MG_TOK_EOS: u32 = 200_001; // <|end_of_text|>
pub const MG_TOK_EOM: u32 = 200_007; // <|eom|>
pub const MG_TOK_EOT: u32 = 200_008; // <|eot|>
pub const MG_TOK_START: u32 = 200_022; // <|start|>
pub const MG_TOK_MESSAGE: u32 = 200_023; // <|message|>

pub const MG_STOP_TOKENS: [u32; 2] = [MG_TOK_EOS, MG_TOK_EOT];

fn escape_mg_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn reasoning_strength_for_effort(effort: &str) -> u32 {
    match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512, // xhigh default
    }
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
        if !instr.trim().is_empty() {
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
            if !reasoning.is_empty() {
                ids.push(MG_TOK_START);
                ids.extend(tok.encode_plain("assistant to=self"));
                ids.push(MG_TOK_MESSAGE);
                ids.extend(tok.encode_plain(&escape_mg_text(reasoning)));
                ids.push(MG_TOK_EOM);
            }
            if !body.is_empty() || reasoning.is_empty() {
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
    Header,
    Reasoning,
    Visible,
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
                    if valid > 0 {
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
        if self.pending_utf8.is_empty() {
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
        if id == MG_TOK_START || id == MG_TOK_EOM {
            let tail = self.flush_utf8_lossy();
            if !tail.is_empty() {
                self.emit_text(&tail, &mut on_event);
            }
            self.header_buf.clear();
            self.state = MgChannelState::Header;
            return;
        }
        if id == MG_TOK_MESSAGE {
            let hdr = self.header_buf.to_ascii_lowercase();
            self.state = if hdr.contains("to=self") {
                MgChannelState::Reasoning
            } else {
                MgChannelState::Visible
            };
            self.header_buf.clear();
            let _ = self.flush_utf8_lossy();
            return;
        }
        if id >= MG_TOK_BOS {
            return;
        }
        self.pending_utf8
            .extend_from_slice(tok.decode_token_bytes(id));
        let piece = self.drain_valid_utf8();
        if piece.is_empty() {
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
        if !tail.is_empty() {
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

fn spawn_mg_batch_scheduler(mut engine: MuseGlimmerGpuEngine) -> Sender<MgBatchJob> {
    let (tx, rx): (Sender<MgBatchJob>, Receiver<MgBatchJob>) = mpsc::channel();
    thread::spawn(move || {
        let max_slots = engine.max_slots().clamp(1, 16);
        let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let mut active: Vec<MgActiveSlot> = Vec::with_capacity(max_slots);
        let mut pending: Vec<MgBatchJob> = Vec::new();

        loop {
            if active.is_empty() && pending.is_empty() {
                match rx.recv() {
                    Ok(job) => pending.push(job),
                    Err(_) => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                pending.push(job);
            }
            if active.is_empty() && pending.len() < max_slots {
                if let Ok(job) = rx.recv_timeout(Duration::from_millis(1)) {
                    pending.push(job);
                    while let Ok(j) = rx.try_recv() {
                        pending.push(j);
                    }
                }
            }

            while !pending.is_empty() && !free_slots.is_empty() {
                let job = pending.remove(0);
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(MgBatchEvent::Done(false));
                    continue;
                }
                let slot = free_slots.pop().unwrap();
                engine.reset_slot(slot);
                match engine.prefill_slot(slot, &job.prompt) {
                    Ok(first_tok) => {
                        let hit_stop = MG_STOP_TOKENS.contains(&first_tok);
                        let _ = job.events.send(MgBatchEvent::Token(first_tok));
                        if hit_stop || job.max_new <= 1 {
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
            }

            if active.is_empty() {
                continue;
            }

            let mut idx = 0;
            while idx < active.len() {
                if active[idx].cancel.load(Ordering::Relaxed) {
                    let done = active.swap_remove(idx);
                    let _ = done.events.send(MgBatchEvent::Done(false));
                    free_slots.push(done.slot);
                } else {
                    idx += 1;
                }
            }
            if active.is_empty() {
                continue;
            }

            let slots: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.cur_tok).collect();
            match engine.decode_batch_slots(&slots, &toks) {
                Ok(next_toks) => {
                    let mut i = 0;
                    let mut out_idx = 0;
                    while i < active.len() {
                        let tok = next_toks[out_idx];
                        out_idx += 1;
                        let hit_stop = MG_STOP_TOKENS.contains(&tok);
                        active[i].cur_tok = tok;
                        active[i].emitted += 1;
                        let send_ok = active[i].events.send(MgBatchEvent::Token(tok)).is_ok();
                        if !send_ok || hit_stop || active[i].emitted >= active[i].max_new {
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
                }
            }

            match rx.recv_timeout(Duration::from_micros(0)) {
                Ok(job) => pending.push(job),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if active.is_empty() && pending.is_empty() {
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
        let (mode, label) = if max_slots > 1 {
            let tx = spawn_mg_batch_scheduler(engine);
            (
                MgEngineMode::Batched(Mutex::new(tx)),
                format!(
                    "Muse-Glimmer-1.5-30B-NVFP4 Continuous Batch (C={max_slots}, Blackwell sm_120a)"
                ),
            )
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
        if !req.messages.is_empty() {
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
        if ids.len() + 16 >= self.max_ctx {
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
        let max_new = req
            .max_tokens
            .min(self.max_ctx.saturating_sub(prompt_tokens + 16));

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
            model: if req.model.is_empty() {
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
