//! Issue `#1713`: `Qwen3.8-Flash-Next` `C = 2..16` `0-ULP` Multi-Slot Continuous-Batching
//! OpenAI-compatible HTTP `ServingBackend`.
//!
//! Combines `StickySlotTable` exact-tip stateful GDN/QSA/PLE prefix reuse with a dedicated
//! background GPU worker thread that runs `step_batch_with_logits_flag` across `1..=16` active
//! slots in a single 48-layer weight + deduplicated-MoE sweep (`100% 0-ULP` `C = 1 == C = 16`).

use std::collections::VecDeque;
use std::env;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::generated_spec::{
    PREFILL_CHUNK_TOKENS, Q38_BURST_COALESCE_MICROS_1713_SSOT, Q38_MAX_CONCURRENT_SLOTS_1713_SSOT,
};
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen_bpe::{
    is_qwen_thinking_disabled_effort, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END,
    QWEN_TOK_THINK_CLOSE, QWEN_TOK_THINK_OPEN,
};
use leansonic_core::serving::{
    CjkScriptBitsetCache, FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage,
    QwenChannelDecoder, ReasoningBudgetGuard, ScriptFilterMode, ServingBackend, StreamDelta,
    TurnScriptFilter,
};
use leansonic_core::sticky_slot::StickySlotTable;

use crate::write_utf8_prefix;

enum Q38BatchEvent1713 {
    Started { reuse_len: usize, delta_len: usize },
    Token(u32),
    Done { token_ids: Vec<u32>, hit_stop: bool },
    Error(String),
}

struct Q38BatchJob1713 {
    prompt_ids: Vec<u32>,
    wait_rounds: usize,
    max_new: usize,
    thinking_on: bool,
    reasoning_budget: Option<usize>,
    script_filter: TurnScriptFilter,
    events: Sender<Q38BatchEvent1713>,
    cancel: Arc<AtomicBool>,
}

struct Q38ActiveSlot1713 {
    slot: usize,
    prompt_ids: Vec<u32>,
    cur_tok: u32,
    generated: Vec<u32>,
    max_new: usize,
    in_thinking: bool,
    budget_guard: Option<ReasoningBudgetGuard>,
    script_filter: TurnScriptFilter,
    events: Sender<Q38BatchEvent1713>,
    cancel: Arc<AtomicBool>,
}

pub(crate) struct Qwen38BatchServingBackend {
    tx: Sender<Q38BatchJob1713>,
    tok: Arc<QwenBpeTokenizer>,
    device_name: String,
    n_slots: usize,
    slot_max_ctx: usize,
    default_effort: String,
    script_filter: ScriptFilterMode,
    script_bitsets: Arc<CjkScriptBitsetCache>,
}

impl Qwen38BatchServingBackend {
    pub(crate) fn start(
        mut gpu: Qwen38GpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        requested_seqs: usize,
        script_filter: ScriptFilterMode,
        script_bitsets: Arc<CjkScriptBitsetCache>,
    ) -> Result<Arc<Self>, String> {
        let n_slots =
            leansonic_core::generated_low_ir::q38_multislot_clamp_1713_ir(requested_seqs as u64)
                as usize;
        let slot_max_ctx = gpu.init_slots(n_slots)?;
        let device_name = gpu.ctx.device_name.clone();
        let tok_arc = Arc::new(tok);
        let tok_worker = Arc::clone(&tok_arc);
        let (tx, rx) = mpsc::channel::<Q38BatchJob1713>();

        eprintln!(
            "[leansonic serve] Qwen3.8 continuous-batching enabled (n_slots={n_slots}, slot_max_ctx={slot_max_ctx})"
        );

        thread::Builder::new()
            .name("q38-batch-1713".to_string())
            .spawn(move || run_qwen38_batch_worker_1713(gpu, tok_worker, n_slots, rx))
            .map_err(|e| format!("spawn q38-batch-1713 worker: {e}"))?;

        Ok(Arc::new(Self {
            tx,
            tok: tok_arc,
            device_name,
            n_slots,
            slot_max_ctx,
            default_effort,
            script_filter,
            script_bitsets,
        }))
    }
}

fn run_qwen38_batch_worker_1713(
    mut gpu: Qwen38GpuEngine,
    tok: Arc<QwenBpeTokenizer>,
    n_slots: usize,
    rx: Receiver<Q38BatchJob1713>,
) {
    let _ = gpu.ctx.bind_current();
    let allow_reuse = env::var("LEANSONIC_Q38_PREFIX_REUSE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let mut slots = StickySlotTable::new(n_slots);
    let mut pending: VecDeque<Q38BatchJob1713> = VecDeque::new();
    let mut active: Vec<Q38ActiveSlot1713> = Vec::with_capacity(n_slots);
    let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    loop {
        if active.is_empty() && pending.is_empty() {
            match rx.recv() {
                Ok(job) => pending.push_back(job),
                Err(_) => break,
            }
            // Sliding inter-arrival burst coalescing (`C <= 16`): waits at most `1,250 us` for
            // the next concurrent arrival (`0` wait once `pending.len() == n_slots`, `1.25 ms` on
            // true `C = 1` solo, capped at `10 ms` max total across a 16-thread HTTP client ramp).
            let gap = Duration::from_micros(Q38_BURST_COALESCE_MICROS_1713_SSOT / 2);
            let max_deadline =
                Instant::now() + Duration::from_micros(Q38_BURST_COALESCE_MICROS_1713_SSOT * 4);
            while pending.len() < n_slots {
                let now = Instant::now();
                if now >= max_deadline {
                    break;
                }
                let wait = gap.min(max_deadline - now);
                match rx.recv_timeout(wait) {
                    Ok(j) => pending.push_back(j),
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        } else {
            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }
        }

        // 1. Retire cancelled active slots before admitting new requests.
        let mut i = 0usize;
        while i < active.len() {
            if active[i].cancel.load(Ordering::Relaxed) {
                let done = active.swap_remove(i);
                slots.release_free(done.slot);
            } else {
                i += 1;
            }
        }

        // 2. Admit queued jobs into available slots (`active.len() < n_slots`).
        //    Defer huge cold prefills (`> 2048` tokens) when decode slots are already streaming,
        //    bounded by Lean 4 `multislot_defer_long_bounded_1739_ir` (`<= 3` wait rounds, `#1739`).
        let mut admitted_long = false;
        let mut aged_head_this_round = false;
        while active.len() < n_slots && !pending.is_empty() {
            let Some(mut job) =
                leansonic_core::serving::prefill_yield::pop_next_starvation_bounded_multislot_job_1739(
                    &mut pending,
                    admitted_long,
                    active.len() >= 2,
                    !active.is_empty(),
                    2048,
                    leansonic_core::generated_spec::SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
                    &mut aged_head_this_round,
                    |j| j.prompt_ids.len(),
                    |j| j.wait_rounds,
                    |j| &mut j.wait_rounds,
                )
            else {
                break;
            };
            if job.cancel.load(Ordering::Relaxed) {
                continue;
            }
            let slot_cap = gpu.slot_max_ctx();
            if job.prompt_ids.is_empty() || job.prompt_ids.len() + job.max_new > slot_cap {
                let _ = job.events.send(Q38BatchEvent1713::Error(format!(
                    "prompt_tokens ({}) + max_tokens ({}) exceeds per-slot max_ctx ({slot_cap})",
                    job.prompt_ids.len(),
                    job.max_new
                )));
                continue;
            }
            let Some(acq) = slots.acquire(&job.prompt_ids) else {
                pending.push_front(job);
                break;
            };
            let slot = acq.slot_id;
            let reuse_len = if allow_reuse
                && acq.reuse_len > 0
                && acq.reuse_len < job.prompt_ids.len()
                && gpu.slot_pos(slot) == acq.reuse_len
            {
                acq.reuse_len
            } else {
                if let Err(e) = gpu.reset_slot(slot) {
                    slots.release_free(slot);
                    let _ = job.events.send(Q38BatchEvent1713::Error(e));
                    continue;
                }
                0
            };
            let is_long = job.prompt_ids.len() > 2048;
            let delta = &job.prompt_ids[reuse_len..];
            let _ = job.events.send(Q38BatchEvent1713::Started {
                reuse_len,
                delta_len: delta.len(),
            });
            let (mut first_tok, _) = match gpu.prefill_slot_tokens(slot, delta) {
                Ok(v) => {
                    if is_long {
                        admitted_long = true;
                    }
                    v
                }
                Err(e) => {
                    slots.release_free(slot);
                    let _ = job.events.send(Q38BatchEvent1713::Error(e));
                    continue;
                }
            };
            if job.script_filter.is_enabled() {
                match job.script_filter.filter_and_observe_token(
                    first_tok,
                    QWEN_TOK_IM_END,
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
                    || gpu.read_slot_last_logits(slot),
                ) {
                    Ok(t) => first_tok = t,
                    Err(e) => {
                        slots.release_free(slot);
                        let _ = job.events.send(Q38BatchEvent1713::Error(e));
                        continue;
                    }
                }
            }
            let budget_guard = job
                .reasoning_budget
                .map(|_| ReasoningBudgetGuard::new(job.reasoning_budget));
            active.push(Q38ActiveSlot1713 {
                slot,
                prompt_ids: job.prompt_ids,
                cur_tok: first_tok,
                generated: Vec::with_capacity(job.max_new),
                max_new: job.max_new,
                in_thinking: job.thinking_on,
                budget_guard,
                script_filter: job.script_filter,
                events: job.events,
                cancel: job.cancel,
            });
        }

        if active.is_empty() {
            continue;
        }

        // 3. Emit `cur_tok` for each active slot, retire completed/stopped slots, and collect
        //    the `1..=16` surviving slots for a single `0-ULP` batched `step_batch` sweep!
        let mut step_inputs: Vec<(usize, u32)> = Vec::with_capacity(active.len());
        let mut step_active_indices: Vec<usize> = Vec::with_capacity(active.len());
        let mut need_full_logits = false;

        let mut idx = 0usize;
        while idx < active.len() {
            if active[idx].cancel.load(Ordering::Relaxed) {
                let done = active.swap_remove(idx);
                slots.release_free(done.slot);
                continue;
            }
            let cur = active[idx].cur_tok;
            if stops.contains(&cur) {
                let done = active.swap_remove(idx);
                release_q38_completed_slot_1713(&gpu, &mut slots, allow_reuse, &done);
                let _ = done.events.send(Q38BatchEvent1713::Done {
                    token_ids: done.generated,
                    hit_stop: true,
                });
                continue;
            }

            let mut forced_close_after = false;
            if cur == QWEN_TOK_THINK_OPEN {
                if active[idx]
                    .budget_guard
                    .as_ref()
                    .is_none_or(|g| !g.is_closed())
                {
                    active[idx].in_thinking = true;
                }
            } else if cur == QWEN_TOK_THINK_CLOSE {
                active[idx].in_thinking = false;
            } else if active[idx].in_thinking {
                if let Some(ref mut guard) = active[idx].budget_guard {
                    let (take, close_now) = guard.accept_thinking_batch(1);
                    if close_now {
                        if take == 0 {
                            active[idx].cur_tok = QWEN_TOK_THINK_CLOSE;
                            active[idx].in_thinking = false;
                        } else {
                            forced_close_after = true;
                        }
                    }
                }
            }

            let emit_cur = active[idx].cur_tok;
            active[idx].generated.push(emit_cur);
            if active[idx]
                .events
                .send(Q38BatchEvent1713::Token(emit_cur))
                .is_err()
            {
                let done = active.swap_remove(idx);
                slots.release_free(done.slot);
                continue;
            }

            if active[idx].generated.len() >= active[idx].max_new {
                let done = active.swap_remove(idx);
                release_q38_completed_slot_1713(&gpu, &mut slots, allow_reuse, &done);
                let _ = done.events.send(Q38BatchEvent1713::Done {
                    token_ids: done.generated,
                    hit_stop: false,
                });
                continue;
            }

            if forced_close_after {
                // Step `emit_cur` into GPU state and force `</think>` on the next turn.
                if let Err(e) = gpu.step_slot_greedy(active[idx].slot, emit_cur) {
                    let done = active.swap_remove(idx);
                    slots.release_free(done.slot);
                    let _ = done.events.send(Q38BatchEvent1713::Error(e));
                    continue;
                }
                active[idx].cur_tok = QWEN_TOK_THINK_CLOSE;
                active[idx].in_thinking = false;
                idx += 1;
                continue;
            }

            if active[idx].script_filter.is_enabled() {
                need_full_logits = true;
            }
            step_inputs.push((active[idx].slot, emit_cur));
            step_active_indices.push(idx);
            idx += 1;
        }

        if step_inputs.is_empty() {
            continue;
        }

        // 4. Execute ONE 48-layer weight + deduplicated-MoE sweep across all `M` active slots!
        match gpu.step_batch_with_logits_flag(&step_inputs, need_full_logits) {
            Ok(next_ids) => {
                let mut err_slots: Vec<(usize, String)> = Vec::new();
                for (row, (&act_i, &raw_next)) in
                    step_active_indices.iter().zip(next_ids.iter()).enumerate()
                {
                    let next_tok = if active[act_i].script_filter.is_enabled() {
                        match active[act_i].script_filter.filter_and_observe_token(
                            raw_next,
                            QWEN_TOK_IM_END,
                            |id| tok.is_special_token(id),
                            |id| tok.decode_token_bytes(id),
                            || {
                                let mut logits = vec![0.0f32; Q38_VOCAB];
                                gpu.copy_verify_logits_row(row, &mut logits)?;
                                Ok(logits)
                            },
                        ) {
                            Ok(t) => t,
                            Err(e) => {
                                err_slots.push((act_i, e));
                                continue;
                            }
                        }
                    } else {
                        raw_next
                    };
                    active[act_i].cur_tok = next_tok;
                }
                // Remove any erroring slots in reverse index order so earlier indices stay valid.
                err_slots.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
                for (act_i, e) in err_slots {
                    let done = active.swap_remove(act_i);
                    slots.release_free(done.slot);
                    let _ = done.events.send(Q38BatchEvent1713::Error(e));
                }
            }
            Err(e) => {
                for done in active.drain(..) {
                    slots.release_free(done.slot);
                    let _ = done.events.send(Q38BatchEvent1713::Error(e.clone()));
                }
            }
        }
    }
}

fn release_q38_completed_slot_1713(
    gpu: &Qwen38GpuEngine,
    slots: &mut StickySlotTable,
    allow_reuse: bool,
    done: &Q38ActiveSlot1713,
) {
    if allow_reuse && !done.cancel.load(Ordering::Relaxed) {
        let mut committed = Vec::with_capacity(done.prompt_ids.len() + done.generated.len());
        committed.extend_from_slice(&done.prompt_ids);
        committed.extend_from_slice(&done.generated);
        committed.truncate(gpu.slot_pos(done.slot));
        slots.release_cached(done.slot, committed);
    } else {
        slots.release_free(done.slot);
    }
}

impl ServingBackend for Qwen38BatchServingBackend {
    fn backend_label(&self) -> String {
        format!(
            "blackwell-gpu:{} (qwen3.8-flash-next, 22-shard, seqs={}, slot_ctx={})",
            self.device_name, self.n_slots, self.slot_max_ctx
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec!["qwen3.8-flash-next".to_string()]
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(
            req,
            slot_id,
            Arc::new(AtomicBool::new(false)),
            &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    on_delta(s);
                }
            },
        )
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
        let thinking_off = is_qwen_thinking_disabled_effort(effort);
        let mut q38_tools_sys = String::new();
        let q38_turns = req.structured_turns_with_tools(&mut q38_tools_sys);
        let (prompt_ids, _role_spans) = self
            .tok
            .encode_qwen38_chat_turns_structured_with_role_spans(&q38_turns, effort);
        let max_new = req.max_tokens.clamp(1, 32768);

        let turn_sf = TurnScriptFilter::for_request(
            self.script_filter,
            req,
            &self.script_bitsets,
            Q38_VOCAB,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );

        let (ev_tx, ev_rx) = mpsc::channel::<Q38BatchEvent1713>();
        let job = Q38BatchJob1713 {
            prompt_ids: prompt_ids.clone(),
            wait_rounds: 0,
            max_new,
            thinking_on: !thinking_off,
            reasoning_budget: req.reasoning_budget_tokens,
            script_filter: turn_sf,
            events: ev_tx,
            cancel: Arc::clone(&cancel),
        };
        self.tx
            .send(job)
            .map_err(|_| "Qwen38BatchServingBackend worker disconnected".to_string())?;

        let mut dec = QwenChannelDecoder::new(!thinking_off);
        let mut vis_cursor = 0usize;
        let mut think_cursor = 0usize;
        let mut reuse_len = 0usize;
        let mut delta_len = prompt_ids.len();

        loop {
            match ev_rx.recv() {
                Ok(Q38BatchEvent1713::Started {
                    reuse_len: rl,
                    delta_len: dl,
                }) => {
                    reuse_len = rl;
                    delta_len = dl;
                }
                Ok(Q38BatchEvent1713::Token(tok_id)) => {
                    let _ = dec.push_token_with(tok_id, self.tok.is_special_token(tok_id), |id| {
                        self.tok.decode_token_bytes(id)
                    });
                    if think_cursor < dec.reasoning_bytes.len() {
                        let mut chunk_buf = Vec::new();
                        if let Ok(consumed) =
                            write_utf8_prefix(&mut chunk_buf, &dec.reasoning_bytes[think_cursor..])
                        {
                            if consumed > 0 {
                                think_cursor += consumed;
                                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                                    on_event(StreamDelta::Reasoning(s));
                                }
                            }
                        }
                    }
                    if vis_cursor < dec.text_bytes.len() {
                        let mut chunk_buf = Vec::new();
                        if let Ok(consumed) =
                            write_utf8_prefix(&mut chunk_buf, &dec.text_bytes[vis_cursor..])
                        {
                            if consumed > 0 {
                                vis_cursor += consumed;
                                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                                    on_event(StreamDelta::Visible(s));
                                }
                            }
                        }
                    }
                }
                Ok(Q38BatchEvent1713::Done {
                    token_ids,
                    hit_stop,
                }) => {
                    dec.finish(hit_stop);
                    if think_cursor < dec.reasoning_bytes.len() {
                        let tail = String::from_utf8_lossy(&dec.reasoning_bytes[think_cursor..]);
                        on_event(StreamDelta::Reasoning(&tail));
                    }
                    if vis_cursor < dec.text_bytes.len() {
                        let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
                        on_event(StreamDelta::Visible(&tail));
                    }
                    let finish_reason = if hit_stop {
                        FinishReason::Stop
                    } else {
                        FinishReason::Length
                    };
                    let usage = OpenAiUsage::with_cached_tokens(
                        prompt_ids.len(),
                        token_ids.len(),
                        reuse_len,
                    );
                    return Ok(GenerationOutput {
                        model: "qwen3.8-flash-next".to_string(),
                        text: String::from_utf8_lossy(&dec.text_bytes).into_owned(),
                        reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes)
                            .into_owned(),
                        tool_calls_json: Vec::new(),
                        token_ids: token_ids.into_iter().map(|t| t as usize).collect(),
                        step_logit_bits: Vec::new(),
                        prefill_chunks_executed: delta_len.div_ceil(PREFILL_CHUNK_TOKENS),
                        finish_reason,
                        usage,
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
                Ok(Q38BatchEvent1713::Error(e)) => return Err(e),
                Err(_) => {
                    cancel.store(true, Ordering::Relaxed);
                    return Err("Qwen38BatchServingBackend stream closed".to_string());
                }
            }
        }
    }
}

#[allow(dead_code)]
const _: usize = Q38_MAX_CONCURRENT_SLOTS_1713_SSOT;
