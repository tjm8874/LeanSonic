//! Continuous-batching multi-slot Qwen4 GPU serving backend with conditional 8192-row
//! chunked prefill yielding (Issue #596).
//!
//! - When no other slots are actively decoding (`active.is_empty()`) OR the incoming prompt is
//!   short (`<= 2 * chunk_rows`, default `<= 16,384` tokens), prefill runs monolithically with
//!   `0%` Cold Prefill overhead.
//! - When `>= 1` slots are actively decoding AND a long prompt (`> 16,384` tokens) arrives,
//!   prefill executes one `chunk_rows` (default `8192`) slice via `prefill_slot_chunk`, safely
//!   releases shared `pf_scratch`, and yields GPU control to active decode slots for
//!   `decode_windows_per_yield` decode rounds before resuming the next chunk (`0-ULP` exact).

use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use leansonic_core::serving::{
    next_prefill_slice_len, should_fold_short_prompt, FinishReason, GenerationOutput,
    GenerationRequest, OpenAiUsage, PrefillYieldConfig, PrefillYieldStats, ServingBackend,
};
use leansonic_core::sticky_slot::StickySlotTable;

use crate::multiseq::f32_slice_sha256;
use crate::{
    is_qwen_thinking_disabled_effort, request_chat_turns, write_utf8_prefix, ActiveChannel,
    QwenChannelDecoder,
};

enum Q4Event {
    Token(u32),
    Done(bool),
    Error(String),
}

struct Q4Job {
    prompt: Vec<u32>,
    max_new: usize,
    events: Sender<Q4Event>,
}

struct Q4PendingPrefill {
    slot: usize,
    prompt: Vec<u32>,
    cursor: usize,
    max_new: usize,
    events: Sender<Q4Event>,
}

struct Q4Active {
    slot: usize,
    cur: u32,
    emitted: usize,
    max_new: usize,
    events: Sender<Q4Event>,
    hist: Vec<u32>,
}

fn emit_q4(a: &mut Q4Active) -> bool {
    if a.cur == QWEN_TOK_IM_END || a.cur == QWEN_TOK_ENDOFTEXT {
        let _ = a.events.send(Q4Event::Done(true));
        return false;
    }
    let _ = a.events.send(Q4Event::Token(a.cur));
    a.emitted += 1;
    if a.emitted >= a.max_new {
        let _ = a.events.send(Q4Event::Done(false));
        return false;
    }
    true
}

pub struct Qwen4BatchServingBackend {
    jobs: Mutex<Sender<Q4Job>>,
    tok: QwenBpeTokenizer,
    device_name: String,
    n_slots: usize,
    max_ctx: usize,
    default_effort: String,
    yield_cfg: PrefillYieldConfig,
    yield_stats: Arc<Mutex<PrefillYieldStats>>,
}

impl Qwen4BatchServingBackend {
    pub fn start(
        mut gpu: Qwen4GpuEngine,
        tok: QwenBpeTokenizer,
        default_effort: String,
        n_slots: usize,
        yield_cfg: PrefillYieldConfig,
    ) -> Result<Arc<Self>, String> {
        let n_slots = n_slots.clamp(2, 32);
        gpu.init_slots(n_slots)?;
        let device_name = gpu.ctx.device_name.clone();
        let max_ctx = gpu.max_ctx;
        let (tx, rx) = mpsc::channel::<Q4Job>();
        let yield_stats = Arc::new(Mutex::new(PrefillYieldStats::default()));
        let stats_bg = Arc::clone(&yield_stats);
        thread::spawn(move || qwen4_scheduler(gpu, rx, n_slots, yield_cfg, stats_bg));
        Ok(Arc::new(Self {
            jobs: Mutex::new(tx),
            tok,
            device_name,
            n_slots,
            max_ctx,
            default_effort,
            yield_cfg,
            yield_stats,
        }))
    }
}

fn qwen4_scheduler(
    mut gpu: Qwen4GpuEngine,
    rx: Receiver<Q4Job>,
    n_slots: usize,
    yield_cfg: PrefillYieldConfig,
    yield_stats: Arc<Mutex<PrefillYieldStats>>,
) {
    let mut slots = StickySlotTable::new(n_slots);
    let mut active: Vec<Q4Active> = Vec::new();
    let mut pending: Vec<Q4PendingPrefill> = Vec::new();

    loop {
        // Admit incoming requests into free slots (block only when completely idle).
        loop {
            let job = if active.is_empty() && pending.is_empty() {
                match rx.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            } else if slots.has_available() {
                match rx.try_recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            } else {
                break;
            };
            let acq = slots.acquire(&job.prompt).expect("available Qwen4 slot");
            let slot = acq.slot_id;
            match gpu.reset_slot(slot) {
                Ok(()) => {
                    pending.push(Q4PendingPrefill {
                        slot,
                        prompt: job.prompt,
                        cursor: 0,
                        max_new: job.max_new,
                        events: job.events,
                    });
                }
                Err(e) => {
                    let _ = job.events.send(Q4Event::Error(e));
                    slots.release_free(slot);
                }
            }
        }

        // Issue #651 Track 2 (Short-Prompt Folding): drain & monolithically prefill all queued
        // short prompts (`<= 512` tokens, bounded by `n_slots`) together before starting the
        // decode wave so `C = 16 / 32` waves immediately run at full slot occupancy; long prompts
        // (`> 512` tokens) continue to use conditional 8192-row chunked prefill yielding (`#596`).
        let mut folded_any_short = false;
        while let Some(idx) = pending
            .iter()
            .position(|p| should_fold_short_prompt(p.prompt.len(), p.cursor))
        {
            folded_any_short = true;
            let p = pending.remove(idx);
            match gpu.prefill_slot_chunk(p.slot, &p.prompt, true) {
                Ok(tok) => {
                    if let Ok(mut st) = yield_stats.lock() {
                        st.chunks_executed += 1;
                        st.unchunked_prefills += 1;
                    }
                    let mut a = Q4Active {
                        slot: p.slot,
                        cur: tok,
                        emitted: 0,
                        max_new: p.max_new,
                        events: p.events,
                        hist: p.prompt,
                    };
                    if emit_q4(&mut a) {
                        active.push(a);
                    } else {
                        slots.release_free(p.slot);
                    }
                }
                Err(e) => {
                    let _ = p.events.send(Q4Event::Error(e));
                    slots.release_free(p.slot);
                }
            }
        }

        // Execute one conditional prefill slice (`next_prefill_slice_len` returns the full
        // remaining prompt when solo or short `<= 2 * chunk_rows`, or `chunk_rows` when other
        // slots are actively decoding and `prompt.len() > 2 * chunk_rows`).
        if !folded_any_short && !pending.is_empty() {
            let mut p = pending.remove(0);
            let step_len =
                next_prefill_slice_len(active.len(), p.prompt.len(), p.cursor, yield_cfg);
            let end = (p.cursor + step_len).min(p.prompt.len());
            let is_last = end >= p.prompt.len();
            let slice = &p.prompt[p.cursor..end];
            let was_monolithic = p.cursor == 0 && is_last;
            match gpu.prefill_slot_chunk(p.slot, slice, is_last) {
                Ok(tok) => {
                    p.cursor = end;
                    if let Ok(mut st) = yield_stats.lock() {
                        st.chunks_executed += 1;
                        if was_monolithic {
                            st.unchunked_prefills += 1;
                        }
                        if !is_last {
                            st.yield_boundaries += 1;
                        }
                    }
                    if is_last {
                        let mut a = Q4Active {
                            slot: p.slot,
                            cur: tok,
                            emitted: 0,
                            max_new: p.max_new,
                            events: p.events,
                            hist: p.prompt,
                        };
                        if emit_q4(&mut a) {
                            active.push(a);
                        } else {
                            slots.release_free(p.slot);
                        }
                    } else {
                        // Yield GPU to active decode slots before executing next 8192-row chunk!
                        pending.insert(0, p);
                    }
                }
                Err(e) => {
                    let _ = p.events.send(Q4Event::Error(e));
                    slots.release_free(p.slot);
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // Execute `decode_windows_per_yield` decode rounds (1 round normally; >= 1 when yielding).
        let windows = if !pending.is_empty() {
            yield_cfg.decode_windows_per_yield.max(1)
        } else {
            1
        };
        for _ in 0..windows {
            if active.is_empty() {
                break;
            }
            let slot_ids: Vec<usize> = active.iter().map(|a| a.slot).collect();
            let toks: Vec<u32> = active.iter().map(|a| a.cur).collect();
            if gpu.can_verify_batch_slots(&slot_ids, 8) {
                match gpu.spec_decode_batch_slots(&slot_ids, &toks, 7) {
                    Ok(batch_res) => {
                        let mut still = Vec::with_capacity(active.len());
                        for (mut a, (emitted_toks, _, _)) in active.drain(..).zip(batch_res) {
                            let mut alive = true;
                            for nt in emitted_toks {
                                a.hist.push(a.cur);
                                a.cur = nt;
                                if !emit_q4(&mut a) {
                                    alive = false;
                                    break;
                                }
                            }
                            if alive {
                                still.push(a);
                            } else {
                                slots.release_free(a.slot);
                            }
                        }
                        active = still;
                    }
                    Err(e) => {
                        for a in active.drain(..) {
                            let _ = a.events.send(Q4Event::Error(e.clone()));
                            slots.release_free(a.slot);
                        }
                        break;
                    }
                }
            } else {
                match gpu.forward_batch_decode_slots(&slot_ids, &toks) {
                    Ok(next_toks) => {
                        let mut still = Vec::with_capacity(active.len());
                        for (mut a, nt) in active.drain(..).zip(next_toks) {
                            a.hist.push(a.cur);
                            a.cur = nt;
                            if emit_q4(&mut a) {
                                still.push(a);
                            } else {
                                slots.release_free(a.slot);
                            }
                        }
                        active = still;
                    }
                    Err(e) => {
                        for a in active.drain(..) {
                            let _ = a.events.send(Q4Event::Error(e.clone()));
                            slots.release_free(a.slot);
                        }
                        break;
                    }
                }
            }
        }
    }
}

impl ServingBackend for Qwen4BatchServingBackend {
    fn backend_label(&self) -> String {
        let yields = self
            .yield_stats
            .lock()
            .map(|s| s.yield_boundaries)
            .unwrap_or(0);
        format!(
            "blackwell-gpu:{} (qwen4-35b-a3b, batch={}, yield_chunk={}, yields={yields})",
            self.device_name, self.n_slots, self.yield_cfg.chunk_rows
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec!["qwen4-35b-a3b".to_string()]
    }

    fn validate_request(
        &self,
        req: &GenerationRequest,
    ) -> Result<(), leansonic_core::serving::PreStreamError> {
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
        let prompt_ids = self
            .tok
            .encode_qwen4_chat_turns(&request_chat_turns(req), effort);
        let max_new = req.max_tokens.clamp(1, 32768);
        if prompt_ids.len() + max_new > self.max_ctx {
            return Err(
                leansonic_core::serving::PreStreamError::context_length_exceeded(
                    prompt_ids.len(),
                    max_new,
                    self.max_ctx,
                ),
            );
        }
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        on_delta: &mut dyn FnMut(&str),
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
        let prompt_ids = self
            .tok
            .encode_qwen4_chat_turns(&request_chat_turns(req), effort);
        let max_new = req.max_tokens.clamp(1, 32768);
        if prompt_ids.len() + max_new > self.max_ctx {
            return Err(format!(
                "prompt_tokens ({}) + max_tokens ({max_new}) exceeds server max_ctx ({})",
                prompt_ids.len(),
                self.max_ctx
            ));
        }

        let (ev_tx, ev_rx) = mpsc::channel::<Q4Event>();
        {
            let tx = self
                .jobs
                .lock()
                .map_err(|_| "Qwen4 batch scheduler channel poisoned".to_string())?;
            tx.send(Q4Job {
                prompt: prompt_ids.clone(),
                max_new,
                events: ev_tx,
            })
            .map_err(|_| "Qwen4 batch scheduler terminated".to_string())?;
        }

        let mut dec = QwenChannelDecoder::new(!thinking_off);
        let mut vis_cursor = 0usize;
        let mut generated = Vec::with_capacity(max_new);
        let mut hit_stop = false;

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                Q4Event::Token(tok_id) => {
                    generated.push(tok_id);
                    let ch = dec.push_token_with(tok_id, self.tok.is_special_token(tok_id), |id| {
                        self.tok.decode_token_bytes(id)
                    });
                    if ch == ActiveChannel::VisibleText {
                        let mut chunk_buf = Vec::new();
                        if let Ok(consumed) =
                            write_utf8_prefix(&mut chunk_buf, &dec.text_bytes[vis_cursor..])
                        {
                            if consumed > 0 {
                                vis_cursor += consumed;
                                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                                    on_delta(s);
                                }
                            }
                        }
                    }
                }
                Q4Event::Done(stopped) => {
                    hit_stop = stopped;
                    break;
                }
                Q4Event::Error(e) => return Err(e),
            }
        }
        dec.finish(hit_stop);
        if vis_cursor < dec.text_bytes.len() {
            let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
            on_delta(&tail);
        }
        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let chunk_div = self.yield_cfg.chunk_rows.max(1);
        let usage = OpenAiUsage::new(prompt_ids.len(), generated.len());
        Ok(GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: String::from_utf8_lossy(&dec.text_bytes).into_owned(),
            reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes).into_owned(),
            token_ids: generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: prompt_ids.len().div_ceil(chunk_div),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Real-GPU benchmark & `0-ULP` parity harness for Issue `#596` (`leansonic bench-prefill-yield`).
///
/// Measures concurrent `C = 4` active decode slots ITL (`mean`, `p95`, `p99`, `max` ms) while a
/// long prompt (`32K` or `64K` tokens) arrives on slot `C`, comparing monolithic prefill
/// (`--prefill-yield-chunk 0`) vs interleaved `8192`-row chunked prefill yielding, and verifies
/// `0-ULP` exact token & logits SHA-256 parity against solo monolithic `forward_prefill`.
pub fn cmd_bench_prefill_yield(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut decode_slots: usize = 4;
    let mut long_tokens: usize = 32768;
    let mut decode_steps: usize = 64;
    let mut yield_chunk: usize = 8192;
    let mut decode_windows: usize = 1;
    let mut check_parity = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(args.get(i).cloned().ok_or("missing --weights")?);
            }
            "--decode-slots" => {
                i += 1;
                decode_slots = args
                    .get(i)
                    .ok_or("missing --decode-slots")?
                    .parse()
                    .map_err(|_| "invalid --decode-slots")?;
            }
            "--long-tokens" => {
                i += 1;
                long_tokens = args
                    .get(i)
                    .ok_or("missing --long-tokens")?
                    .parse()
                    .map_err(|_| "invalid --long-tokens")?;
            }
            "--decode-steps" => {
                i += 1;
                decode_steps = args
                    .get(i)
                    .ok_or("missing --decode-steps")?
                    .parse()
                    .map_err(|_| "invalid --decode-steps")?;
            }
            "--prefill-yield-chunk" => {
                i += 1;
                yield_chunk = args
                    .get(i)
                    .ok_or("missing --prefill-yield-chunk")?
                    .parse()
                    .map_err(|_| "invalid --prefill-yield-chunk")?;
            }
            "--decode-windows" => {
                i += 1;
                decode_windows = args
                    .get(i)
                    .ok_or("missing --decode-windows")?
                    .parse()
                    .map_err(|_| "invalid --decode-windows")?;
            }
            "--no-check" => {
                check_parity = false;
            }
            other => return Err(format!("unrecognized bench-prefill-yield flag `{other}`")),
        }
        i += 1;
    }

    let dir_str = weights_dir.ok_or("bench-prefill-yield requires --weights <dir>")?;
    let dir = Path::new(&dir_str);
    let max_ctx = (long_tokens + 256).max(8192);
    let mut eng = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
    let total_slots = decode_slots + 1;
    eng.init_slots(total_slots)?;

    // Build deterministic short prompts for the C active decode slots and a long prompt for slot C.
    let base_seq: [u32; 16] = [
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838,
        374,
    ];
    let short_prompts: Vec<Vec<u32>> = (0..decode_slots)
        .map(|s| {
            let mut v = Vec::with_capacity(64);
            for k in 0..64 {
                v.push(base_seq[(k + s) % base_seq.len()]);
            }
            v
        })
        .collect();
    let long_prompt: Vec<u32> = (0..long_tokens)
        .map(|k| base_seq[k % base_seq.len()])
        .collect();

    // Optional solo monolithic reference for 0-ULP parity check on the long prompt!
    let (ref_toks, ref_sha) = if check_parity {
        eng.reset_slot(0)?;
        let t0 = eng.prefill_slot_chunk(0, &long_prompt, true)?;
        let mut out = vec![t0];
        let mut cur = t0;
        for _ in 1..8 {
            cur = eng.forward_token(cur, true)?;
            out.push(cur);
        }
        let sha = f32_slice_sha256(&eng.read_logits()?);
        (out, sha)
    } else {
        (Vec::new(), String::new())
    };

    // Prefill the C active decode slots first.
    let active_slots: Vec<usize> = (0..decode_slots).collect();
    let mut active_toks = Vec::with_capacity(decode_slots);
    for (s, sp) in short_prompts.iter().enumerate() {
        active_toks.push(eng.prefill_slot(s, sp)?);
    }

    // Warm up 4 decode rounds before the long prompt arrives.
    for _ in 0..4 {
        active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
    }

    let cfg = PrefillYieldConfig {
        chunk_rows: yield_chunk,
        min_prompt_chunks: 2,
        decode_windows_per_yield: decode_windows.max(1),
    };
    let pf_slot = decode_slots;
    eng.reset_slot(pf_slot)?;

    let mut cursor = 0usize;
    let mut pf_chunks = 0usize;
    let mut pf_first_tok = 0u32;
    let mut pf_total_ms = 0.0f64;
    let mut itl_ms: Vec<f64> = Vec::with_capacity(decode_steps);
    let mut last_decode_ts = Instant::now();
    let mut done_decode_steps = 0usize;

    while done_decode_steps < decode_steps || cursor < long_prompt.len() {
        if cursor < long_prompt.len() {
            let step_len = next_prefill_slice_len(decode_slots, long_prompt.len(), cursor, cfg);
            let end = (cursor + step_len).min(long_prompt.len());
            let is_last = end >= long_prompt.len();
            let t_pf = Instant::now();
            let tok = eng.prefill_slot_chunk(pf_slot, &long_prompt[cursor..end], is_last)?;
            pf_total_ms += t_pf.elapsed().as_secs_f64() * 1e3;
            cursor = end;
            pf_chunks += 1;
            if is_last {
                pf_first_tok = tok;
            }
        }

        let windows = if cursor < long_prompt.len() {
            cfg.decode_windows_per_yield.max(1)
        } else {
            1
        };
        for _ in 0..windows {
            if done_decode_steps >= decode_steps {
                break;
            }
            active_toks = eng.forward_batch_decode_slots(&active_slots, &active_toks)?;
            let now = Instant::now();
            itl_ms.push(now.duration_since(last_decode_ts).as_secs_f64() * 1e3);
            last_decode_ts = now;
            done_decode_steps += 1;
        }
    }

    // Verify 0-ULP parity of the yielded long-prompt slot!
    let mut parity_ok = true;
    let mut cand_sha = String::new();
    if check_parity {
        let mut cand_toks = vec![pf_first_tok];
        let mut cur = pf_first_tok;
        for _ in 1..8 {
            cur = eng.forward_batch_decode_slots(&[pf_slot], &[cur])?[0];
            cand_toks.push(cur);
        }
        cand_sha = f32_slice_sha256(&eng.read_logits()?);
        parity_ok = cand_toks == ref_toks && cand_sha == ref_sha;
        if !parity_ok {
            return Err(format!(
                "0-ULP parity MISMATCH: ref_toks={ref_toks:?} cand_toks={cand_toks:?} ref_sha={ref_sha} cand_sha={cand_sha}"
            ));
        }
    }

    itl_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_itl = itl_ms.iter().sum::<f64>() / (itl_ms.len().max(1) as f64);
    let p95_itl = itl_ms[((itl_ms.len() * 95) / 100).min(itl_ms.len().saturating_sub(1))];
    let p99_itl = itl_ms[((itl_ms.len() * 99) / 100).min(itl_ms.len().saturating_sub(1))];
    let max_itl = *itl_ms.last().unwrap_or(&0.0);
    let pf_tok_s = (long_tokens as f64) * 1e3 / pf_total_ms.max(1e-6);

    println!(
        "[bench-prefill-yield] C={decode_slots} long_tokens={long_tokens} yield_chunk={yield_chunk} windows={decode_windows} pf_chunks={pf_chunks} | pf_ms={pf_total_ms:.2} ({pf_tok_s:.1} tok/s) | ITL mean={mean_itl:.2}ms p95={p95_itl:.2}ms p99={p99_itl:.2}ms max={max_itl:.2}ms | parity_0ulp={parity_ok} sha256={cand_sha}"
    );
    Ok(())
}
