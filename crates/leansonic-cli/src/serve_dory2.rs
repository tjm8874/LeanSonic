//! `NVIDIA-Nemotron-Labs-Dory2.0-4B` OpenAI-compatible HTTP `serve` backend (`#1423`).
//!
//! Supports:
//! - GGUF `Q8_K_XL` (`4.40 GB`, Blackwell `sm_120a` SoA `Q8_0` DP4A / W8A8 INT8 TC) & `BF16`.
//! - Dynamic per-request `num_loops ∈ {1, 2, 3, 4}` (default `K = 4`, also accepts `vllm_xargs.num_loops`).
//! - `per_loop` / `last_loop` KV modes with `(num_loops, kv_mode)`-salted Prefix Cache isolation.
//! - Built-in `loop_draft` self-speculative decoding (`0 B` extra weights, `0-ULP` Input-14 sharing).
//! - `<think>...</think>` reasoning separation + `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` XML parsing + `response_format` JSON grammar.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::dory2_gpu::{
    argmax_excluding_tok_1473, masked_argmax_dory2_cpu_1454, parse_dory2_xml_tool_calls_for_tools,
    Dory2ForkStats1720, Dory2GpuEngine, Dory2KvMode, Dory2PrefixCache, Dory2Tokenizer,
    DORY2_STOP_TOKENS, DORY2_TOK_IM_END, DORY2_TOK_THINK, DORY2_TOK_THINK_END, DORY2_TOK_TOOL_CALL,
};
use leansonic_core::generated_low_ir::{
    dory2_c2_chunk_fork_admit_1720_ir, dory2_cold_long_short_out_skip_draft_1491_ir,
    dory2_gamma_clamp_1465_ir, dory2_max1_host_answer_eligible_1485_ir,
    dory2_ms_json_row_eligible_1706_ir, dory2_multislot_batch_compatible_1682_ir,
    dory2_serve_max_new_clamp_1465_ir, dory2_serve_need_first_logits_1465_ir,
    dory2_serve_prefill_chunks_1465_ir, dory2_serve_prompt_fits_ctx_1465_ir,
    dory2_stream_latch_tool_xml_1681_ir, dory2_stream_safe_vis_limit_1681_ir,
    dory2_tool_none_spec_eligible_1473_ir, dory2_tool_none_spec_worth_draft_1473_ir,
    dory2_valid_num_loops_1423_ir, serving_tool_choice_none_mask_active_1443_ir,
    serving_tools_allow_call_1443_ir,
};
use leansonic_core::generated_spec::{
    DORY2_FORK_CHUNK_TOKENS_1720_SSOT, DORY2_JSON_MASK_WORDS_1706_SSOT,
    DORY2_TOOL_OPEN_TAG_BYTES_1681_SSOT, DORY2_TOOL_TAG_HOLDBACK_BYTES_1681_SSOT,
    DORY2_VOCAB_1423_SSOT,
};
use leansonic_core::grammar::{CompiledGrammar, SharedGrammarVocab};
use leansonic_core::serving::channel_dialects::Dory2Dialect;
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiToolDef, OpenAiUsage, ServingBackend,
    ServingTurnPipeline, StreamDelta, ToolChoice, ToolChoiceEnforcer, TurnStepDecision,
};

struct Dory2ServeState {
    gpu: Dory2GpuEngine,
    /// Last live prompt+gen salt `(num_loops, kv_mode, cache_salt_tag)` (`#1447`, `#1616`)
    /// to prevent cross-loop and cross-tenant live GPU KV/GDP state reuse.
    last_salt: (usize, Dory2KvMode, u64),
    /// `(num_loops, kv_mode, cache_salt_tag)`-salted multi-turn prefix snapshot cache (`#1447`, `#1616`).
    prefix_cache: Dory2PrefixCache,
}

enum Dory2BatchEvent1682 {
    ReasoningToken(u32),
    VisibleToken(u32),
    Done { token_ids: Vec<u32>, hit_stop: bool },
    Error(String),
}

struct Dory2BatchJob1682 {
    prompt_ids: Vec<u32>,
    wait_rounds: usize,
    max_new: usize,
    num_loops: usize,
    in_think: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: leansonic_core::serving::TurnScriptFilter,
    turn_pipe: ServingTurnPipeline<Dory2Dialect>,
    events: Sender<Dory2BatchEvent1682>,
    cancel: Arc<AtomicBool>,
    salt_hi_1720: u64,
    salt_lo_1720: u64,
    salt_hex_1720: Option<[u8; 64]>,
}

struct Dory2ReservedFollower1720 {
    slot: usize,
    fork_gen: u64,
    fork_tokens: usize,
    job: Dory2BatchJob1682,
}

struct Dory2ActiveSlot1682 {
    slot: usize,
    cur_tok: u32,
    pending_forced_tok: Option<u32>,
    generated: Vec<u32>,
    max_new: usize,
    num_loops: usize,
    in_think: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<CompiledGrammar>,
    rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: leansonic_core::serving::TurnScriptFilter,
    turn_pipe: ServingTurnPipeline<Dory2Dialect>,
    events: Sender<Dory2BatchEvent1682>,
    cancel: Arc<AtomicBool>,
}

enum Dory2EngineMode1682 {
    Single(Box<Mutex<Dory2ServeState>>),
    Batched {
        tx: Mutex<Sender<Dory2BatchJob1682>>,
        max_slots: usize,
        #[cfg_attr(not(test), allow(dead_code))]
        c2_fork_opt_in_1720: Arc<AtomicBool>,
        #[cfg_attr(not(test), allow(dead_code))]
        fork_metrics_1720: Arc<Mutex<Dory2ForkStats1720>>,
        inflight_pre_enqueue_1720: Arc<AtomicUsize>,
    },
}

struct InflightPreEnqueueGuard1720<'a>(&'a AtomicUsize);

impl<'a> InflightPreEnqueueGuard1720<'a> {
    #[inline]
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for InflightPreEnqueueGuard1720<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Issue `#1720` + `#1616`: Computes domain-separated SHA-256 `(salt_hi, salt_lo, full_hex)`
/// ONLY when `raw_salt` is `Some` and passes `validate_cache_salt`. Retains zero raw `cache_salt`
/// plaintext; unsalted or invalid requests return `(0, 0, None)` and never share fork state.
fn compute_verified_cache_salt_fingerprint_1720(
    raw_salt: Option<&str>,
) -> (u64, u64, Option<[u8; 64]>) {
    let Some(s) = raw_salt else {
        return (0, 0, None);
    };
    if leansonic_core::serving::validate_cache_salt(s).is_err() {
        return (0, 0, None);
    }
    let mut payload = Vec::with_capacity(17 + 8 + s.len());
    payload.extend_from_slice(b"ls.cache_salt.v1\0");
    payload.extend_from_slice(&(s.len() as u64).to_le_bytes());
    payload.extend_from_slice(s.as_bytes());
    let hex = leansonic_core::sha256::sha256_hex(&payload);
    let raw_hi = u64::from_str_radix(&hex[..16], 16).unwrap_or(1);
    let hi = leansonic_core::generated_low_ir::cache_salt_normalize_nonzero_1616_ir(raw_hi);
    let lo = u64::from_str_radix(&hex[16..32], 16).unwrap_or(0);
    let mut full = [0u8; 64];
    full.copy_from_slice(hex.as_bytes());
    (hi, lo, Some(full))
}

/// Issue `#1706`: Packs an eligible row's `4,096 × u32` grammar allow-mask into `dst_words`:
/// 1) Intersects `cg.allow_bitset()` with active `ScriptGuard` via `intersect_if_nonempty` FIRST
///    (preserving exact CPU non-emptiness semantics before `tool_choice=none` masking!),
/// 2) Clears `DORY2_TOK_TOOL_CALL` AFTER `intersect_if_nonempty` when `suppress_tool_call_tok`,
/// 3) Zero-fills any trailing words `< 4,096` for short vocabularies.
fn pack_dory2_json_row_mask_1706(
    cg: &mut CompiledGrammar,
    script_filter: &leansonic_core::serving::TurnScriptFilter,
    suppress_tool_call_tok: bool,
    dst_words: &mut [u32; DORY2_JSON_MASK_WORDS_1706_SSOT],
) {
    dst_words.fill(0);
    if let Some(sf_bs) = script_filter.active_bitset() {
        let eff = cg.allow_bitset().intersect_if_nonempty(sf_bs);
        let src = eff.as_u32_slice();
        let copy_n = src.len().min(DORY2_JSON_MASK_WORDS_1706_SSOT);
        dst_words[..copy_n].copy_from_slice(&src[..copy_n]);
    } else {
        let src = cg.allow_bitset().as_u32_slice();
        let copy_n = src.len().min(DORY2_JSON_MASK_WORDS_1706_SSOT);
        dst_words[..copy_n].copy_from_slice(&src[..copy_n]);
    }
    if suppress_tool_call_tok {
        let tid = DORY2_TOK_TOOL_CALL as usize;
        let wi = tid >> 5;
        if wi < DORY2_JSON_MASK_WORDS_1706_SSOT {
            dst_words[wi] &= !(1u32 << (tid & 31));
        }
    }
}

fn dory2_kv_mode_tag_1682(mode: Dory2KvMode) -> u64 {
    match mode {
        Dory2KvMode::PerLoop => 0,
        Dory2KvMode::LastLoop => 1,
    }
}

#[inline]
fn dory2_is_special_tok_1685(id: u32) -> bool {
    leansonic_core::generated_low_ir::dory2_tok_is_special_id_1465_ir(id as u64)
}

#[allow(clippy::too_many_arguments)]
fn select_dory2_slot_token_1682(
    raw_tok: u32,
    logits_opt: Option<Vec<f32>>,
    engine: &Dory2GpuEngine,
    row_idx: usize,
    in_think: bool,
    suppress_tool_call_tok: bool,
    grammar: Option<&mut CompiledGrammar>,
    rf_arbiter: &leansonic_core::serving::ResponseFormatToolArbiter1730,
    script_filter: &mut leansonic_core::serving::TurnScriptFilter,
    vocab_bytes: &[Vec<u8>],
    turn_pipe: &mut ServingTurnPipeline<Dory2Dialect>,
) -> Result<u32, String> {
    let forbidden_tok = if suppress_tool_call_tok {
        Some(DORY2_TOK_TOOL_CALL)
    } else {
        None
    };
    if turn_pipe.is_tool_forcing_active() {
        let mut logits = match logits_opt {
            Some(v) => v,
            None => engine.read_logits_row(row_idx)?,
        };
        return Ok(turn_pipe
            .select_forced_token_from_logits(&mut logits, DORY2_TOK_IM_END as usize)
            .unwrap_or(raw_tok));
    }
    if let Some(bs) = turn_pipe
        .tool_enforcer_ref()
        .and_then(|enf| enf.step_allow_bitset(DORY2_VOCAB_1423_SSOT))
    {
        let mut logits = match logits_opt {
            Some(v) => v,
            None => engine.read_logits_row(row_idx)?,
        };
        if suppress_tool_call_tok {
            leansonic_core::serving::mask_logits_for_tool_choice_none(
                &mut logits,
                Some(&ToolChoice::None),
                &[DORY2_TOK_TOOL_CALL as usize],
            );
        }
        let chosen = if let Some(sf_bs) = script_filter.active_bitset() {
            let eff = bs.intersect_if_nonempty(sf_bs);
            masked_argmax_dory2(&logits, &eff)
        } else {
            masked_argmax_dory2(&logits, &bs)
        };
        let _ = script_filter.observe_emitted_token(chosen, dory2_is_special_tok_1685, |id| {
            vocab_bytes
                .get(id as usize)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        });
        return Ok(chosen);
    }
    if let Some(cg) = grammar {
        if let Some(base_bs) =
            rf_arbiter.effective_allow_bitset(cg, in_think, false, &[DORY2_TOK_TOOL_CALL])
        {
            let mut logits = match logits_opt {
                Some(v) => v,
                None => engine.read_logits_row(row_idx)?,
            };
            if suppress_tool_call_tok {
                leansonic_core::serving::mask_logits_for_tool_choice_none(
                    &mut logits,
                    Some(&ToolChoice::None),
                    &[DORY2_TOK_TOOL_CALL as usize],
                );
            }
            let chosen = if let Some(sf_bs) = script_filter.active_bitset() {
                let eff = base_bs.intersect_if_nonempty(sf_bs);
                masked_argmax_dory2(&logits, &eff)
            } else {
                masked_argmax_dory2(&logits, &base_bs)
            };
            let _ = script_filter.observe_emitted_token(chosen, dory2_is_special_tok_1685, |id| {
                vocab_bytes
                    .get(id as usize)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            });
            return Ok(chosen);
        }
    }
    if suppress_tool_call_tok && raw_tok == DORY2_TOK_TOOL_CALL {
        let mut logits = match logits_opt {
            Some(v) => v,
            None => engine.read_logits_row(row_idx)?,
        };
        let chosen = if let Some(sf_bs) = script_filter.active_bitset() {
            leansonic_core::serving::mask_logits_for_tool_choice_none(
                &mut logits,
                Some(&ToolChoice::None),
                &[DORY2_TOK_TOOL_CALL as usize],
            );
            masked_argmax_dory2(&logits, sf_bs)
        } else {
            argmax_excluding_tok_1473(&logits, forbidden_tok, DORY2_TOK_IM_END)
        };
        let _ = script_filter.observe_emitted_token(chosen, dory2_is_special_tok_1685, |id| {
            vocab_bytes
                .get(id as usize)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        });
        return Ok(chosen);
    }
    if script_filter.is_enabled() {
        return script_filter.filter_and_observe_token(
            raw_tok,
            DORY2_TOK_IM_END,
            dory2_is_special_tok_1685,
            |id| {
                vocab_bytes
                    .get(id as usize)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            },
            || {
                let mut v = match logits_opt {
                    Some(v) => v,
                    None => engine.read_logits_row(row_idx)?,
                };
                if suppress_tool_call_tok {
                    leansonic_core::serving::mask_logits_for_tool_choice_none(
                        &mut v,
                        Some(&ToolChoice::None),
                        &[DORY2_TOK_TOOL_CALL as usize],
                    );
                }
                Ok(v)
            },
        );
    }
    Ok(raw_tok)
}

/// Applies `dory2_observe_committed_token_1605` to a single slot token inside the multi-slot
/// scheduler (`#1682`), streaming incremental `ReasoningToken` / `VisibleToken` events to the
/// HTTP worker and scheduling `pending_forced_tok = Some(DORY2_TOK_THINK_END)` when thinking
/// budget closes without requiring any out-of-band solo forward pass.
/// Returns `(finished, hit_stop)`.
fn commit_dory2_active_slot_token_1682(
    slot_st: &mut Dory2ActiveSlot1682,
    tok: u32,
) -> (bool, bool) {
    let mut r_tmp = Vec::new();
    let mut v_tmp = Vec::new();
    let (dec, keep_tok) = dory2_observe_committed_token_1605(
        &mut slot_st.turn_pipe,
        tok,
        &mut slot_st.in_think,
        &mut r_tmp,
        &mut v_tmp,
        Some((&mut slot_st.grammar, &mut slot_st.rf_arbiter)),
    );
    let mut send_ok = true;
    for &rt in &r_tmp {
        send_ok = send_ok
            && slot_st
                .events
                .send(Dory2BatchEvent1682::ReasoningToken(rt))
                .is_ok();
    }
    for &vt in &v_tmp {
        send_ok = send_ok
            && slot_st
                .events
                .send(Dory2BatchEvent1682::VisibleToken(vt))
                .is_ok();
    }
    match dec {
        TurnStepDecision::StopEos => (true, true),
        TurnStepDecision::Cancelled => (true, false),
        TurnStepDecision::StopLength => {
            if keep_tok {
                slot_st.generated.push(tok);
                slot_st.cur_tok = tok;
            }
            (true, false)
        }
        TurnStepDecision::ForceCloseThinking => {
            if keep_tok {
                slot_st.generated.push(tok);
                slot_st.cur_tok = tok;
                if !send_ok || slot_st.generated.len() >= slot_st.max_new {
                    return (true, false);
                }
                // Feed `tok` in the next normal batched decode step, then emit `</think>`!
                slot_st.pending_forced_tok = Some(DORY2_TOK_THINK_END);
                (false, false)
            } else {
                // `reasoning_budget_tokens == Some(0)`: emit `</think>` immediately at step 0!
                let mut r2 = Vec::new();
                let mut v2 = Vec::new();
                let (close_dec, _) = dory2_observe_committed_token_1605(
                    &mut slot_st.turn_pipe,
                    DORY2_TOK_THINK_END,
                    &mut slot_st.in_think,
                    &mut r2,
                    &mut v2,
                    None,
                );
                slot_st.generated.push(DORY2_TOK_THINK_END);
                slot_st.cur_tok = DORY2_TOK_THINK_END;
                let done = !send_ok
                    || slot_st.generated.len() >= slot_st.max_new
                    || matches!(
                        close_dec,
                        TurnStepDecision::StopLength | TurnStepDecision::Cancelled
                    );
                (done, false)
            }
        }
        TurnStepDecision::Continue => {
            if keep_tok {
                slot_st.generated.push(tok);
                slot_st.cur_tok = tok;
            }
            let done = !send_ok || slot_st.generated.len() >= slot_st.max_new;
            (done, false)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_dory2_prefilled_slot_1682(
    slot: usize,
    mut job: Dory2BatchJob1682,
    raw_first: u32,
    logits_opt: Option<Vec<f32>>,
    engine: &Dory2GpuEngine,
    vocab_bytes: &[Vec<u8>],
    active: &mut Vec<Dory2ActiveSlot1682>,
    free_slots: &mut Vec<usize>,
) {
    let first_res = select_dory2_slot_token_1682(
        raw_first,
        logits_opt,
        engine,
        0,
        job.in_think,
        job.suppress_tool_call_tok,
        job.grammar.as_mut(),
        &job.rf_arbiter,
        &mut job.script_filter,
        vocab_bytes,
        &mut job.turn_pipe,
    );
    match first_res {
        Ok(first_tok) => {
            let mut slot_st = Dory2ActiveSlot1682 {
                slot,
                cur_tok: first_tok,
                pending_forced_tok: None,
                generated: Vec::with_capacity(job.max_new.min(1024)),
                max_new: job.max_new,
                num_loops: job.num_loops,
                in_think: job.in_think,
                suppress_tool_call_tok: job.suppress_tool_call_tok,
                grammar: job.grammar,
                rf_arbiter: job.rf_arbiter,
                script_filter: job.script_filter,
                turn_pipe: job.turn_pipe,
                events: job.events,
                cancel: job.cancel,
            };
            let (done, hit_stop) = commit_dory2_active_slot_token_1682(&mut slot_st, first_tok);
            if done {
                let _ = slot_st.events.send(Dory2BatchEvent1682::Done {
                    token_ids: slot_st.generated,
                    hit_stop,
                });
                free_slots.push(slot);
            } else {
                active.push(slot_st);
            }
        }
        Err(e) => {
            let _ = job.events.send(Dory2BatchEvent1682::Error(e));
            free_slots.push(slot);
        }
    }
}

fn spawn_dory2_batch_scheduler_1682(
    mut engine: Dory2GpuEngine,
    kv_mode: Dory2KvMode,
    vocab_bytes: Arc<Vec<Vec<u8>>>,
    c2_fork_opt_in_1720: Arc<AtomicBool>,
    fork_metrics_1720: Arc<Mutex<Dory2ForkStats1720>>,
    inflight_pre_enqueue_1720: Arc<AtomicUsize>,
) -> Sender<Dory2BatchJob1682> {
    let (tx, rx): (Sender<Dory2BatchJob1682>, Receiver<Dory2BatchJob1682>) = mpsc::channel();
    thread::spawn(move || {
        let _ = engine.bind_cuda_ctx();
        let max_slots = engine.max_slots();
        let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let mut active: Vec<Dory2ActiveSlot1682> = Vec::with_capacity(max_slots);
        let mut pending: VecDeque<Dory2BatchJob1682> = VecDeque::new();
        let mut reserved_follower_1720: Option<Dory2ReservedFollower1720> = None;
        let mut packed_json_masks_1706: Vec<u32> =
            Vec::with_capacity(max_slots * DORY2_JSON_MASK_WORDS_1706_SSOT);
        let kv_tag = dory2_kv_mode_tag_1682(kv_mode);

        let sync_fork_metrics = |eng: &Dory2GpuEngine| {
            if let Ok(mut g) = fork_metrics_1720.lock() {
                *g = eng.fork_stats_1720();
            }
        };

        loop {
            if active.is_empty() && pending.is_empty() && reserved_follower_1720.is_none() {
                match rx.recv() {
                    Ok(job) => pending.push_back(job),
                    Err(_) => break,
                }
            }
            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }
            if active.is_empty() && reserved_follower_1720.is_none() && pending.len() < max_slots {
                if let Ok(job) = rx.recv_timeout(Duration::from_millis(1)) {
                    pending.push_back(job);
                    while let Ok(j) = rx.try_recv() {
                        pending.push_back(j);
                    }
                } else if c2_fork_opt_in_1720.load(Ordering::Relaxed)
                    && max_slots == 2
                    && pending.len() == 1
                    && pending[0].prompt_ids.len() > DORY2_FORK_CHUNK_TOKENS_1720_SSOT
                    && inflight_pre_enqueue_1720.load(Ordering::Acquire) > 0
                {
                    // Zero added wait when solo (`inflight_pre_enqueue_1720 == 0`); if a sibling
                    // HTTP request has ALREADY entered `Dory2ServingBackend` and is mid-BPE encode,
                    // wake immediately upon `sender.send` completion.
                    if let Ok(job) = rx.recv_timeout(Duration::from_millis(15)) {
                        pending.push_back(job);
                        while let Ok(j) = rx.try_recv() {
                            pending.push_back(j);
                        }
                    }
                }
            }

            let mut admitted_long = false;

            // 1. Resume any reserved `#1720` follower tail `[4096..)` after leader's 1st decode step
            // (or immediately if leader finished on token 1!).
            if let Some(res) = reserved_follower_1720.take() {
                if res.job.cancel.load(Ordering::Relaxed) || res.job.max_new == 0 {
                    let _ = engine.invalidate_fork_reservation_1720(res.slot, res.fork_gen);
                    sync_fork_metrics(&engine);
                    free_slots.push(res.slot);
                    let _ = res.job.events.send(Dory2BatchEvent1682::Done {
                        token_ids: Vec::new(),
                        hit_stop: false,
                    });
                } else {
                    let need_logits = res.job.turn_pipe.is_tool_forcing_active()
                        || res.job.turn_pipe.tool_enforcer_ref().is_some()
                        || (res.job.grammar.is_some() && !res.job.in_think)
                        || res.job.suppress_tool_call_tok;
                    match engine.prefill_forked_follower_tail_1720(
                        res.slot,
                        res.fork_gen,
                        &res.job.prompt_ids,
                        res.fork_tokens,
                        res.job.num_loops,
                        kv_mode,
                        need_logits,
                    ) {
                        Ok((raw_first, logits_opt)) => {
                            sync_fork_metrics(&engine);
                            finalize_dory2_prefilled_slot_1682(
                                res.slot,
                                res.job,
                                raw_first,
                                logits_opt,
                                &engine,
                                &vocab_bytes,
                                &mut active,
                                &mut free_slots,
                            );
                            admitted_long = true;
                        }
                        Err(e) => {
                            sync_fork_metrics(&engine);
                            let _ = res.job.events.send(Dory2BatchEvent1682::Error(e));
                            free_slots.push(res.slot);
                        }
                    }
                }
            }

            // 2. Check `#1720` opt-in `C = 2` idle 2-request `4,096`-token non-terminal chunk fork!
            if active.is_empty()
                && reserved_follower_1720.is_none()
                && pending.len() == 2
                && free_slots.len() == 2
            {
                let a = &pending[0];
                let b = &pending[1];
                let eff_chunk = engine.effective_prefill_chunk();
                let uncancelled_both =
                    !a.cancel.load(Ordering::Relaxed) && !b.cancel.load(Ordering::Relaxed);
                let full_salt_match =
                    a.salt_hex_1720.is_some() && a.salt_hex_1720 == b.salt_hex_1720;
                let prefix_4k_eq = full_salt_match
                    && a.prompt_ids.len() > DORY2_FORK_CHUNK_TOKENS_1720_SSOT
                    && b.prompt_ids.len() == a.prompt_ids.len()
                    && a.prompt_ids[..DORY2_FORK_CHUNK_TOKENS_1720_SSOT]
                        == b.prompt_ids[..DORY2_FORK_CHUNK_TOKENS_1720_SSOT];
                if dory2_c2_chunk_fork_admit_1720_ir(
                    c2_fork_opt_in_1720.load(Ordering::Relaxed),
                    max_slots as u64,
                    active.len() as u64,
                    pending.len() as u64,
                    free_slots.len() as u64,
                    uncancelled_both,
                    a.max_new as u64,
                    b.max_new as u64,
                    a.num_loops as u64,
                    b.num_loops as u64,
                    matches!(kv_mode, Dory2KvMode::PerLoop),
                    !engine.is_fp8_prefill_enabled(),
                    engine.is_wy_gdp_enabled(),
                    eff_chunk as u64,
                    a.prompt_ids.len() as u64,
                    b.prompt_ids.len() as u64,
                    engine.slot_max_ctx() as u64,
                    a.salt_hi_1720,
                    b.salt_hi_1720,
                    a.salt_lo_1720,
                    b.salt_lo_1720,
                    prefix_4k_eq,
                ) {
                    let job_a = pending.pop_front().unwrap();
                    let job_b = pending.pop_front().unwrap();
                    let slot_a = free_slots.pop().unwrap();
                    let slot_b = free_slots.pop().unwrap();
                    let need_logits_a = job_a.turn_pipe.is_tool_forcing_active()
                        || job_a.turn_pipe.tool_enforcer_ref().is_some()
                        || (job_a.grammar.is_some() && !job_a.in_think)
                        || job_a.suppress_tool_call_tok;
                    match engine.prefill_leader_and_fork_chunk0_1720(
                        slot_a,
                        slot_b,
                        &job_a.prompt_ids,
                        DORY2_FORK_CHUNK_TOKENS_1720_SSOT,
                        job_a.num_loops,
                        kv_mode,
                        need_logits_a,
                    ) {
                        Ok((raw_first_a, logits_opt_a, Some(fork_gen))) => {
                            sync_fork_metrics(&engine);
                            finalize_dory2_prefilled_slot_1682(
                                slot_a,
                                job_a,
                                raw_first_a,
                                logits_opt_a,
                                &engine,
                                &vocab_bytes,
                                &mut active,
                                &mut free_slots,
                            );
                            reserved_follower_1720 = Some(Dory2ReservedFollower1720 {
                                slot: slot_b,
                                fork_gen,
                                fork_tokens: DORY2_FORK_CHUNK_TOKENS_1720_SSOT,
                                job: job_b,
                            });
                            admitted_long = true;
                        }
                        Ok((raw_first_a, logits_opt_a, None)) => {
                            sync_fork_metrics(&engine);
                            free_slots.push(slot_b);
                            pending.push_front(job_b);
                            finalize_dory2_prefilled_slot_1682(
                                slot_a,
                                job_a,
                                raw_first_a,
                                logits_opt_a,
                                &engine,
                                &vocab_bytes,
                                &mut active,
                                &mut free_slots,
                            );
                            admitted_long = true;
                        }
                        Err(e) => {
                            sync_fork_metrics(&engine);
                            let _ = job_a.events.send(Dory2BatchEvent1682::Error(e.clone()));
                            let _ = job_b.events.send(Dory2BatchEvent1682::Error(e));
                            free_slots.push(slot_b);
                            free_slots.push(slot_a);
                        }
                    }
                }
            }

            let mut aged_head_this_round = false;
            while !free_slots.is_empty() {
                let Some(job) =
                    leansonic_core::serving::prefill_yield::pop_next_starvation_bounded_multislot_job_1739(
                        &mut pending,
                        admitted_long,
                        false,
                        !active.is_empty(),
                        leansonic_core::generated_spec::DORY2_MULTISLOT_LONG_PROMPT_TOK_1682_SSOT,
                        leansonic_core::generated_spec::SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
                        &mut aged_head_this_round,
                        |j| j.prompt_ids.len(),
                        |j| j.wait_rounds,
                        |j| &mut j.wait_rounds,
                    )
                else {
                    break;
                };
                if job.cancel.load(Ordering::Relaxed) || job.max_new == 0 {
                    let _ = job.events.send(Dory2BatchEvent1682::Done {
                        token_ids: Vec::new(),
                        hit_stop: false,
                    });
                    continue;
                }
                let is_long = job.prompt_ids.len()
                    > leansonic_core::generated_spec::DORY2_MULTISLOT_LONG_PROMPT_TOK_1682_SSOT;
                let slot = free_slots.pop().unwrap();
                let need_logits = job.turn_pipe.is_tool_forcing_active()
                    || job.turn_pipe.tool_enforcer_ref().is_some()
                    || (job.grammar.is_some() && !job.in_think)
                    || job.suppress_tool_call_tok;
                match engine.prefill_slot(
                    slot,
                    &job.prompt_ids,
                    job.num_loops,
                    kv_mode,
                    need_logits,
                ) {
                    Ok((raw_first, logits_opt)) => {
                        if is_long {
                            admitted_long = true;
                        }
                        sync_fork_metrics(&engine);
                        finalize_dory2_prefilled_slot_1682(
                            slot,
                            job,
                            raw_first,
                            logits_opt,
                            &engine,
                            &vocab_bytes,
                            &mut active,
                            &mut free_slots,
                        );
                    }
                    Err(e) => {
                        let _ = job.events.send(Dory2BatchEvent1682::Error(e));
                        free_slots.push(slot);
                    }
                }
                if is_long {
                    admitted_long = true;
                }
            }

            // Retire cancelled active slots before GPU launch.
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].cancel.load(Ordering::Relaxed) {
                    let done = active.remove(idx);
                    free_slots.push(done.slot);
                    let _ = done.events.send(Dory2BatchEvent1682::Done {
                        token_ids: done.generated,
                        hit_stop: false,
                    });
                } else {
                    idx += 1;
                }
            }
            if active.is_empty() {
                continue;
            }

            // Step each compatible `num_loops ∈ 1..=4` cohort present in `active` (`1` single
            // `B = active.len()` pass whenever all requests share `default_num_loops`).
            let mut cohort_error: Option<String> = None;
            for lk in 1..=4usize {
                let mut cohort_indices = Vec::with_capacity(active.len());
                let mut b_slots = Vec::with_capacity(active.len());
                let mut b_toks = Vec::with_capacity(active.len());
                for (i, a) in active.iter().enumerate() {
                    if dory2_multislot_batch_compatible_1682_ir(
                        lk as u64,
                        a.num_loops as u64,
                        kv_tag,
                        kv_tag,
                    ) {
                        cohort_indices.push(i);
                        b_slots.push(a.slot);
                        b_toks.push(a.cur_tok);
                    }
                }
                if b_slots.is_empty() {
                    continue;
                }

                // Issue `#1706`: Build `row_mask_r` over cohort `row_idx ∈ 0..b_slots.len()`
                // and pack `M = popcount(R)` grammar masks without touching `grammar` state!
                let mut row_mask_r = 0u32;
                packed_json_masks_1706.clear();
                if engine.use_ms_json_gpu_1706() {
                    let mut tmp_words = [0u32; DORY2_JSON_MASK_WORDS_1706_SSOT];
                    for (row_idx, &act_idx) in cohort_indices.iter().enumerate() {
                        let a = &mut active[act_idx];
                        if !a
                            .rf_arbiter
                            .unions_tool_opener(a.in_think, a.turn_pipe.is_tool_forcing_active())
                            && dory2_ms_json_row_eligible_1706_ir(
                                a.grammar.is_some(),
                                a.in_think,
                                a.pending_forced_tok.is_some(),
                                a.turn_pipe.is_tool_forcing_active(),
                                a.turn_pipe.tool_enforcer_ref().is_some(),
                            )
                        {
                            if let Some(ref mut cg) = a.grammar {
                                pack_dory2_json_row_mask_1706(
                                    cg,
                                    &a.script_filter,
                                    a.suppress_tool_call_tok,
                                    &mut tmp_words,
                                );
                                row_mask_r |= 1u32 << row_idx;
                                packed_json_masks_1706.extend_from_slice(&tmp_words);
                            }
                        }
                    }
                }

                match engine.decode_batch_slots_with_json_masks_1706(
                    &b_slots,
                    &b_toks,
                    lk,
                    kv_mode,
                    row_mask_r,
                    &packed_json_masks_1706,
                ) {
                    Ok((raw_next_toks, gpu_masked_applied)) => {
                        let mut finished_indices: Vec<(usize, bool)> = Vec::new();
                        for (row_idx, &act_idx) in cohort_indices.iter().enumerate() {
                            let forced_opt = active[act_idx].pending_forced_tok.take();
                            let next_tok = if let Some(ftok) = forced_opt {
                                ftok
                            } else if gpu_masked_applied && ((row_mask_r >> row_idx) & 1) != 0 {
                                let chosen = raw_next_toks[row_idx];
                                let _ = active[act_idx].script_filter.observe_emitted_token(
                                    chosen,
                                    dory2_is_special_tok_1685,
                                    |id| {
                                        vocab_bytes
                                            .get(id as usize)
                                            .map(Vec::as_slice)
                                            .unwrap_or(&[])
                                    },
                                );
                                chosen
                            } else {
                                let a = &mut active[act_idx];
                                match select_dory2_slot_token_1682(
                                    raw_next_toks[row_idx],
                                    None,
                                    &engine,
                                    row_idx,
                                    a.in_think,
                                    a.suppress_tool_call_tok,
                                    a.grammar.as_mut(),
                                    &a.rf_arbiter,
                                    &mut a.script_filter,
                                    &vocab_bytes,
                                    &mut a.turn_pipe,
                                ) {
                                    Ok(t) => t,
                                    Err(e) => {
                                        cohort_error = Some(e);
                                        break;
                                    }
                                }
                            };
                            let (done, hit_stop) =
                                commit_dory2_active_slot_token_1682(&mut active[act_idx], next_tok);
                            if done {
                                finished_indices.push((act_idx, hit_stop));
                            }
                        }
                        if cohort_error.is_some() {
                            break;
                        }
                        for (act_idx, hit_stop) in finished_indices.into_iter().rev() {
                            let done = active.remove(act_idx);
                            free_slots.push(done.slot);
                            let _ = done.events.send(Dory2BatchEvent1682::Done {
                                token_ids: done.generated,
                                hit_stop,
                            });
                        }
                    }
                    Err(e) => {
                        cohort_error = Some(e);
                        break;
                    }
                }
            }
            if let Some(err) = cohort_error {
                if let Some(res) = reserved_follower_1720.take() {
                    let _ = engine.invalidate_fork_reservation_1720(res.slot, res.fork_gen);
                    sync_fork_metrics(&engine);
                    free_slots.push(res.slot);
                    let _ = res.job.events.send(Dory2BatchEvent1682::Error(err.clone()));
                }
                for done in active.drain(..) {
                    free_slots.push(done.slot);
                    let _ = done.events.send(Dory2BatchEvent1682::Error(err.clone()));
                }
            }

            match rx.recv_timeout(Duration::from_micros(0)) {
                Ok(job) => pending.push_back(job),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    if active.is_empty() && pending.is_empty() && reserved_follower_1720.is_none() {
                        break;
                    }
                }
            }
        }
    });
    tx
}

pub struct Dory2ServingBackend {
    mode: Dory2EngineMode1682,
    tokenizer: Arc<Dory2Tokenizer>,
    vocab_bytes: Arc<Vec<Vec<u8>>>,
    grammar_vocab: Arc<SharedGrammarVocab>,
    default_script_filter: leansonic_core::serving::ScriptFilterMode,
    script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
    device_name: String,
    max_ctx: usize,
    default_num_loops: usize,
    kv_mode: Dory2KvMode,
    draft_loops: usize,
    spec_enabled: bool,
    gamma: usize,
}

impl Dory2ServingBackend {
    pub fn new(
        mut gpu: Dory2GpuEngine,
        default_num_loops: usize,
        kv_mode: Dory2KvMode,
        draft_loops: usize,
        spec_enabled: bool,
    ) -> Result<Self, String> {
        gpu.set_num_loops(default_num_loops)?;
        gpu.set_kv_mode(kv_mode);
        gpu.set_draft_loops(draft_loops)?;

        let tokenizer = Arc::new(gpu.tokenizer().clone());
        let vocab_size = tokenizer.vocab_size().min(DORY2_VOCAB_1423_SSOT);
        let mut raw_vocab_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            raw_vocab_bytes.push(tokenizer.decode_token_bytes(id as u32).to_vec());
        }
        let vocab_bytes = Arc::new(raw_vocab_bytes);
        let grammar_vocab = Arc::new(SharedGrammarVocab::from_vocab_with_special_mask(
            vocab_size,
            |id| tokenizer.is_special_token(id),
            |id| leansonic_core::generated_low_ir::dory2_tok_is_stop_1465_ir(id as u64),
            |id| tokenizer.decode_token_bytes(id),
        ));
        let device_name = gpu.device_name().to_string();
        let max_ctx = gpu.max_ctx();
        let max_slots = gpu.max_slots();
        let gamma = dory2_gamma_clamp_1465_ir(
            std::env::var("LEANSONIC_DORY2_GAMMA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4u64),
        ) as usize;
        let mode = if max_slots > 1 {
            let opt_in = std::env::var("LEANSONIC_DORY2_C2_CHUNK_FORK_1720")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let c2_fork_opt_in_1720 = Arc::new(AtomicBool::new(opt_in));
            let fork_metrics_1720 = Arc::new(Mutex::new(Dory2ForkStats1720::default()));
            let inflight_pre_enqueue_1720 = Arc::new(AtomicUsize::new(0));
            let tx = spawn_dory2_batch_scheduler_1682(
                gpu,
                kv_mode,
                Arc::clone(&vocab_bytes),
                Arc::clone(&c2_fork_opt_in_1720),
                Arc::clone(&fork_metrics_1720),
                Arc::clone(&inflight_pre_enqueue_1720),
            );
            Dory2EngineMode1682::Batched {
                tx: Mutex::new(tx),
                max_slots,
                c2_fork_opt_in_1720,
                fork_metrics_1720,
                inflight_pre_enqueue_1720,
            }
        } else {
            Dory2EngineMode1682::Single(Box::new(Mutex::new(Dory2ServeState {
                gpu,
                last_salt: (default_num_loops, kv_mode, 0),
                prefix_cache: Dory2PrefixCache::new(4),
            })))
        };

        Ok(Self {
            mode,
            tokenizer,
            vocab_bytes,
            grammar_vocab,
            default_script_filter: leansonic_core::serving::ScriptFilterMode::Off,
            script_bitsets: Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new()),
            device_name,
            max_ctx,
            default_num_loops,
            kv_mode,
            draft_loops,
            spec_enabled,
            gamma,
        })
    }

    pub fn with_script_filter(mut self, mode: leansonic_core::serving::ScriptFilterMode) -> Self {
        self.default_script_filter = mode;
        self.script_bitsets.prewarm_for_mode(
            mode,
            DORY2_VOCAB_1423_SSOT,
            dory2_is_special_tok_1685,
            |id| self.tokenizer.decode_token_bytes(id),
        );
        self
    }

    #[cfg(test)]
    pub fn set_c2_chunk_fork_1720(&self, enable: bool) {
        if let Dory2EngineMode1682::Batched {
            ref c2_fork_opt_in_1720,
            ..
        } = self.mode
        {
            c2_fork_opt_in_1720.store(enable, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub fn fork_stats_1720(&self) -> Dory2ForkStats1720 {
        if let Dory2EngineMode1682::Batched {
            ref fork_metrics_1720,
            ..
        } = self.mode
        {
            fork_metrics_1720.lock().map(|g| *g).unwrap_or_default()
        } else {
            Dory2ForkStats1720::default()
        }
    }
}

fn masked_argmax_dory2(logits: &[f32], allow: &leansonic_core::grammar::AllowBitset) -> u32 {
    masked_argmax_dory2_cpu_1454(logits, allow, DORY2_TOK_IM_END)
}

impl ServingBackend for Dory2ServingBackend {
    fn backend_label(&self) -> String {
        match &self.mode {
            Dory2EngineMode1682::Single(_) => format!(
                "blackwell-gpu:{} (dory2.0-4b-q8, K={}, kv={:?}, loop_draft={})",
                self.device_name, self.default_num_loops, self.kv_mode, self.spec_enabled
            ),
            Dory2EngineMode1682::Batched { max_slots, .. } => format!(
                "blackwell-gpu:{} (dory2.0-4b-q8, C={max_slots}, K={}, kv={:?})",
                self.device_name, self.default_num_loops, self.kv_mode
            ),
        }
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            "nvidia-nemotron-labs-dory2.0-4b".to_string(),
            "dory2.0-4b".to_string(),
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
        let req_loops = req.num_loops.unwrap_or(self.default_num_loops);
        if !dory2_valid_num_loops_1423_ir(req_loops as u64) {
            return Err(format!("invalid num_loops={req_loops} (must be 1..=4)"));
        }
        let enable_thinking = !req.thinking_disabled();
        let tool_choice_none = matches!(req.tool_choice, Some(ToolChoice::None));
        let tools_active =
            serving_tools_allow_call_1443_ir(!req.tools.is_empty(), tool_choice_none);
        let suppress_tool_call_tok =
            serving_tool_choice_none_mask_active_1443_ir(!req.tools.is_empty(), tool_choice_none);
        let forced_tool_choice = tools_active
            && matches!(
                req.tool_choice,
                Some(ToolChoice::Required | ToolChoice::NamedFunction(_))
            );

        if let Dory2EngineMode1682::Batched {
            ref tx,
            ref inflight_pre_enqueue_1720,
            ..
        } = self.mode
        {
            let pre_enqueue_guard = InflightPreEnqueueGuard1720::enter(inflight_pre_enqueue_1720);
            let formatted_prompt = {
                let structured = req.structured_turns();
                if structured.is_empty() {
                    self.tokenizer.format_chat_turns(
                        &[leansonic_core::serving::ChatTurnRef {
                            role: "user",
                            content: &req.prompt,
                            reasoning_content: "",
                            tool_calls: &[],
                        }],
                        &req.tools,
                        req.tool_choice.as_ref(),
                        enable_thinking,
                    )
                } else {
                    self.tokenizer.format_chat_turns(
                        &structured,
                        &req.tools,
                        req.tool_choice.as_ref(),
                        enable_thinking,
                    )
                }
            };
            let prompt_ids = self.tokenizer.encode(&formatted_prompt);
            let prompt_len = prompt_ids.len();
            if !dory2_serve_prompt_fits_ctx_1465_ir(prompt_len as u64, self.max_ctx as u64) {
                return Err(format!(
                    "prompt length {prompt_len} exceeds Dory2 max_ctx {}",
                    self.max_ctx
                ));
            }
            let max_new = dory2_serve_max_new_clamp_1465_ir(
                req.max_tokens as u64,
                prompt_len as u64,
                self.max_ctx as u64,
            ) as usize;
            let (grammar, rf_arbiter) =
                leansonic_core::serving::compile_request_response_format_1730(
                    req,
                    &self.grammar_vocab,
                    DORY2_STOP_TOKENS.to_vec(),
                    256,
                );
            let in_think = enable_thinking;
            let tool_enforcer_opt = if forced_tool_choice {
                let forced_prefix = match req.tool_choice.as_ref() {
                    Some(ToolChoice::NamedFunction(name)) => {
                        let mut p = vec![DORY2_TOK_TOOL_CALL as usize];
                        p.extend(
                            self.tokenizer
                                .encode(&format!("<function={name}>"))
                                .into_iter()
                                .map(|t| t as usize),
                        );
                        p
                    }
                    _ => Vec::new(),
                };
                Some(
                    ToolChoiceEnforcer::new(
                        req.tool_choice.clone(),
                        vec![DORY2_TOK_TOOL_CALL as usize],
                        in_think,
                        Some(DORY2_TOK_THINK_END as usize),
                        forced_prefix,
                    )
                    .with_thinking_guard(!enable_thinking, vec![DORY2_TOK_THINK as usize]),
                )
            } else {
                None
            };
            let turn_pipe = ServingTurnPipeline::with_optional_controls(
                Dory2Dialect::new(in_think, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
                req.reasoning_budget_tokens,
                tool_enforcer_opt,
                !enable_thinking,
                max_new,
                Some(Arc::clone(&cancel)),
            );
            let script_filter = leansonic_core::serving::TurnScriptFilter::for_request(
                self.default_script_filter,
                req,
                &self.script_bitsets,
                DORY2_VOCAB_1423_SSOT,
                dory2_is_special_tok_1685,
                |id| self.tokenizer.decode_token_bytes(id),
            );
            let (salt_hi_1720, salt_lo_1720, salt_hex_1720) =
                compute_verified_cache_salt_fingerprint_1720(req.cache_salt.as_deref());
            let (ev_tx, ev_rx) = mpsc::channel();
            {
                let sender = tx
                    .lock()
                    .map_err(|_| "Dory2ServingBackend batch_tx poisoned".to_string())?;
                sender
                    .send(Dory2BatchJob1682 {
                        prompt_ids,
                        wait_rounds: 0,
                        max_new,
                        num_loops: req_loops,
                        in_think,
                        suppress_tool_call_tok,
                        grammar,
                        rf_arbiter,
                        script_filter,
                        turn_pipe,
                        events: ev_tx,
                        cancel: Arc::clone(&cancel),
                        salt_hi_1720,
                        salt_lo_1720,
                        salt_hex_1720,
                    })
                    .map_err(|_| "Dory2 batch scheduler disconnected".to_string())?;
                drop(pre_enqueue_guard);
            }
            let mut streamer = Dory2ChannelStreamer1681::new(&self.vocab_bytes, tools_active);
            let mut final_tokens = Vec::new();
            let mut hit_stop = false;
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    Dory2BatchEvent1682::ReasoningToken(tok) => {
                        streamer.on_reasoning_token(tok, on_event);
                    }
                    Dory2BatchEvent1682::VisibleToken(tok) => {
                        streamer.on_visible_token(tok, on_event);
                    }
                    Dory2BatchEvent1682::Done {
                        token_ids,
                        hit_stop: hs,
                    } => {
                        final_tokens = token_ids;
                        hit_stop = hs;
                        break;
                    }
                    Dory2BatchEvent1682::Error(e) => return Err(e),
                }
            }
            let (reasoning_content, visible_text, tool_calls_json) =
                streamer.finalize(&req.tools, cancel.load(Ordering::Relaxed), on_event);
            let finish_reason = if !tool_calls_json.is_empty() {
                FinishReason::ToolCalls
            } else if hit_stop {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            let usage = OpenAiUsage::with_cached_tokens(prompt_len, final_tokens.len(), 0);
            return Ok(GenerationOutput {
                model: "nvidia-nemotron-labs-dory2.0-4b".to_string(),
                text: visible_text,
                reasoning_content,
                tool_calls_json,
                token_ids: final_tokens.into_iter().map(|t| t as usize).collect(),
                step_logit_bits: Vec::new(),
                prefill_chunks_executed: dory2_serve_prefill_chunks_1465_ir(prompt_len as u64, 0)
                    as usize,
                finish_reason,
                usage,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let Dory2EngineMode1682::Single(ref single_mtx) = self.mode else {
            unreachable!();
        };
        let mut guard = single_mtx
            .lock()
            .map_err(|_| "Dory2ServingBackend mutex poisoned".to_string())?;
        guard.gpu.bind_cuda_ctx()?;

        // Salt check: switch loop count or tenant `cache_salt` dynamically with zero reload
        // and strict live GPU KV/GDP isolation (`#1447`, `#1616`).
        let req_salt_tag = req.cache_salt_tag();
        let cur_salt = (req_loops, self.kv_mode, req_salt_tag);
        let salt_changed = guard.last_salt != cur_salt;
        if salt_changed {
            guard.gpu.set_num_loops(req_loops)?;
            guard.gpu.set_kv_mode(self.kv_mode);
            guard.gpu.reset()?;
            guard.last_salt = cur_salt;
        }

        let formatted_prompt = {
            let structured = req.structured_turns();
            if structured.is_empty() {
                guard.gpu.tokenizer().format_chat_turns(
                    &[leansonic_core::serving::ChatTurnRef {
                        role: "user",
                        content: &req.prompt,
                        reasoning_content: "",
                        tool_calls: &[],
                    }],
                    &req.tools,
                    req.tool_choice.as_ref(),
                    enable_thinking,
                )
            } else {
                guard.gpu.tokenizer().format_chat_turns(
                    &structured,
                    &req.tools,
                    req.tool_choice.as_ref(),
                    enable_thinking,
                )
            }
        };
        let prompt_ids = guard.gpu.tokenizer().encode(&formatted_prompt);
        let prompt_len = prompt_ids.len();
        if !dory2_serve_prompt_fits_ctx_1465_ir(prompt_len as u64, self.max_ctx as u64) {
            return Err(format!(
                "prompt length {prompt_len} exceeds Dory2 max_ctx {}",
                self.max_ctx
            ));
        }
        let max_new = dory2_serve_max_new_clamp_1465_ir(
            req.max_tokens as u64,
            prompt_len as u64,
            self.max_ctx as u64,
        ) as usize;

        let (mut grammar, mut rf_arbiter) =
            leansonic_core::serving::compile_request_response_format_1730(
                req,
                &self.grammar_vocab,
                DORY2_STOP_TOKENS.to_vec(),
                256,
            );

        let mut in_think = enable_thinking;
        let need_first_logits = dory2_serve_need_first_logits_1465_ir(
            grammar.is_some(),
            in_think,
            suppress_tool_call_tok,
        );
        // Issues `#1477` & `#1479`: estimate cached prefix using the exact same `need_first_logits`
        // and Row-7 long-resend eligibility predicates used during execution.
        let est_cached_host = guard
            .prefix_cache
            .find_best_for_grammar_with_salt(
                &prompt_ids,
                req_loops,
                self.kv_mode,
                req_salt_tag,
                true,
                need_first_logits,
            )
            .map_or(0, |s| s.tokens.len());
        let est_cached_row7 = if guard.gpu.can_hit_row7_resend(
            &prompt_ids,
            req_loops,
            self.kv_mode,
            true,
            need_first_logits,
        ) || guard.gpu.can_hit_row7_json_1509(
            &prompt_ids,
            req_loops,
            self.kv_mode,
            false,
            need_first_logits,
        ) {
            prompt_len
        } else {
            0
        };
        let est_cached_row6 = guard.gpu.row6_fork_hit_len(
            &prompt_ids,
            req_loops,
            self.kv_mode,
            true,
            need_first_logits,
            est_cached_host,
        );
        let est_cached = est_cached_host.max(est_cached_row7).max(est_cached_row6);
        let uncached_len = prompt_len.saturating_sub(est_cached);
        let cold_short_skip_enabled = std::env::var("DORY2_COLD_SHORT_SKIP_DRAFT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let keep_draft_for_resend = std::env::var("DORY2_KEEP_DRAFT_FOR_RESEND")
            .map(|v| v == "1")
            .unwrap_or(false);
        let has_any_reusable_1491 = guard.gpu.has_any_reusable_prefix_or_row7_1491(
            &prompt_ids,
            req_loops,
            self.kv_mode,
            need_first_logits,
            &guard.prefix_cache,
        );
        // Issue `#1491`: Skip the 38-layer draft cold prefill on uncacheable (`P > 16,384`)
        // cold prompts whose clamped output limit is `1` or `2` tokens (`use_spec = false` for
        // BOTH prefill and decode -> `0` draft prefill layers & `0` unsynced Row-7 saves).
        let skip_cold_draft_1491 = dory2_cold_long_short_out_skip_draft_1491_ir(
            prompt_len as u64,
            max_new as u64,
            req_loops as u64,
            self.draft_loops as u64,
            self.spec_enabled,
            grammar.is_some(),
            !req.tools.is_empty(),
            enable_thinking,
            true,
            has_any_reusable_1491,
            keep_draft_for_resend,
            cold_short_skip_enabled,
        );
        let tool_enforcer_opt = if forced_tool_choice {
            let forced_prefix = match req.tool_choice.as_ref() {
                Some(ToolChoice::NamedFunction(name)) => {
                    let mut p = vec![DORY2_TOK_TOOL_CALL as usize];
                    p.extend(
                        guard
                            .gpu
                            .tokenizer()
                            .encode(&format!("<function={name}>"))
                            .into_iter()
                            .map(|t| t as usize),
                    );
                    p
                }
                _ => Vec::new(),
            };
            Some(
                ToolChoiceEnforcer::new(
                    req.tool_choice.clone(),
                    vec![DORY2_TOK_TOOL_CALL as usize],
                    in_think,
                    Some(DORY2_TOK_THINK_END as usize),
                    forced_prefix,
                )
                .with_thinking_guard(!enable_thinking, vec![DORY2_TOK_THINK as usize]),
            )
        } else {
            None
        };
        let mut turn_pipe = ServingTurnPipeline::with_optional_controls(
            Dory2Dialect::new(in_think, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
            req.reasoning_budget_tokens,
            tool_enforcer_opt,
            !enable_thinking,
            max_new,
            Some(Arc::clone(&cancel)),
        );
        let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
            self.default_script_filter,
            req,
            &self.script_bitsets,
            DORY2_VOCAB_1423_SSOT,
            dory2_is_special_tok_1685,
            |id| self.tokenizer.decode_token_bytes(id),
        );
        let sf_enabled = turn_sf.is_enabled();
        let need_first_logits = (grammar.is_some() && !in_think)
            || suppress_tool_call_tok
            || turn_pipe.tool_enforcer_ref().is_some();
        let use_spec = !skip_cold_draft_1491
            && turn_pipe.tool_enforcer_ref().is_none()
            && dory2_tool_none_spec_eligible_1473_ir(
                req_loops as u64,
                self.draft_loops as u64,
                self.spec_enabled,
                grammar.is_some(),
                suppress_tool_call_tok,
            )
            && dory2_tool_none_spec_worth_draft_1473_ir(
                suppress_tool_call_tok,
                uncached_len as u64,
                max_new as u64,
            );

        let mut reasoning_ids: Vec<u32> = Vec::new();
        let mut visible_ids: Vec<u32> = Vec::new();
        let mut streamer = Dory2ChannelStreamer1681::new(&self.vocab_bytes, tools_active);

        // Issue `#1485`: When `max_tokens == 1` hits an exact same-engine `FullState` snapshot
        // (with `first_logits` present whenever `need_first_logits` is true and no salt switch),
        // answer directly from the host snapshot with `0` GPU transfers, `0` syncs, and `0`
        // mutations to GPU `pos` / `last_prompt_tokens` / `live_kv` / cache LRU order.
        let max1_host_enabled = !sf_enabled
            && turn_pipe.tool_enforcer_ref().is_none()
            && !(in_think && req.reasoning_budget_tokens == Some(0))
            && std::env::var("DORY2_MAX1_HOST_ANSWER")
                .map(|v| v != "0")
                .unwrap_or(true);
        let max1_host_sel = if max1_host_enabled {
            let eng_id = guard.gpu.engine_id();
            let snap_opt = guard.prefix_cache.find_exact_full_for_grammar_with_salt(
                &prompt_ids,
                req_loops,
                self.kv_mode,
                req_salt_tag,
                use_spec,
                need_first_logits,
            );
            let same_engine = snap_opt.is_some_and(|s| s.origin_engine_id == eng_id);
            let has_first_logits = snap_opt.is_some_and(|s| {
                s.first_logits
                    .as_ref()
                    .is_some_and(|l| l.len() == DORY2_VOCAB_1423_SSOT)
            });
            if dory2_max1_host_answer_eligible_1485_ir(
                max_new as u64,
                snap_opt.is_some(),
                same_engine,
                need_first_logits,
                has_first_logits,
                salt_changed,
            ) {
                let snap = snap_opt.expect("checked by dory2_max1_host_answer_eligible_1485_ir");
                let tok = select_first_token_from_host_1485(
                    snap.first_tok,
                    snap.first_logits.as_deref(),
                    grammar.as_mut(),
                    &rf_arbiter,
                    in_think,
                    suppress_tool_call_tok,
                );
                Some(tok)
            } else {
                None
            }
        } else {
            None
        };

        let (all_generated, hit_stop, cached_tokens) = if let Some(first_tok_host) = max1_host_sel {
            let mut gen = Vec::with_capacity(1);
            let mut stopped = false;
            let (dec, keep_tok) = dory2_observe_and_stream_token_1681(
                &mut turn_pipe,
                first_tok_host,
                &mut in_think,
                &mut reasoning_ids,
                &mut visible_ids,
                Some((&mut grammar, &mut rf_arbiter)),
                &mut streamer,
                on_event,
            );
            match dec {
                TurnStepDecision::StopEos => stopped = true,
                TurnStepDecision::Cancelled => {}
                _ => {
                    if keep_tok {
                        gen.push(first_tok_host);
                    }
                }
            }
            (gen, stopped, prompt_len)
        } else {
            let (first_tok, cached_tokens, first_logits_opt) = {
                let st = &mut *guard;
                st.gpu.prefill_with_prefix_cache_for_grammar_with_salt(
                    &prompt_ids,
                    use_spec,
                    need_first_logits,
                    req_salt_tag,
                    &mut st.prefix_cache,
                )?
            };

            let (all_generated, hit_stop) = if grammar.is_some() {
                let mut gen = Vec::with_capacity(max_new.min(4096));
                let mut cur = if !in_think {
                    let mut logits = match first_logits_opt {
                        Some(fl) => fl,
                        None => guard.gpu.read_last_logits()?,
                    };
                    if suppress_tool_call_tok {
                        leansonic_core::serving::mask_logits_for_tool_choice_none(
                            &mut logits,
                            Some(&ToolChoice::None),
                            &[DORY2_TOK_TOOL_CALL as usize],
                        );
                    }
                    let base_bs = rf_arbiter
                        .effective_allow_bitset(
                            grammar.as_mut().unwrap(),
                            false,
                            false,
                            &[DORY2_TOK_TOOL_CALL],
                        )
                        .unwrap();
                    let chosen = if let Some(sf_bs) = turn_sf.active_bitset() {
                        let eff = base_bs.intersect_if_nonempty(sf_bs);
                        masked_argmax_dory2(&logits, &eff)
                    } else {
                        masked_argmax_dory2(&logits, &base_bs)
                    };
                    let _ =
                        turn_sf.observe_emitted_token(chosen, dory2_is_special_tok_1685, |id| {
                            self.vocab_bytes
                                .get(id as usize)
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                        });
                    chosen
                } else if sf_enabled {
                    let mut fl_slot = first_logits_opt;
                    turn_sf.filter_and_observe_token(
                        first_tok,
                        DORY2_TOK_IM_END,
                        dory2_is_special_tok_1685,
                        |id| {
                            self.vocab_bytes
                                .get(id as usize)
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                        },
                        || match fl_slot.take() {
                            Some(fl) => Ok(fl),
                            None => guard.gpu.read_last_logits(),
                        },
                    )?
                } else {
                    first_tok
                };
                let mut stopped = false;
                while gen.len() < max_new && !cancel.load(Ordering::Relaxed) {
                    let (dec, keep_tok) = dory2_observe_and_stream_token_1681(
                        &mut turn_pipe,
                        cur,
                        &mut in_think,
                        &mut reasoning_ids,
                        &mut visible_ids,
                        Some((&mut grammar, &mut rf_arbiter)),
                        &mut streamer,
                        on_event,
                    );
                    match dec {
                        TurnStepDecision::StopEos => {
                            stopped = true;
                            break;
                        }
                        TurnStepDecision::Cancelled => break,
                        TurnStepDecision::ForceCloseThinking => {
                            if keep_tok {
                                gen.push(cur);
                                if gen.len() >= max_new {
                                    break;
                                }
                                let _ = guard.gpu.forward_token(cur)?;
                            }
                            let close_dec = dory2_observe_and_stream_token_1681(
                                &mut turn_pipe,
                                DORY2_TOK_THINK_END,
                                &mut in_think,
                                &mut reasoning_ids,
                                &mut visible_ids,
                                None,
                                &mut streamer,
                                on_event,
                            )
                            .0;
                            gen.push(DORY2_TOK_THINK_END);
                            if gen.len() >= max_new
                                || matches!(
                                    close_dec,
                                    TurnStepDecision::StopLength | TurnStepDecision::Cancelled
                                )
                            {
                                break;
                            }
                            cur = if let Some(ref mut cg) = grammar {
                                let mut bs = rf_arbiter
                                    .effective_allow_bitset(
                                        cg,
                                        false,
                                        false,
                                        &[DORY2_TOK_TOOL_CALL],
                                    )
                                    .unwrap();
                                if suppress_tool_call_tok {
                                    bs.disallow(DORY2_TOK_TOOL_CALL as usize);
                                }
                                guard
                                    .gpu
                                    .forward_token_sparse_masked_1484(DORY2_TOK_THINK_END, &bs)?
                            } else {
                                guard.gpu.forward_token(DORY2_TOK_THINK_END)?
                            };
                            continue;
                        }
                        TurnStepDecision::StopLength => {
                            if keep_tok {
                                gen.push(cur);
                            }
                            break;
                        }
                        TurnStepDecision::Continue => {
                            if keep_tok {
                                gen.push(cur);
                            }
                        }
                    }
                    if gen.len() >= max_new {
                        break;
                    }
                    // Issue `#1480` + `#1484`: When outside `<think>` and grammar can propose 2..=6
                    // deterministic structural tokens, verify the batch in ONE target pass (`#1480`);
                    // otherwise run direct sparse masked Q8 LM head + 1,024-CTA argmax (`#1484`)!
                    if !sf_enabled
                        && !in_think
                        && self.spec_enabled
                        && req_loops == 4
                        && !rf_arbiter.unions_tool_opener(in_think, false)
                        && grammar.is_some()
                    {
                        let rem_now = max_new - gen.len();
                        let (g_drafts, g_masks) = Dory2GpuEngine::propose_grammar_draft_window_1480(
                            grammar.as_mut().unwrap(),
                            rem_now.saturating_sub(1),
                            suppress_tool_call_tok,
                        );
                        if g_drafts.len() >= 2 {
                            if let Some(emitted) = guard
                                .gpu
                                .verify_grammar_batch_1480(cur, &g_drafts, &g_masks, rem_now)?
                            {
                                let last_idx = emitted.len() - 1;
                                for &tok in &emitted[..last_idx] {
                                    let (b_dec, b_keep) = dory2_observe_and_stream_token_1681(
                                        &mut turn_pipe,
                                        tok,
                                        &mut in_think,
                                        &mut reasoning_ids,
                                        &mut visible_ids,
                                        Some((&mut grammar, &mut rf_arbiter)),
                                        &mut streamer,
                                        on_event,
                                    );
                                    if b_dec == TurnStepDecision::StopEos {
                                        stopped = true;
                                        break;
                                    }
                                    if b_dec == TurnStepDecision::Cancelled {
                                        break;
                                    }
                                    if b_keep {
                                        gen.push(tok);
                                    }
                                    if b_dec == TurnStepDecision::StopLength {
                                        break;
                                    }
                                }
                                if stopped || gen.len() >= max_new || cancel.load(Ordering::Relaxed)
                                {
                                    break;
                                }
                                cur = emitted[last_idx];
                                continue;
                            }
                        }
                    }
                    cur = if !in_think {
                        if let Some(base_bs) = grammar.as_mut().and_then(|cg| {
                            rf_arbiter.effective_allow_bitset(
                                cg,
                                false,
                                false,
                                &[DORY2_TOK_TOOL_CALL],
                            )
                        }) {
                            let chosen =
                                if suppress_tool_call_tok || turn_sf.active_bitset().is_some() {
                                    let mut bs = match turn_sf.active_bitset() {
                                        Some(sf_bs) => base_bs.intersect_if_nonempty(sf_bs),
                                        None => base_bs,
                                    };
                                    if suppress_tool_call_tok {
                                        bs.disallow(DORY2_TOK_TOOL_CALL as usize);
                                    }
                                    guard.gpu.forward_token_sparse_masked_1484(cur, &bs)?
                                } else {
                                    guard.gpu.forward_token_sparse_masked_1484(cur, &base_bs)?
                                };
                            let _ = turn_sf.observe_emitted_token(
                                chosen,
                                dory2_is_special_tok_1685,
                                |id| {
                                    self.vocab_bytes
                                        .get(id as usize)
                                        .map(Vec::as_slice)
                                        .unwrap_or(&[])
                                },
                            );
                            chosen
                        } else {
                            let raw_next = guard.gpu.forward_token(cur)?;
                            if sf_enabled {
                                turn_sf.filter_and_observe_token(
                                    raw_next,
                                    DORY2_TOK_IM_END,
                                    dory2_is_special_tok_1685,
                                    |id| {
                                        self.vocab_bytes
                                            .get(id as usize)
                                            .map(Vec::as_slice)
                                            .unwrap_or(&[])
                                    },
                                    || guard.gpu.read_last_logits(),
                                )?
                            } else {
                                raw_next
                            }
                        }
                    } else {
                        let raw_next = guard.gpu.forward_token(cur)?;
                        if sf_enabled {
                            turn_sf.filter_and_observe_token(
                                raw_next,
                                DORY2_TOK_IM_END,
                                dory2_is_special_tok_1685,
                                |id| {
                                    self.vocab_bytes
                                        .get(id as usize)
                                        .map(Vec::as_slice)
                                        .unwrap_or(&[])
                                },
                                || guard.gpu.read_last_logits(),
                            )?
                        } else {
                            raw_next
                        }
                    };
                }
                (gen, stopped)
            } else {
                // Issue `#1473`: Both normal and `tool_choice="none"` (static forbidden ID 14) share
                // the unified `loop_draft` + `Suffix` verify loop with pre-acceptance forbidden-ID
                // exclusion and explicit `use_spec` enforcement (`--spec 0` stays Solo!).
                let forbidden_tok = if suppress_tool_call_tok {
                    Some(DORY2_TOK_TOOL_CALL)
                } else {
                    None
                };
                // Issue `#1502`: If `ToolChoice::Required` / `NamedFunction` is active, run
                // Lean-governed step enforcement (allowing `<think>...</think>` to complete first
                // when `enable_thinking = true`) before handing off remaining tokens to fast decode.
                let mut pre_gen: Vec<u32> = Vec::new();
                let mut stopped_early = false;
                let mut first_logits_slot = first_logits_opt;
                let mut cur_tok = if turn_pipe.is_tool_forcing_active() {
                    let mut logits = match first_logits_slot.take() {
                        Some(fl) => fl,
                        None => guard.gpu.read_last_logits()?,
                    };
                    turn_pipe
                        .select_forced_token_from_logits(&mut logits, DORY2_TOK_IM_END as usize)
                        .unwrap_or(first_tok)
                } else if suppress_tool_call_tok && first_tok == DORY2_TOK_TOOL_CALL {
                    let mut logits = match first_logits_slot.take() {
                        Some(fl) => fl,
                        None => guard.gpu.read_last_logits()?,
                    };
                    let chosen = if let Some(sf_bs) = turn_sf.active_bitset() {
                        leansonic_core::serving::mask_logits_for_tool_choice_none(
                            &mut logits,
                            Some(&ToolChoice::None),
                            &[DORY2_TOK_TOOL_CALL as usize],
                        );
                        masked_argmax_dory2(&logits, sf_bs)
                    } else {
                        argmax_excluding_tok_1473(&logits, forbidden_tok, DORY2_TOK_IM_END)
                    };
                    let _ =
                        turn_sf.observe_emitted_token(chosen, dory2_is_special_tok_1685, |id| {
                            self.vocab_bytes
                                .get(id as usize)
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                        });
                    chosen
                } else if sf_enabled {
                    turn_sf.filter_and_observe_token(
                        first_tok,
                        DORY2_TOK_IM_END,
                        dory2_is_special_tok_1685,
                        |id| {
                            self.vocab_bytes
                                .get(id as usize)
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                        },
                        || {
                            let mut v = match first_logits_slot.take() {
                                Some(fl) => fl,
                                None => guard.gpu.read_last_logits()?,
                            };
                            if suppress_tool_call_tok {
                                leansonic_core::serving::mask_logits_for_tool_choice_none(
                                    &mut v,
                                    Some(&ToolChoice::None),
                                    &[DORY2_TOK_TOOL_CALL as usize],
                                );
                            }
                            Ok(v)
                        },
                    )?
                } else {
                    first_tok
                };
                if turn_pipe.tool_enforcer_ref().is_some() {
                    while turn_pipe.is_tool_forcing_active()
                        && pre_gen.len() < max_new
                        && !turn_pipe.is_cancelled()
                    {
                        let (dec, keep_tok) = dory2_observe_and_stream_token_1681(
                            &mut turn_pipe,
                            cur_tok,
                            &mut in_think,
                            &mut reasoning_ids,
                            &mut visible_ids,
                            None,
                            &mut streamer,
                            on_event,
                        );
                        match dec {
                            TurnStepDecision::StopEos => {
                                stopped_early = true;
                                break;
                            }
                            TurnStepDecision::Cancelled => break,
                            TurnStepDecision::ForceCloseThinking => {
                                if keep_tok {
                                    pre_gen.push(cur_tok);
                                    if pre_gen.len() >= max_new {
                                        break;
                                    }
                                    let _ = guard.gpu.forward_token(cur_tok)?;
                                }
                                let close_dec = dory2_observe_and_stream_token_1681(
                                    &mut turn_pipe,
                                    DORY2_TOK_THINK_END,
                                    &mut in_think,
                                    &mut reasoning_ids,
                                    &mut visible_ids,
                                    None,
                                    &mut streamer,
                                    on_event,
                                )
                                .0;
                                pre_gen.push(DORY2_TOK_THINK_END);
                                if pre_gen.len() >= max_new
                                    || matches!(
                                        close_dec,
                                        TurnStepDecision::StopLength | TurnStepDecision::Cancelled
                                    )
                                {
                                    break;
                                }
                                let bs_opt = turn_pipe
                                    .tool_enforcer_ref()
                                    .and_then(|enf| enf.step_allow_bitset(DORY2_VOCAB_1423_SSOT));
                                cur_tok = if let Some(bs) = bs_opt {
                                    guard.gpu.forward_token_sparse_masked_1484(
                                        DORY2_TOK_THINK_END,
                                        &bs,
                                    )?
                                } else {
                                    guard.gpu.forward_token(DORY2_TOK_THINK_END)?
                                };
                                continue;
                            }
                            TurnStepDecision::StopLength => {
                                if keep_tok {
                                    pre_gen.push(cur_tok);
                                }
                                break;
                            }
                            TurnStepDecision::Continue => {
                                if keep_tok {
                                    pre_gen.push(cur_tok);
                                }
                            }
                        }
                        if pre_gen.len() >= max_new {
                            break;
                        }
                        // Issue `#1514`: Batch-verify 3..=7 forced NamedFunction prefix IDs in 1 pass
                        // using shared 8-slot `draft_toks_dev` + 1 warp/row Q8 projection (`+0 B` VRAM).
                        let rem_out = max_new - pre_gen.len();
                        let forbid_think_ids = if !enable_thinking {
                            &[DORY2_TOK_THINK as usize][..]
                        } else {
                            &[][..]
                        };
                        let (step_mode, rem_pfx) = {
                            let enf = turn_pipe.tool_enforcer_ref().unwrap();
                            (enf.step_mode(), enf.remaining_forced_prefix().to_vec())
                        };
                        if let Some(emitted) = guard.gpu.verify_named_tool_batch_1514(
                            cur_tok,
                            step_mode,
                            &rem_pfx,
                            rem_out,
                            self.spec_enabled,
                            suppress_tool_call_tok,
                            forbid_think_ids,
                            Some(DORY2_TOK_THINK_END as usize),
                        )? {
                            let n_em = emitted.len();
                            for &tok in &emitted[..n_em - 1] {
                                let (b_dec, b_keep) = dory2_observe_and_stream_token_1681(
                                    &mut turn_pipe,
                                    tok,
                                    &mut in_think,
                                    &mut reasoning_ids,
                                    &mut visible_ids,
                                    None,
                                    &mut streamer,
                                    on_event,
                                );
                                if b_dec == TurnStepDecision::StopEos {
                                    stopped_early = true;
                                    break;
                                }
                                if b_dec == TurnStepDecision::Cancelled {
                                    break;
                                }
                                if b_keep {
                                    pre_gen.push(tok);
                                }
                                if b_dec == TurnStepDecision::StopLength {
                                    break;
                                }
                            }
                            if stopped_early || pre_gen.len() >= max_new || turn_pipe.is_cancelled()
                            {
                                break;
                            }
                            cur_tok = emitted[n_em - 1];
                        } else {
                            let bs_opt = turn_pipe
                                .tool_enforcer_ref()
                                .and_then(|enf| enf.step_allow_bitset(DORY2_VOCAB_1423_SSOT));
                            cur_tok = if let Some(bs) = bs_opt {
                                guard.gpu.forward_token_sparse_masked_1484(cur_tok, &bs)?
                            } else {
                                guard.gpu.forward_token(cur_tok)?
                            };
                        }
                    }
                }
                if stopped_early || pre_gen.len() >= max_new {
                    (pre_gen, stopped_early)
                } else {
                    // Issue `#1605`: Enforce Lean-verified `ServingTurnPipeline::observe_token`
                    // reasoning budget across both speculative `loop_draft` and Solo decode.
                    // When a thinking budget is active while `in_think`, cap each speculative
                    // phase to `rem_budget.min(rem_max)` so multi-token verify rounds can never
                    // overshoot `reasoning_budget_tokens`, then force-inject `DORY2_TOK_THINK_END`
                    // with draft-state sync so answer tokens resume cleanly at full speed.
                    let mut stopped_final = false;
                    while pre_gen.len() < max_new && !turn_pipe.is_cancelled() {
                        let rem_max = max_new - pre_gen.len();
                        let rem_budget_opt = if in_think {
                            turn_pipe.budget_guard.remaining_thinking()
                        } else {
                            None
                        };
                        if rem_budget_opt == Some(0) {
                            let (dec, _keep) = dory2_observe_and_stream_token_1681(
                                &mut turn_pipe,
                                cur_tok,
                                &mut in_think,
                                &mut reasoning_ids,
                                &mut visible_ids,
                                None,
                                &mut streamer,
                                on_event,
                            );
                            if dec == TurnStepDecision::StopEos {
                                stopped_final = true;
                                break;
                            }
                            let close_dec = dory2_observe_and_stream_token_1681(
                                &mut turn_pipe,
                                DORY2_TOK_THINK_END,
                                &mut in_think,
                                &mut reasoning_ids,
                                &mut visible_ids,
                                None,
                                &mut streamer,
                                on_event,
                            )
                            .0;
                            pre_gen.push(DORY2_TOK_THINK_END);
                            if pre_gen.len() >= max_new
                                || matches!(
                                    close_dec,
                                    TurnStepDecision::StopLength | TurnStepDecision::Cancelled
                                )
                            {
                                break;
                            }
                            cur_tok = guard.gpu.forward_token_with_draft_sync_1605(
                                DORY2_TOK_THINK_END,
                                use_spec,
                                forbidden_tok,
                            )?;
                            continue;
                        }
                        let phase_max = match rem_budget_opt {
                            Some(b) => b.min(rem_max),
                            None => rem_max,
                        };
                        let mut force_close_pending = false;
                        let vocab_ref = &self.vocab_bytes;
                        let mut rf = |eng: &Dory2GpuEngine, row: usize, cand: u32| {
                            turn_sf.filter_and_observe_token(
                                cand,
                                DORY2_TOK_IM_END,
                                dory2_is_special_tok_1685,
                                |id| vocab_ref.get(id as usize).map(Vec::as_slice).unwrap_or(&[]),
                                || {
                                    let mut v = eng.read_verify_row_logits_1685(row)?;
                                    if suppress_tool_call_tok {
                                        leansonic_core::serving::mask_logits_for_tool_choice_none(
                                            &mut v,
                                            Some(&ToolChoice::None),
                                            &[DORY2_TOK_TOOL_CALL as usize],
                                        );
                                    }
                                    Ok(v)
                                },
                            )
                        };
                        let rf_opt: leansonic_core::serving::RowScriptFilter1685<
                            '_,
                            Dory2GpuEngine,
                            usize,
                        > = if sf_enabled { Some(&mut rf) } else { None };
                        let (mut rest_gen, stopped, _stats) =
                            guard.gpu.decode_loop_draft_streaming_with_filter_1685(
                                cur_tok,
                                phase_max,
                                self.gamma,
                                &DORY2_STOP_TOKENS,
                                &cancel,
                                use_spec,
                                forbidden_tok,
                                rf_opt,
                                |tok| {
                                    let (dec, _keep) = dory2_observe_and_stream_token_1681(
                                        &mut turn_pipe,
                                        tok,
                                        &mut in_think,
                                        &mut reasoning_ids,
                                        &mut visible_ids,
                                        None,
                                        &mut streamer,
                                        on_event,
                                    );
                                    if dec == TurnStepDecision::ForceCloseThinking {
                                        force_close_pending = true;
                                    }
                                },
                            )?;
                        let last_emitted = rest_gen.last().copied();
                        pre_gen.append(&mut rest_gen);
                        if stopped {
                            stopped_final = true;
                            break;
                        }
                        if pre_gen.len() >= max_new || turn_pipe.is_cancelled() {
                            break;
                        }
                        let Some(last_tok) = last_emitted else {
                            break;
                        };
                        if force_close_pending {
                            let _ = guard
                                .gpu
                                .forward_token_with_draft_sync_1605(last_tok, use_spec, None)?;
                            let close_dec = dory2_observe_and_stream_token_1681(
                                &mut turn_pipe,
                                DORY2_TOK_THINK_END,
                                &mut in_think,
                                &mut reasoning_ids,
                                &mut visible_ids,
                                None,
                                &mut streamer,
                                on_event,
                            )
                            .0;
                            pre_gen.push(DORY2_TOK_THINK_END);
                            if pre_gen.len() >= max_new
                                || matches!(
                                    close_dec,
                                    TurnStepDecision::StopLength | TurnStepDecision::Cancelled
                                )
                            {
                                break;
                            }
                            cur_tok = guard.gpu.forward_token_with_draft_sync_1605(
                                DORY2_TOK_THINK_END,
                                use_spec,
                                forbidden_tok,
                            )?;
                        } else if rem_budget_opt.is_some() {
                            // Model closed `</think>` naturally before hitting `rem_budget` and
                            // completed the bounded phase; advance `last_tok` and resume full decode.
                            cur_tok = guard.gpu.forward_token_with_draft_sync_1605(
                                last_tok,
                                use_spec,
                                forbidden_tok,
                            )?;
                        } else {
                            break;
                        }
                    }
                    (pre_gen, stopped_final)
                }
            };
            (all_generated, hit_stop, cached_tokens)
        };

        drop(guard);
        let (reasoning_content, visible_text, tool_calls_json) =
            streamer.finalize(&req.tools, cancel.load(Ordering::Relaxed), on_event);

        let finish_reason = if !tool_calls_json.is_empty() {
            FinishReason::ToolCalls
        } else if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };

        let usage = OpenAiUsage::with_cached_tokens(prompt_len, all_generated.len(), cached_tokens);
        Ok(GenerationOutput {
            model: "nvidia-nemotron-labs-dory2.0-4b".to_string(),
            text: visible_text,
            reasoning_content,
            tool_calls_json,
            token_ids: all_generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: dory2_serve_prefill_chunks_1465_ir(
                prompt_len as u64,
                cached_tokens as u64,
            ) as usize,
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Issue `#1681`: Incremental UTF-8 channel delta streamer for `Dory2ServingBackend`,
/// backed by Lean 4 `LowRustIR` `dory2_stream_latch_tool_xml_1681_ir` and
/// `dory2_stream_safe_vis_limit_1681_ir`:
/// - Flushes complete UTF-8 codepoints immediately per committed token when `!tools_active`
///   (`0 B` holdback, solving the `200×` end-of-turn SSE buffering TTFT defect).
/// - When `tools_active`, holds back at most `<= 10 B` (`"<tool_call>".len() - 1`) on trailing
///   prefixes of `"<tool_call>"` and latches at `open_tag_pos` once `DORY2_TOK_TOOL_CALL` or
///   `"<tool_call>"` appears so `0` raw XML bytes ever leak to `StreamDelta::Visible`.
pub(crate) struct Dory2ChannelStreamer1681<'a> {
    vocab_bytes: &'a [Vec<u8>],
    tools_active: bool,
    reasoning_bytes: Vec<u8>,
    think_cursor: usize,
    think_started: bool,
    visible_bytes: Vec<u8>,
    vis_cursor: usize,
    vis_started: bool,
    streamed_vis_text: String,
    latched_tool_xml: bool,
    open_tag_pos: usize,
}

impl<'a> Dory2ChannelStreamer1681<'a> {
    const TOOL_OPEN_TAG: &'static [u8] =
        leansonic_core::generated_spec::DORY2_TOOL_OPEN_TAG_LIT_1668_SSOT;

    pub(crate) fn new(vocab_bytes: &'a [Vec<u8>], tools_active: bool) -> Self {
        debug_assert_eq!(
            Self::TOOL_OPEN_TAG.len(),
            DORY2_TOOL_OPEN_TAG_BYTES_1681_SSOT
        );
        Self {
            vocab_bytes,
            tools_active,
            reasoning_bytes: Vec::new(),
            think_cursor: 0,
            think_started: false,
            visible_bytes: Vec::new(),
            vis_cursor: 0,
            vis_started: false,
            streamed_vis_text: String::new(),
            latched_tool_xml: false,
            open_tag_pos: 0,
        }
    }

    #[inline]
    fn token_bytes(&self, tok: u32) -> &'a [u8] {
        self.vocab_bytes
            .get(tok as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    fn is_ascii_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\n' | b'\r' | b'\t')
    }

    pub(crate) fn on_reasoning_token(
        &mut self,
        tok: u32,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) {
        self.reasoning_bytes
            .extend_from_slice(self.token_bytes(tok));
        if !self.think_started {
            while self.think_cursor < self.reasoning_bytes.len()
                && Self::is_ascii_ws(self.reasoning_bytes[self.think_cursor])
            {
                self.think_cursor += 1;
            }
            if self.think_cursor < self.reasoning_bytes.len() {
                self.think_started = true;
            }
        }
        if self.think_cursor < self.reasoning_bytes.len() {
            let mut chunk_buf = Vec::new();
            if let Ok(consumed) =
                crate::write_utf8_prefix(&mut chunk_buf, &self.reasoning_bytes[self.think_cursor..])
            {
                if consumed > 0 {
                    self.think_cursor += consumed;
                    if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                        on_event(StreamDelta::Reasoning(s));
                    }
                }
            }
        }
    }

    pub(crate) fn on_visible_token(&mut self, tok: u32, on_event: &mut dyn FnMut(StreamDelta<'_>)) {
        let saw_tool_tok = tok == DORY2_TOK_TOOL_CALL;
        if self.tools_active && !self.latched_tool_xml && saw_tool_tok {
            self.open_tag_pos = self.visible_bytes.len();
        }
        self.visible_bytes.extend_from_slice(self.token_bytes(tok));
        if !self.vis_started {
            let ws_bound = if self.tools_active && (self.latched_tool_xml || saw_tool_tok) {
                self.open_tag_pos.min(self.visible_bytes.len())
            } else {
                self.visible_bytes.len()
            };
            while self.vis_cursor < ws_bound
                && Self::is_ascii_ws(self.visible_bytes[self.vis_cursor])
            {
                self.vis_cursor += 1;
            }
            if self.vis_cursor < ws_bound {
                self.vis_started = true;
            }
        }

        let mut found_open_tag = false;
        let mut tail_lt_holdback = 0usize;
        if self.tools_active && !self.latched_tool_xml {
            let scan_start = self
                .vis_cursor
                .saturating_sub(DORY2_TOOL_TAG_HOLDBACK_BYTES_1681_SSOT);
            if self.visible_bytes.len().saturating_sub(scan_start)
                >= DORY2_TOOL_OPEN_TAG_BYTES_1681_SSOT
            {
                if let Some(rel) = self.visible_bytes[scan_start..]
                    .windows(DORY2_TOOL_OPEN_TAG_BYTES_1681_SSOT)
                    .position(|w| w == Self::TOOL_OPEN_TAG)
                {
                    found_open_tag = true;
                    self.open_tag_pos = (scan_start + rel).max(self.vis_cursor);
                }
            }
            if !found_open_tag && !saw_tool_tok {
                let avail = self.visible_bytes.len().saturating_sub(self.vis_cursor);
                let max_hb = avail.min(DORY2_TOOL_TAG_HOLDBACK_BYTES_1681_SSOT);
                for hb in (1..=max_hb).rev() {
                    let tail = &self.visible_bytes[self.visible_bytes.len() - hb..];
                    if Self::TOOL_OPEN_TAG.starts_with(tail) {
                        tail_lt_holdback = hb;
                        break;
                    }
                }
            }
        }

        self.latched_tool_xml = dory2_stream_latch_tool_xml_1681_ir(
            self.tools_active,
            self.latched_tool_xml,
            saw_tool_tok,
            found_open_tag,
        );
        let safe_limit = dory2_stream_safe_vis_limit_1681_ir(
            self.tools_active,
            self.latched_tool_xml,
            self.visible_bytes.len() as u64,
            self.vis_cursor as u64,
            self.open_tag_pos as u64,
            tail_lt_holdback as u64,
        ) as usize;

        if self.vis_cursor < safe_limit {
            let mut chunk_buf = Vec::new();
            if let Ok(consumed) = crate::write_utf8_prefix(
                &mut chunk_buf,
                &self.visible_bytes[self.vis_cursor..safe_limit],
            ) {
                if consumed > 0 {
                    self.vis_cursor += consumed;
                    if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                        self.streamed_vis_text.push_str(s);
                        on_event(StreamDelta::Visible(s));
                    }
                }
            }
        }
    }

    pub(crate) fn finalize(
        self,
        tools: &[OpenAiToolDef],
        cancelled: bool,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> (String, String, Vec<String>) {
        if !cancelled && self.think_cursor < self.reasoning_bytes.len() {
            let tail = String::from_utf8_lossy(&self.reasoning_bytes[self.think_cursor..]);
            let tail_t = if self.think_started {
                tail.trim_end()
            } else {
                tail.trim()
            };
            if !tail_t.is_empty() {
                on_event(StreamDelta::Reasoning(tail_t));
            }
        }
        let reasoning_content = String::from_utf8_lossy(&self.reasoning_bytes)
            .trim()
            .to_string();
        let raw_visible = String::from_utf8_lossy(&self.visible_bytes);
        let (visible_text, tool_calls_json) = if self.tools_active {
            parse_dory2_xml_tool_calls_for_tools(&raw_visible, tools)
        } else {
            (raw_visible.trim().to_string(), Vec::new())
        };

        if !cancelled {
            if !self.tools_active {
                if self.vis_cursor < self.visible_bytes.len() {
                    let tail = String::from_utf8_lossy(&self.visible_bytes[self.vis_cursor..]);
                    let tail_t = if self.vis_started {
                        tail.trim_end()
                    } else {
                        tail.trim()
                    };
                    if !tail_t.is_empty() {
                        on_event(StreamDelta::Visible(tail_t));
                    }
                }
            } else {
                let emitted_trimmed = self.streamed_vis_text.trim_end();
                if visible_text.len() > emitted_trimmed.len()
                    && visible_text.starts_with(emitted_trimmed)
                {
                    let rem_vis = &visible_text[emitted_trimmed.len()..];
                    if !rem_vis.is_empty() {
                        on_event(StreamDelta::Visible(rem_vis));
                    }
                } else if emitted_trimmed.is_empty() && !visible_text.is_empty() {
                    on_event(StreamDelta::Visible(&visible_text));
                }
            }
        }

        (reasoning_content, visible_text, tool_calls_json)
    }
}

/// Issue `#1681`: Observes a committed Dory2 token via `dory2_observe_committed_token_1605` and
/// immediately emits any newly completed UTF-8 reasoning/visible delta to `on_event`.
#[allow(clippy::too_many_arguments)]
fn dory2_observe_and_stream_token_1681(
    turn_pipe: &mut ServingTurnPipeline<Dory2Dialect>,
    tok: u32,
    in_think: &mut bool,
    reasoning_ids: &mut Vec<u32>,
    visible_ids: &mut Vec<u32>,
    grammar_and_arbiter: Option<(
        &mut Option<CompiledGrammar>,
        &mut leansonic_core::serving::ResponseFormatToolArbiter1730,
    )>,
    streamer: &mut Dory2ChannelStreamer1681<'_>,
    on_event: &mut dyn FnMut(StreamDelta<'_>),
) -> (TurnStepDecision, bool) {
    let prev_r = reasoning_ids.len();
    let prev_v = visible_ids.len();
    let res = dory2_observe_committed_token_1605(
        turn_pipe,
        tok,
        in_think,
        reasoning_ids,
        visible_ids,
        grammar_and_arbiter,
    );
    if reasoning_ids.len() > prev_r {
        streamer.on_reasoning_token(tok, on_event);
    }
    if visible_ids.len() > prev_v {
        streamer.on_visible_token(tok, on_event);
    }
    res
}

/// Issue `#1605`: Unified Lean-governed per-token observation & thinking-budget enforcement
/// shared across all Dory2 decode paths (normal/speculative, grammar-constrained, forced
/// `ToolChoice`, and `max_tokens == 1` host answer).
///
/// Returns `(decision, keep_token)`. When `budget == Some(0)` triggers `ForceCloseThinking`
/// before emitting any thinking token, `keep_token` is `false` so callers inject
/// `DORY2_TOK_THINK_END` immediately with `reasoning_ids.len() == 0`.
fn dory2_observe_committed_token_1605(
    turn_pipe: &mut ServingTurnPipeline<Dory2Dialect>,
    tok: u32,
    in_think: &mut bool,
    reasoning_ids: &mut Vec<u32>,
    visible_ids: &mut Vec<u32>,
    grammar_and_arbiter: Option<(
        &mut Option<CompiledGrammar>,
        &mut leansonic_core::serving::ResponseFormatToolArbiter1730,
    )>,
) -> (TurnStepDecision, bool) {
    turn_pipe.dialect.in_thinking = *in_think;
    let prev_emitted = turn_pipe.budget_guard.emitted_thinking_tokens();
    let dec = turn_pipe.observe_token_with_bytes(tok, &[]);
    if matches!(dec, TurnStepDecision::Cancelled | TurnStepDecision::StopEos) {
        return (dec, false);
    }
    if *in_think
        && tok != DORY2_TOK_THINK
        && tok != DORY2_TOK_THINK_END
        && dec == TurnStepDecision::ForceCloseThinking
        && turn_pipe.budget_guard.emitted_thinking_tokens() == prev_emitted
    {
        // `reasoning_budget_tokens == Some(0)`: zero thinking tokens permitted.
        turn_pipe.generated_tokens = turn_pipe.generated_tokens.saturating_sub(1);
        *in_think = false;
        turn_pipe.dialect.in_thinking = false;
        return (TurnStepDecision::ForceCloseThinking, false);
    }
    if tok == DORY2_TOK_THINK {
        if !turn_pipe.forbid_thinking && !turn_pipe.budget_guard.is_closed() {
            *in_think = true;
            turn_pipe.dialect.in_thinking = true;
        }
    } else if tok == DORY2_TOK_THINK_END {
        *in_think = false;
        turn_pipe.dialect.in_thinking = false;
    } else if *in_think {
        reasoning_ids.push(tok);
    } else {
        if let Some((g_opt, arb)) = grammar_and_arbiter {
            arb.observe_committed_token(g_opt, tok, false, &[DORY2_TOK_TOOL_CALL]);
        }
        visible_ids.push(tok);
    }
    if dec == TurnStepDecision::ForceCloseThinking {
        *in_think = false;
        turn_pipe.dialect.in_thinking = false;
    }
    (dec, true)
}

/// Issue `#1485`: Pure host-side first-token selection from an immutable `FullState` snapshot
/// (`0` GPU calls, `0` mutation of `first_logits`, cloning only if `suppress_tool_call_tok` must
/// mask ID `14` alongside a grammar bitset).
fn select_first_token_from_host_1485(
    first_tok: u32,
    first_logits: Option<&[f32]>,
    grammar: Option<&mut CompiledGrammar>,
    rf_arbiter: &leansonic_core::serving::ResponseFormatToolArbiter1730,
    in_think: bool,
    suppress_tool_call_tok: bool,
) -> u32 {
    if let Some(cg) = grammar {
        if let Some(base_bs) =
            rf_arbiter.effective_allow_bitset(cg, in_think, false, &[DORY2_TOK_TOOL_CALL])
        {
            let fl = first_logits.expect("checked by dory2_max1_host_answer_eligible_1485_ir");
            if suppress_tool_call_tok {
                let mut local_logits = fl.to_vec();
                leansonic_core::serving::mask_logits_for_tool_choice_none(
                    &mut local_logits,
                    Some(&ToolChoice::None),
                    &[DORY2_TOK_TOOL_CALL as usize],
                );
                return masked_argmax_dory2(&local_logits, &base_bs);
            }
            return masked_argmax_dory2(fl, &base_bs);
        }
        return first_tok;
    }
    if suppress_tool_call_tok && first_tok == DORY2_TOK_TOOL_CALL {
        let fl = first_logits.expect("checked by dory2_max1_host_answer_eligible_1485_ir");
        return argmax_excluding_tok_1473(fl, Some(DORY2_TOK_TOOL_CALL), DORY2_TOK_IM_END);
    }
    first_tok
}

/// Deterministic lowest-ID-wins greedy argmax over FP32 logits (excluding NaN and `-inf`; `#1443`).
#[cfg(test)]
fn argmax_dory2_f32(logits: &[f32]) -> u32 {
    leansonic_core::serving::argmax_f32_det_or(logits, DORY2_STOP_TOKENS[0])
}

#[cfg(test)]
#[path = "serve_dory2_tests.rs"]
mod serve_dory2_tests_host;
