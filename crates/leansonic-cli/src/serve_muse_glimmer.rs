#![allow(unused_imports)]
//! OpenAI-compatible serving backend, chat template encoder, and channel decoder for
//! `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`Phase 3.0`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use leansonic_core::config::{parse_json, JsonVal};
use leansonic_core::generated_low_ir::{
    mg_atem_close_tag_fits_1442_ir, mg_atem_double_name_split_idx_1310_ir,
    mg_atem_eof_should_recover_1467_ir, mg_atem_invoke_body_end_1467_ir,
    mg_atem_invoke_used_close_1467_ir, mg_atem_match_mode_1310_ir,
    mg_atem_open_prefix_fits_1442_ir, mg_atem_open_tag_complete_1442_ir,
    mg_atem_should_extract_1310_ir, mg_bare_header_fits_1261_ir, mg_batch_max_slots_1236_ir,
    mg_batch_prefill_done_1236_ir, mg_batch_should_finish_1236_ir, mg_both_empty_1236_ir,
    mg_budget_accept_cap_1275_ir, mg_can_dispatch_slot_1236_ir, mg_can_wait_batch_1236_ir,
    mg_channel_next_state_with_budget_1275_ir, mg_header_or_bare_recipient_is_self_1261_ir,
    mg_header_span_nonempty_1442_ir, mg_interleave_burst_steps_v370_ir, mg_is_batched_mode_1236_ir,
    mg_is_channel_message_tok_1236_ir, mg_is_channel_reset_tok_1236_ir, mg_is_control_tok_1236_ir,
    mg_is_long_prompt_v370_ir, mg_is_stop_tok_1236_ir, mg_max_new_clamped_1236_ir,
    mg_non_empty_1236_ir, mg_prefix_reuse_plan_1278_ir, mg_prompt_exceeds_ctx_1236_ir,
    mg_reasoning_strength_1236_ir, mg_should_defer_long_prompt_v370_ir, mg_slot_in_bounds_1236_ir,
    park_on_opening_divergence_1651_ir, serving_tools_allow_call_1443_ir,
    serving_tools_inject_prompt_1443_ir,
};
use leansonic_core::generated_spec::{
    EXPPACK_PARK_MIN_TOKENS_1425_SSOT, MG_ATEM_CLOSE_TAG_1442_SSOT, MG_ATEM_OPEN_TAG_1442_SSOT,
    MG_BARE_HEADER_MAX_BYTES_SSOT, MG_LONG_PROMPT_INTERLEAVE_THRESHOLD_SSOT, MG_TOK_BOS_SSOT,
    MG_TOK_EOM_SSOT, MG_TOK_EOS_SSOT, MG_TOK_EOT_SSOT, MG_TOK_MESSAGE_SSOT, MG_TOK_START_SSOT,
    PARK_OPENING_DIVERGENCE_CAP_1651_SSOT,
};
use leansonic_core::muse_glimmer_gpu::{MuseGlimmerGpuEngine, MuseGlimmerParkedState};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::{
    eff_rem_at_admission, json_escape, select_next_pending_prefill, ChatToolCall, FinishReason,
    GenerationOutput, GenerationRequest, OpenAiToolDef, OpenAiUsage, PendingPrefillMeta,
    PreStreamError, ServingBackend, ServingTurnPipeline, StreamDelta, ToolChoice,
    SHORT_FOLD_MAX_LONG_WAIT_ROUNDS,
};

pub use leansonic_core::serving::channel_dialects::*;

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
    script_filter: leansonic_core::serving::TurnScriptFilter,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

struct MgActiveSlot {
    slot: usize,
    cur_tok: u32,
    emitted: usize,
    max_new: usize,
    turn_pipe: ServingTurnPipeline<MuseAtemDialect>,
    budget_active: bool,
    script_filter: leansonic_core::serving::TurnScriptFilter,
    committed_hist: Vec<u32>,
    copy_ctrl: leansonic_core::spec_copy_controller::SpecCopyController,
    events: Sender<MgBatchEvent>,
    cancel: Arc<AtomicBool>,
}

/// Checks whether a single newly generated token triggers `ServingTurnPipeline` budget closure (`#1275`, `#1554`).
fn observe_mg_budget_token(
    tok: &QwenBpeTokenizer,
    turn_pipe: &mut ServingTurnPipeline<MuseAtemDialect>,
    tok_id: u32,
) -> bool {
    turn_pipe.dialect.push_token(tok, tok_id, |_| {});
    if turn_pipe.dialect.is_reasoning()
        && !turn_pipe.dialect.budget_closed()
        && !mg_is_control_tok_1236_ir(tok_id as u64)
    {
        let (_take, close_now) =
            turn_pipe.accept_thinking_step_with_watch_1755(tok_id, tok.decode_token_bytes(tok_id));
        if close_now {
            turn_pipe.dialect.set_budget_closed(true);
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

            // Interleaved admission (v3.7.0 Lever 5a + `#1352` `#1338` `eff_rem` short-prompt priority):
            // select next pending job by Lean-verified `eff_rem` (short prompts preempt queued 16K/64K
            // prefills without starvation), while admitting at most ONE long prompt (> 512 tok) per tick.
            let mut admitted_long = false;
            while mg_can_dispatch_slot_1236_ir(pending.len() as u64, free_slots.len() as u64) {
                let metas: Vec<PendingPrefillMeta> = pending
                    .iter()
                    .map(|j| PendingPrefillMeta {
                        orig_len: j.prompt.len(),
                        cursor: 0,
                        eff_rem: eff_rem_at_admission(j.prompt.len(), 0),
                        has_yielded: mg_is_long_prompt_v370_ir(j.prompt.len() as u64),
                        wait_rounds: 0,
                    })
                    .collect();
                let next_idx = select_next_pending_prefill(&metas, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS)
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if mg_should_defer_long_prompt_v370_ir(
                    admitted_long,
                    pending[next_idx].prompt.len() as u64,
                ) {
                    break;
                }
                let mut job = pending.remove(next_idx);
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(MgBatchEvent::Done(false));
                    continue;
                }
                let is_long = mg_is_long_prompt_v370_ir(job.prompt.len() as u64);
                let slot = free_slots.pop().unwrap();
                engine.reset_slot(slot);
                match engine.prefill_slot(slot, &job.prompt) {
                    Ok(raw_first_tok) => {
                        let first_tok = match job.script_filter.filter_and_observe_token(
                            raw_first_tok,
                            MG_STOP_TOKENS[0],
                            |id| tok.is_special_token(id),
                            |id| tok.decode_token_bytes(id),
                            || engine.read_slot0_logits_1685(),
                        ) {
                            Ok(t) => t,
                            Err(e) => {
                                let _ = job.events.send(MgBatchEvent::Error(e));
                                free_slots.push(slot);
                                continue;
                            }
                        };
                        let hit_stop = mg_is_stop_tok_1236_ir(first_tok as u64);
                        let _ = job.events.send(MgBatchEvent::Token(first_tok));
                        if mg_batch_prefill_done_1236_ir(hit_stop, job.max_new as u64) {
                            let _ = job.events.send(MgBatchEvent::Done(hit_stop));
                            free_slots.push(slot);
                        } else {
                            let budget_active = job.reasoning_budget_tokens.is_some();
                            let mut turn_pipe = ServingTurnPipeline::with_optional_controls(
                                MuseAtemDialect::new(),
                                job.reasoning_budget_tokens,
                                None,
                                false,
                                job.max_new,
                                Some(Arc::clone(&job.cancel)),
                            );
                            if budget_active {
                                let _ = observe_mg_budget_token(&tok, &mut turn_pipe, first_tok);
                            }
                            let mut committed_hist =
                                Vec::with_capacity(job.prompt.len() + job.max_new.min(256));
                            committed_hist.extend_from_slice(&job.prompt);
                            committed_hist.push(first_tok);
                            let copy_ctrl =
                                leansonic_core::spec_copy_controller::SpecCopyController::new(
                                    &committed_hist,
                                    leansonic_core::generated_spec::MG_VOCAB_SSOT,
                                    16,
                                );
                            active.push(MgActiveSlot {
                                slot,
                                cur_tok: first_tok,
                                emitted: 1,
                                max_new: job.max_new,
                                turn_pipe,
                                budget_active,
                                script_filter: job.script_filter,
                                committed_hist,
                                copy_ctrl,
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
            let any_script_filter = active.iter().any(|a| a.script_filter.is_enabled());
            if use_dflash2 && !any_script_filter && engine.can_decode_batch_df2(&slots) {
                let verify_k = leansonic_core::generated_low_ir::mg_df2_adaptive_verify_k_v370_ir(
                    slots.len() as u64,
                ) as usize;
                let draft_share = verify_k.saturating_sub(1);
                let pre_copied: Vec<Option<Vec<u32>>> = active
                    .iter_mut()
                    .map(|a| {
                        a.copy_ctrl.sync_to_committed_history(&a.committed_hist);
                        let rem_ctx = engine.slot_rem_ctx_1740(a.slot);
                        let rem_out = a.max_new.saturating_sub(a.emitted);
                        let dec = a.copy_ctrl.propose_multislot_neural_skip_1740(
                            &[],
                            draft_share,
                            rem_ctx,
                            rem_out,
                            true,
                            true,
                            a.script_filter.is_enabled(),
                            None,
                        );
                        if dec.skip_neural_drafter {
                            Some(dec.draft_tokens)
                        } else {
                            None
                        }
                    })
                    .collect();
                match engine.decode_batch_slots_df2_with_copy_1740(
                    &slots,
                    &toks,
                    Some(&pre_copied),
                    MuseGlimmerGpuEngine::mg_df2_c2_tree_default_enabled_1740(),
                ) {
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
                                active[i].budget_active,
                                active[i]
                                    .turn_pipe
                                    .budget_guard
                                    .remaining_thinking()
                                    .unwrap_or(acc.len()) as u64,
                                active[i].budget_active
                                    && active[i].turn_pipe.dialect.is_reasoning(),
                            );
                            for (k, &tid) in acc.iter().enumerate() {
                                let hit_stop = mg_is_stop_tok_1236_ir(tid as u64);
                                active[i].cur_tok = tid;
                                active[i].emitted += 1;
                                active[i].committed_hist.push(tid);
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
                                let trigger_close = if active[i].budget_active {
                                    observe_mg_budget_token(&tok, &mut active[i].turn_pipe, tid)
                                } else {
                                    false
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
                                    active[i].budget_active = false;
                                    if !engine.can_inject_budget_close_slot(
                                        slot_id,
                                        active[i].emitted,
                                        active[i].max_new,
                                        close_seq.len(),
                                    ) {
                                        // Issue #1405 (TensorFold#11470): close_seq would exceed
                                        // max_ctx, BasinKV gpu_full_cap, or max_new; terminate
                                        // cleanly with finish_reason="length" without affecting
                                        // sibling slots.
                                        finished = true;
                                        stopped = false;
                                    } else {
                                        let _ = active[i].events.send(MgBatchEvent::BudgetClosed);
                                        for &ct in &close_seq {
                                            let _ = active[i].events.send(MgBatchEvent::Token(ct));
                                        }
                                        active[i].committed_hist.extend_from_slice(&close_seq);
                                        active[i].emitted += close_seq.len();
                                        match engine.prefill_slot(slot_id, &close_seq) {
                                            Ok(next_tok) => {
                                                let hit_stop =
                                                    mg_is_stop_tok_1236_ir(next_tok as u64);
                                                active[i].cur_tok = next_tok;
                                                active[i].emitted += 1;
                                                active[i].committed_hist.push(next_tok);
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
                                                let _ =
                                                    active[i].events.send(MgBatchEvent::Error(e));
                                                finished = true;
                                            }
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
                                let raw_tok_id = next_toks[out_idx];
                                let batch_row = out_idx;
                                out_idx += 1;
                                let tok_id = match active[i].script_filter.filter_and_observe_token(
                                    raw_tok_id,
                                    MG_STOP_TOKENS[0],
                                    |id| tok.is_special_token(id),
                                    |id| tok.decode_token_bytes(id),
                                    || engine.read_batch_slot_logits_1685(batch_row),
                                ) {
                                    Ok(t) => t,
                                    Err(e) => {
                                        let done = active.remove(i);
                                        let _ = done.events.send(MgBatchEvent::Error(e));
                                        free_slots.push(done.slot);
                                        continue;
                                    }
                                };
                                let hit_stop = mg_is_stop_tok_1236_ir(tok_id as u64);
                                active[i].cur_tok = tok_id;
                                active[i].emitted += 1;
                                active[i].committed_hist.push(tok_id);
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
                                    let trigger_close = if active[i].budget_active {
                                        observe_mg_budget_token(
                                            &tok,
                                            &mut active[i].turn_pipe,
                                            tok_id,
                                        )
                                    } else {
                                        false
                                    };
                                    if trigger_close {
                                        let slot_id = active[i].slot;
                                        active[i].budget_active = false;
                                        if !engine.can_inject_budget_close_slot(
                                            slot_id,
                                            active[i].emitted,
                                            active[i].max_new,
                                            close_seq.len(),
                                        ) {
                                            done_now = true;
                                            stop_now = false;
                                        } else {
                                            let _ =
                                                active[i].events.send(MgBatchEvent::BudgetClosed);
                                            for &ct in &close_seq {
                                                let _ =
                                                    active[i].events.send(MgBatchEvent::Token(ct));
                                            }
                                            active[i].committed_hist.extend_from_slice(&close_seq);
                                            active[i].emitted += close_seq.len();
                                            match engine.prefill_slot(slot_id, &close_seq) {
                                                Ok(next_tok) => {
                                                    let hs2 =
                                                        mg_is_stop_tok_1236_ir(next_tok as u64);
                                                    active[i].cur_tok = next_tok;
                                                    active[i].emitted += 1;
                                                    active[i].committed_hist.push(next_tok);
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
                                                    let _ = active[i]
                                                        .events
                                                        .send(MgBatchEvent::Error(e));
                                                    done_now = true;
                                                }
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
fn mg_swa_retain_shared_1535_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_RETAIN_SHARED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
fn mg_swa_exact_reuse_1536_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_EXACT_REUSE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
fn mg_swa_live_exact_1548_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_LIVE_EXACT")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
fn mg_swa_block_share_1549_enabled() -> bool {
    std::env::var("LEANSONIC_MG_SWA_BLOCK_SHARE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

fn mg_prefix_reuse_enabled() -> bool {
    std::env::var("LEANSONIC_MG_PREFIX_REUSE").ok().as_deref() == Some("1")
}

/// Issue `#1522`: Opt-in 2-slot Host-RAM SWA-only ring checkpoints (`--swa-checkpoints <N>` or
/// `LEANSONIC_MG_SWA_CHECKPOINTS=<N>`, default `0` = disabled, capped at `2` slots).
#[inline]
fn mg_swa_checkpoints_slots() -> usize {
    std::env::var("LEANSONIC_MG_SWA_CHECKPOINTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(leansonic_core::generated_spec::MG_SWA_CKPT_MAX_SLOTS_1522_SSOT)
}

fn mg_exppack_enabled() -> bool {
    leansonic_core::prefix_park::exppack_kv_enabled()
}

/// Issue `#1425` / `#1527` Phase 2: Delegated directly to shared `UnifiedPrefixParkPool`.
type MgSessionParkPool = leansonic_core::prefix_park::UnifiedPrefixParkPool<MuseGlimmerParkedState>;

/// Opt-in `C=1` multi-turn KV prefix reuse state (`#1278`), multi-session `PromptParkPool`
/// (`#1425`), opt-in 2-slot Host-RAM SWA-only ring checkpoints (`#1522`), and live dual-ring
/// exact-match epoch tracker (`#1548`).
struct MgSinglePrefixState {
    prompt_ids: Vec<u32>,
    /// Exact token sequence currently resident in GPU slot-0 Global KV `[0..len)` (`#1522`).
    gpu_global_tokens: Vec<u32>,
    valid: bool,
    park_pool: MgSessionParkPool,
    swa_ckpts: leansonic_core::muse_glimmer_gpu::MgSwaCheckpointPool,
    /// Issue `#1548`: Live dual-ring exact-match epoch tracking the prompt currently anchored at
    /// slot-0 with zero writes below `base_pos`. Invalidated before any non-matching mutation.
    live_exact_prompt_ids: Vec<u32>,
    live_exact_df2_enabled: bool,
    live_exact_valid: bool,
}

impl Default for MgSinglePrefixState {
    fn default() -> Self {
        Self {
            prompt_ids: Vec::new(),
            gpu_global_tokens: Vec::new(),
            valid: false,
            park_pool: MgSessionParkPool::default(),
            swa_ckpts: leansonic_core::muse_glimmer_gpu::MgSwaCheckpointPool::new(
                mg_swa_checkpoints_slots(),
            ),
            live_exact_prompt_ids: Vec::new(),
            live_exact_df2_enabled: false,
            live_exact_valid: false,
        }
    }
}

impl MgSinglePrefixState {
    fn invalidate(&mut self) {
        self.prompt_ids.clear();
        self.valid = false;
    }

    fn invalidate_live_exact_1548(&mut self) {
        self.live_exact_prompt_ids.clear();
        self.live_exact_valid = false;
    }

    fn is_live_exact_epoch_valid_1548(&self, prompt_ids: &[u32], df2_enabled: bool) -> bool {
        self.live_exact_valid
            && self.live_exact_df2_enabled == df2_enabled
            && self.live_exact_prompt_ids == prompt_ids
    }

    fn arm_live_exact_1548(&mut self, prompt_ids: &[u32], df2_enabled: bool) {
        self.live_exact_prompt_ids.clear();
        self.live_exact_prompt_ids.extend_from_slice(prompt_ids);
        self.live_exact_df2_enabled = df2_enabled;
        self.live_exact_valid = true;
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
    default_script_filter: leansonic_core::serving::ScriptFilterMode,
    script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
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
            default_script_filter: leansonic_core::serving::ScriptFilterMode::Off,
            script_bitsets: Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new()),
            use_dflash2: has_df2,
            max_ctx,
            model_id: "muse-glimmer-1.5-30b-nvfp4".to_string(),
            label,
        }
    }

    pub fn with_script_filter(mut self, mode: leansonic_core::serving::ScriptFilterMode) -> Self {
        self.default_script_filter = mode;
        self.script_bitsets.prewarm_for_mode(
            mode,
            leansonic_core::generated_spec::MG_VOCAB_SSOT,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );
        self
    }

    fn encode_req(&self, req: &GenerationRequest) -> Vec<u32> {
        let effort = req
            .reasoning_effort
            .as_deref()
            .unwrap_or(self.default_effort.as_str());
        if mg_non_empty_1236_ir(req.messages.len() as u64) {
            encode_muse_glimmer_chat_prompt_with_tools(
                &self.tok,
                &req.messages,
                &req.message_tool_calls,
                &req.message_tool_call_ids,
                &req.message_reasoning,
                effort,
                &req.tools,
                req.tool_choice.as_ref(),
            )
        } else {
            let turns = vec![("user".to_string(), req.prompt.clone())];
            encode_muse_glimmer_chat_prompt_with_tools(
                &self.tok,
                &turns,
                &[],
                &[],
                &[],
                effort,
                &req.tools,
                req.tool_choice.as_ref(),
            )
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

        let mut dec = MgChannelDecoder::with_tools(&req.tools, req.tool_choice.as_ref());
        let mut token_ids = Vec::with_capacity(max_new.min(4096));
        let mut prefill_chunks_executed = 1usize;
        let (emitted, hit_stop) = match &self.mode {
            MgEngineMode::Single(mtx) => {
                let mut guard = mtx
                    .lock()
                    .map_err(|_| "MuseGlimmerGpuEngine mutex poisoned".to_string())?;
                let (engine, prefix_state) = &mut *guard;
                let chunk_cap = engine.chunk_cap().max(1);
                let mut reuse_len = if mg_prefix_reuse_enabled() {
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
                // Issue `#1522` / `#1535` / `#1536` / `#1651`: Plan SWA-only ring checkpoint reuse
                // read-only first so live slot-0 parking (`#1651` Park-Before-Mutate) snapshots
                // unmutated GPU state before `restore_slot0_swa_only` touches slot 0.
                let mut swa_ckpt_reuse_len = 0usize;
                let mut swa_restore_sel: Option<
                    leansonic_core::muse_glimmer_gpu::SwaMatchSelection,
                > = None;
                let mut swa_restore_plan: Option<
                    leansonic_core::muse_glimmer_gpu::SwaMatchSelection,
                > = None;
                let mut global_valid_prefix = 0usize;
                let mut swa_exact_first_tok: Option<u32> = None;
                let swa_ckpt_enabled = prefix_state.swa_ckpts.max_slots() > 0;
                let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
                    self.default_script_filter,
                    req,
                    &self.script_bitsets,
                    leansonic_core::generated_spec::MG_VOCAB_SSOT,
                    |id| self.tok.is_special_token(id),
                    |id| self.tok.decode_token_bytes(id),
                );
                let sf_enabled = turn_sf.is_enabled();
                let is_plain_greedy_exact_1536 = req.tools.is_empty()
                    && req.tool_choice.is_none()
                    && req.reasoning_budget_tokens.is_none()
                    && req.response_format.is_none()
                    && !sf_enabled
                    && max_new > 1;
                if reuse_len == 0 && swa_ckpt_enabled && !engine.basin_enabled() {
                    global_valid_prefix =
                        leansonic_core::muse_glimmer_gpu::longest_common_prefix_len(
                            &prefix_state.gpu_global_tokens,
                            &prompt_ids,
                        );
                    // `#1548` + `#1536`: Exact-match reuse (`snap_pos == N == global_valid_prefix`):
                    // Try `#1548` zero-H2D live dual-ring rewind first when epoch is valid and both
                    // target/DF2 monotonic high-water marks remain non-overlapping; otherwise fall
                    // back cleanly to `#1536` H2D restore (skipping 1-row prefill & D2H recompression).
                    if mg_swa_exact_reuse_1536_enabled() && is_plain_greedy_exact_1536 {
                        if let Some((_n, _tok, ckpt)) = prefix_state.swa_ckpts.plan_exact_match(
                            &prompt_ids,
                            global_valid_prefix,
                            engine.gpu_full_cap(),
                            engine.swa_ring_cap(),
                            max_new,
                            self.use_dflash2,
                            engine.basin_enabled(),
                            is_plain_greedy_exact_1536,
                        ) {
                            let live_epoch_ok = prefix_state
                                .is_live_exact_epoch_valid_1548(&prompt_ids, self.use_dflash2);
                            if mg_swa_live_exact_1548_enabled() && live_epoch_ok {
                                if let Ok(restored_tok) = engine.restore_slot0_swa_live_exact_1548(
                                    &ckpt,
                                    &prompt_ids,
                                    global_valid_prefix,
                                    max_new,
                                    is_plain_greedy_exact_1536,
                                    live_epoch_ok,
                                ) {
                                    swa_exact_first_tok = Some(restored_tok);
                                }
                            }
                            if swa_exact_first_tok.is_none() {
                                prefix_state.invalidate_live_exact_1548();
                                if let Ok(restored_tok) = engine.restore_slot0_swa_exact_1536(
                                    &ckpt,
                                    &prompt_ids,
                                    global_valid_prefix,
                                    max_new,
                                    is_plain_greedy_exact_1536,
                                ) {
                                    swa_exact_first_tok = Some(restored_tok);
                                }
                            }
                        }
                    }
                    // `#1522` + `#1535` + `#1651`: Plan strict-prefix SWA restore read-only first;
                    // actual `restore_slot0_swa_only` runs AFTER any live-session parking below.
                    if swa_exact_first_tok.is_none() {
                        prefix_state.invalidate_live_exact_1548();
                        swa_restore_plan = prefix_state.swa_ckpts.plan_restore(
                            &prompt_ids,
                            global_valid_prefix,
                            engine.gpu_full_cap(),
                            engine.swa_ring_cap(),
                            self.use_dflash2,
                            engine.basin_enabled(),
                        );
                    }
                } else {
                    prefix_state.invalidate_live_exact_1548();
                }
                // Issue `#1425` + `#1651` (`Strata#12277`, `#12260`):
                // 1. Check `park_pool` read-only even when `reuse_len > 0` or `swa_restore_plan`
                //    matches a short shared opening (e.g., system prompt).
                // 2. Park live conversation BEFORE mutating GPU slot 0 when either a longer parked
                //    match is being restored OR `park_on_opening_divergence_1651_ir` holds.
                // 3. Enforce combined `pool_used + pinned_restore + outgoing_snap <= budget_bytes`
                //    BEFORE allocating the outgoing GPU snapshot.
                let mut parked_reuse_len = 0usize;
                if swa_exact_first_tok.is_none()
                    && mg_prefix_reuse_enabled()
                    && !engine.basin_enabled()
                {
                    let swa_plan_lcp = swa_restore_plan.as_ref().map_or(0, |s| s.lcp);
                    let direct_reuse_len = reuse_len.max(swa_plan_lcp);
                    let peeked = prefix_state
                        .park_pool
                        .peek_longest_strict_prefix(&prompt_ids);
                    let will_pop_parked = peeked.is_some_and(|(plen, _)| plen > direct_reuse_len);
                    let live_len = if prefix_state.valid {
                        prefix_state.prompt_ids.len()
                    } else {
                        0
                    };
                    let leaves_conversation = park_on_opening_divergence_1651_ir(
                        live_len as u64,
                        direct_reuse_len as u64,
                        EXPPACK_PARK_MIN_TOKENS_1425_SSOT as u64,
                        PARK_OPENING_DIVERGENCE_CAP_1651_SSOT as u64,
                    );
                    let should_park_live = prefix_state.valid
                        && prefix_state.park_pool.budget_bytes() > 0
                        && live_len >= EXPPACK_PARK_MIN_TOKENS_1425_SSOT
                        && (will_pop_parked || leaves_conversation);
                    if will_pop_parked || should_park_live {
                        let popped = if will_pop_parked {
                            prefix_state
                                .park_pool
                                .pop_longest_strict_prefix(&prompt_ids)
                        } else {
                            None
                        };
                        let pinned_restore_bytes =
                            popped.as_ref().map_or(0, |(_, s)| s.stored_bytes);
                        if should_park_live {
                            let est_snap_bytes = engine.estimate_slot0_snapshot_bytes(live_len);
                            if prefix_state.park_pool.evict_for_pinned_and_incoming(
                                &prefix_state.prompt_ids,
                                0,
                                pinned_restore_bytes,
                                est_snap_bytes,
                            ) {
                                if let Ok(snap) = engine.snapshot_slot0_state_pure_prefill(
                                    live_len,
                                    mg_exppack_enabled(),
                                ) {
                                    let prev_toks = std::mem::take(&mut prefix_state.prompt_ids);
                                    let _ = prefix_state.park_pool.park_with_pinned_budget(
                                        prev_toks,
                                        snap,
                                        pinned_restore_bytes,
                                    );
                                }
                            }
                        }
                        if let Some((pop_toks, pop_snap)) = popped {
                            let restore_ok = engine
                                .restore_slot0_state_checked(&pop_snap, pop_toks.len())
                                .is_ok();
                            drop(pop_snap);
                            reuse_len = 0;
                            swa_restore_plan = None;
                            if restore_ok {
                                parked_reuse_len = pop_toks.len();
                                prefix_state.gpu_global_tokens = pop_toks;
                            }
                        }
                    }
                    if parked_reuse_len == 0 {
                        if let Some(sel) = swa_restore_plan {
                            if engine
                                .restore_slot0_swa_only(&sel.ckpt, sel.lcp, global_valid_prefix)
                                .is_ok()
                            {
                                swa_ckpt_reuse_len = sel.lcp;
                                swa_restore_sel = Some(sel);
                            }
                        }
                    }
                }
                // Invalidate before mutating GPU KV so any error/cancel leaves state conservatively cold.
                prefix_state.invalidate();
                let was_cold_prefill_1536 = reuse_len == 0
                    && swa_exact_first_tok.is_none()
                    && swa_ckpt_reuse_len == 0
                    && parked_reuse_len == 0;
                let first_tok = if let Some(exact_tok) = swa_exact_first_tok {
                    // `#1536`: 0 prefill chunks, 0 B redundant checkpoint D2H/recompression;
                    // Global KV `[0..N)` and existing checkpoint Arc remain intact.
                    prefill_chunks_executed = 0;
                    exact_tok
                } else {
                    let prefill_slice = if reuse_len > 0 && reuse_len < prompt_ids.len() {
                        engine.restore_prefix_pos_slot0(reuse_len);
                        prefix_state.gpu_global_tokens.truncate(reuse_len);
                        &prompt_ids[reuse_len..]
                    } else if swa_ckpt_reuse_len > 0 && swa_ckpt_reuse_len < prompt_ids.len() {
                        prefix_state.gpu_global_tokens.truncate(swa_ckpt_reuse_len);
                        &prompt_ids[swa_ckpt_reuse_len..]
                    } else if parked_reuse_len > 0 && parked_reuse_len < prompt_ids.len() {
                        &prompt_ids[parked_reuse_len..]
                    } else {
                        engine.reset();
                        prefix_state.gpu_global_tokens.clear();
                        &prompt_ids[..]
                    };
                    prefill_chunks_executed = prefill_slice.len().div_ceil(chunk_cap);
                    let ft = engine.prefill_tokens(prefill_slice)?;
                    prefix_state.gpu_global_tokens.clear();
                    prefix_state
                        .gpu_global_tokens
                        .extend_from_slice(&prompt_ids);
                    if swa_ckpt_enabled
                        && !engine.basin_enabled()
                        && prompt_ids.len() >= leansonic_core::generated_spec::MG_SWA_WINDOW_SSOT
                        && prompt_ids.len() <= engine.gpu_full_cap()
                    {
                        if let Ok(ckpt) = engine.snapshot_slot0_swa_with_parent_1549(
                            prompt_ids.clone(),
                            mg_exppack_enabled(),
                            swa_restore_sel.as_ref(),
                            mg_swa_block_share_1549_enabled(),
                        ) {
                            prefix_state.swa_ckpts.commit_after_save(
                                ckpt,
                                swa_restore_sel.as_ref(),
                                engine.swa_ring_cap(),
                                self.use_dflash2,
                                engine.basin_enabled(),
                                mg_swa_retain_shared_1535_enabled(),
                            );
                        }
                    }
                    ft
                };
                let forced_tool_prefix_1502: Option<Vec<u32>> = if !req.tools.is_empty() {
                    match req.tool_choice.as_ref() {
                        Some(ToolChoice::Required) => {
                            let p = self.tok.encode("<atem:function_calls><atem:invoke name=\"");
                            if p.is_empty() {
                                None
                            } else {
                                Some(p)
                            }
                        }
                        Some(ToolChoice::NamedFunction(name)) => {
                            let p = self.tok.encode(&format!(
                                "<atem:function_calls><atem:invoke name=\"{}\">",
                                escape_mg_text(name)
                            ));
                            if p.is_empty() {
                                None
                            } else {
                                Some(p)
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let tool_enforcer_1502 = if let Some(pfx) = forced_tool_prefix_1502.as_ref() {
                    let pfx_usize: Vec<usize> = pfx.iter().map(|&t| t as usize).collect();
                    Some(
                        leansonic_core::serving::ToolChoiceEnforcer::new(
                            req.tool_choice.clone(),
                            pfx_usize.first().copied().into_iter().collect(),
                            false,
                            Some(MG_TOK_EOM as usize),
                            pfx_usize,
                        )
                        .with_thinking_guard(req.thinking_disabled(), vec![MG_TOK_START as usize]),
                    )
                } else if leansonic_core::generated_low_ir::mg_tool_choice_none_suppressed_1765_ir(
                    !req.tools.is_empty(),
                    matches!(req.tool_choice, Some(ToolChoice::None)),
                ) {
                    // Issue `#1765` Vuln 4 (`Strata#13303`): mask ATEM function-call opener tokens
                    // when `tool_choice: "none"` while keeping the system prompt prefix untouched.
                    let mut banned_ids: Vec<usize> = Vec::new();
                    for pat in ["<atem:function_calls>", "<atem:invoke"] {
                        if let Some(&id) = self.tok.encode(pat).first() {
                            let u = id as usize;
                            if !banned_ids.contains(&u) {
                                banned_ids.push(u);
                            }
                        }
                    }
                    Some(
                        leansonic_core::serving::ToolChoiceEnforcer::new(
                            Some(ToolChoice::None),
                            banned_ids,
                            false,
                            Some(MG_TOK_EOM as usize),
                            Vec::new(),
                        )
                        .with_thinking_guard(req.thinking_disabled(), vec![MG_TOK_START as usize]),
                    )
                } else {
                    None
                };
                let mut single_turn = ServingTurnPipeline::with_optional_controls(
                    MuseAtemDialect::new(),
                    req.reasoning_budget_tokens,
                    tool_enforcer_1502,
                    req.thinking_disabled(),
                    max_new,
                    Some(Arc::clone(&cancel)),
                );
                let mut forced_close_injected = false;
                let (em, hs) = if req.reasoning_budget_tokens.is_none()
                    && single_turn.tool_enforcer_ref().is_none()
                {
                    let tok_ref = &self.tok;
                    let mut rf = |eng: &MuseGlimmerGpuEngine, row_opt: Option<usize>, cand: u32| {
                        turn_sf.filter_and_observe_token(
                            cand,
                            MG_STOP_TOKENS[0],
                            |id| tok_ref.is_special_token(id),
                            |id| tok_ref.decode_token_bytes(id),
                            || match row_opt {
                                Some(r) => eng.compute_verify_row_logits_1685(r),
                                None => eng.read_slot0_logits_1685(),
                            },
                        )
                    };
                    let rf_opt: leansonic_core::serving::RowScriptFilter1685<
                        '_,
                        MuseGlimmerGpuEngine,
                        Option<usize>,
                    > = if sf_enabled { Some(&mut rf) } else { None };
                    let (em, hs, _acc, _cyc) = engine.decode_streaming_with_filter_1685(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        rf_opt,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                            true
                        },
                    )?;
                    (em, hs)
                } else if single_turn.tool_enforcer_ref().is_some() {
                    // Issue `#1502` / `#1554`: Allow internal `to=self` reasoning to finish first
                    // when enabled, then enforce the required/named ATEM prefix via `ServingTurnPipeline`.
                    let mut saw_reasoning = false;
                    let mut need_inject_tool = false;
                    let (mut em, mut hs, _acc, _cyc) = engine.decode_streaming_until(
                        first_tok,
                        max_new,
                        self.use_dflash2,
                        &MG_STOP_TOKENS,
                        &cancel,
                        |tok_id| {
                            token_ids.push(tok_id as usize);
                            dec.push_token(&self.tok, tok_id, &mut *on_event);
                            single_turn.observe_tool_token(tok_id);
                            if dec.is_reasoning() {
                                saw_reasoning = true;
                                return true;
                            }
                            if single_turn.is_tool_forcing_active()
                                && dec.tool_calls_json.is_empty()
                                && (saw_reasoning
                                    || req.thinking_disabled()
                                    || tok_id == MG_TOK_MESSAGE)
                            {
                                need_inject_tool = true;
                                return false;
                            }
                            true
                        },
                    )?;
                    if need_inject_tool && !hs && em < max_new && !single_turn.is_cancelled() {
                        let pfx: Vec<u32> = single_turn
                            .tool_enforcer_ref()
                            .map(|enf| {
                                enf.remaining_forced_prefix()
                                    .iter()
                                    .map(|&t| t as u32)
                                    .collect()
                            })
                            .unwrap_or_default();
                        if !pfx.is_empty() {
                            for &pt in &pfx {
                                token_ids.push(pt as usize);
                                dec.push_token(&self.tok, pt, &mut *on_event);
                                single_turn.observe_tool_token(pt);
                            }
                            if let Ok(next_tok) = engine.prefill_tokens(&pfx) {
                                forced_close_injected = true;
                                let rem = max_new.saturating_sub(em);
                                if rem > 0 {
                                    let (em2, hs2, _acc2, _cyc2) = engine.decode_streaming(
                                        next_tok,
                                        rem,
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
                            }
                        }
                    }
                    (em, hs)
                } else {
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
                                let (_take, close_now) = single_turn
                                    .accept_thinking_step_with_watch_1755(
                                        tok_id,
                                        self.tok.decode_token_bytes(tok_id),
                                    );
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
                        let close_seq = build_mg_budget_close_tokens(&self.tok);
                        if engine.can_inject_budget_close_slot(0, em, max_new, close_seq.len()) {
                            forced_close_injected = true;
                            for &ct in &close_seq {
                                token_ids.push(ct as usize);
                                dec.push_token(&self.tok, ct, &mut *on_event);
                            }
                            em += close_seq.len();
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
                        } else {
                            // Issue #1405 (TensorFold#11470): close_seq would exceed max_ctx,
                            // BasinKV gpu_full_cap, or max_new; finish cleanly with length.
                            hs = false;
                        }
                    }
                    (em, hs)
                };
                if !cancel.load(Ordering::Relaxed) && !forced_close_injected {
                    if swa_ckpt_enabled && was_cold_prefill_1536 && is_plain_greedy_exact_1536 {
                        prefix_state
                            .swa_ckpts
                            .activate_verified_cold_first_tok(&prompt_ids, first_tok);
                        prefix_state.arm_live_exact_1548(&prompt_ids, self.use_dflash2);
                    } else if swa_ckpt_enabled && swa_exact_first_tok.is_some() {
                        prefix_state.arm_live_exact_1548(&prompt_ids, self.use_dflash2);
                    } else {
                        prefix_state.invalidate_live_exact_1548();
                    }
                    if mg_prefix_reuse_enabled() {
                        prefix_state.commit(&prompt_ids);
                    }
                } else {
                    prefix_state.invalidate_live_exact_1548();
                }
                (em, hs)
            }
            MgEngineMode::Batched(tx_mtx) => {
                let turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
                    self.default_script_filter,
                    req,
                    &self.script_bitsets,
                    leansonic_core::generated_spec::MG_VOCAB_SSOT,
                    |id| self.tok.is_special_token(id),
                    |id| self.tok.decode_token_bytes(id),
                );
                let (ev_tx, ev_rx) = mpsc::channel();
                {
                    let tx = tx_mtx
                        .lock()
                        .map_err(|_| "MuseGlimmer batch scheduler mutex poisoned".to_string())?;
                    tx.send(MgBatchJob {
                        prompt: prompt_ids,
                        max_new,
                        reasoning_budget_tokens: req.reasoning_budget_tokens,
                        script_filter: turn_sf,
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
        dec.finish_with_stop(hit_stop, on_event);

        let finish_reason = if !dec.tool_calls_json.is_empty() {
            FinishReason::ToolCalls
        } else if hit_stop {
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
            tool_calls_json: dec.tool_calls_json,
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
                StreamDelta::Keepalive
                | StreamDelta::ToolCallStart { .. }
                | StreamDelta::ToolCallArgs { .. } => {}
            });
        }
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => streamed_vis.push_str(s),
            StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
            StreamDelta::Keepalive
            | StreamDelta::ToolCallStart { .. }
            | StreamDelta::ToolCallArgs { .. } => {}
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
        let mut guard = leansonic_core::serving::ReasoningBudgetGuard::new(Some(2));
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
                StreamDelta::Keepalive
                | StreamDelta::ToolCallStart { .. }
                | StreamDelta::ToolCallArgs { .. } => {}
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
            StreamDelta::Keepalive
            | StreamDelta::ToolCallStart { .. }
            | StreamDelta::ToolCallArgs { .. } => {}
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

    fn sample_tools_1310() -> Vec<OpenAiToolDef> {
        vec![
            OpenAiToolDef {
                name: "run".to_string(),
                description: "Run shell command".to_string(),
                parameters_json: r#"{"type":"object","properties":{"cmd":{"type":"string"},"timeout":{"type":"integer"},"dry_run":{"type":"boolean"}}}"#.to_string(),
            },
            OpenAiToolDef {
                name: "a.b".to_string(),
                description: "Dotted tool".to_string(),
                parameters_json: r#"{"type":"object","properties":{"count":{"type":"number"},"items":{"type":"array"}}}"#.to_string(),
            },
        ]
    }

    fn run_stream_with_tools(
        events: &[(u32, &[u8])],
        tools: &[OpenAiToolDef],
        tool_choice: Option<&ToolChoice>,
    ) -> (String, String, Vec<String>) {
        let mut dec = MgChannelDecoder::with_tools(tools, tool_choice);
        let mut streamed_vis = String::new();
        let mut streamed_rea = String::new();
        for &(id, bytes) in events {
            dec.push_token_bytes(id, bytes, |ev| match ev {
                StreamDelta::Visible(s) => streamed_vis.push_str(s),
                StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
                StreamDelta::Keepalive
                | StreamDelta::ToolCallStart { .. }
                | StreamDelta::ToolCallArgs { .. } => {}
            });
        }
        dec.finish(|ev| match ev {
            StreamDelta::Visible(s) => streamed_vis.push_str(s),
            StreamDelta::Reasoning(s) => streamed_rea.push_str(s),
            StreamDelta::Keepalive
            | StreamDelta::ToolCallStart { .. }
            | StreamDelta::ToolCallArgs { .. } => {}
        });
        assert_eq!(dec.visible, streamed_vis);
        assert_eq!(dec.reasoning, streamed_rea);
        (dec.visible, dec.reasoning, dec.tool_calls_json)
    }

    #[test]
    fn red_green_1310_atem_channel_double_name_coercion_and_byte_streaming() {
        let tools = sample_tools_1310();
        // 1. Channel header `to=run.run` (doubled name!) + ATEM parameters with schema coercion
        // 2. Inline `<atem:function_calls>` with dotted doubled `a.b.a.b` inside `to=user`
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=self"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"planning command"),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=run.run"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"run.run\"><atem:parameter name=\"cmd\">ls -la</atem:parameter><atem:parameter name=\"timeout\">30</atem:parameter><atem:parameter name=\"dry_run\">true</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOM, b""),
            (MG_TOK_START, b""),
            (NORMAL_TOK, b"assistant to=user"),
            (MG_TOK_MESSAGE, b""),
            (NORMAL_TOK, b"Calling helper: "),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"a.b.a.b\"><atem:parameter name=\"count\">2.5</atem:parameter><atem:parameter name=\"items\">[1,2]</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (NORMAL_TOK, b" Done."),
            (MG_TOK_EOT, b""),
        ];
        let (vis, rea, calls) = run_stream_with_tools(&seq, &tools, None);
        assert_eq!(rea, "planning command");
        assert_eq!(vis, "Calling helper:  Done.");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[0],
            r#"{"name":"run","arguments":{"cmd":"ls -la","timeout":30,"dry_run":true}}"#
        );
        assert_eq!(
            calls[1],
            r#"{"name":"a.b","arguments":{"count":2.5,"items":[1,2]}}"#
        );

        // Verify byte-by-byte streaming invariance!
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
        let (vis_b, rea_b, calls_b) = run_stream_with_tools(&byte_seq, &tools, None);
        assert_eq!(vis_b, vis);
        assert_eq!(rea_b, rea);
        assert_eq!(calls_b, calls);
    }

    #[test]
    fn red_green_1310_code_fence_undeclared_tool_and_tool_choice_none_guards() {
        let tools = sample_tools_1310();
        // 1. ATEM inside fenced code block & inline backticks MUST NOT be extracted, while
        //    ATEM after closing fence IS extracted!
        let seq: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"Example:\n```xml\n<atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"cmd\">echo fake</atem:parameter></atem:invoke></atem:function_calls>\n```\nInline `<atem:function_calls><atem:invoke name=\"run\"></atem:invoke></atem:function_calls>` ok.\n",
            ),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"undeclared_fn\"></atem:invoke></atem:function_calls>\n",
            ),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"cmd\">echo real</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis, _rea, calls) = run_stream_with_tools(&seq, &tools, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0],
            r#"{"name":"run","arguments":{"cmd":"echo real"}}"#
        );
        assert!(
            vis.contains("echo fake"),
            "fenced ATEM example must remain visible"
        );
        assert!(
            vis.contains("Inline `<atem:function_calls>"),
            "inline backtick ATEM must remain visible"
        );
        assert!(
            vis.contains("undeclared_fn"),
            "undeclared tool ATEM must remain visible"
        );
        assert!(
            !vis.contains("echo real"),
            "extracted real ATEM must be stripped"
        );

        // Byte-by-byte streaming invariance for code fences too!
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
        let (vis_b, _, calls_b) = run_stream_with_tools(&byte_seq, &tools, None);
        assert_eq!(vis_b, vis);
        assert_eq!(calls_b, calls);

        // 2. `tool_choice: "none"` disables all ATEM extraction AND suppresses declared tool
        //    markup outside code fences (`#1765` Vuln 4) while keeping fenced examples visible.
        let (vis_none, _, calls_none) =
            run_stream_with_tools(&seq, &tools, Some(&ToolChoice::None));
        assert!(calls_none.is_empty());
        assert!(vis_none.contains("echo fake"));
        assert!(!vis_none.contains("echo real"));

        // 3. Asymmetric `a.c` does NOT match `a.b`, and Lean IR double-split checks
        assert!(resolve_declared_tool_name("run.run", &tools, true, false).is_some());
        assert!(resolve_declared_tool_name("a.b.a.b", &tools, true, false).is_some());
        assert!(resolve_declared_tool_name("a.c", &tools, true, false).is_none());
        assert!(resolve_declared_tool_name("run", &tools, true, true).is_none());
        assert_eq!(mg_atem_double_name_split_idx_1310_ir(7), 3);
        assert_eq!(mg_atem_double_name_split_idx_1310_ir(6), 0);
        assert_eq!(FinishReason::ToolCalls.as_openai_str(), "tool_calls");

        // 4. OpenAI JSON request parser extracts `tools` cleanly
        let req_json = r#"{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"run","description":"Run cmd","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}],"tool_choice":"auto"}"#;
        let parsed = leansonic_core::serving::parse_openai_generation_request(
            req_json,
            "muse-glimmer-1.5-30b-nvfp4",
        )
        .expect("parse tools request");
        assert_eq!(parsed.tools.len(), 1);
        assert_eq!(parsed.tools[0].name, "run");
        assert_eq!(parsed.tools[0].description, "Run cmd");
        assert!(parsed.tools[0].parameters_json.contains("\"cmd\""));
    }

    /// Gate 5 Real Red->Green (Issue #1405 / TensorFold#11470 & basalt#4234):
    /// 1. `mg_budget_close_fits_bounds_1405_ir` rejects close_seq injection whenever
    ///    `cur_pos + close_len >= max_ctx`, `emitted + close_len >= max_new`, or
    ///    BasinKV `full_pos + close_len >= gpu_full_cap`, preventing `prefill_slot` Err.
    /// 2. `InklingChannelDecoder` with `tools_active = false` (`tools=[]` or `tool_choice="none"`)
    ///    never extracts `tool_calls`, keeping spontaneous tool JSON in visible text.
    #[test]
    fn red_green_1405_mg_budget_close_bounds_and_inkling2_tools_gate() {
        use leansonic_core::generated_low_ir::mg_budget_close_fits_bounds_1405_ir;
        // Part A: Muse-Glimmer close_seq (5 tokens) boundary matrix
        let close_len = 5u64;
        // Fits comfortably: cur_pos=100, max_ctx=4096, emitted=10, max_new=64, no basin
        assert!(mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Exact boundary fit: cur_pos + 5 == max_ctx - 1, emitted + 5 == max_new - 1
        assert!(mg_budget_close_fits_bounds_1405_ir(
            4090, 4096, 58, 64, close_len, false, 0, 0
        ));
        // Near max_ctx overflow (`cur_pos = max_ctx - 2` -> 4094 + 5 >= 4096) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            4094, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Exact max_ctx boundary (`cur_pos + 5 == max_ctx`) -> MUST reject (prefill_slot requires `<`)!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            4091, 4096, 10, 64, close_len, false, 0, 0
        ));
        // Near max_new overflow (`emitted = max_new - 2`) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 62, 64, close_len, false, 0, 0
        ));
        // Exact max_new boundary (`emitted + 5 == max_new`, leaving 0 room for resumed token) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 59, 64, close_len, false, 0, 0
        ));
        // BasinKV gpu_full_cap overflow (`basin_full_pos + 5 >= gpu_full_cap`) -> MUST reject!
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 32768, 10, 64, close_len, true, 2045, 2048
        ));
        // BasinKV fits (`basin_full_pos + 5 < gpu_full_cap`) -> MUST allow!
        assert!(mg_budget_close_fits_bounds_1405_ir(
            100, 32768, 10, 64, close_len, true, 2042, 2048
        ));
        // Zero close_len -> fail-closed
        assert!(!mg_budget_close_fits_bounds_1405_ir(
            100, 4096, 10, 64, 0, false, 0, 0
        ));

        // Part B: Inkling-2 `tools_active` gate (basalt#4234)
        use leansonic_core::generated_low_ir::serving_tools_inject_active_1352_ir;
        let payload = br#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#;

        // 1. tools=[] -> tools_active = false -> NEVER extracts tool_calls; payload stays visible text
        let tools_empty_active = serving_tools_inject_active_1352_ir(false, false);
        assert!(!tools_empty_active);
        let mut dec_no_tools =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_empty_active);
        dec_no_tools.push_token_with(200_005, |_| b"");
        let ch = dec_no_tools.push_token_with(10, |_| payload.as_slice());
        assert_eq!(ch, crate::ActiveChannel::VisibleText);
        assert!(
            dec_no_tools.tool_calls_json().is_empty(),
            "#1405: tools=[] must never emit tool_calls"
        );
        assert!(
            dec_no_tools.tool_bytes.is_empty(),
            "#1405: tools=[] must not accumulate tool_bytes"
        );
        assert_eq!(
            String::from_utf8_lossy(&dec_no_tools.text_bytes),
            std::str::from_utf8(payload).unwrap()
        );

        // 2. tools=[...] + tool_choice="none" -> tools_active = false -> NEVER extracts tool_calls
        let tools_none_active = serving_tools_inject_active_1352_ir(true, true);
        assert!(!tools_none_active);
        let mut dec_tc_none =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_none_active);
        dec_tc_none.push_token_with(200_004, |_| b"");
        dec_tc_none.push_token_with(1, |_| b"Hello ");
        dec_tc_none.push_token_with(200_005, |_| b"");
        dec_tc_none.push_token_with(10, |_| payload.as_slice());
        dec_tc_none.push_token_with(200_004, |_| b"");
        dec_tc_none.push_token_with(2, |_| b" world");
        assert!(dec_tc_none.tool_calls_json().is_empty());
        let vis = String::from_utf8_lossy(&dec_tc_none.text_bytes);
        assert!(vis.starts_with("Hello "));
        assert!(vis.contains("get_weather"));
        assert!(
            vis.ends_with(" world"),
            "#1405: subsequent <|content_text|> must remain visible when tools_active=false: {vis}"
        );

        // 3. tools=[...] + tool_choice="auto" -> tools_active = true -> extracts tool_calls cleanly
        let tools_auto_active = serving_tools_inject_active_1352_ir(true, false);
        assert!(tools_auto_active);
        let mut dec_active =
            crate::InklingChannelDecoder::new_for_effort_with_tools("low", tools_auto_active);
        dec_active.push_token_with(200_005, |_| b"");
        let ch_active = dec_active.push_token_with(10, |_| payload.as_slice());
        assert_eq!(ch_active, crate::ActiveChannel::ToolCall);
        assert_eq!(dec_active.tool_calls_json().len(), 1);
        assert!(dec_active.text_bytes.is_empty());

        // Part C (#1443): Muse-Glimmer `tool_choice: "none"` preserves exact system prompt prefix
        // (`auto` == `none`) while `MgChannelDecoder` still strictly blocks extraction!
        assert!(serving_tools_inject_prompt_1443_ir(true));
        assert!(!serving_tools_allow_call_1443_ir(true, true));
        assert!(serving_tools_allow_call_1443_ir(true, false));
    }

    #[test]
    fn red_green_1467_unclosed_atem_eof_and_cross_paired_invoke() {
        let edit_tool = OpenAiToolDef {
            name: "edit".to_string(),
            description: "Edit a file".to_string(),
            parameters_json:
                r#"{"type":"object","properties":{"path":{"type":"string"},"edits":{"type":"array"}}}"#
                    .to_string(),
        };
        let tools = vec![edit_tool];

        // Case 1: Model omits `</atem:parameter></atem:invoke></atem:function_calls>` before `<|eot|>`.
        let seq_unclosed: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"path\">src/main.rs</atem:parameter><atem:parameter name=\"edits\">[{\"old\":\"a\",\"new\":\"b\"}]",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis1, _rea1, calls1) = run_stream_with_tools(&seq_unclosed, &tools, None);
        assert_eq!(
            calls1.len(),
            1,
            "#1467 Case 1: unclosed ATEM at <|eot|> must recover declared tool call (got vis={vis1:?})"
        );
        assert_eq!(
            calls1[0],
            r#"{"name":"edit","arguments":{"path":"src/main.rs","edits":[{"old":"a","new":"b"}]}}"#
        );
        assert!(
            vis1.is_empty(),
            "#1467 Case 1: recovered ATEM must not leak raw XML into visible text: {vis1:?}"
        );

        // Case 2: Two consecutive `<atem:invoke>` where #1 misses `</atem:invoke>` and #2 is closed.
        let seq_cross: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"path\">a.py</atem:parameter><atem:parameter name=\"edits\">[{\"line\":1}]</atem:parameter><atem:invoke name=\"edit\"><atem:parameter name=\"path\">b.py</atem:parameter><atem:parameter name=\"edits\">[{\"line\":2}]</atem:parameter></atem:invoke></atem:function_calls>",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vis2, _rea2, calls2) = run_stream_with_tools(&seq_cross, &tools, None);
        assert_eq!(
            calls2.len(),
            2,
            "#1467 Case 2: missing </atem:invoke> on call #1 must not cross-pair into call #2 (got {calls2:?})"
        );
        assert_eq!(
            calls2[0],
            r#"{"name":"edit","arguments":{"path":"a.py","edits":[{"line":1}]}}"#
        );
        assert_eq!(
            calls2[1],
            r#"{"name":"edit","arguments":{"path":"b.py","edits":[{"line":2}]}}"#
        );
        assert!(vis2.is_empty());

        // Case 3: Byte-by-byte streaming invariance for both Case 1 & Case 2.
        for (label, seq, exp_vis, exp_calls) in [
            ("unclosed_eot", &seq_unclosed, &vis1, &calls1),
            ("cross_paired", &seq_cross, &vis2, &calls2),
        ] {
            let mut byte_seq: Vec<(u32, &[u8])> = Vec::new();
            for &(id, bytes) in seq {
                if id == NORMAL_TOK {
                    for i in 0..bytes.len() {
                        byte_seq.push((NORMAL_TOK, &bytes[i..i + 1]));
                    }
                } else {
                    byte_seq.push((id, b""));
                }
            }
            let (vb, _, cb) = run_stream_with_tools(&byte_seq, &tools, None);
            assert_eq!(
                &vb, exp_vis,
                "#1467 byte streaming visible mismatch on {label}"
            );
            assert_eq!(
                &cb, exp_calls,
                "#1467 byte streaming calls mismatch on {label}"
            );
        }

        // Case 4: Fail-closed invariants preserved: undeclared tool, code fence, tool_choice="none".
        let seq_undeclared: Vec<(u32, &[u8])> = vec![
            (NORMAL_TOK, b" to=user"),
            (MG_TOK_MESSAGE, b""),
            (
                NORMAL_TOK,
                b"<atem:function_calls><atem:invoke name=\"unknown_fn\"><atem:parameter name=\"x\">1",
            ),
            (MG_TOK_EOT, b""),
        ];
        let (vu, _, cu) = run_stream_with_tools(&seq_undeclared, &tools, None);
        assert!(cu.is_empty(), "undeclared unclosed ATEM must not extract");
        assert!(
            vu.contains("unknown_fn"),
            "undeclared unclosed ATEM must remain visible"
        );

        let (v_none, _, c_none) =
            run_stream_with_tools(&seq_unclosed, &tools, Some(&ToolChoice::None));
        assert!(c_none.is_empty(), "tool_choice=none must never extract");
        assert!(
            !v_none.contains("src/main.rs"),
            "#1765 Vuln 4: tool_choice=none must suppress declared ATEM markup"
        );
    }
}
