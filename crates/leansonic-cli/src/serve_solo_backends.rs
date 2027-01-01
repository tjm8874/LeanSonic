//! Issue `#1597` (Wave 2C): Thin Solo `ServingBackend` adapters hoisted out of `cli/main.rs`.
//!
//! Consolidates `InklingGpuServingBackend`, `QwenGpuServingBackend`, and `Qwen4GpuServingBackend`
//! onto shared UTF-8 channel-delta streaming helpers so `main.rs` stays focused on CLI dispatch.

use std::env;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::generated_spec::PREFILL_CHUNK_TOKENS;
use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::qwen38_dmtp::{
    dmtp_spec_decode_tokens_cancellable_with_filter_1685 as q38_dmtp_spec_decode_tokens_cancellable_with_filter_1685,
    dmtp_spec_prefill_prompt as q38_dmtp_spec_prefill_prompt, Qwen38DmtpDrafter,
};
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_auto_with_filter_1685 as q38_spec_decode_tokens_auto_with_filter_1685,
    spec_decode_tokens_with_filter_1685 as q38_spec_decode_tokens_with_filter_1685,
    spec_prefill_prompt_with_early_token as q38_spec_prefill_prompt_with_early_token,
    spec_reserve_verify as q38_spec_reserve_verify, Qwen38MtpDrafter, SpecStats as Q38SpecStats,
};
use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
use leansonic_core::qwen_bpe::{
    is_qwen_thinking_disabled_effort, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END,
    QWEN_TOK_THINK_CLOSE, QWEN_TOK_THINK_OPEN,
};
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, InklingChannelDecoder, OpenAiUsage,
    QwenChannelDecoder, ServingBackend, StreamDelta,
};
use leansonic_core::tiktoken::{TiktokenBpe, TOK_END_SAMPLING};

use crate::{request_chat_turns_rendered_for_inkling, serve_qwen4, write_utf8_prefix};

#[inline]
fn effective_reasoning_effort<'a>(req: &'a GenerationRequest, default_effort: &'a str) -> &'a str {
    if req.thinking_disabled() {
        "off"
    } else {
        req.reasoning_effort.as_deref().unwrap_or(default_effort)
    }
}

#[inline]
fn flush_utf8_channel_deltas(
    reasoning_bytes: &[u8],
    text_bytes: &[u8],
    think_cursor: &mut usize,
    vis_cursor: &mut usize,
    on_event: &mut dyn FnMut(StreamDelta<'_>),
) {
    if *think_cursor < reasoning_bytes.len() {
        let mut chunk_buf = Vec::new();
        if let Ok(consumed) = write_utf8_prefix(&mut chunk_buf, &reasoning_bytes[*think_cursor..]) {
            if consumed > 0 {
                *think_cursor += consumed;
                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                    on_event(StreamDelta::Reasoning(s));
                }
            }
        }
    }
    if *vis_cursor < text_bytes.len() {
        let mut chunk_buf = Vec::new();
        if let Ok(consumed) = write_utf8_prefix(&mut chunk_buf, &text_bytes[*vis_cursor..]) {
            if consumed > 0 {
                *vis_cursor += consumed;
                if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                    on_event(StreamDelta::Visible(s));
                }
            }
        }
    }
}

#[inline]
fn flush_channel_tails(
    reasoning_bytes: &[u8],
    text_bytes: &[u8],
    think_cursor: usize,
    vis_cursor: usize,
    on_event: &mut dyn FnMut(StreamDelta<'_>),
) {
    if think_cursor < reasoning_bytes.len() {
        let tail = String::from_utf8_lossy(&reasoning_bytes[think_cursor..]);
        on_event(StreamDelta::Reasoning(&tail));
    }
    if vis_cursor < text_bytes.len() {
        let tail = String::from_utf8_lossy(&text_bytes[vis_cursor..]);
        on_event(StreamDelta::Visible(&tail));
    }
}

pub(crate) struct InklingGpuServingBackend {
    pub(crate) gpu: Mutex<(
        Inkling2GpuEngine,
        leansonic_core::sticky_slot::StickySlotTable,
    )>,
    pub(crate) tok: TiktokenBpe,
    pub(crate) device_name: String,
    pub(crate) spec_k: usize,
    pub(crate) default_effort: String,
    pub(crate) script_filter: leansonic_core::serving::ScriptFilterMode,
    pub(crate) script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
}

impl ServingBackend for InklingGpuServingBackend {
    fn backend_label(&self) -> String {
        format!(
            "blackwell-gpu:{} (inkling-2-mini, spec={})",
            self.device_name, self.spec_k
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec!["inkling-2-mini".to_string()]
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
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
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
        _cancel: Arc<std::sync::atomic::AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = effective_reasoning_effort(req, &self.default_effort);
        let ink_turns_owned = request_chat_turns_rendered_for_inkling(req);
        let ink_turns: Vec<(&str, &str)> = ink_turns_owned
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect();
        let (prompt_ids, role_spans) = self
            .tok
            .encode_inkling2_chat_turns_with_role_spans(&ink_turns, effort);
        let max_new = req.max_tokens.clamp(1, 8192);

        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| "GPU engine mutex poisoned".to_string())?;
        let (gpu, slots) = &mut *guard;
        gpu.ctx.bind_current()?;
        let allow_reuse = env::var("LEANSONIC_INK2_PREFIX_REUSE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let acq =
            slots
                .acquire(&prompt_ids)
                .unwrap_or(leansonic_core::sticky_slot::SlotAcquisition {
                    slot_id: 0,
                    reuse_len: 0,
                });
        let reuse_len = leansonic_core::generated_low_ir::ink2_c1_prefix_reuse_len_1353_ir(
            acq.reuse_len as u64,
            gpu.current_pos() as u64,
            prompt_ids.len() as u64,
            gpu.basin_kv_enabled(),
            allow_reuse,
        ) as usize;
        if reuse_len == 0 {
            gpu.reset()?;
        }
        gpu.set_basin_kv_authority_spans(&role_spans);
        if prompt_ids.len() + max_new > gpu.max_ctx {
            slots.release_free(0);
            return Err(format!(
                "prompt_tokens ({}) + max_tokens ({max_new}) exceeds server max_ctx ({})",
                prompt_ids.len(),
                gpu.max_ctx
            ));
        }

        let delta_prompt = &prompt_ids[reuse_len..];
        let (mut next, _prefill_ms) = match gpu.prefill_tokens(delta_prompt) {
            Ok(v) => v,
            Err(e) => {
                slots.release_free(0);
                return Err(e);
            }
        };
        let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
            self.script_filter,
            req,
            &self.script_bitsets,
            leansonic_core::inkling2_gpu::VOCAB,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );
        let tools_active = leansonic_core::generated_low_ir::serving_tools_allow_call_1443_ir(
            !req.tools.is_empty(),
            matches!(
                req.tool_choice,
                Some(leansonic_core::serving::ToolChoice::None)
            ),
        );
        let mut dec = InklingChannelDecoder::new_for_effort_with_tools(effort, tools_active);
        let mut vis_cursor = 0usize;
        let mut think_cursor = 0usize;
        let mut emit_ink_tok = |tok_id: u32| {
            let _ch = dec.push_token_with(tok_id, |id| self.tok.decode_token_bytes(id));
            flush_utf8_channel_deltas(
                &dec.reasoning_bytes,
                &dec.text_bytes,
                &mut think_cursor,
                &mut vis_cursor,
                on_event,
            );
        };
        let (generated, terminal_tok) = if req.reasoning_budget_tokens.is_some() {
            if turn_sf.is_enabled() {
                next = turn_sf.filter_and_observe_token(
                    next,
                    TOK_END_SAMPLING,
                    |id| self.tok.is_special_token(id),
                    |id| self.tok.decode_token_bytes(id),
                    || gpu.read_last_logits(),
                )?;
            }
            // Issue `#1352`: Enforce exact `ReasoningBudgetGuard` on Inkling-2 C=1 serving.
            let mut budget_guard =
                leansonic_core::serving::ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
            let mut in_thinking = false;
            let mut forbid_thinking =
                req.thinking_disabled() || is_qwen_thinking_disabled_effort(effort);
            let mut cur = next;
            let mut generated = Vec::with_capacity(max_new);
            let mut terminal_tok = cur;
            while generated.len() < max_new {
                if _cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                if cur == TOK_END_SAMPLING {
                    terminal_tok = TOK_END_SAMPLING;
                    break;
                }
                if cur == leansonic_core::tiktoken::TOK_CONTENT_THINKING {
                    if forbid_thinking || budget_guard.is_closed() {
                        forbid_thinking = true;
                        in_thinking = false;
                    } else {
                        in_thinking = true;
                    }
                } else if cur == leansonic_core::tiktoken::TOK_CONTENT_TEXT {
                    in_thinking = false;
                } else if in_thinking {
                    let (take, close_now) = budget_guard.accept_thinking_batch(1);
                    if close_now {
                        if take == 1 {
                            generated.push(cur);
                            emit_ink_tok(cur);
                            if generated.len() >= max_new {
                                terminal_tok = cur;
                                break;
                            }
                            let _ = gpu.forward_greedy_token(cur)?;
                        }
                        cur = leansonic_core::tiktoken::TOK_CONTENT_TEXT;
                        in_thinking = false;
                        forbid_thinking = true;
                        gpu.set_seq_forbid_thinking(0, true);
                    }
                }
                generated.push(cur);
                emit_ink_tok(cur);
                terminal_tok = cur;
                if generated.len() >= max_new {
                    break;
                }
                let raw_cur = gpu.forward_greedy_token(cur)?;
                cur = if turn_sf.is_enabled() {
                    turn_sf.filter_and_observe_token(
                        raw_cur,
                        TOK_END_SAMPLING,
                        |id| self.tok.is_special_token(id),
                        |id| self.tok.decode_token_bytes(id),
                        || gpu.read_last_logits(),
                    )?
                } else {
                    raw_cur
                };
            }
            (generated, terminal_tok)
        } else if turn_sf.is_enabled() {
            let tok_ref = &self.tok;
            let mut rf = |eng: &Inkling2GpuEngine, row_opt: Option<usize>, cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    TOK_END_SAMPLING,
                    |id| tok_ref.is_special_token(id),
                    |id| tok_ref.decode_token_bytes(id),
                    || eng.read_batch_row_logits_1685(row_opt),
                )
            };
            gpu.generate_greedy_tokens_with_filter_1685(
                next,
                max_new,
                Some(TOK_END_SAMPLING),
                &prompt_ids,
                Some(&mut rf),
                emit_ink_tok,
            )?
        } else {
            gpu.generate_greedy_tokens(
                next,
                max_new,
                Some(TOK_END_SAMPLING),
                &prompt_ids,
                emit_ink_tok,
            )?
        };
        flush_channel_tails(
            &dec.reasoning_bytes,
            &dec.text_bytes,
            think_cursor,
            vis_cursor,
            on_event,
        );

        // Record exact committed prefix in VRAM for C=1 sticky-slot multi-turn reuse (#1353).
        if allow_reuse && !_cancel.load(std::sync::atomic::Ordering::Relaxed) {
            let mut committed = Vec::with_capacity(prompt_ids.len() + generated.len());
            committed.extend_from_slice(&prompt_ids);
            committed.extend_from_slice(&generated);
            committed.truncate(gpu.current_pos());
            slots.release_cached(0, committed);
        } else {
            slots.release_free(0);
        }
        let hit_stop =
            terminal_tok == TOK_END_SAMPLING || (max_new > 0 && generated.len() < max_new);
        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let usage = OpenAiUsage::with_cached_tokens(prompt_ids.len(), generated.len(), reuse_len);
        Ok(GenerationOutput {
            model: "inkling-2-mini".to_string(),
            text: String::from_utf8_lossy(&dec.text_bytes).into_owned(),
            reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes).into_owned(),
            tool_calls_json: dec.tool_calls_json_for_tools(&req.tools),
            token_ids: generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: delta_prompt.len().div_ceil(PREFILL_CHUNK_TOKENS),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

pub(crate) type Qwen38ServeState = (
    Qwen38GpuEngine,
    Option<Qwen38MtpDrafter>,
    Option<Qwen38DmtpDrafter>,
    leansonic_core::sticky_slot::StickySlotTable,
    Option<leansonic_core::qwen38_gpu::Qwen38HostRecurrentSnapshot>,
);

pub(crate) struct QwenGpuServingBackend {
    pub(crate) gpu: Mutex<Qwen38ServeState>,
    pub(crate) tok: QwenBpeTokenizer,
    pub(crate) device_name: String,
    pub(crate) spec_k: usize,
    /// `--spec auto` (#297): per-cycle suffix-vs-MTP choice, `spec_k` = MTP depth cap.
    pub(crate) spec_auto: bool,
    pub(crate) default_effort: String,
    pub(crate) script_filter: leansonic_core::serving::ScriptFilterMode,
    pub(crate) script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
}

impl ServingBackend for QwenGpuServingBackend {
    fn backend_label(&self) -> String {
        let spec = if self.spec_auto && self.spec_k > 0 {
            "auto".to_string()
        } else {
            self.spec_k.to_string()
        };
        format!(
            "blackwell-gpu:{} (qwen3.8-flash-next, 22-shard, spec={spec})",
            self.device_name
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
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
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
        _cancel: Arc<std::sync::atomic::AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = effective_reasoning_effort(req, &self.default_effort);
        let thinking_off = is_qwen_thinking_disabled_effort(effort);
        let mut q38_tools_sys = String::new();
        let q38_turns = req.structured_turns_with_tools(&mut q38_tools_sys);
        let (prompt_ids, role_spans) = self
            .tok
            .encode_qwen38_chat_turns_structured_with_role_spans(&q38_turns, effort);
        let max_new = req.max_tokens.clamp(1, 32768);

        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| "GPU engine mutex poisoned".to_string())?;
        let (gpu, mtp_opt, dmtp_opt, slots, host_snap_opt) = &mut *guard;
        let prev_loop = gpu.loop_active();
        gpu.ctx.bind_current()?;
        gpu.set_loop_passes_for_thinking(!thinking_off)?;
        let loop_changed = prev_loop != gpu.loop_active();
        let allow_reuse = env::var("LEANSONIC_Q38_PREFIX_REUSE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let acq =
            slots
                .acquire(&prompt_ids)
                .unwrap_or(leansonic_core::sticky_slot::SlotAcquisition {
                    slot_id: 0,
                    reuse_len: 0,
                });
        let mtp_synced = mtp_opt
            .as_ref()
            .is_none_or(|m| m.position() == acq.reuse_len);
        let dmtp_synced = dmtp_opt
            .as_ref()
            .is_none_or(|d| d.ring_state().1 == acq.reuse_len);
        let snap_pos = host_snap_opt
            .as_ref()
            .filter(|s| {
                s.tokens
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    >= s.saved_pos
            })
            .map_or(0, |s| s.saved_pos);
        let lcp_effective = acq.reuse_len.max(snap_pos);
        let reuse_mode = leansonic_core::generated_low_ir::q38_c1_prefix_reuse_mode_1353_ir(
            lcp_effective as u64,
            gpu.current_pos() as u64,
            snap_pos as u64,
            prompt_ids.len() as u64,
            loop_changed,
            mtp_synced,
            dmtp_synced,
            allow_reuse,
        );
        let reuse_len = match reuse_mode {
            1 => acq.reuse_len,
            2 => {
                // Issue #1353: Rewind via +0 B VRAM host PLE+GDN recurrent snapshot while retaining QSA KV!
                let snap = host_snap_opt.as_ref().expect("snap verified by Lean IR");
                let rlen = snap.saved_pos;
                gpu.restore_recurrent_state_host(snap)?;
                if let Some(mtp) = mtp_opt.as_mut() {
                    mtp.rewind(rlen);
                }
                if let Some(dmtp) = dmtp_opt.as_mut() {
                    dmtp.rewind(rlen);
                }
                rlen
            }
            _ => {
                gpu.reset()?;
                if let Some(mtp) = mtp_opt.as_mut() {
                    mtp.reset();
                }
                if let Some(dmtp) = dmtp_opt.as_mut() {
                    dmtp.reset();
                }
                0
            }
        };
        gpu.set_basin_kv_authority_spans(&role_spans);
        if prompt_ids.len() + max_new > gpu.max_ctx {
            slots.release_free(0);
            return Err(format!(
                "prompt_tokens ({}) + max_tokens ({max_new}) exceeds server max_ctx ({})",
                prompt_ids.len(),
                gpu.max_ctx
            ));
        }
        let delta_prompt = &prompt_ids[reuse_len..];

        let refs = Qwen38MtpDrafter::target_q4_refs(gpu);
        let mut spec_k_auto = self.spec_k;
        let mut dec = QwenChannelDecoder::new(!thinking_off);
        let mut vis_cursor = 0usize;
        let mut think_cursor = 0usize;
        let mut spec_stats = Q38SpecStats::default();
        let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];
        let mut emit_tok = |tok_id: u32| {
            let _ch = dec.push_token_with(tok_id, self.tok.is_special_token(tok_id), |id| {
                self.tok.decode_token_bytes(id)
            });
            flush_utf8_channel_deltas(
                &dec.reasoning_bytes,
                &dec.text_bytes,
                &mut think_cursor,
                &mut vis_cursor,
                on_event,
            );
        };
        let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
            self.script_filter,
            req,
            &self.script_bitsets,
            Q38_VOCAB,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );
        let sf_enabled = turn_sf.is_enabled();
        let mut early_emitted_first = false;
        let (mut next, first_draft, _prefill_ms) = if let (Some(mtp), Some(dmtp)) =
            (mtp_opt.as_mut(), dmtp_opt.as_mut())
        {
            let r =
                match q38_dmtp_spec_prefill_prompt(gpu, mtp, dmtp, refs, delta_prompt, max_new > 0)
                {
                    Ok(v) => v,
                    Err(e) => {
                        slots.release_free(0);
                        return Err(e);
                    }
                };
            if let Err(e) = q38_spec_reserve_verify(
                gpu,
                leansonic_core::generated_spec::Q38_SPEC_AUTO_MAX_K_1712_SSOT,
                true,
            ) {
                slots.release_free(0);
                return Err(e);
            }
            r
        } else if let Some(mtp) = mtp_opt.as_mut() {
            let r = match q38_spec_prefill_prompt_with_early_token(
                gpu,
                mtp,
                refs,
                delta_prompt,
                max_new > 0,
                |tok1| {
                    if !sf_enabled && max_new > 0 && !stops.contains(&tok1) {
                        emit_tok(tok1);
                        early_emitted_first = true;
                    }
                },
            ) {
                Ok(v) => v,
                Err(e) => {
                    slots.release_free(0);
                    return Err(e);
                }
            };
            // Verify checkpoints after the prompt; `auto` drafts as deep as they fit (#306).
            let k_vram = match q38_spec_reserve_verify(gpu, self.spec_k, self.spec_auto) {
                Ok(v) => v,
                Err(e) => {
                    slots.release_free(0);
                    return Err(e);
                }
            };
            if self.spec_auto {
                spec_k_auto = k_vram;
            }
            r
        } else {
            let (n0, p_ms) = match gpu.prefill_tokens(delta_prompt) {
                Ok(v) => v,
                Err(e) => {
                    slots.release_free(0);
                    return Err(e);
                }
            };
            (n0, 0, p_ms)
        };
        if sf_enabled {
            next = turn_sf.filter_and_observe_token(
                next,
                QWEN_TOK_IM_END,
                |id| self.tok.is_special_token(id),
                |id| self.tok.decode_token_bytes(id),
                || gpu.read_last_logits(),
            )?;
        }
        // Issue #1353: Snapshot prompt-end PLE+GDN recurrent state to host RAM (+0 B VRAM)
        // so branching/shared-system-prompt turns rewind cleanly without resetting to 0!
        if allow_reuse {
            if let Ok(snap) = gpu.snapshot_recurrent_state_host(&prompt_ids) {
                *host_snap_opt = Some(snap);
            }
        }
        let mut on_tok = |tok_id: u32| {
            if early_emitted_first {
                early_emitted_first = false;
                return;
            }
            emit_tok(tok_id);
        };
        let generated = if req.reasoning_budget_tokens.is_some() {
            // Issue `#1352`: Enforce exact `ReasoningBudgetGuard` on Qwen3.8 C=1 serving.
            let mut budget_guard =
                leansonic_core::serving::ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
            let mut in_thinking = !thinking_off;
            let mut cur = next;
            let mut out = Vec::with_capacity(max_new);
            while out.len() < max_new {
                if _cancel.load(std::sync::atomic::Ordering::Relaxed) || stops.contains(&cur) {
                    break;
                }
                if cur == QWEN_TOK_THINK_OPEN {
                    if !budget_guard.is_closed() {
                        in_thinking = true;
                    }
                } else if cur == QWEN_TOK_THINK_CLOSE {
                    in_thinking = false;
                } else if in_thinking {
                    let (take, close_now) = budget_guard.accept_thinking_batch(1);
                    if close_now {
                        if take == 1 {
                            out.push(cur);
                            on_tok(cur);
                            if out.len() >= max_new {
                                break;
                            }
                            let _ = gpu.forward_greedy_token(cur)?;
                        }
                        cur = QWEN_TOK_THINK_CLOSE;
                        in_thinking = false;
                    }
                }
                out.push(cur);
                on_tok(cur);
                if out.len() >= max_new {
                    break;
                }
                let raw_cur = gpu.forward_greedy_token(cur)?;
                cur = if sf_enabled {
                    turn_sf.filter_and_observe_token(
                        raw_cur,
                        QWEN_TOK_IM_END,
                        |id| self.tok.is_special_token(id),
                        |id| self.tok.decode_token_bytes(id),
                        || gpu.read_last_logits(),
                    )?
                } else {
                    raw_cur
                };
            }
            out
        } else if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
            let tok_ref = &self.tok;
            let mut rf = |eng: &Qwen38GpuEngine, row: usize, cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    QWEN_TOK_IM_END,
                    |id| tok_ref.is_special_token(id),
                    |id| tok_ref.decode_token_bytes(id),
                    || {
                        let mut logits = vec![0.0f32; Q38_VOCAB];
                        eng.copy_verify_logits_row(row, &mut logits)?;
                        Ok(logits)
                    },
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilter1685<'_, Qwen38GpuEngine, usize> =
                if sf_enabled { Some(&mut rf) } else { None };
            q38_dmtp_spec_decode_tokens_cancellable_with_filter_1685(
                gpu,
                mtp,
                dmtp,
                refs,
                &prompt_ids,
                next,
                first_draft,
                max_new,
                &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                Some(&_cancel),
                &mut spec_stats,
                rf_opt,
                &mut on_tok,
            )?
        } else if let Some(mtp) = mtp_opt.as_mut() {
            let tok_ref = &self.tok;
            let mut rf = |eng: &Qwen38GpuEngine, row: usize, cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    QWEN_TOK_IM_END,
                    |id| tok_ref.is_special_token(id),
                    |id| tok_ref.decode_token_bytes(id),
                    || {
                        let mut logits = vec![0.0f32; Q38_VOCAB];
                        eng.copy_verify_logits_row(row, &mut logits)?;
                        Ok(logits)
                    },
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilter1685<'_, Qwen38GpuEngine, usize> =
                if sf_enabled { Some(&mut rf) } else { None };
            if self.spec_auto {
                q38_spec_decode_tokens_auto_with_filter_1685(
                    gpu,
                    mtp,
                    refs,
                    &prompt_ids,
                    next,
                    first_draft,
                    max_new,
                    spec_k_auto,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    &mut spec_stats,
                    rf_opt,
                    &mut on_tok,
                )?
            } else {
                q38_spec_decode_tokens_with_filter_1685(
                    gpu,
                    mtp,
                    refs,
                    next,
                    first_draft,
                    max_new,
                    self.spec_k,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    &mut spec_stats,
                    rf_opt,
                    &mut on_tok,
                )?
            }
        } else if sf_enabled {
            let mut out = Vec::with_capacity(max_new);
            let mut cur = next;
            for step in 0..max_new {
                if _cancel.load(std::sync::atomic::Ordering::Relaxed) || stops.contains(&cur) {
                    break;
                }
                out.push(cur);
                on_tok(cur);
                if step + 1 == max_new {
                    break;
                }
                let raw_cur = gpu.forward_greedy_token(cur)?;
                cur = turn_sf.filter_and_observe_token(
                    raw_cur,
                    QWEN_TOK_IM_END,
                    |id| self.tok.is_special_token(id),
                    |id| self.tok.decode_token_bytes(id),
                    || gpu.read_last_logits(),
                )?;
            }
            out
        } else {
            gpu.generate_greedy_tokens(
                next,
                max_new,
                &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                &mut on_tok,
            )?
        };
        // Record exact committed prefix in VRAM (KV + GDN + ShortConv + PLE 9-tok window)
        // for zero-copy in-place multi-turn sticky-slot reuse (#334).
        let mut committed = Vec::with_capacity(prompt_ids.len() + generated.len());
        committed.extend_from_slice(&prompt_ids);
        committed.extend_from_slice(&generated);
        committed.truncate(gpu.current_pos());
        slots.release_cached(0, committed);

        let hit_stop = max_new > 0 && generated.len() < max_new;
        dec.finish(hit_stop);
        flush_channel_tails(
            &dec.reasoning_bytes,
            &dec.text_bytes,
            think_cursor,
            vis_cursor,
            on_event,
        );
        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let usage = OpenAiUsage::with_cached_tokens(prompt_ids.len(), generated.len(), reuse_len);
        Ok(GenerationOutput {
            model: "qwen3.8-flash-next".to_string(),
            text: String::from_utf8_lossy(&dec.text_bytes).into_owned(),
            reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes).into_owned(),
            tool_calls_json: Vec::new(),
            token_ids: generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: delta_prompt.len().div_ceil(PREFILL_CHUNK_TOKENS),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

pub(crate) struct Qwen4GpuServingBackend {
    pub(crate) gpu: Mutex<Qwen4GpuEngine>,
    pub(crate) cache: Mutex<serve_qwen4::Q4SlotCacheManager>,
    pub(crate) tok: QwenBpeTokenizer,
    pub(crate) device_name: String,
    pub(crate) spec_k: usize,
    pub(crate) spec_auto: bool,
    pub(crate) default_effort: String,
    pub(crate) script_filter: leansonic_core::serving::ScriptFilterMode,
    pub(crate) script_bitsets: Arc<leansonic_core::serving::CjkScriptBitsetCache>,
    pub(crate) prefix_token_cache: Mutex<leansonic_core::qwen_bpe::PrefixTokenCache>,
}

impl ServingBackend for Qwen4GpuServingBackend {
    fn backend_label(&self) -> String {
        let spec = if self.spec_auto && self.spec_k > 0 {
            "auto".to_string()
        } else {
            self.spec_k.to_string()
        };
        format!(
            "blackwell-gpu:{} (qwen4-35b-a3b, spec={spec})",
            self.device_name
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec!["qwen4-35b-a3b".to_string()]
    }

    fn prepare_request(
        &self,
        req: &GenerationRequest,
    ) -> Result<Option<Vec<u32>>, leansonic_core::serving::PreStreamError> {
        let effort = effective_reasoning_effort(req, &self.default_effort);
        let mut tools_sys = String::new();
        let turns = req.structured_turns_with_tools(&mut tools_sys);
        let prompt_ids = match self.prefix_token_cache.lock() {
            Ok(mut cache) => self
                .tok
                .encode_qwen4_chat_turns_structured_cached(&mut cache, &turns, effort),
            Err(_) => self.tok.encode_qwen4_chat_turns_structured(&turns, effort),
        };
        let max_new = req.max_tokens.clamp(1, 32768);
        if let Ok(gpu) = self.gpu.lock() {
            if prompt_ids.len() + max_new > gpu.max_ctx {
                return Err(
                    leansonic_core::serving::PreStreamError::context_length_exceeded(
                        prompt_ids.len(),
                        max_new,
                        gpu.max_ctx,
                    ),
                );
            }
        }
        Ok(Some(prompt_ids))
    }

    fn validate_request(
        &self,
        req: &GenerationRequest,
    ) -> Result<(), leansonic_core::serving::PreStreamError> {
        self.prepare_request(req).map(|_| ())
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
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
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
        slot_id: usize,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.generate_prepared_stream_cancellable(req, slot_id, cancel, None, on_event)
    }

    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = effective_reasoning_effort(req, &self.default_effort);
        let thinking_off = is_qwen_thinking_disabled_effort(effort);
        let prompt_ids = match prepared_prompt_ids {
            Some(ids) => ids,
            None => {
                let mut tools_sys = String::new();
                let turns = req.structured_turns_with_tools(&mut tools_sys);
                match self.prefix_token_cache.lock() {
                    Ok(mut cache) => self
                        .tok
                        .encode_qwen4_chat_turns_structured_cached(&mut cache, &turns, effort),
                    Err(_) => self.tok.encode_qwen4_chat_turns_structured(&turns, effort),
                }
            }
        };
        let max_new = req.max_tokens.clamp(1, 32768);

        let mut gpu = self
            .gpu
            .lock()
            .map_err(|_| "GPU engine mutex poisoned".to_string())?;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| "Qwen4 slot cache mutex poisoned".to_string())?;
        if prompt_ids.len() + max_new > gpu.max_ctx {
            return Err(format!(
                "prompt_tokens ({}) + max_tokens ({max_new}) exceeds server max_ctx ({})",
                prompt_ids.len(),
                gpu.max_ctx
            ));
        }
        gpu.ctx.bind_current()?;
        gpu.set_loop_passes_for_thinking(!thinking_off)?;
        gpu.set_forbid_thinking(thinking_off);
        gpu.set_sampling(req.temperature, req.top_p, req.seed);
        let (slot_id, mut reuse_len, eff_opt) =
            cache.acquire_and_prepare_respelled(&mut gpu, &prompt_ids, Some(&self.tok))?;
        let prompt_ids = match eff_opt {
            Some(eff) if eff.len() + max_new <= gpu.max_ctx => eff,
            Some(_) => {
                cache.gdn_store.purge_slot(slot_id);
                gpu.reset_slot(slot_id)?;
                reuse_len = 0;
                prompt_ids
            }
            None => prompt_ids,
        };
        let cached_tokens = OpenAiUsage::finalize_cached_prompt_tokens(
            prompt_ids.len(),
            reuse_len,
            gpu.slot_pos(slot_id),
        );
        if reuse_len > 0 && cached_tokens == 0 {
            cache.gdn_store.purge_slot(slot_id);
            gpu.reset_slot(slot_id)?;
            reuse_len = 0;
        }
        let _ = gpu.audit_dflash2_slot_alignment(slot_id);
        let mut turn_sf = leansonic_core::serving::TurnScriptFilter::for_request(
            self.script_filter,
            req,
            &self.script_bitsets,
            leansonic_core::qwen4_gpu::Q4_VOCAB,
            |id| self.tok.is_special_token(id),
            |id| self.tok.decode_token_bytes(id),
        );
        if let Some(bs) = turn_sf.active_bitset() {
            gpu.set_allow_bitset(bs)?;
        } else {
            gpu.clear_allow_bitset();
        }

        let mut dec = QwenChannelDecoder::new(!thinking_off);
        let mut vis_cursor = 0usize;
        let mut think_cursor = 0usize;
        let mut emit_tok = |tok_id: u32| {
            let _ch = dec.push_token_with(tok_id, self.tok.is_special_token(tok_id), |id| {
                self.tok.decode_token_bytes(id)
            });
            flush_utf8_channel_deltas(
                &dec.reasoning_bytes,
                &dec.text_bytes,
                &mut think_cursor,
                &mut vis_cursor,
                on_event,
            );
        };

        let mut next = match gpu.forward_prefill(&prompt_ids[reuse_len..], true) {
            Ok(t) => t,
            Err(e) => {
                cache.release_error(slot_id);
                return Err(e);
            }
        };
        let mut saved_prompt_end = false;
        let mut generated = Vec::with_capacity(max_new);
        let mut history = prompt_ids.clone();
        let mut hit_stop = false;
        let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];
        // Issue `#1352`: Enforce exact `ReasoningBudgetGuard` on Qwen4 C=1 serving.
        let mut budget_guard =
            leansonic_core::serving::ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
        let mut in_thinking = !thinking_off;
        while generated.len() < max_new {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            if stops.contains(&next) {
                hit_stop = true;
                break;
            }
            if next == QWEN_TOK_THINK_OPEN {
                if !budget_guard.is_closed() {
                    in_thinking = true;
                }
            } else if next == QWEN_TOK_THINK_CLOSE {
                in_thinking = false;
            } else if in_thinking && req.reasoning_budget_tokens.is_some() {
                let (take, close_now) = budget_guard.accept_thinking_batch(1);
                if close_now {
                    if take == 1 {
                        generated.push(next);
                        emit_tok(next);
                        if generated.len() >= max_new
                            || cancel.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            break;
                        }
                        if !saved_prompt_end {
                            cache.save_prompt_end(&mut gpu, slot_id, &prompt_ids);
                            saved_prompt_end = true;
                        }
                        history.push(next);
                        let _ = match gpu.forward_token(next, false) {
                            Ok(t) => t,
                            Err(e) => {
                                cache.release_error(slot_id);
                                return Err(e);
                            }
                        };
                    }
                    next = QWEN_TOK_THINK_CLOSE;
                    in_thinking = false;
                    gpu.set_forbid_thinking(true);
                }
            }
            generated.push(next);
            emit_tok(next);
            if turn_sf.observe_emitted_token(
                next,
                |id| self.tok.is_special_token(id),
                |id| self.tok.decode_token_bytes(id),
            ) {
                if let Some(bs) = turn_sf.active_bitset() {
                    gpu.set_allow_bitset(bs)?;
                } else {
                    gpu.clear_allow_bitset();
                }
            }
            if generated.len() >= max_new || cancel.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            if !saved_prompt_end {
                cache.save_prompt_end(&mut gpu, slot_id, &prompt_ids);
                saved_prompt_end = true;
            }
            if self.spec_k > 0
                && !gpu.loop_active()
                && !(in_thinking && req.reasoning_budget_tokens.is_some())
            {
                let rem = max_new - generated.len();
                let burst_max = if gpu.has_dflash2()
                    && std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref() != Some("0")
                {
                    self.spec_k.max(15)
                } else {
                    self.spec_k
                };
                let (emitted, _, _, _) = match gpu.spec_decode_step(
                    &history,
                    next,
                    burst_max.min(rem.saturating_sub(1)),
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        cache.release_error(slot_id);
                        return Err(e);
                    }
                };
                history.push(next);
                let mut stopped_early = false;
                for (ei, &etok) in emitted.iter().enumerate() {
                    if ei + 1 < emitted.len() {
                        history.push(etok);
                        if !stopped_early {
                            if stops.contains(&etok) {
                                hit_stop = true;
                                stopped_early = true;
                            } else {
                                generated.push(etok);
                                emit_tok(etok);
                                if turn_sf.observe_emitted_token(
                                    etok,
                                    |id| self.tok.is_special_token(id),
                                    |id| self.tok.decode_token_bytes(id),
                                ) {
                                    if let Some(bs) = turn_sf.active_bitset() {
                                        gpu.set_allow_bitset(bs)?;
                                    } else {
                                        gpu.clear_allow_bitset();
                                    }
                                }
                                if generated.len() >= max_new {
                                    stopped_early = true;
                                }
                            }
                        }
                    } else {
                        next = etok;
                    }
                }
                if stopped_early {
                    break;
                }
            } else {
                history.push(next);
                next = match gpu.forward_token(next, true) {
                    Ok(t) => t,
                    Err(e) => {
                        cache.release_error(slot_id);
                        return Err(e);
                    }
                };
            }
        }
        cache.release_completed(&gpu, slot_id, history);
        dec.finish(hit_stop);
        if !cancel.load(std::sync::atomic::Ordering::Relaxed) {
            flush_channel_tails(
                &dec.reasoning_bytes,
                &dec.text_bytes,
                think_cursor,
                vis_cursor,
                on_event,
            );
        }
        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let usage =
            OpenAiUsage::with_cached_tokens(prompt_ids.len(), generated.len(), cached_tokens);
        Ok(GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: String::from_utf8_lossy(&dec.text_bytes).into_owned(),
            reasoning_content: String::from_utf8_lossy(&dec.reasoning_bytes).into_owned(),
            tool_calls_json: Vec::new(),
            token_ids: generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: prompt_ids.len().div_ceil(PREFILL_CHUNK_TOKENS),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
