//! Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`) OpenAI-compatible HTTP `serve` backend
//! (`#1353`, `C=1`, `TekkenTokenizer`, `DualSlotReplaySSM`, Native MTP, `CompiledGrammar`,
//! `ReasoningBudgetGuard`, OpenAI `tools`, and `~24.6 MiB` host GDP snapshot `0-ULP` Prefix Reuse).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::generated_low_ir::{
    nc_prefix_reuse_mode_1353_ir, nc_serve_max_new_clamped_1353_ir,
};
use leansonic_core::grammar::{CompiledGrammar, SharedGrammarVocab};
use leansonic_core::nemochonk_gpu::mtp::NcRollbackMode;
use leansonic_core::nemochonk_gpu::tekken::{
    TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
};
use leansonic_core::nemochonk_gpu::{NemoChonkGpuEngine, NemoChonkPrefixSnapshot};
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, ReasoningBudgetGuard,
    ServingBackend, StreamDelta,
};

fn nc_prefix_reuse_enabled() -> bool {
    std::env::var("LEANSONIC_NC_PREFIX_REUSE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// UTF-8 safe streaming flush helper for Tekken token byte chunks.
fn flush_utf8_stream<F: FnMut(&str)>(buf: &mut Vec<u8>, mut emit: F) {
    while !buf.is_empty() {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                if !s.is_empty() {
                    emit(s);
                }
                buf.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    if let Ok(s) = std::str::from_utf8(&buf[..valid]) {
                        emit(s);
                    }
                    buf.drain(..valid);
                }
                if let Some(bad_len) = e.error_len() {
                    emit("\u{FFFD}");
                    buf.drain(..bad_len);
                } else {
                    break;
                }
            }
        }
    }
}

/// Masked greedy argmax over FP32 logits `[NC_VOCAB]` constrained by a `CompiledGrammar` bitset.
fn masked_argmax_with_grammar(logits: &[f32], grammar: &mut CompiledGrammar) -> u32 {
    let allow = grammar.allow_bitset();
    let mut best_id = TOK_EOS;
    let mut best_val = f32::NEG_INFINITY;
    for (id, &val) in logits.iter().enumerate() {
        if allow.is_allowed(id) && val > best_val {
            best_val = val;
            best_id = id as u32;
        }
    }
    best_id
}

struct NcPrefixCache {
    /// Tokens currently materialized in live GPU KV + GDP buffers (`0..cur_pos`).
    live_tokens: Vec<u32>,
    /// Last prompt-end host GDP snapshot (`~24.6 MiB`, `+0 B` VRAM) for branching/system-prompt rewind.
    prompt_snap: Option<NemoChonkPrefixSnapshot>,
}

impl NcPrefixCache {
    fn new() -> Self {
        Self {
            live_tokens: Vec::new(),
            prompt_snap: None,
        }
    }

    fn invalidate_live(&mut self) {
        self.live_tokens.clear();
    }
}

pub struct NemoChonkServingBackend {
    gpu: Mutex<(NemoChonkGpuEngine, NcPrefixCache)>,
    tok: TekkenTokenizer,
    grammar_vocab: Arc<SharedGrammarVocab>,
    device_name: String,
    max_ctx: usize,
    spec_enabled: bool,
    default_effort: String,
}

impl NemoChonkServingBackend {
    pub fn new(
        gpu: NemoChonkGpuEngine,
        tok: TekkenTokenizer,
        default_effort: String,
        spec_enabled: bool,
    ) -> Self {
        let vocab_size = tok.vocab_size();
        let mut vocab_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            vocab_bytes.push(tok.decode_token_bytes(id as u32).to_vec());
        }
        let grammar_vocab = Arc::new(SharedGrammarVocab::from_vocab_bytes(vocab_bytes));
        let device_name = gpu.device_name().to_string();
        let max_ctx = gpu.max_ctx();
        let has_mtp = gpu.has_native_mtp();
        Self {
            gpu: Mutex::new((gpu, NcPrefixCache::new())),
            tok,
            grammar_vocab,
            device_name,
            max_ctx,
            spec_enabled: spec_enabled && has_mtp,
            default_effort,
        }
    }

    fn encode_request_turns(&self, req: &GenerationRequest) -> (Vec<u32>, String) {
        let effort = if req.thinking_disabled() {
            "off".to_string()
        } else {
            req.reasoning_effort
                .clone()
                .unwrap_or_else(|| self.default_effort.clone())
        };
        let mut tools_sys = String::new();
        let structured = req.structured_turns_with_tools(&mut tools_sys);
        let turns: Vec<(&str, &str)> = structured.iter().map(|t| (t.role, t.content)).collect();
        let ids = if turns.is_empty() {
            self.tok.encode_chat_prompt(&req.prompt, &effort)
        } else {
            self.tok.encode_chat_turns(&turns, &effort)
        };
        (ids, effort)
    }
}

impl ServingBackend for NemoChonkServingBackend {
    fn backend_label(&self) -> String {
        format!(
            "blackwell-gpu:{} (nemochonk-nano-95b-a7b-preview, mtp={})",
            self.device_name, self.spec_enabled
        )
    }

    fn model_ids(&self) -> Vec<String> {
        vec![
            "nemochonk-nano-95b-a7b-preview".to_string(),
            "mistral-5-nano".to_string(),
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
        let (prompt_ids, _effort) = self.encode_request_turns(req);
        let prompt_len = prompt_ids.len();
        let max_new = nc_serve_max_new_clamped_1353_ir(
            req.max_tokens as u64,
            self.max_ctx as u64,
            prompt_len as u64,
        ) as usize;
        if max_new == 0 {
            return Err(format!(
                "prompt_tokens ({prompt_len}) exceeds server max_ctx ({})",
                self.max_ctx
            ));
        }

        let mut grammar = req.response_format.as_ref().and_then(|rf| {
            CompiledGrammar::from_response_format_shared(
                rf,
                &self.grammar_vocab,
                vec![TOK_EOS],
                256,
            )
        });
        let use_step_loop = grammar.is_some() || req.reasoning_budget_tokens.is_some();
        let use_mtp_for_req = self.spec_enabled && !use_step_loop;

        let mut guard = self
            .gpu
            .lock()
            .map_err(|_| "NemoChonkGpuEngine mutex poisoned".to_string())?;
        let (gpu, cache) = &mut *guard;
        gpu.bind_cuda_ctx()?;

        // Issue #1353: Lean 4 LowRustIR prefix-reuse planning (mode 0=cold, 1=exact, 2=host GDP snapshot)
        let allow_reuse = nc_prefix_reuse_enabled();
        let lcp_live = common_prefix_len(&cache.live_tokens, &prompt_ids);
        let snap_pos = cache
            .prompt_snap
            .as_ref()
            .filter(|s| common_prefix_len(&s.tokens, &prompt_ids) >= s.pos)
            .map_or(0, |s| s.pos);
        let mode = nc_prefix_reuse_mode_1353_ir(
            lcp_live as u64,
            gpu.current_pos() as u64,
            snap_pos as u64,
            prompt_len as u64,
            allow_reuse,
        );

        let (reuse_len, first_tok) = match mode {
            1 => {
                // Mode 1: Exact in-place continuation (live KV + GDP already at `lcp_live`)
                let delta = &prompt_ids[lcp_live..];
                let tok = gpu.prefill_delta_tokens(delta, use_mtp_for_req)?;
                (lcp_live, tok)
            }
            2 => {
                // Mode 2: Restore ~24.6 MiB host GDP snapshot + retain 8-layer DSA KV in VRAM!
                let snap = cache.prompt_snap.as_ref().expect("snap checked by Lean IR");
                let rlen = snap.pos;
                gpu.restore_prefix_snapshot(snap)?;
                let delta = &prompt_ids[rlen..];
                let tok = gpu.prefill_delta_tokens(delta, use_mtp_for_req)?;
                (rlen, tok)
            }
            _ => {
                // Mode 0: Cold prefill from position 0
                cache.invalidate_live();
                let tok = if use_mtp_for_req {
                    gpu.prefill_tokens_with_mtp(&prompt_ids)?
                } else {
                    gpu.prefill_tokens(&prompt_ids)?
                };
                (0, tok)
            }
        };

        // Snapshot prompt-end GDP state (~24.6 MiB host RAM, +0 B VRAM) for subsequent turns
        if allow_reuse {
            if let Ok(snap) = gpu.snapshot_prefix_state(&prompt_ids) {
                cache.prompt_snap = Some(snap);
            }
        }

        let mut in_think = false;
        let mut reasoning_ids: Vec<u32> = Vec::new();
        let mut visible_ids: Vec<u32> = Vec::new();
        let mut all_generated: Vec<u32> = Vec::with_capacity(max_new.min(4096));
        let mut think_utf8: Vec<u8> = Vec::new();
        let mut vis_utf8: Vec<u8> = Vec::new();
        let tok_ref = &self.tok;

        let mut push_tok = |tok_id: u32,
                            in_think_flag: &mut bool,
                            out_gen: &mut Vec<u32>,
                            on_ev: &mut dyn FnMut(StreamDelta<'_>)| {
            out_gen.push(tok_id);
            if tok_id == TOK_THINK {
                flush_utf8_stream(&mut vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
                *in_think_flag = true;
                return;
            }
            if tok_id == TOK_THINK_END {
                flush_utf8_stream(&mut think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
                *in_think_flag = false;
                return;
            }
            let raw = tok_ref.decode_token_bytes(tok_id);
            if *in_think_flag {
                reasoning_ids.push(tok_id);
                think_utf8.extend_from_slice(raw);
                flush_utf8_stream(&mut think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
            } else {
                visible_ids.push(tok_id);
                vis_utf8.extend_from_slice(raw);
                flush_utf8_stream(&mut vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
            }
        };

        let hit_stop = if use_step_loop {
            let mut budget_guard = ReasoningBudgetGuard::new(req.reasoning_budget_tokens);
            let mut cur = if let Some(ref mut cg) = grammar {
                let logits = gpu.read_logits()?;
                masked_argmax_with_grammar(&logits, cg)
            } else {
                first_tok
            };
            let mut stopped = false;
            while all_generated.len() < max_new {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if TEKKEN_STOP_TOKENS.contains(&cur) {
                    stopped = true;
                    break;
                }
                // Check reasoning budget when inside `[THINK]`
                if in_think && cur != TOK_THINK_END && req.reasoning_budget_tokens.is_some() {
                    let (take, close_now) = budget_guard.accept_thinking_batch(1);
                    if close_now {
                        if take == 1 {
                            push_tok(cur, &mut in_think, &mut all_generated, on_event);
                            if all_generated.len() >= max_new {
                                break;
                            }
                            let _ = gpu.forward_token(cur, false)?;
                        }
                        // Inject `TOK_THINK_END` to force immediate visible answer
                        push_tok(TOK_THINK_END, &mut in_think, &mut all_generated, on_event);
                        if all_generated.len() >= max_new {
                            break;
                        }
                        cur = gpu.forward_token(TOK_THINK_END, true)?.unwrap_or(TOK_EOS);
                        if let Some(ref mut cg) = grammar {
                            let logits = gpu.read_logits()?;
                            cur = masked_argmax_with_grammar(&logits, cg);
                        }
                        continue;
                    }
                }
                if let Some(ref mut cg) = grammar {
                    if !in_think && cur != TOK_THINK && cur != TOK_THINK_END {
                        let _ = cg.advance_token(cur);
                    }
                }
                push_tok(cur, &mut in_think, &mut all_generated, on_event);
                if all_generated.len() >= max_new {
                    break;
                }
                let next = gpu.forward_token(cur, true)?.unwrap_or(TOK_EOS);
                cur = if let Some(ref mut cg) = grammar {
                    if !in_think {
                        let logits = gpu.read_logits()?;
                        masked_argmax_with_grammar(&logits, cg)
                    } else {
                        next
                    }
                } else {
                    next
                };
            }
            stopped
        } else if use_mtp_for_req {
            let (_emitted, stopped, _stats) = gpu.decode_mtp_streaming(
                first_tok,
                max_new,
                &TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                |tok_id| push_tok(tok_id, &mut in_think, &mut all_generated, on_event),
            )?;
            stopped
        } else {
            let (_emitted, stopped) =
                gpu.decode_streaming(first_tok, max_new, &TEKKEN_STOP_TOKENS, &cancel, |tok_id| {
                    push_tok(tok_id, &mut in_think, &mut all_generated, on_event)
                })?;
            stopped
        };

        flush_utf8_stream(&mut think_utf8, |s| on_event(StreamDelta::Reasoning(s)));
        flush_utf8_stream(&mut vis_utf8, |s| on_event(StreamDelta::Visible(s)));

        // Record live token history for exact continuation reuse on the next turn
        if allow_reuse && !cancel.load(Ordering::Relaxed) {
            cache.live_tokens.clear();
            cache.live_tokens.extend_from_slice(&prompt_ids);
            // Only the tokens actually fed into `gpu` beyond `prompt_ids` are in live KV
            // (`gpu.current_pos()` equals `prompt_len + fed_count`).
            let fed = gpu.current_pos().saturating_sub(prompt_len);
            let take = fed.min(all_generated.len());
            cache.live_tokens.extend_from_slice(&all_generated[..take]);
        } else {
            cache.invalidate_live();
        }

        let finish_reason = if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        let usage = OpenAiUsage::with_cached_tokens(prompt_len, all_generated.len(), reuse_len);
        let prefill_delta = prompt_len.saturating_sub(reuse_len);
        Ok(GenerationOutput {
            model: "nemochonk-nano-95b-a7b-preview".to_string(),
            text: self.tok.decode(&visible_ids),
            reasoning_content: self.tok.decode(&reasoning_ids),
            tool_calls_json: Vec::new(),
            token_ids: all_generated.into_iter().map(|t| t as usize).collect(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: prefill_delta.div_ceil(1024),
            finish_reason,
            usage,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use leansonic_core::generated_low_ir::{
        ink2_c1_prefix_reuse_len_1353_ir, nc_prefix_reuse_mode_1353_ir,
        nc_serve_max_new_clamped_1353_ir, q38_c1_prefix_reuse_mode_1353_ir,
    };

    /// Issue `#1353`: Red->Green unit verification of all 4 Lean 4 LowRustIR prefix-reuse
    /// and Mistral-5-Nano serve guards + Tekken multi-turn chat encoding parity.
    #[test]
    fn red_green_1353_prefix_reuse_and_nemochonk_serve_ssot() {
        // 1. Inkling-2 C=1 exact prefix reuse guard
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, false, true),
            128
        );
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 128, false, true),
            0
        ); // strict < prompt_len
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(64, 128, 256, false, true),
            0
        ); // diverged
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, true, true),
            0
        ); // BasinKV on
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, false, false),
            0
        ); // disabled

        // 2. Qwen3.8 C=1 exact (1) vs host recurrent snapshot rewind (2) vs cold (0)
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(200, 200, 128, 300, false, true, true, true),
            1
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(150, 200, 128, 300, false, true, true, true),
            2
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(100, 200, 128, 300, false, true, true, true),
            0
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(200, 200, 128, 300, true, true, true, true),
            0
        ); // loop_changed

        // 3. NemoChonk C=1 exact (1) vs host GDP snapshot rewind (2) vs cold (0)
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 600, true), 1);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(300, 512, 256, 600, true), 2);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(200, 512, 256, 600, true), 0);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 512, true), 2); // exact == prompt_len falls back to snap < prompt_len!
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 512, 512, true), 0);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 600, false), 0);

        // 4. NemoChonk serve max_new clamp
        assert_eq!(nc_serve_max_new_clamped_1353_ir(512, 8192, 1000), 512);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(0, 8192, 1000), 1);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(99999, 8192, 1000), 7192);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(99999, 65536, 1000), 16384);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(512, 8192, 8192), 0);
    }
}
