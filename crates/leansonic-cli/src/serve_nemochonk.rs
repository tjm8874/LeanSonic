//! Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`) OpenAI-compatible HTTP `serve` backend
//! (`#1353`, `C=1`, `TekkenTokenizer`, `DualSlotReplaySSM`, Native MTP, `CompiledGrammar`,
//! `ReasoningBudgetGuard`, OpenAI `tools`, and `~24.6 MiB` host GDP snapshot `0-ULP` Prefix Reuse).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::generated_low_ir::{
    nc_channel_next_state_1367_ir, nc_finish_reason_tool_calls_1367_ir,
    nc_prefix_reuse_mode_1353_ir, nc_serve_max_new_clamped_1353_ir,
    serving_tools_inject_active_1352_ir,
};
use leansonic_core::generated_spec::{
    NC_CH_REASONING_1367_SSOT, NC_CH_TOOL_ARGS_1367_SSOT, NC_CH_TOOL_NAME_1367_SSOT,
    NC_CH_VISIBLE_1367_SSOT,
};
use leansonic_core::grammar::{CompiledGrammar, SharedGrammarVocab};
use leansonic_core::nemochonk_gpu::mtp::NcRollbackMode;
use leansonic_core::nemochonk_gpu::tekken::{
    TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
};
use leansonic_core::nemochonk_gpu::{NemoChonkGpuEngine, NemoChonkPrefixSnapshot};
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, ReasoningBudgetGuard,
    ServingBackend, StreamDelta, ToolChoice,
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
        let structured = req.structured_turns();
        let ids = if structured.is_empty() {
            self.tok.encode_chat_prompt(&req.prompt, &effort)
        } else {
            self.tok.encode_chat_turns_structured(
                &structured,
                &req.tools,
                req.tool_choice.as_ref(),
                &effort,
            )
        };
        (ids, effort)
    }
}

/// Token-ID-only Tekken v15 channel & tool-call decoder (`#1367`) backed by Lean 4 `LowRustIR`
/// `nc_channel_next_state_1367_ir` & `nc_finish_reason_tool_calls_1367_ir`.
struct NcChannelDecoder {
    state: u64,
    tools_active: bool,
    tok_tool_calls: u32,
    tok_args: u32,
    reasoning_ids: Vec<u32>,
    visible_ids: Vec<u32>,
    think_utf8: Vec<u8>,
    vis_utf8: Vec<u8>,
    cur_tool_name: Vec<u8>,
    cur_tool_args: Vec<u8>,
    tool_calls_json: Vec<String>,
}

impl NcChannelDecoder {
    fn new(tools_active: bool, tok_tool_calls: u32, tok_args: u32) -> Self {
        Self {
            state: NC_CH_VISIBLE_1367_SSOT,
            tools_active,
            tok_tool_calls,
            tok_args,
            reasoning_ids: Vec::new(),
            visible_ids: Vec::new(),
            think_utf8: Vec::new(),
            vis_utf8: Vec::new(),
            cur_tool_name: Vec::new(),
            cur_tool_args: Vec::new(),
            tool_calls_json: Vec::new(),
        }
    }

    #[inline]
    fn in_reasoning(&self) -> bool {
        self.state == NC_CH_REASONING_1367_SSOT
    }

    fn flush_current_tool_call(&mut self) {
        let name_str = String::from_utf8_lossy(&self.cur_tool_name);
        let name = name_str.trim();
        if !name.is_empty() {
            let args_str = String::from_utf8_lossy(&self.cur_tool_args);
            let args_trimmed = args_str.trim();
            let args_val = if args_trimmed.is_empty() {
                "{}"
            } else {
                args_trimmed
            };
            let mut obj = String::with_capacity(name.len() + args_val.len() + 32);
            obj.push_str("{\"name\":\"");
            push_nc_json_escaped(&mut obj, name);
            obj.push_str("\",\"arguments\":\"");
            push_nc_json_escaped(&mut obj, args_val);
            obj.push_str("\"}");
            self.tool_calls_json.push(obj);
        }
        self.cur_tool_name.clear();
        self.cur_tool_args.clear();
    }

    fn push_tok(
        &mut self,
        tok_id: u32,
        tok_ref: &TekkenTokenizer,
        out_gen: &mut Vec<u32>,
        on_ev: &mut dyn FnMut(StreamDelta<'_>),
    ) {
        out_gen.push(tok_id);
        let next_state = nc_channel_next_state_1367_ir(
            self.state,
            tok_id as u64,
            self.tok_tool_calls as u64,
            self.tok_args as u64,
            self.tools_active,
        );
        if tok_id == TOK_THINK {
            flush_utf8_stream(&mut self.vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
            self.state = next_state;
            return;
        }
        if tok_id == TOK_THINK_END {
            flush_utf8_stream(&mut self.think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
            self.state = next_state;
            return;
        }
        if self.tools_active && tok_id == self.tok_tool_calls {
            flush_utf8_stream(&mut self.vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
            flush_utf8_stream(&mut self.think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
            self.flush_current_tool_call();
            self.state = next_state;
            return;
        }
        if self.state == NC_CH_TOOL_NAME_1367_SSOT && tok_id == self.tok_args {
            self.state = next_state;
            return;
        }
        let raw = tok_ref.decode_token_bytes(tok_id);
        if self.state == NC_CH_REASONING_1367_SSOT {
            self.reasoning_ids.push(tok_id);
            self.think_utf8.extend_from_slice(raw);
            flush_utf8_stream(&mut self.think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
        } else if self.state == NC_CH_TOOL_NAME_1367_SSOT {
            self.cur_tool_name.extend_from_slice(raw);
        } else if self.state == NC_CH_TOOL_ARGS_1367_SSOT {
            self.cur_tool_args.extend_from_slice(raw);
        } else {
            self.visible_ids.push(tok_id);
            self.vis_utf8.extend_from_slice(raw);
            flush_utf8_stream(&mut self.vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
        }
    }

    fn finish(&mut self, on_ev: &mut dyn FnMut(StreamDelta<'_>)) {
        flush_utf8_stream(&mut self.think_utf8, |s| on_ev(StreamDelta::Reasoning(s)));
        flush_utf8_stream(&mut self.vis_utf8, |s| on_ev(StreamDelta::Visible(s)));
        self.flush_current_tool_call();
    }
}

fn push_nc_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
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

        let tool_choice_none = matches!(req.tool_choice, Some(ToolChoice::None));
        let tools_active =
            serving_tools_inject_active_1352_ir(!req.tools.is_empty(), tool_choice_none);
        let mut ch_dec =
            NcChannelDecoder::new(tools_active, self.tok.tok_tool_calls(), self.tok.tok_args());
        let mut all_generated: Vec<u32> = Vec::with_capacity(max_new.min(4096));
        let tok_ref = &self.tok;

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
                if ch_dec.in_reasoning()
                    && cur != TOK_THINK_END
                    && req.reasoning_budget_tokens.is_some()
                {
                    let (take, close_now) = budget_guard.accept_thinking_batch(1);
                    if close_now {
                        if take == 1 {
                            ch_dec.push_tok(cur, tok_ref, &mut all_generated, on_event);
                            if all_generated.len() >= max_new {
                                break;
                            }
                            let _ = gpu.forward_token(cur, false)?;
                        }
                        // Inject `TOK_THINK_END` to force immediate visible answer
                        ch_dec.push_tok(TOK_THINK_END, tok_ref, &mut all_generated, on_event);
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
                    if !ch_dec.in_reasoning() && cur != TOK_THINK && cur != TOK_THINK_END {
                        let _ = cg.advance_token(cur);
                    }
                }
                ch_dec.push_tok(cur, tok_ref, &mut all_generated, on_event);
                if all_generated.len() >= max_new {
                    break;
                }
                let next = gpu.forward_token(cur, true)?.unwrap_or(TOK_EOS);
                cur = if let Some(ref mut cg) = grammar {
                    if !ch_dec.in_reasoning() {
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
                |tok_id| ch_dec.push_tok(tok_id, tok_ref, &mut all_generated, on_event),
            )?;
            stopped
        } else {
            let (_emitted, stopped) =
                gpu.decode_streaming(first_tok, max_new, &TEKKEN_STOP_TOKENS, &cancel, |tok_id| {
                    ch_dec.push_tok(tok_id, tok_ref, &mut all_generated, on_event)
                })?;
            stopped
        };

        ch_dec.finish(on_event);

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

        let finish_reason =
            if nc_finish_reason_tool_calls_1367_ir(ch_dec.tool_calls_json.len() as u64) {
                FinishReason::ToolCalls
            } else if hit_stop {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
        let usage = OpenAiUsage::with_cached_tokens(prompt_len, all_generated.len(), reuse_len);
        let prefill_delta = prompt_len.saturating_sub(reuse_len);
        Ok(GenerationOutput {
            model: "nemochonk-nano-95b-a7b-preview".to_string(),
            text: self.tok.decode(&ch_dec.visible_ids),
            reasoning_content: self.tok.decode(&ch_dec.reasoning_ids),
            tool_calls_json: ch_dec.tool_calls_json,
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

    fn build_synthetic_tekken_for_1367() -> leansonic_core::nemochonk_gpu::tekken::TekkenTokenizer {
        // Minimal self-contained Tekken v15 JSON with 1,000 special slots + all 256 single bytes
        // (`base64` encoded) so ordinary text encodes deterministically without model weights.
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut vocab_entries = Vec::with_capacity(256);
        for b in 0u16..256 {
            let b0 = b as u8;
            let c0 = B64[(b0 >> 2) as usize] as char;
            let c1 = B64[((b0 & 0x03) << 4) as usize] as char;
            vocab_entries.push(format!("{{\"rank\":{b},\"token_bytes\":\"{c0}{c1}==\"}}"));
        }
        let json = format!(
            "{{\"config\":{{\"default_vocab_size\":1300,\"default_num_special_tokens\":1000}},\
             \"special_tokens\":[\
               {{\"rank\":1,\"token_str\":\"<s>\"}},\
               {{\"rank\":2,\"token_str\":\"</s>\"}},\
               {{\"rank\":3,\"token_str\":\"[INST]\"}},\
               {{\"rank\":4,\"token_str\":\"[/INST]\"}},\
               {{\"rank\":5,\"token_str\":\"[AVAILABLE_TOOLS]\"}},\
               {{\"rank\":6,\"token_str\":\"[/AVAILABLE_TOOLS]\"}},\
               {{\"rank\":7,\"token_str\":\"[TOOL_RESULTS]\"}},\
               {{\"rank\":8,\"token_str\":\"[/TOOL_RESULTS]\"}},\
               {{\"rank\":9,\"token_str\":\"[TOOL_CALLS]\"}},\
               {{\"rank\":17,\"token_str\":\"[SYSTEM_PROMPT]\"}},\
               {{\"rank\":18,\"token_str\":\"[/SYSTEM_PROMPT]\"}},\
               {{\"rank\":32,\"token_str\":\"[ARGS]\"}},\
               {{\"rank\":33,\"token_str\":\"[CALL_ID]\"}},\
               {{\"rank\":34,\"token_str\":\"[THINK]\"}},\
               {{\"rank\":35,\"token_str\":\"[/THINK]\"}},\
               {{\"rank\":36,\"token_str\":\"[MODEL_SETTINGS]\"}},\
               {{\"rank\":37,\"token_str\":\"[/MODEL_SETTINGS]\"}}\
             ],\"vocab\":[{}]}}",
            vocab_entries.join(",")
        );
        leansonic_core::nemochonk_gpu::tekken::TekkenTokenizer::from_json_str(&json)
            .expect("synthetic tekken tokenizer")
    }

    /// Issue `#1367`: Red->Green verification of all 5 hardening invariants:
    /// (a) literal `"[/THINK]"` / `"[TOOL_CALLS]"` text immunity (`tessera#4222`),
    /// (b) `[THINK]`-omitted `[TOOL_CALLS]fn[ARGS]{...}` extraction (`TensorFold#11343`),
    /// (c) unclosed `[THINK]` -> `[TOOL_CALLS]` transition (`TensorFold#11272`),
    /// (d) mid-conversation `system` after `tool` preserves leading `TOK_SYS` Prefix Reuse (`basalt#3995`),
    /// (e) structured `[AVAILABLE_TOOLS]`, assistant `tool_calls`, and `[TOOL_RESULTS]` control tokens.
    #[test]
    fn red_green_1367_tekken_tools_channel_and_mid_system_prefix_reuse() {
        use super::{
            nc_channel_next_state_1367_ir, nc_finish_reason_tool_calls_1367_ir, NcChannelDecoder,
            StreamDelta,
        };
        use leansonic_core::generated_low_ir::nc_inline_system_role_1367_ir;
        use leansonic_core::generated_spec::{
            NC_CH_REASONING_1367_SSOT, NC_CH_TOOL_ARGS_1367_SSOT, NC_CH_TOOL_NAME_1367_SSOT,
            NC_CH_VISIBLE_1367_SSOT,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TOK_ARGS, TOK_AVAILABLE_TOOLS, TOK_AVAILABLE_TOOLS_END, TOK_EOS, TOK_INST,
            TOK_INST_END, TOK_SYS, TOK_SYS_END, TOK_THINK, TOK_THINK_END, TOK_TOOL_CALLS,
            TOK_TOOL_RESULTS, TOK_TOOL_RESULTS_END,
        };
        use leansonic_core::serving::{
            parse_inkling_json_tool_calls, ChatToolCall, ChatTurnRef, OpenAiToolDef, ToolChoice,
        };

        let tok = build_synthetic_tekken_for_1367();

        // Lean IR direct checks
        assert!(!nc_inline_system_role_1367_ir(true, false));
        assert!(nc_inline_system_role_1367_ir(true, true));
        assert!(!nc_inline_system_role_1367_ir(false, true));
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_REASONING_1367_SSOT,
                1042,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_REASONING_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_VISIBLE_1367_SSOT,
                TOK_TOOL_CALLS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_NAME_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_REASONING_1367_SSOT,
                TOK_TOOL_CALLS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_NAME_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_TOOL_NAME_1367_SSOT,
                TOK_ARGS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_ARGS_1367_SSOT
        );
        assert!(!nc_finish_reason_tool_calls_1367_ir(0));
        assert!(nc_finish_reason_tool_calls_1367_ir(1));

        // (a) Literal "[/THINK]" and "[TOOL_CALLS]" encoded as ordinary BPE tokens inside [THINK]
        // must NOT prematurely close reasoning or trigger tool-call state (`tessera#4222`).
        let mut dec_a = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_a = Vec::new();
        let mut vis_stream_a = String::new();
        let mut seq_a = vec![TOK_THINK];
        seq_a.extend(tok.encode_ordinary("literal [/THINK] and [TOOL_CALLS] stay in reasoning"));
        seq_a.push(TOK_THINK_END);
        seq_a.extend(tok.encode_ordinary("final visible"));
        for tid in seq_a {
            dec_a.push_tok(tid, &tok, &mut gen_a, &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    vis_stream_a.push_str(s);
                }
            });
        }
        dec_a.finish(&mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_stream_a.push_str(s);
            }
        });
        assert_eq!(
            tok.decode(&dec_a.reasoning_ids),
            "literal [/THINK] and [TOOL_CALLS] stay in reasoning"
        );
        assert_eq!(tok.decode(&dec_a.visible_ids), "final visible");
        assert_eq!(vis_stream_a, "final visible");
        assert!(dec_a.tool_calls_json.is_empty());

        // (b) Omitted [THINK]: leading [TOOL_CALLS]get_weather[ARGS]{"city":"Tokyo"} (`TensorFold#11343`)
        let mut dec_b = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_b = Vec::new();
        let mut vis_stream_b = String::new();
        let mut seq_b = vec![TOK_TOOL_CALLS];
        seq_b.extend(tok.encode_ordinary("get_weather"));
        seq_b.push(TOK_ARGS);
        seq_b.extend(tok.encode_ordinary("{\"city\":\"Tokyo\"}"));
        for tid in seq_b {
            dec_b.push_tok(tid, &tok, &mut gen_b, &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    vis_stream_b.push_str(s);
                }
            });
        }
        dec_b.finish(&mut |_| {});
        assert!(
            vis_stream_b.is_empty(),
            "tool call must not leak to Visible"
        );
        assert_eq!(dec_b.tool_calls_json.len(), 1);
        let parsed_b = parse_inkling_json_tool_calls(&dec_b.tool_calls_json);
        assert_eq!(parsed_b.len(), 1);
        assert_eq!(parsed_b[0].name, "get_weather");
        assert_eq!(parsed_b[0].arguments_json, "{\"city\":\"Tokyo\"}");

        // (c) Unclosed [THINK] transitioning directly to [TOOL_CALLS] (`TensorFold#11272`)
        let mut dec_c = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_c = Vec::new();
        let mut seq_c = vec![TOK_THINK];
        seq_c.extend(tok.encode_ordinary("need tool"));
        seq_c.push(TOK_TOOL_CALLS);
        seq_c.extend(tok.encode_ordinary("run_cmd"));
        seq_c.push(TOK_ARGS);
        seq_c.extend(tok.encode_ordinary("{\"cmd\":\"ls\"}"));
        for tid in seq_c {
            dec_c.push_tok(tid, &tok, &mut gen_c, &mut |_| {});
        }
        dec_c.finish(&mut |_| {});
        assert_eq!(tok.decode(&dec_c.reasoning_ids), "need tool");
        assert!(dec_c.visible_ids.is_empty());
        let parsed_c = parse_inkling_json_tool_calls(&dec_c.tool_calls_json);
        assert_eq!(parsed_c.len(), 1);
        assert_eq!(parsed_c[0].name, "run_cmd");
        assert_eq!(parsed_c[0].arguments_json, "{\"cmd\":\"ls\"}");

        // (d) & (e) Mid-conversation `system` after `tool` preserves leading `TOK_SYS` Prefix Reuse,
        // AND structured tools/tool_calls/tool results emit exact Tekken v15 special token IDs (`basalt#3995`).
        let tools = vec![OpenAiToolDef {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters_json: "{\"type\":\"object\"}".to_string(),
        }];
        let tc_hist = vec![ChatToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: "{\"path\":\"a.rs\"}".to_string(),
            parsed_params: Vec::new(),
            recovered_malformed: false,
            written_params: Vec::new(),
        }];
        let turn1 = vec![
            ChatTurnRef {
                role: "system",
                content: "Base system prompt",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "user",
                content: "Check a.rs",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "assistant",
                content: "",
                tool_calls: &tc_hist,
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "tool",
                content: "fn main() {}",
                tool_calls: &[],
                reasoning_content: "",
            },
        ];
        let mut turn2 = turn1.clone();
        turn2.push(ChatTurnRef {
            role: "system",
            content: "Hook reminder after tool output",
            tool_calls: &[],
            reasoning_content: "",
        });
        turn2.push(ChatTurnRef {
            role: "user",
            content: "Continue",
            tool_calls: &[],
            reasoning_content: "",
        });

        let ids1 =
            tok.encode_chat_turns_structured(&turn1, &tools, Some(&ToolChoice::Auto), "high");
        let ids2 =
            tok.encode_chat_turns_structured(&turn2, &tools, Some(&ToolChoice::Auto), "high");

        // Strict prefix preservation: EVERY token of `ids1` must match `ids2[..ids1.len()]`!
        assert!(ids2.len() > ids1.len());
        assert_eq!(
            &ids2[..ids1.len()],
            ids1.as_slice(),
            "mid-conversation system after tool must NOT mutate leading TOK_SYS prefix"
        );
        // Verify real Tekken special control tokens (and NO Qwen4 XML `<tools>` pollution)
        assert!(ids1.contains(&TOK_SYS));
        assert!(ids1.contains(&TOK_SYS_END));
        assert!(ids1.contains(&TOK_AVAILABLE_TOOLS));
        assert!(ids1.contains(&TOK_AVAILABLE_TOOLS_END));
        assert!(ids1.contains(&TOK_TOOL_CALLS));
        assert!(ids1.contains(&TOK_ARGS));
        assert!(ids1.contains(&TOK_TOOL_RESULTS));
        assert!(ids1.contains(&TOK_TOOL_RESULTS_END));
        assert!(ids1.contains(&TOK_EOS));
        let suffix = &ids2[ids1.len()..];
        assert_eq!(suffix.first().copied(), Some(TOK_INST));
        assert!(suffix.contains(&TOK_INST_END));
        assert!(!tok.decode(&ids1).contains("<tools>"));
    }
}
