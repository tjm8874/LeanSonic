//! `NVIDIA-Nemotron-Labs-Dory2.0-4B` OpenAI-compatible HTTP `serve` backend (`#1423`).
//!
//! Supports:
//! - GGUF `Q8_K_XL` (`4.40 GB`, Blackwell `sm_120a` SoA `Q8_0` DP4A / W8A8 INT8 TC) & `BF16`.
//! - Dynamic per-request `num_loops ∈ {1, 2, 3, 4}` (default `K = 4`, also accepts `vllm_xargs.num_loops`).
//! - `per_loop` / `last_loop` KV modes with `(num_loops, kv_mode)`-salted Prefix Cache isolation.
//! - Built-in `loop_draft` self-speculative decoding (`0 B` extra weights, `0-ULP` Input-14 sharing).
//! - `<think>...</think>` reasoning separation + `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` XML parsing + `response_format` JSON grammar.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::dory2_gpu::{
    argmax_excluding_tok_1473, masked_argmax_dory2_cpu_1454, parse_dory2_xml_tool_calls_for_tools,
    Dory2GpuEngine, Dory2KvMode, Dory2PrefixCache, DORY2_STOP_TOKENS, DORY2_TOK_IM_END,
    DORY2_TOK_THINK, DORY2_TOK_THINK_END, DORY2_TOK_TOOL_CALL,
};
use leansonic_core::generated_low_ir::{
    dory2_cold_long_short_out_skip_draft_1491_ir, dory2_gamma_clamp_1465_ir,
    dory2_max1_host_answer_eligible_1485_ir, dory2_serve_max_new_clamp_1465_ir,
    dory2_serve_need_first_logits_1465_ir, dory2_serve_prefill_chunks_1465_ir,
    dory2_serve_prompt_fits_ctx_1465_ir, dory2_tok_is_stop_1465_ir,
    dory2_tool_none_spec_eligible_1473_ir, dory2_tool_none_spec_worth_draft_1473_ir,
    dory2_valid_num_loops_1423_ir, serving_tool_choice_none_mask_active_1443_ir,
    serving_tools_allow_call_1443_ir,
};
use leansonic_core::generated_spec::DORY2_VOCAB_1423_SSOT;
use leansonic_core::grammar::{CompiledGrammar, SharedGrammarVocab};
use leansonic_core::serving::channel_dialects::Dory2Dialect;
use leansonic_core::serving::{
    FinishReason, GenerationOutput, GenerationRequest, OpenAiUsage, ServingBackend,
    ServingTurnPipeline, StreamDelta, ToolChoice, ToolChoiceEnforcer,
};

struct Dory2ServeState {
    gpu: Dory2GpuEngine,
    /// Last live prompt+gen salt `(num_loops, kv_mode)` to prevent cross-loop state reuse.
    last_salt: (usize, Dory2KvMode),
    /// `(num_loops, kv_mode)`-salted multi-turn prefix snapshot cache (`#1447` Phase 5).
    prefix_cache: Dory2PrefixCache,
}

pub struct Dory2ServingBackend {
    state: Mutex<Dory2ServeState>,
    grammar_vocab: Arc<SharedGrammarVocab>,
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

        let vocab_size = gpu.tokenizer().vocab_size().min(DORY2_VOCAB_1423_SSOT);
        let mut vocab_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            vocab_bytes.push(gpu.tokenizer().decode_token_bytes(id as u32).to_vec());
        }
        let grammar_vocab = Arc::new(SharedGrammarVocab::from_vocab_bytes(vocab_bytes));
        let device_name = gpu.device_name().to_string();
        let max_ctx = gpu.max_ctx();
        let gamma = dory2_gamma_clamp_1465_ir(
            std::env::var("LEANSONIC_DORY2_GAMMA")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4u64),
        ) as usize;

        Ok(Self {
            state: Mutex::new(Dory2ServeState {
                gpu,
                last_salt: (default_num_loops, kv_mode),
                prefix_cache: Dory2PrefixCache::new(4),
            }),
            grammar_vocab,
            device_name,
            max_ctx,
            default_num_loops,
            kv_mode,
            draft_loops,
            spec_enabled,
            gamma,
        })
    }
}

fn masked_argmax_dory2(logits: &[f32], allow: &leansonic_core::grammar::AllowBitset) -> u32 {
    masked_argmax_dory2_cpu_1454(logits, allow, DORY2_TOK_IM_END)
}

impl ServingBackend for Dory2ServingBackend {
    fn backend_label(&self) -> String {
        format!(
            "blackwell-gpu:{} (dory2.0-4b-q8, K={}, kv={:?}, loop_draft={})",
            self.device_name, self.default_num_loops, self.kv_mode, self.spec_enabled
        )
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

        let mut guard = self
            .state
            .lock()
            .map_err(|_| "Dory2ServingBackend mutex poisoned".to_string())?;
        guard.gpu.bind_cuda_ctx()?;

        // Salt check: switch loop count dynamically with zero reload and isolated KV/GDP state
        let cur_salt = (req_loops, self.kv_mode);
        let salt_changed = guard.last_salt != cur_salt;
        if salt_changed {
            guard.gpu.set_num_loops(req_loops)?;
            guard.gpu.set_kv_mode(self.kv_mode);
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

        let mut grammar = req.response_format.as_ref().and_then(|rf| {
            CompiledGrammar::from_response_format_shared(
                rf,
                &self.grammar_vocab,
                DORY2_STOP_TOKENS.to_vec(),
                256,
            )
        });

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
            .find_best_for_grammar(
                &prompt_ids,
                req_loops,
                self.kv_mode,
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

        // Issue `#1485`: When `max_tokens == 1` hits an exact same-engine `FullState` snapshot
        // (with `first_logits` present whenever `need_first_logits` is true and no salt switch),
        // answer directly from the host snapshot with `0` GPU transfers, `0` syncs, and `0`
        // mutations to GPU `pos` / `last_prompt_tokens` / `live_kv` / cache LRU order.
        let max1_host_enabled = turn_pipe.tool_enforcer_ref().is_none()
            && std::env::var("DORY2_MAX1_HOST_ANSWER")
                .map(|v| v != "0")
                .unwrap_or(true);
        let max1_host_sel = if max1_host_enabled {
            let eng_id = guard.gpu.engine_id();
            let snap_opt = guard.prefix_cache.find_exact_full_for_grammar(
                &prompt_ids,
                req_loops,
                self.kv_mode,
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
            if !cancel.load(Ordering::Relaxed) {
                if dory2_tok_is_stop_1465_ir(first_tok_host as u64) {
                    stopped = true;
                } else {
                    if first_tok_host != DORY2_TOK_THINK && first_tok_host != DORY2_TOK_THINK_END {
                        if in_think {
                            reasoning_ids.push(first_tok_host);
                        } else {
                            if let Some(ref mut cg) = grammar {
                                let _ = cg.advance_token(first_tok_host);
                            }
                            visible_ids.push(first_tok_host);
                        }
                    }
                    gen.push(first_tok_host);
                }
            }
            (gen, stopped, prompt_len)
        } else {
            let (first_tok, cached_tokens, first_logits_opt) = {
                let st = &mut *guard;
                st.gpu.prefill_with_prefix_cache_for_grammar(
                    &prompt_ids,
                    use_spec,
                    need_first_logits,
                    &mut st.prefix_cache,
                )?
            };

            let (all_generated, hit_stop) = if let Some(ref mut cg) = grammar {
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
                    masked_argmax_dory2(&logits, cg.allow_bitset())
                } else {
                    first_tok
                };
                let mut stopped = false;
                while gen.len() < max_new && !cancel.load(Ordering::Relaxed) {
                    if dory2_tok_is_stop_1465_ir(cur as u64) {
                        stopped = true;
                        break;
                    }
                    if cur == DORY2_TOK_THINK {
                        in_think = true;
                    } else if cur == DORY2_TOK_THINK_END {
                        in_think = false;
                    } else if in_think {
                        reasoning_ids.push(cur);
                    } else {
                        let _ = cg.advance_token(cur);
                        visible_ids.push(cur);
                    }
                    gen.push(cur);
                    if gen.len() >= max_new {
                        break;
                    }
                    // Issue `#1480` + `#1484`: When outside `<think>` and grammar can propose 2..=6
                    // deterministic structural tokens, verify the batch in ONE target pass (`#1480`);
                    // otherwise run direct sparse masked Q8 LM head + 1,024-CTA argmax (`#1484`)!
                    if !in_think && self.spec_enabled && req_loops == 4 {
                        let rem_now = max_new - gen.len();
                        let (g_drafts, g_masks) = Dory2GpuEngine::propose_grammar_draft_window_1480(
                            cg,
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
                                    if dory2_tok_is_stop_1465_ir(tok as u64) {
                                        stopped = true;
                                        break;
                                    }
                                    let _ = cg.advance_token(tok);
                                    visible_ids.push(tok);
                                    gen.push(tok);
                                }
                                if stopped || gen.len() >= max_new {
                                    break;
                                }
                                cur = emitted[last_idx];
                                continue;
                            }
                        }
                    }
                    cur = if !in_think {
                        // Issue `#1484` + `#1454`: Sparse masked Q8 LM head (when <= 4,096 allowed)
                        // or full masked Solo CUDA Graph (`4 B` D2H, `+0 B` VRAM, `0-ULP`!).
                        if suppress_tool_call_tok {
                            let mut bs = cg.allow_bitset().clone();
                            bs.disallow(DORY2_TOK_TOOL_CALL as usize);
                            guard.gpu.forward_token_sparse_masked_1484(cur, &bs)?
                        } else {
                            guard
                                .gpu
                                .forward_token_sparse_masked_1484(cur, cg.allow_bitset())?
                        }
                    } else {
                        guard.gpu.forward_token(cur)?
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
                let mut cur_tok = if turn_pipe.is_tool_forcing_active() {
                    let mut logits = match first_logits_opt {
                        Some(fl) => fl,
                        None => guard.gpu.read_last_logits()?,
                    };
                    turn_pipe
                        .select_forced_token_from_logits(&mut logits, DORY2_TOK_IM_END as usize)
                        .unwrap_or(first_tok)
                } else if suppress_tool_call_tok && first_tok == DORY2_TOK_TOOL_CALL {
                    let logits = match first_logits_opt {
                        Some(fl) => fl,
                        None => guard.gpu.read_last_logits()?,
                    };
                    argmax_excluding_tok_1473(&logits, forbidden_tok, DORY2_TOK_IM_END)
                } else {
                    first_tok
                };
                if turn_pipe.tool_enforcer_ref().is_some() {
                    while turn_pipe.is_tool_forcing_active()
                        && pre_gen.len() < max_new
                        && !turn_pipe.is_cancelled()
                    {
                        if dory2_tok_is_stop_1465_ir(cur_tok as u64) {
                            stopped_early = true;
                            break;
                        }
                        if cur_tok == DORY2_TOK_THINK {
                            in_think = true;
                            turn_pipe.dialect.in_thinking = true;
                        } else if cur_tok == DORY2_TOK_THINK_END {
                            in_think = false;
                            turn_pipe.dialect.in_thinking = false;
                        } else if in_think {
                            reasoning_ids.push(cur_tok);
                        } else {
                            visible_ids.push(cur_tok);
                        }
                        turn_pipe.observe_tool_token(cur_tok);
                        pre_gen.push(cur_tok);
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
                                if dory2_tok_is_stop_1465_ir(tok as u64) {
                                    stopped_early = true;
                                    break;
                                }
                                if tok == DORY2_TOK_THINK {
                                    in_think = true;
                                    turn_pipe.dialect.in_thinking = true;
                                } else if tok == DORY2_TOK_THINK_END {
                                    in_think = false;
                                    turn_pipe.dialect.in_thinking = false;
                                } else if in_think {
                                    reasoning_ids.push(tok);
                                } else {
                                    visible_ids.push(tok);
                                }
                                turn_pipe.observe_tool_token(tok);
                                pre_gen.push(tok);
                            }
                            if stopped_early || pre_gen.len() >= max_new {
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
                    let rem_max = max_new - pre_gen.len();
                    let (mut rest_gen, stopped, _stats) =
                        guard.gpu.decode_loop_draft_streaming_with_options_1473(
                            cur_tok,
                            rem_max,
                            self.gamma,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            use_spec,
                            forbidden_tok,
                            |tok| {
                                if tok == DORY2_TOK_THINK {
                                    in_think = true;
                                } else if tok == DORY2_TOK_THINK_END {
                                    in_think = false;
                                } else if in_think {
                                    reasoning_ids.push(tok);
                                } else {
                                    visible_ids.push(tok);
                                }
                            },
                        )?;
                    pre_gen.append(&mut rest_gen);
                    (pre_gen, stopped)
                }
            };
            (all_generated, hit_stop, cached_tokens)
        };

        let reasoning_content = guard
            .gpu
            .tokenizer()
            .decode(&reasoning_ids)
            .trim()
            .to_string();
        let raw_visible = guard.gpu.tokenizer().decode(&visible_ids);
        let (visible_text, tool_calls_json) = if tools_active {
            parse_dory2_xml_tool_calls_for_tools(&raw_visible, &req.tools)
        } else {
            (raw_visible.trim().to_string(), Vec::new())
        };

        if !reasoning_content.is_empty() {
            on_event(StreamDelta::Reasoning(&reasoning_content));
        }
        if !visible_text.is_empty() {
            on_event(StreamDelta::Visible(&visible_text));
        }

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

/// Issue `#1485`: Pure host-side first-token selection from an immutable `FullState` snapshot
/// (`0` GPU calls, `0` mutation of `first_logits`, cloning only if `suppress_tool_call_tok` must
/// mask ID `14` alongside a grammar bitset).
fn select_first_token_from_host_1485(
    first_tok: u32,
    first_logits: Option<&[f32]>,
    grammar: Option<&mut CompiledGrammar>,
    in_think: bool,
    suppress_tool_call_tok: bool,
) -> u32 {
    if let Some(cg) = grammar {
        if !in_think {
            let fl = first_logits.expect("checked by dory2_max1_host_answer_eligible_1485_ir");
            if suppress_tool_call_tok {
                let mut local_logits = fl.to_vec();
                leansonic_core::serving::mask_logits_for_tool_choice_none(
                    &mut local_logits,
                    Some(&ToolChoice::None),
                    &[DORY2_TOK_TOOL_CALL as usize],
                );
                return masked_argmax_dory2(&local_logits, cg.allow_bitset());
            }
            return masked_argmax_dory2(fl, cg.allow_bitset());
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
mod tests {
    use super::*;
    use leansonic_core::generated_low_ir::{
        serving_tool_choice_none_mask_active_1443_ir, serving_tools_allow_call_1443_ir,
        serving_tools_inject_prompt_1443_ir,
    };
    use leansonic_core::serving::{mask_logits_for_tool_choice_none, OpenAiToolDef};

    #[test]
    fn red_green_1443_dory2_tool_choice_none_mask_and_ssot() {
        assert!(serving_tools_inject_prompt_1443_ir(true));
        assert!(!serving_tools_inject_prompt_1443_ir(false));
        assert!(serving_tools_allow_call_1443_ir(true, false));
        assert!(!serving_tools_allow_call_1443_ir(true, true));
        assert!(serving_tool_choice_none_mask_active_1443_ir(true, true));
        assert!(!serving_tool_choice_none_mask_active_1443_ir(true, false));
        assert!(!serving_tool_choice_none_mask_active_1443_ir(false, true));

        let mut logits = vec![-1.0f32; 32];
        logits[DORY2_TOK_TOOL_CALL as usize] = 9.5;
        logits[7] = 4.2;
        assert_eq!(argmax_dory2_f32(&logits), DORY2_TOK_TOOL_CALL);
        mask_logits_for_tool_choice_none(
            &mut logits,
            Some(&ToolChoice::None),
            &[DORY2_TOK_TOOL_CALL as usize],
        );
        assert_eq!(argmax_dory2_f32(&logits), 7);

        let tools = vec![OpenAiToolDef {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];
        let req_auto = leansonic_core::serving::format_openai_tools_system_block(
            &tools,
            Some(&ToolChoice::Auto),
        );
        let req_none = leansonic_core::serving::format_openai_tools_system_block(
            &tools,
            Some(&ToolChoice::None),
        );
        assert_eq!(req_auto, req_none);
    }

    #[test]
    fn red_green_1473_tool_none_spec_eligibility_and_solo_mask_parity() {
        // 1. Spec eligibility under tool_choice="none" (K=4, d=1, spec ON, no grammar)
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, false, true
        ));
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, false, false
        ));
        // Respects --spec 0, grammar, and K<=d fail-closed!
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, false, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, true, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            1, 1, true, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 0, true, false, true
        ));
        assert!(!dory2_tool_none_spec_worth_draft_1473_ir(true, 4096, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 512, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 32, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 4096, 512));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(false, 4096, 32));

        // 2. argmax_excluding_tok_1473 matches Solo `mask_logits_for_tool_choice_none` + argmax_dory2_f32
        let specials = [
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::NAN,
        ];
        for (idx, &v14) in specials.iter().enumerate() {
            for &v7 in &specials {
                let mut logits = vec![f32::NEG_INFINITY; 32];
                logits[DORY2_TOK_TOOL_CALL as usize] = v14;
                logits[7] = v7;
                logits[20] = if idx % 2 == 0 { 0.0 } else { f32::NEG_INFINITY };
                let got =
                    argmax_excluding_tok_1473(&logits, Some(DORY2_TOK_TOOL_CALL), DORY2_TOK_IM_END);
                let mut masked = logits.clone();
                mask_logits_for_tool_choice_none(
                    &mut masked,
                    Some(&ToolChoice::None),
                    &[DORY2_TOK_TOOL_CALL as usize],
                );
                let solo = argmax_dory2_f32(&masked);
                assert_eq!(got, solo, "mismatch for v14={v14}, v7={v7}");
                assert_ne!(got, DORY2_TOK_TOOL_CALL);
            }
        }
    }

    #[test]
    fn red_green_1491_serve_dory2_cold_long_short_out_skip_policy() {
        // Primary target: P=19,600 (>16,384), max_new in {1, 2}, K=4, d=1, no tools/grammar/think, cold
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, false, true, false, false, true
        ));
        // Clamped max_new=2 at ctx=32,768, P=32,766 -> max_new = 2 -> eligible
        let clamped = dory2_serve_max_new_clamp_1465_ir(128, 32_766, 32_768);
        assert_eq!(clamped, 2);
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            32_766, clamped, 4, 1, true, false, false, false, true, false, false, true
        ));
        // Secondary boundaries: P=16,384 (cacheable), max_new=3, reusable parent, keep_for_resend -> false
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            16_384, 1, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            16_385, 3, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, true, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, false, true, true
        ));
    }
}
