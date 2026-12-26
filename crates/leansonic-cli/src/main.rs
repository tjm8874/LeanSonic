mod cmd_tools;
use cmd_tools::{
    cmd_collect_calib, cmd_dump_config, cmd_impact, cmd_init_config, cmd_quantize_flist,
    cmd_strategy,
};

mod bench_matrix;
mod canary;
mod eval_kld;
mod eval_memt;
mod hive;
mod hive_phase2;
mod multiseq;
mod serve_batch;
mod serve_dory2;
mod serve_muse_glimmer;
mod serve_nemochonk;
mod serve_qwen4;

use std::env;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use leansonic_core::bytecode::VisitProgram;
use leansonic_core::engine::{
    verify_inkling2_batch_invariance, verify_inkling2_resident_vs_spilled_0ulp,
    verify_qwen38_engram_boundary_0ulp, MinimalEngine,
};
use leansonic_core::generated_spec::{
    ENGRAM_NGRAM_ORDER, ENGRAM_RESIDUAL_INJECT_VISIT, ENGRAM_SLOT_TAIL_TOKENS,
    MAX_CONCURRENT_SLOTS, MOE_GROUPED_MMA_MIN_PAIRS, PREFILL_CHUNK_TOKENS, RECURRENT_STATE_SLOTS,
    SERVE_DEFAULT_MAX_NEW_TOKENS, SERVE_MAX_HTTP_STREAMS, SPEC_VERIFY_WINDOW,
    SPILLED_LATE_WAIT_OVERLAP_OPS, SPILLED_PING_PONG_BUFFERS, SWA_RING_CAPACITY_TOKENS,
};
use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::muse_glimmer_gpu::{is_muse_glimmer_dir, MuseGlimmerGpuEngine};
use leansonic_core::nemochonk_gpu::{
    is_nemochonk_dir,
    mtp::NcRollbackMode,
    offload::NcOffloadSchedule,
    tekken::{TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_THINK, TOK_THINK_END},
    NemoChonkGpuEngine,
};
use leansonic_core::qwen38_dmtp::{
    dmtp_spec_decode_tokens as q38_dmtp_spec_decode_tokens,
    dmtp_spec_decode_tokens_cancellable as q38_dmtp_spec_decode_tokens_cancellable,
    dmtp_spec_prefill_prompt as q38_dmtp_spec_prefill_prompt, Qwen38DmtpDrafter,
};
use leansonic_core::qwen38_gpu::Qwen38GpuEngine;
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens as q38_spec_decode_tokens,
    spec_decode_tokens_auto as q38_spec_decode_tokens_auto,
    spec_prefill_prompt as q38_spec_prefill_prompt,
    spec_prefill_prompt_with_early_token as q38_spec_prefill_prompt_with_early_token,
    spec_reserve_verify as q38_spec_reserve_verify, Qwen38MtpDrafter, SpecStats as Q38SpecStats,
};
use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine};
use leansonic_core::qwen_bpe::{
    is_qwen_thinking_disabled_effort, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END,
    QWEN_TOK_THINK_CLOSE, QWEN_TOK_THINK_OPEN,
};
use leansonic_core::serving::{
    execute_generation_on_slot, json_escape, run_single_prompt, FinishReason, GenerationOutput,
    GenerationRequest, OpenAiUsage, ServingBackend,
};
use leansonic_core::tiktoken::{TiktokenBpe, TOK_END_SAMPLING};
#[cfg(test)]
use leansonic_core::tiktoken::{
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MSG_MODEL,
};
use leansonic_tuner::{
    compute_decode_ceiling_tok_s, compute_spilled_engram_ceiling_tok_s, rank_valid_candidates,
    BlackwellSkuProfile, CandidateKnob, ModelRooflineInput, SpilledEngramRooflineInput,
};

fn is_qwen38_weights_dir(dir: &Path, model_flag: &str) -> bool {
    if model_flag.to_ascii_lowercase().contains("qwen") {
        return true;
    }
    if let Ok(cfg) = std::fs::read_to_string(dir.join("config.json")) {
        if cfg.contains("qwen4_exp") || cfg.contains("Qwen4Exp") {
            return true;
        }
    }
    false
}

fn print_help() {
    println!(
        "LeanSonic v{} — Lean 4-Verified Blackwell Inference Engine & OpenAI Server",
        env!("CARGO_PKG_VERSION")
    );
    println!();
    println!("USAGE:");
    println!(
        "  leansonic -p \"<prompt>\" [--weights <dir>] [--spec 0..7|auto] [--effort none|low|high] [--max-tokens N] [--show-thinking] [--json]"
    );
    println!("  leansonic bench --weights <dir> --tokens <id1,id2|@file|synth:N|chat:@file.txt> [--spec 0..7|auto] [--gen N] [--repeat R] [--no-graph]");
    println!("  leansonic multiseq --weights <dir> --slots <C> --tokens <spec> [--gen N] [--spec K] [--ctx N] [--repeat R]");
    println!("  leansonic bench-matrix --weights <dir> [--gpus all|0,1] [--n 5] [--ctx 20480] [--spec-prompts <dir>] [--quick] [--out <json>]");
    println!("  leansonic bench-matrix --merge <a.json> <b.json> ...   Combine per-host results into one 4-GPU table");
    println!("  leansonic hive <plan|status|run|verify|draft|stop>     Private Hive opportunistic idle-GPU scheduler (#1498)");
    println!("  leansonic eval-kld (--weights <dir> | --logits-f32 <file|->) --ref <reference.kld> [--start-chunk INDEX] [--chunks COUNT]");
    println!(
        "  leansonic canary --weights <dir> [--short-only] [--long] [--long-only] [--no-spec]"
    );
    println!("  leansonic serve [--weights <dir>] [--spec 0..7|auto] [--effort none|low|high] [--host 127.0.0.1] [--port 8080] [--model inkling-2-mini]");
    println!("  leansonic quantize-flist --input <bf16_dir> [--base <q38_dir>] --output <out_dir> [--profile 16gb-jp-en-code] [--bpw 2.5|3.0|3.5|4.0|6.0] [--scale-mode u8|shift2] [--beam 8..128] [--cd-iters N] [--hq] [--calib <file.fcal>] [--device auto|cuda|cpu] [--max-layers N] [--threads N]");
    println!("  leansonic collect-calib --weights <model_dir> --output <calib.fcal> [--calib-preset default|jp-en-code] [--text <corpus.txt>] [--max-tokens N]");
    println!("  leansonic init-config --preset <16gb-qwen4|16gb-inkling|16gb-dory2|32gb-inkling|32gb-muse-glimmer|32gb-mistral5|72gb-qwen38|72gb-mistral5> [--output <config.json>]");
    println!("  leansonic dump-config [--config <config.json>] [--preset <name>] [--sha256-only]");
    println!("  leansonic impact [--diff <base>..HEAD | --files <f1,f2,...> | --trace-kernel <name>] [--audit] [--json]");
    println!("  leansonic strategy --model <dir|config.json|slug> [--sku <5070ti|pro4500|pro5000|gb10> | --vram-gib <N>] [--geforce] [--kv <bf16|int8|nvfp4>] [--non-greedy] [--grammar-conflict] [--json]");
    println!("  leansonic --audit-sku-portability");
    println!("  leansonic --config <config.json> <subcommand> [CLI overrides...]");
    println!(
        "  leansonic info            Print Lean-verified SM120, Hybrid Pool & Offload constants"
    );
    println!("  leansonic schedules       Compile & validate Inkling-2-mini and Qwen3.8-Flash-Next schedules");
    println!("  leansonic verify-parity   Run Gate 3 4-way 0-ULP invariance checks");
    println!("  leansonic tune            Run Layer 2 SM120 cliff pruning & whole-model roofline ceilings");
}

fn cmd_info() {
    println!("=== LeanSonic Verified Specification Summary ===");
    println!("  Max Concurrent Slots (C)     : {MAX_CONCURRENT_SLOTS}");
    println!("  Max OpenAI HTTP/SSE Streams  : {SERVE_MAX_HTTP_STREAMS}");
    println!("  Chunked Prefill Slice        : {PREFILL_CHUNK_TOKENS} tokens (64-aligned)");
    println!("  Speculative Verify Cap (W)   : {SPEC_VERIFY_WINDOW}");
    println!("  SWA Ring Capacity (64-align) : {SWA_RING_CAPACITY_TOKENS} tokens");
    println!("  Recurrent/GDN State Pool     : {RECURRENT_STATE_SLOTS} slots (O(1) rollback)");
    println!("  MoE Grouped MMA Switch       : >= {MOE_GROUPED_MMA_MIN_PAIRS} routed pairs");
    println!(
        "  Spilled Ping-Pong Staging    : {SPILLED_PING_PONG_BUFFERS} buffers, {SPILLED_LATE_WAIT_OVERLAP_OPS}-op Late-Wait"
    );
    println!(
        "  Qwen3.8 Engram Offload       : {ENGRAM_NGRAM_ORDER}-gram (tail={ENGRAM_SLOT_TAIL_TOKENS}), issue@v0 -> inject@v{ENGRAM_RESIDUAL_INJECT_VISIT}"
    );
}

fn cmd_schedules() -> Result<(), String> {
    let inkling = VisitProgram::inkling2_mini();
    inkling.validate().map_err(|e| format!("{e:?}"))?;
    println!(
        "[OK] {} : {} physical layers -> {} visits ({} Full + {} SWA=1024)",
        inkling.model_name,
        inkling.physical_layers,
        inkling.visits.len(),
        inkling.count_full_attention_visits(),
        inkling.count_swa_visits()
    );

    let qwen = VisitProgram::qwen38_flash_next();
    qwen.validate().map_err(|e| format!("{e:?}"))?;
    let mut eng = MinimalEngine::new_synthetic(qwen.clone(), 64, 42);
    let step = eng.forward_step(&[(0, vec![0.1; 64])]);
    println!(
        "[OK] {} : {} layers ({} GDN + {} QSA, 4-branch GR, Engram Async HtoD: {:?})",
        qwen.model_name, qwen.physical_layers, step.gdn_visits, step.qsa_visits, step.htod_plan
    );
    Ok(())
}

// A BPE token may end inside a UTF-8 character. Keep its incomplete suffix for
// the next token, while replacing genuinely invalid sequences as from_utf8_lossy does.
fn write_utf8_prefix(out: &mut impl Write, bytes: &[u8]) -> io::Result<usize> {
    let mut pos = 0;
    while pos < bytes.len() {
        match std::str::from_utf8(&bytes[pos..]) {
            Ok(_) => {
                out.write_all(&bytes[pos..])?;
                return Ok(bytes.len());
            }
            Err(e) => {
                let end = pos + e.valid_up_to();
                out.write_all(&bytes[pos..end])?;
                let Some(invalid_len) = e.error_len() else {
                    let expected = bytes
                        .get(end)
                        .map(|&b| {
                            leansonic_core::generated_low_ir::cli_utf8_expected_seq_len_1424_ir(
                                b as u64,
                            )
                        })
                        .unwrap_or(1);
                    let safe_end = leansonic_core::generated_low_ir::cli_utf8_prefix_end_1424_ir(
                        bytes.len() as u64,
                        end as u64,
                        expected,
                    ) as usize;
                    return Ok(safe_end);
                };
                out.write_all("�".as_bytes())?;
                pos = end + invalid_len;
            }
        }
    }
    Ok(pos)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveChannel {
    None,
    Thinking,
    VisibleText,
    ToolCall,
}

impl ActiveChannel {
    #[inline]
    const fn to_u64(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Thinking => 1,
            Self::VisibleText => 2,
            Self::ToolCall => 3,
        }
    }

    #[inline]
    const fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Thinking,
            2 => Self::VisibleText,
            3 => Self::ToolCall,
            _ => Self::None,
        }
    }
}

/// Answer-channel state machine for `Inkling-2-Mini` (`Issue #25`, `#333`, `#1172`):
/// Driven 1-to-1 by Lean 4 `LowRustIR` (`inkling_channel_*_1172_ir`), separating
/// `model/thinking` (`200008`), `model/text` (`200004`), and `model/tool_call` (`200005`)
/// while cleanly recovering omitted `<|message_model|>` / `<|end_message|>` boundaries
/// and preserving `forbid_thinking`, `answer_complete`, and zero special-tag leakage.
struct InklingChannelDecoder {
    in_model_msg: bool,
    channel: ActiveChannel,
    pub answer_complete: bool,
    pub forbid_thinking: bool,
    pub thinking_violated: bool,
    pub tools_active: bool,
    pub text_bytes: Vec<u8>,
    pub reasoning_bytes: Vec<u8>,
    pub tool_bytes: Vec<u8>,
    pub tool_calls_raw: Vec<Vec<u8>>,
}

impl InklingChannelDecoder {
    fn new() -> Self {
        Self::new_for_effort("low")
    }

    pub(crate) fn new_for_effort(effort: &str) -> Self {
        Self::new_for_effort_with_tools(effort, true)
    }

    pub(crate) fn new_for_effort_with_tools(effort: &str, tools_active: bool) -> Self {
        Self {
            in_model_msg: false,
            channel: ActiveChannel::None,
            answer_complete: false,
            forbid_thinking: is_qwen_thinking_disabled_effort(effort),
            thinking_violated: false,
            tools_active,
            text_bytes: Vec::new(),
            reasoning_bytes: Vec::new(),
            tool_bytes: Vec::new(),
            tool_calls_raw: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn tool_calls_json(&self) -> Vec<String> {
        if !self.tools_active {
            return Vec::new();
        }
        self.tool_calls_raw
            .iter()
            .filter_map(|raw| {
                let s = String::from_utf8_lossy(raw);
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let candidate = trimmed.to_string();
                if leansonic_core::serving::parse_inkling_json_tool_calls(std::slice::from_ref(
                    &candidate,
                ))
                .is_empty()
                {
                    None
                } else {
                    Some(candidate)
                }
            })
            .collect()
    }

    /// Filter extracted JSON tool call blocks against `req.tools` (`#1483`), rejecting unoffered
    /// function names via Lean 4 `LowRustIR` `serving_tool_call_name_allowed_1483_ir`.
    pub(crate) fn tool_calls_json_for_tools(
        &self,
        tools: &[leansonic_core::serving::OpenAiToolDef],
    ) -> Vec<String> {
        if !self.tools_active || tools.is_empty() {
            return Vec::new();
        }
        self.tool_calls_raw
            .iter()
            .filter_map(|raw| {
                let s = String::from_utf8_lossy(raw);
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return None;
                }
                let candidate = trimmed.to_string();
                let filtered = leansonic_core::serving::parse_inkling_json_tool_calls_filtered(
                    std::slice::from_ref(&candidate),
                    tools,
                );
                if filtered.is_empty() {
                    None
                } else {
                    Some(candidate)
                }
            })
            .collect()
    }

    fn push_token_with<'a>(
        &mut self,
        tok_id: u32,
        decode_fn: impl FnOnce(u32) -> &'a [u8],
    ) -> ActiveChannel {
        use leansonic_core::generated_low_ir::{
            inkling_channel_accept_tool_open_1405_ir,
            inkling_channel_emit_target_with_tools_1405_ir,
            inkling_channel_next_answer_complete_with_tools_1405_ir,
            inkling_channel_step_next_channel_1172_ir, inkling_channel_step_next_in_model_1172_ir,
            inkling_channel_step_next_thinking_violated_1172_ir,
        };
        let cur_ch = self.channel.to_u64();
        let tid = tok_id as u64;
        let emitted = ActiveChannel::from_u64(inkling_channel_emit_target_with_tools_1405_ir(
            cur_ch,
            tid,
            self.tools_active,
        ));
        let next_ch = ActiveChannel::from_u64(inkling_channel_step_next_channel_1172_ir(
            cur_ch,
            self.answer_complete,
            self.forbid_thinking,
            tid,
        ));
        let next_in_model = inkling_channel_step_next_in_model_1172_ir(
            self.in_model_msg,
            self.answer_complete,
            self.forbid_thinking,
            tid,
        );
        let next_ans_complete = inkling_channel_next_answer_complete_with_tools_1405_ir(
            cur_ch,
            self.answer_complete,
            tid,
            self.tools_active,
        );
        let next_violated = inkling_channel_step_next_thinking_violated_1172_ir(
            self.answer_complete,
            self.forbid_thinking,
            self.thinking_violated,
            tid,
        );

        self.in_model_msg = next_in_model;
        self.channel = next_ch;
        self.answer_complete = next_ans_complete;
        self.thinking_violated = next_violated;

        if inkling_channel_accept_tool_open_1405_ir(tid, self.tools_active) {
            self.tool_calls_raw.push(Vec::new());
        }

        match emitted {
            ActiveChannel::VisibleText => {
                self.text_bytes.extend_from_slice(decode_fn(tok_id));
                ActiveChannel::VisibleText
            }
            ActiveChannel::Thinking => {
                self.reasoning_bytes.extend_from_slice(decode_fn(tok_id));
                ActiveChannel::Thinking
            }
            ActiveChannel::ToolCall => {
                let bytes = decode_fn(tok_id);
                self.tool_bytes.extend_from_slice(bytes);
                if let Some(cur_call) = self.tool_calls_raw.last_mut() {
                    cur_call.extend_from_slice(bytes);
                } else {
                    self.tool_calls_raw.push(bytes.to_vec());
                }
                ActiveChannel::ToolCall
            }
            ActiveChannel::None => ActiveChannel::None,
        }
    }
}

/// Answer-channel state machine for `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` (`<think>...</think>`):
/// Separates `<think>` (`248068..248069`) and text-level sticky `</think>` boundaries
/// (e.g. `` </think>```python ``, `</think>"answer"`, split chunks) from visible assistant text (`#585`).
struct QwenChannelDecoder {
    parser: leansonic_core::serving::ThinkTagStreamParser,
    pub answer_complete: bool,
    pub text_bytes: Vec<u8>,
    pub reasoning_bytes: Vec<u8>,
}

impl QwenChannelDecoder {
    fn new(starts_in_thinking: bool) -> Self {
        Self {
            // Issue #1276 (`Strata#10440`): Qwen4 / Qwen3.8 use special token ID
            // `QWEN_TOK_THINK_CLOSE` (248069) as the authoritative channel boundary so
            // literal BPE `</think>` inside reasoning prose never leaks into visible content.
            parser: leansonic_core::serving::ThinkTagStreamParser::new_token_id_authoritative(
                starts_in_thinking,
            ),
            answer_complete: false,
            text_bytes: Vec::new(),
            reasoning_bytes: Vec::new(),
        }
    }

    fn push_token_with<'a>(
        &mut self,
        tok_id: u32,
        is_special: bool,
        decode_fn: impl FnOnce(u32) -> &'a [u8],
    ) -> ActiveChannel {
        match tok_id {
            QWEN_TOK_THINK_OPEN => {
                self.parser
                    .push_think_open_token(&mut self.reasoning_bytes, &mut self.text_bytes);
                ActiveChannel::None
            }
            QWEN_TOK_THINK_CLOSE => {
                self.parser
                    .push_think_close_token(&mut self.reasoning_bytes);
                ActiveChannel::None
            }
            QWEN_TOK_IM_END | QWEN_TOK_ENDOFTEXT => {
                self.parser
                    .finish(&mut self.reasoning_bytes, &mut self.text_bytes);
                if !self.parser.in_thinking() {
                    self.answer_complete = true;
                }
                ActiveChannel::None
            }
            _ if is_special => ActiveChannel::None,
            _ => {
                let outcome = self.parser.push_bytes(
                    decode_fn(tok_id),
                    &mut self.reasoning_bytes,
                    &mut self.text_bytes,
                );
                if outcome.emitted_visible > 0 {
                    ActiveChannel::VisibleText
                } else if outcome.emitted_reasoning > 0 {
                    ActiveChannel::Thinking
                } else {
                    ActiveChannel::None
                }
            }
        }
    }

    fn finish(&mut self, hit_stop_token: bool) {
        self.parser
            .finish(&mut self.reasoning_bytes, &mut self.text_bytes);
        if hit_stop_token && !self.parser.in_thinking() {
            self.answer_complete = true;
        }
    }
}

fn optional_uuid_json_kv(uuid: &str) -> String {
    if !uuid.is_empty() && env::var("LEANSONIC_EMIT_UUID").as_deref() == Ok("1") {
        format!(",\"gpu_uuid\":\"{}\"", json_escape(uuid))
    } else {
        String::new()
    }
}

fn cmd_prompt(args: &[String]) -> Result<(), String> {
    let mut prompt: Option<String> = None;
    let mut model = "inkling-2-mini".to_string();
    let mut weights_dir: Option<String> = None;
    let mut effort = "none".to_string();
    let mut max_tokens = 64usize;
    let mut emit_json = false;
    let mut show_thinking = false;
    let mut spec_opt: Option<usize> = None;
    let mut spec_auto = false;
    let mut drafter_path: Option<String> = None;
    let mut temp = 0.0f32;
    let mut top_p = 1.0f32;
    let mut seed = 42u64;
    let mut allow_synthetic = false;
    let mut script_filter = leansonic_core::serving::ScriptFilterMode::Off;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned();
            }
            "-m" | "--model" => {
                i += 1;
                model = args.get(i).cloned().ok_or("missing value after --model")?;
            }
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing value after --weights")?,
                );
            }
            "--effort" => {
                i += 1;
                effort = args.get(i).cloned().ok_or("missing value after --effort")?;
            }
            "--ctx" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --ctx")?;
                let _ = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ctx: {raw}"))?;
                env::set_var("LEANSONIC_CTX", raw);
            }
            "--kv" => {
                i += 1;
                let kv_mode = args.get(i).ok_or("missing value after --kv")?;
                env::set_var("LEANSONIC_KV", kv_mode);
            }
            "--qsa-int-max" => {
                env::set_var("LEANSONIC_QSA_INT_MAX", "1");
            }
            "--certified-rounding" => {
                env::set_var("LEANSONIC_CERTIFIED_ROUNDING", "1");
            }
            "--cert-head-topk" => {
                env::set_var("LEANSONIC_CERT_HEAD_TOPK", "1");
            }
            "--top-k" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --top-k")?;
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            other if other.starts_with("--top-k=") => {
                let raw = &other["--top-k=".len()..];
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            "-n" | "--max-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --max-tokens")?;
                max_tokens = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens: {raw}"))?;
            }
            "--json" => {
                emit_json = true;
            }
            "--show-thinking" => {
                show_thinking = true;
            }
            "--script-filter" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --script-filter")?;
                script_filter = leansonic_core::serving::ScriptFilterMode::parse(raw)?;
            }
            "--spec" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --spec")?;
                (spec_opt, spec_auto) = parse_spec_flag(raw)?;
            }
            "--drafter" => {
                i += 1;
                drafter_path = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing value after --drafter")?,
                );
            }
            "--q4-dense-quant" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .ok_or("missing value after --q4-dense-quant")?;
                leansonic_core::qwen4_gpu::dense_quant::Q4DenseQuantProfile::parse_spec(
                    if spec.eq_ignore_ascii_case("auto") {
                        "bf16"
                    } else {
                        &spec
                    },
                )?;
                leansonic_core::qwen4_gpu::dense_quant::set_cli_dense_quant_override(Some(spec));
            }
            "--cpu-governor" => {
                env::set_var("LEANSONIC_CPU_GOVERNOR", "1");
            }
            "--synthetic" => {
                allow_synthetic = true;
            }
            "--temp" | "--temperature" => {
                i += 1;
                temp = args
                    .get(i)
                    .ok_or("missing value after --temp")?
                    .parse()
                    .map_err(|_| "bad --temp")?;
            }
            "--top-p" => {
                i += 1;
                top_p = args
                    .get(i)
                    .ok_or("missing value after --top-p")?
                    .parse()
                    .map_err(|_| "bad --top-p")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("missing value after --seed")?
                    .parse()
                    .map_err(|_| "bad --seed")?;
            }
            other if prompt.is_none() && !other.starts_with('-') => {
                prompt = Some(other.to_string());
            }
            other => return Err(format!("unrecognized flag `{other}`")),
        }
        i += 1;
    }
    let _ = leansonic_core::certified_head::resolve_sampling_top_k_from_env()?;

    let prompt_text = prompt.ok_or("missing prompt string after `-p` / `--prompt`")?;

    // Real Blackwell GPU execution when `--weights <dir>` is supplied!
    if let Some(dir_str) = weights_dir {
        let dir = Path::new(&dir_str);
        if !dir.is_dir() {
            return Err(format!(
                "weights directory not found: {} (download weights first; e.g. `hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4`)",
                dir.display()
            ));
        }
        if is_nemochonk_dir(dir) {
            let tok = TekkenTokenizer::load_from_dir(dir)
                .map_err(|e| format!("load tekken.json from {}: {e}", dir.display()))?;
            let prompt_ids = tok.encode_chat_prompt(&prompt_text, &effort);
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192)
                .max(prompt_ids.len() + max_tokens + 64);
            let mut gpu = NemoChonkGpuEngine::load_from_dir(dir, max_ctx)?;
            let t_pf = Instant::now();
            let first_tok = gpu.prefill_tokens(&prompt_ids)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let t_dec = Instant::now();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut in_think = false;
            let mut reasoning_ids = Vec::new();
            let mut visible_ids = Vec::new();
            let mut utf8_pending: Vec<u8> = Vec::new();
            let flush_utf8 = |buf: &mut Vec<u8>, allow_print: bool| {
                while !buf.is_empty() {
                    match std::str::from_utf8(buf) {
                        Ok(s) => {
                            if allow_print {
                                print!("{s}");
                                let _ = io::stdout().flush();
                            }
                            buf.clear();
                        }
                        Err(e) => {
                            let valid = e.valid_up_to();
                            if valid > 0 {
                                if allow_print {
                                    let s = std::str::from_utf8(&buf[..valid]).unwrap_or("");
                                    print!("{s}");
                                    let _ = io::stdout().flush();
                                }
                                buf.drain(..valid);
                            }
                            if let Some(bad_len) = e.error_len() {
                                if allow_print {
                                    print!("\u{FFFD}");
                                    let _ = io::stdout().flush();
                                }
                                buf.drain(..bad_len);
                            } else {
                                break; // incomplete multi-byte UTF-8 sequence; wait for next token
                            }
                        }
                    }
                }
            };
            let (emitted, hit_stop) = gpu.decode_streaming(
                first_tok,
                max_tokens,
                &TEKKEN_STOP_TOKENS,
                &cancel,
                |tok_id| {
                    if tok_id == TOK_THINK {
                        flush_utf8(
                            &mut utf8_pending,
                            !emit_json && (!in_think || show_thinking),
                        );
                        in_think = true;
                        if !emit_json && show_thinking {
                            println!("<think>");
                            let _ = io::stdout().flush();
                        }
                        return;
                    }
                    if tok_id == TOK_THINK_END {
                        flush_utf8(&mut utf8_pending, !emit_json && show_thinking);
                        if in_think && !emit_json && show_thinking {
                            print!("\n</think>\n\n");
                            let _ = io::stdout().flush();
                        }
                        in_think = false;
                        return;
                    }
                    let raw = tok.decode_token_bytes(tok_id);
                    if in_think {
                        reasoning_ids.push(tok_id);
                        if !emit_json && show_thinking {
                            utf8_pending.extend_from_slice(raw);
                            flush_utf8(&mut utf8_pending, true);
                        }
                    } else {
                        visible_ids.push(tok_id);
                        if !emit_json {
                            utf8_pending.extend_from_slice(raw);
                            flush_utf8(&mut utf8_pending, true);
                        }
                    }
                },
            )?;
            flush_utf8(
                &mut utf8_pending,
                !emit_json && (!in_think || show_thinking),
            );
            let dec_s = t_dec.elapsed().as_secs_f64();
            let dec_toks = emitted.saturating_sub(1);
            let dec_tps = if dec_s > 0.0 && dec_toks > 0 {
                dec_toks as f64 / dec_s
            } else {
                0.0
            };
            if emit_json {
                let finish = if hit_stop { "stop" } else { "length" };
                let r_txt = tok.decode(&reasoning_ids);
                let v_txt = tok.decode(&visible_ids);
                println!(
                    "{{\"model\":\"nemochonk-nano-95b-a7b-preview\",\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_tok_s\":{:.1},\"finish_reason\":\"{}\",\"reasoning_content\":{:?},\"content\":{:?}}}",
                    prompt_ids.len(),
                    emitted,
                    prefill_ms,
                    dec_tps,
                    finish,
                    r_txt,
                    v_txt,
                );
            } else {
                println!();
                eprintln!(
                    "[nemochonk] prompt={} tok prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.2}s, stop={})",
                    prompt_ids.len(),
                    prefill_ms,
                    (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                    dec_tps,
                    emitted,
                    dec_s,
                    hit_stop,
                );
            }
            return Ok(());
        }
        if is_muse_glimmer_dir(dir) {
            let tok_path = dir.join("tokenizer.json");
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("load tokenizer.json from {}: {e}", tok_path.display()))?;
            let turns = vec![("user".to_string(), prompt_text.clone())];
            let prompt_ids =
                serve_muse_glimmer::encode_muse_glimmer_chat_prompt(&tok, &turns, &[], &effort);
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192)
                .max(prompt_ids.len() + max_tokens + 64);
            let mut gpu = MuseGlimmerGpuEngine::load_from_dir(dir, max_ctx)?;
            let want_df2 = spec_auto || spec_opt != Some(0);
            let has_df2 = if want_df2 {
                gpu.load_dflash2_from_dir(dir)?
            } else {
                false
            };
            let t_pf = Instant::now();
            let first_tok = gpu.prefill_tokens(&prompt_ids)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let t_dec = Instant::now();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut dec = serve_muse_glimmer::MgChannelDecoder::new();
            let mut in_think_hdr = false;
            let mut printed_visible = false;
            let (emitted, hit_stop, acc_drafts, cycles) = gpu.decode_streaming(
                first_tok,
                max_tokens,
                has_df2,
                &serve_muse_glimmer::MG_STOP_TOKENS,
                &cancel,
                |tok_id| {
                    dec.push_token(&tok, tok_id, |ev| {
                        if !emit_json {
                            match ev {
                                leansonic_core::serving::StreamDelta::Reasoning(s) => {
                                    if show_thinking {
                                        if !in_think_hdr {
                                            println!("<think>");
                                            in_think_hdr = true;
                                        }
                                        print!("{s}");
                                        let _ = io::stdout().flush();
                                    }
                                }
                                leansonic_core::serving::StreamDelta::Visible(s) => {
                                    if in_think_hdr {
                                        print!("\n</think>\n\n");
                                        in_think_hdr = false;
                                    }
                                    printed_visible = true;
                                    print!("{s}");
                                    let _ = io::stdout().flush();
                                }
                                leansonic_core::serving::StreamDelta::Keepalive => {}
                            }
                        }
                    });
                },
            )?;
            dec.finish(|ev| {
                if !emit_json {
                    if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
                        if in_think_hdr {
                            print!("\n</think>\n\n");
                            in_think_hdr = false;
                        }
                        printed_visible = true;
                        print!("{s}");
                        let _ = io::stdout().flush();
                    }
                }
            });
            let dec_s = t_dec.elapsed().as_secs_f64();
            let dec_tps = if dec_s > 0.0 {
                emitted as f64 / dec_s
            } else {
                0.0
            };
            if emit_json {
                let finish = if hit_stop { "stop" } else { "length" };
                println!(
                    "{{\"model\":\"muse-glimmer-1.5-30b-nvfp4\",\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_tok_s\":{:.1},\"finish_reason\":\"{}\",\"reasoning_content\":{},\"content\":{}}}",
                    prompt_ids.len(),
                    emitted,
                    prefill_ms,
                    dec_tps,
                    finish,
                    json_escape(&dec.reasoning),
                    json_escape(&dec.visible),
                );
            } else {
                if printed_visible || in_think_hdr {
                    println!();
                }
                let mode_tag = if has_df2 {
                    format!("DFlash-2 (cycles={cycles}, acc_drafts={acc_drafts})")
                } else {
                    "Solo".to_string()
                };
                eprintln!(
                    "[muse-glimmer -p] {mode_tag} prompt={} gen={} prefill={prefill_ms:.1}ms decode={dec_tps:.1} tok/s",
                    prompt_ids.len(),
                    emitted
                );
            }
            return Ok(());
        }
        if is_qwen4_35b_dir(dir) {
            let tok_path = if dir.join("tokenizer.json").exists() {
                dir.join("tokenizer.json")
            } else {
                dir.join("tokenizer-compat").join("tokenizer.json")
            };
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("load tokenizer.json from {}: {e}", tok_path.display()))?;
            let prompt_ids = tok.encode_qwen4_chat_prompt(&prompt_text, &effort);
            let thinking_off = is_qwen_thinking_disabled_effort(&effort);
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096)
                .max(prompt_ids.len() + max_tokens + 64);
            let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
            gpu.ctx.bind_current()?;
            gpu.set_loop_passes_for_thinking(!thinking_off)?;
            gpu.set_forbid_thinking(thinking_off);
            gpu.set_sampling(temp, top_p, seed);
            let mut script_guard =
                leansonic_core::serving::ScriptGuardState::new(script_filter, &prompt_text);
            let ja_bitset = if script_filter != leansonic_core::serving::ScriptFilterMode::Off {
                let (bs, dis) = leansonic_core::serving::build_japanese_script_allow_bitset(
                    leansonic_core::qwen4_gpu::Q4_VOCAB,
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
                );
                eprintln!(
                    "[leansonic -p] --script-filter={} active={} (masked {dis}/{} non-JIS/foreign tokens)",
                    script_filter.as_str(),
                    script_guard.is_mask_active(),
                    leansonic_core::qwen4_gpu::Q4_VOCAB,
                );
                if script_guard.is_mask_active() {
                    gpu.set_allow_bitset(&bs)?;
                }
                Some(bs)
            } else {
                None
            };
            let spec_k = if gpu.loop_active() {
                0usize
            } else if spec_auto {
                15usize
            } else {
                spec_opt
                    .or_else(|| {
                        env::var("LEANSONIC_SPEC_K")
                            .ok()
                            .and_then(|s| s.parse().ok())
                    })
                    .unwrap_or(if drafter_path.is_some() { 7 } else { 0 })
                    .min(15)
            };
            if spec_k > 0 {
                let force_mtp = drafter_path.as_deref().is_some_and(|s| {
                    s.eq_ignore_ascii_case("mtp") || s.eq_ignore_ascii_case("none")
                });
                let loaded_df2 = if force_mtp {
                    false
                } else {
                    gpu.load_dflash2(drafter_path.as_deref().map(Path::new))?
                };
                if !loaded_df2 {
                    let _ = gpu.load_mtp()?;
                } else {
                    gpu.tree_spec_enabled = false;
                }
            }
            let mut dec = QwenChannelDecoder::new(!thinking_off);
            let mut vis_stream_cursor = 0usize;
            let mut think_stream_cursor = 0usize;
            let mut stdout = io::stdout();
            let mut stderr = io::stderr();
            let mut stream_status = Ok(());
            let mut emit_tok = |tok_id: u32| {
                let ch = dec.push_token_with(tok_id, tok.is_special_token(tok_id), |id| {
                    tok.decode_token_bytes(id)
                });
                if !emit_json && stream_status.is_ok() {
                    match ch {
                        ActiveChannel::VisibleText => {
                            stream_status = write_utf8_prefix(
                                &mut stdout,
                                &dec.text_bytes[vis_stream_cursor..],
                            )
                            .and_then(|w| {
                                vis_stream_cursor += w;
                                stdout.flush()
                            });
                        }
                        ActiveChannel::Thinking if show_thinking => {
                            stream_status = write_utf8_prefix(
                                &mut stderr,
                                &dec.reasoning_bytes[think_stream_cursor..],
                            )
                            .and_then(|w| {
                                think_stream_cursor += w;
                                stderr.flush()
                            });
                        }
                        _ => {}
                    }
                }
            };
            let t_pf = Instant::now();
            let mut next = gpu.forward_prefill(&prompt_ids, true)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let t_dec = Instant::now();
            let mut gen_ids = Vec::with_capacity(max_tokens);
            let mut history = prompt_ids.clone();
            let mut finish_reason = "length";
            let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];
            while gen_ids.len() < max_tokens {
                if stops.contains(&next) {
                    finish_reason = "stop";
                    break;
                }
                gen_ids.push(next);
                emit_tok(next);
                if let Some(ref bs) = ja_bitset {
                    if !tok.is_special_token(next)
                        && script_guard.observe_bytes(tok.decode_token_bytes(next))
                    {
                        if script_guard.is_mask_active() {
                            gpu.set_allow_bitset(bs)?;
                        } else {
                            gpu.clear_allow_bitset();
                        }
                    }
                }
                if gen_ids.len() >= max_tokens {
                    break;
                }
                if spec_k > 0 {
                    let rem = max_tokens - gen_ids.len();
                    let burst_max = if gpu.has_dflash2()
                        && std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref() != Some("0")
                    {
                        spec_k.max(15)
                    } else {
                        spec_k
                    };
                    let (emitted, _, _, _) =
                        gpu.spec_decode_step(&history, next, burst_max.min(rem.saturating_sub(1)))?;
                    history.push(next);
                    for (ei, &etok) in emitted.iter().enumerate() {
                        if ei + 1 < emitted.len() {
                            if stops.contains(&etok) {
                                next = etok;
                                break;
                            }
                            gen_ids.push(etok);
                            emit_tok(etok);
                            if let Some(ref bs) = ja_bitset {
                                if !tok.is_special_token(etok)
                                    && script_guard.observe_bytes(tok.decode_token_bytes(etok))
                                {
                                    if script_guard.is_mask_active() {
                                        gpu.set_allow_bitset(bs)?;
                                    } else {
                                        gpu.clear_allow_bitset();
                                    }
                                }
                            }
                            history.push(etok);
                            if gen_ids.len() >= max_tokens {
                                next = etok;
                                break;
                            }
                        } else {
                            next = etok;
                        }
                    }
                } else {
                    history.push(next);
                    next = gpu.forward_token(next, true)?;
                }
            }
            stream_status.map_err(|e| format!("write output: {e}"))?;
            dec.finish(finish_reason == "stop");
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let tok_s = if decode_ms > 0.0 {
                (gen_ids.len() as f64) * 1000.0 / decode_ms
            } else {
                0.0
            };
            let full_text = String::from_utf8_lossy(&dec.text_bytes);
            let full_reasoning = String::from_utf8_lossy(&dec.reasoning_bytes);
            if emit_json {
                let uuid_kv = optional_uuid_json_kv(&gpu.ctx.device_uuid);
                println!(
                    "{{\"model\":\"qwen4-35b-a3b\",\"gpu\":\"{}\"{uuid_kv},\"text\":\"{}\",\"reasoning_content\":\"{}\",\"finish_reason\":\"{}\",\"answer_complete\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2}}}",
                    json_escape(&gpu.ctx.device_name),
                    json_escape(&full_text),
                    json_escape(&full_reasoning),
                    finish_reason,
                    dec.answer_complete,
                    prompt_ids.len(),
                    gen_ids.len(),
                    prefill_ms,
                    decode_ms,
                    tok_s
                );
            } else {
                if vis_stream_cursor < dec.text_bytes.len() {
                    print!(
                        "{}",
                        String::from_utf8_lossy(&dec.text_bytes[vis_stream_cursor..])
                    );
                }
                println!();
            }
            return Ok(());
        }
        if is_qwen38_weights_dir(dir, &model) {
            let tok = QwenBpeTokenizer::load_from_file(dir.join("tokenizer.json"))
                .map_err(|e| format!("load tokenizer.json from {}: {e}", dir.display()))?;
            let prompt_ids = tok.encode_chat_prompt(&prompt_text, &effort);
            let thinking_off = is_qwen_thinking_disabled_effort(&effort);
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096)
                .max(prompt_ids.len() + max_tokens + 64);
            let mut spec_k = spec_opt
                .or_else(|| {
                    env::var("LEANSONIC_SPEC_K")
                        .ok()
                        .and_then(|s| s.parse().ok())
                })
                .unwrap_or(0)
                .min(8);
            let mut gpu = Qwen38GpuEngine::load_from_dir_for_spec(
                dir,
                max_ctx,
                true,
                spec_k > 0 || drafter_path.is_some(),
            )?;
            gpu.ctx.bind_current()?;
            gpu.set_loop_passes_for_thinking(!thinking_off)?;
            let want_dmtp = drafter_path
                .as_deref()
                .map(Path::new)
                .filter(|p| Qwen38DmtpDrafter::is_dmtp_dir(p));
            if want_dmtp.is_some() && spec_k == 0 {
                spec_k = 7;
            }
            let mut mtp_opt = if spec_k > 0
                && gpu.supports_batched_verify()
                && Qwen38MtpDrafter::has_mtp_weights(&gpu)
            {
                Some(Qwen38MtpDrafter::load_for_engine(&gpu)?)
            } else {
                None
            };
            let mut dmtp_opt = if let (Some(dp), true) = (want_dmtp, mtp_opt.is_some()) {
                Some(Qwen38DmtpDrafter::load(gpu.cuda_ctx(), dp, gpu.pdl)?)
            } else {
                None
            };
            let refs = Qwen38MtpDrafter::target_q4_refs(&gpu);
            let mut dec = QwenChannelDecoder::new(!thinking_off);
            let mut vis_stream_cursor = 0usize;
            let mut think_stream_cursor = 0usize;
            let mut stdout = io::stdout();
            let mut stderr = io::stderr();
            let mut stream_status = Ok(());
            let mut spec_stats = Q38SpecStats::default();
            let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];
            let mut emit_tok = |tok_id: u32| {
                let ch = dec.push_token_with(tok_id, tok.is_special_token(tok_id), |id| {
                    tok.decode_token_bytes(id)
                });
                if !emit_json && stream_status.is_ok() {
                    match ch {
                        ActiveChannel::VisibleText => {
                            stream_status = write_utf8_prefix(
                                &mut stdout,
                                &dec.text_bytes[vis_stream_cursor..],
                            )
                            .and_then(|w| {
                                vis_stream_cursor += w;
                                stdout.flush()
                            });
                        }
                        ActiveChannel::Thinking if show_thinking => {
                            stream_status = write_utf8_prefix(
                                &mut stderr,
                                &dec.reasoning_bytes[think_stream_cursor..],
                            )
                            .and_then(|w| {
                                think_stream_cursor += w;
                                stderr.flush()
                            });
                        }
                        _ => {}
                    }
                }
            };
            let mut early_emitted_first = false;
            let (next, first_draft, prefill_ms) =
                if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
                    let r = q38_dmtp_spec_prefill_prompt(
                        &mut gpu,
                        mtp,
                        dmtp,
                        refs,
                        &prompt_ids,
                        max_tokens > 0,
                    )?;
                    let _ = q38_spec_reserve_verify(&mut gpu, 8, false)?;
                    r
                } else if let Some(mtp) = mtp_opt.as_mut() {
                    let r = q38_spec_prefill_prompt_with_early_token(
                        &mut gpu,
                        mtp,
                        refs,
                        &prompt_ids,
                        max_tokens > 0,
                        |tok1| {
                            if max_tokens > 0 && !stops.contains(&tok1) {
                                emit_tok(tok1);
                                early_emitted_first = true;
                            }
                        },
                    )?;
                    // Verify checkpoints after the prompt; `auto` drafts as deep as they fit (#306).
                    let k_vram = q38_spec_reserve_verify(&mut gpu, spec_k, spec_auto)?;
                    if spec_auto {
                        spec_k = k_vram;
                    }
                    r
                } else {
                    let (n0, p_ms) = gpu.prefill_tokens(&prompt_ids)?;
                    (n0, 0, p_ms)
                };
            let t_gen = Instant::now();
            let mut on_tok = |tok_id: u32| {
                if early_emitted_first {
                    early_emitted_first = false;
                    return;
                }
                emit_tok(tok_id);
            };
            let generated = if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
                q38_dmtp_spec_decode_tokens(
                    &mut gpu,
                    mtp,
                    dmtp,
                    refs,
                    &prompt_ids,
                    next,
                    first_draft,
                    max_tokens,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    &mut spec_stats,
                    &mut on_tok,
                )?
            } else if let Some(mtp) = mtp_opt.as_mut() {
                if spec_auto {
                    q38_spec_decode_tokens_auto(
                        &mut gpu,
                        mtp,
                        refs,
                        &prompt_ids,
                        next,
                        first_draft,
                        max_tokens,
                        spec_k,
                        &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                        &mut spec_stats,
                        &mut on_tok,
                    )?
                } else {
                    q38_spec_decode_tokens(
                        &mut gpu,
                        mtp,
                        refs,
                        next,
                        first_draft,
                        max_tokens,
                        spec_k,
                        &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                        &mut spec_stats,
                        &mut on_tok,
                    )?
                }
            } else {
                gpu.generate_greedy_tokens(
                    next,
                    max_tokens,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    &mut on_tok,
                )?
            };
            stream_status.map_err(|e| format!("write output: {e}"))?;
            let hit_stop = max_tokens > 0 && generated.len() < max_tokens;
            dec.finish(hit_stop);
            let finish_reason = if hit_stop { "stop" } else { "length" };
            let full_text = String::from_utf8_lossy(&dec.text_bytes);
            let full_reasoning = String::from_utf8_lossy(&dec.reasoning_bytes);
            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
            let gen_tok_s = (generated.len() as f64) / (gen_ms / 1000.0).max(1e-9);
            if emit_json {
                let uuid_kv = optional_uuid_json_kv(&gpu.ctx.device_uuid);
                println!(
                    "{{\"model\":\"qwen3.8-flash-next\",\"gpu\":\"{}\"{uuid_kv},\"text\":\"{}\",\"reasoning_content\":\"{}\",\"finish_reason\":\"{finish_reason}\",\"answer_complete\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2}}}",
                    json_escape(&gpu.ctx.device_name),
                    json_escape(&full_text),
                    json_escape(&full_reasoning),
                    dec.answer_complete,
                    prompt_ids.len(),
                    generated.len(),
                    prefill_ms,
                    gen_ms,
                    gen_tok_s
                );
            } else {
                if vis_stream_cursor < dec.text_bytes.len() {
                    print!(
                        "{}",
                        String::from_utf8_lossy(&dec.text_bytes[vis_stream_cursor..])
                    );
                }
                println!();
                eprintln!(
                    "[leansonic -p GPU] {} | prompt={} toks ({:.1} ms, {:.1} tok/s) | gen={} toks ({:.1} ms, {:.1} tok/s) | finish={finish_reason} | answer_complete={}",
                    gpu.ctx.device_name,
                    prompt_ids.len(),
                    prefill_ms,
                    (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-9),
                    generated.len(),
                    gen_ms,
                    gen_tok_s,
                    dec.answer_complete
                );
            }
            return Ok(());
        }

        if spec_auto {
            return Err("--spec auto is Qwen3.8-only (use --spec <K> for Inkling)".to_string());
        }
        let tok = TiktokenBpe::from_model_dir(dir)
            .map_err(|e| format!("load tiktoken from {}: {e}", dir.display()))?;
        let prompt_ids = tok.format_inkling2_chat(&prompt_text, &effort);
        let max_ctx = env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let default_spec = if dir.join("mtp.safetensors").exists() {
            7
        } else {
            0
        };
        let spec_k = spec_opt
            .or_else(|| {
                env::var("LEANSONIC_SPEC_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(default_spec);
        let mut gpu =
            Inkling2GpuEngine::load_for_prompt(dir, max_ctx, true, spec_k, prompt_ids.len())?;
        maybe_attach_memt_from_env(&mut gpu)?;

        let (next, prefill_ms) = gpu.prefill_tokens(&prompt_ids)?;
        let t_gen = Instant::now();
        let mut dec = InklingChannelDecoder::new();
        let mut vis_stream_cursor = 0usize;
        let mut think_stream_cursor = 0usize;
        let mut stdout = io::stdout();
        let mut stderr = io::stderr();
        let mut stream_status = Ok(());
        let (generated, terminal_tok) = gpu.generate_greedy_tokens(
            next,
            max_tokens,
            Some(TOK_END_SAMPLING),
            &prompt_ids,
            |tok_id| {
                let ch = dec.push_token_with(tok_id, |id| tok.decode_token_bytes(id));
                if !emit_json && stream_status.is_ok() {
                    match ch {
                        ActiveChannel::VisibleText => {
                            stream_status = write_utf8_prefix(
                                &mut stdout,
                                &dec.text_bytes[vis_stream_cursor..],
                            )
                            .and_then(|w| {
                                vis_stream_cursor += w;
                                stdout.flush()
                            });
                        }
                        ActiveChannel::Thinking if show_thinking => {
                            stream_status = write_utf8_prefix(
                                &mut stderr,
                                &dec.reasoning_bytes[think_stream_cursor..],
                            )
                            .and_then(|w| {
                                think_stream_cursor += w;
                                stderr.flush()
                            });
                        }
                        _ => {}
                    }
                }
            },
        )?;
        stream_status.map_err(|e| format!("write output: {e}"))?;
        let hit_stop =
            terminal_tok == TOK_END_SAMPLING || (max_tokens > 0 && generated.len() < max_tokens);
        let finish_reason = if hit_stop { "stop" } else { "length" };
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let gen_tok_s = (generated.len() as f64) / (gen_ms / 1000.0).max(1e-9);
        let full_text = String::from_utf8_lossy(&dec.text_bytes);
        let full_reasoning = String::from_utf8_lossy(&dec.reasoning_bytes);
        if emit_json {
            let uuid_kv = optional_uuid_json_kv(&gpu.ctx.device_uuid);
            println!(
                "{{\"model\":\"inkling-2-mini\",\"gpu\":\"{}\"{uuid_kv},\"text\":\"{}\",\"reasoning_content\":\"{}\",\"finish_reason\":\"{finish_reason}\",\"answer_complete\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2}}}",
                json_escape(&gpu.ctx.device_name),
                json_escape(&full_text),
                json_escape(&full_reasoning),
                dec.answer_complete,
                prompt_ids.len(),
                generated.len(),
                prefill_ms,
                gen_ms,
                gen_tok_s
            );
        } else {
            if vis_stream_cursor < dec.text_bytes.len() {
                print!(
                    "{}",
                    String::from_utf8_lossy(&dec.text_bytes[vis_stream_cursor..])
                );
            }
            println!();
            eprintln!(
                "[leansonic -p GPU] {} | prompt={} toks ({:.1} ms, {:.1} tok/s) | gen={} toks ({:.1} ms, {:.1} tok/s) | finish={finish_reason} | answer_complete={}",
                gpu.ctx.device_name,
                prompt_ids.len(),
                prefill_ms,
                (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-9),
                generated.len(),
                gen_ms,
                gen_tok_s,
                dec.answer_complete
            );
        }
        return Ok(());
    }

    let ci_json_smoke = emit_json && env::var("CI").is_ok_and(|v| !v.is_empty() && v != "0");
    if !(allow_synthetic || ci_json_smoke) {
        return Err(
            "--weights <dir> is required for `-p` inference (pass `--synthetic` for the CPU dummy demo, or run `leansonic info` / `leansonic verify-parity` without a GPU)".to_string(),
        );
    }
    if !allow_synthetic && ci_json_smoke {
        eprintln!(
            "[NOTE] CI detected without `--weights`; running synthetic CPU smoke path (pass `--synthetic` explicitly outside CI)"
        );
    }

    let req = GenerationRequest {
        model,
        prompt: prompt_text,
        messages: Vec::new(),
        message_tool_calls: Vec::new(),
        message_tool_call_ids: Vec::new(),
        message_reasoning: Vec::new(),
        tools: Vec::new(),
        max_tokens: if max_tokens == 0 {
            SERVE_DEFAULT_MAX_NEW_TOKENS
        } else {
            max_tokens
        },
        stream: !emit_json,
        reasoning_effort: None,
        include_usage: false,
        continuous_usage_stats: false,
        reasoning_budget_tokens: None,
        tool_choice: None,
        response_format: None,
        temperature: temp,
        top_p,
        seed,
        script_filter: None,
        num_loops: None,
    };

    if emit_json {
        let out = run_single_prompt(&req, |_, _| {});
        let tok_s = if out.elapsed_ms > 0.0 {
            (out.usage.completion_tokens as f64) / (out.elapsed_ms / 1000.0)
        } else {
            0.0
        };
        println!(
            "{{\"model\":\"{}\",\"text\":\"{}\",\"finish_reason\":\"{}\",\"prefill_chunks\":{},\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"elapsed_ms\":{:.2},\"tok_s\":{:.1}}}",
            out.model,
            json_escape(&out.text),
            out.finish_reason.as_openai_str(),
            out.prefill_chunks_executed,
            out.usage.prompt_tokens,
            out.usage.completion_tokens,
            out.usage.total_tokens,
            out.elapsed_ms,
            tok_s
        );
    } else {
        let out = run_single_prompt(&req, |_, piece| {
            print!("{piece}");
            let _ = io::stdout().flush();
        });
        println!();
        let tok_s = if out.elapsed_ms > 0.0 {
            (out.usage.completion_tokens as f64) / (out.elapsed_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "[leansonic -p] model={} | prompt_toks={} | gen_toks={} | prefill_chunks={} | {:.2} ms ({:.1} tok/s)",
            out.model,
            out.usage.prompt_tokens,
            out.usage.completion_tokens,
            out.prefill_chunks_executed,
            out.elapsed_ms,
            tok_s
        );
    }
    Ok(())
}

/// `--spec <K>` (`0..=8`, MTP depth) or `--spec auto` (Qwen3.8: per-cycle choice between a
/// suffix draft of up to 8 tokens and confidence-gated MTP at depth `1..=8`, #297/#306/v1.9.2).
fn parse_spec_flag(raw: &str) -> Result<(Option<usize>, bool), String> {
    if raw == "auto" {
        // MTP depth cap for `auto`: the whole `W = 8` verify window (#306).
        return Ok((Some(8), true));
    }
    raw.parse::<usize>()
        .map(|k| (Some(k), false))
        .map_err(|_| format!("invalid --spec: {raw} (expected 0..=8 or `auto`)"))
}

fn parse_bench_tokens(spec: &str) -> Result<Vec<u32>, String> {
    if let Some(n_str) = spec.strip_prefix("synth:") {
        let n: usize = n_str
            .parse()
            .map_err(|_| format!("bad synth length: {n_str}"))?;
        return Ok((0..n).map(|i| ((i * 7 + 100) % 50_000) as u32).collect());
    }
    let raw = if let Some(path) = spec.strip_prefix('@') {
        std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?
    } else {
        spec.to_string()
    };
    raw.trim()
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|_| format!("invalid token ID `{s}`"))
        })
        .collect()
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut weights_dir: Option<String> = None;
    let mut tokens_spec: Option<String> = None;
    let mut n_gen = 32usize;
    let mut repeat = 1usize;
    let mut use_graph = true;
    let mut spec_opt: Option<usize> = None;
    let mut spec_auto = false;
    let mut use_curvek = false;
    let mut fixed_k = false;
    let mut stop_eos = false;
    let mut tree_spec_opt: Option<bool> = None;
    let mut tree_spec_legacy = false;
    let mut taps_budget_opt: Option<usize> = None;
    let mut tree_tau_opt: Option<f32> = None;
    let mut drafter_path: Option<String> = None;
    let mut tap_mode_opt: Option<i32> = None;
    let mut temp = 0.0f32;
    let mut top_p = 1.0f32;
    let mut seed = 42u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_dir = args.get(i).cloned();
            }
            "-t" | "--tokens" => {
                i += 1;
                tokens_spec = args.get(i).cloned();
            }
            "-g" | "--gen" => {
                i += 1;
                n_gen = args
                    .get(i)
                    .ok_or("missing value after --gen")?
                    .parse()
                    .map_err(|_| "bad --gen")?;
            }
            "-r" | "--repeat" => {
                i += 1;
                repeat = args
                    .get(i)
                    .ok_or("missing value after --repeat")?
                    .parse()
                    .map_err(|_| "bad --repeat")?;
            }
            "--spec" => {
                i += 1;
                (spec_opt, spec_auto) =
                    parse_spec_flag(args.get(i).ok_or("missing value after --spec")?)?;
            }
            "--drafter" => {
                i += 1;
                drafter_path = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing value after --drafter")?,
                );
            }
            "--q4-dense-quant" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .ok_or("missing value after --q4-dense-quant")?;
                leansonic_core::qwen4_gpu::dense_quant::Q4DenseQuantProfile::parse_spec(
                    if spec.eq_ignore_ascii_case("auto") {
                        "bf16"
                    } else {
                        &spec
                    },
                )?;
                leansonic_core::qwen4_gpu::dense_quant::set_cli_dense_quant_override(Some(spec));
            }
            "--tap-mode" => {
                i += 1;
                tap_mode_opt = Some(
                    args.get(i)
                        .ok_or("missing value after --tap-mode")?
                        .parse()
                        .map_err(|_| "bad --tap-mode")?,
                );
            }
            "--curvek" => {
                use_curvek = true;
            }
            "--fixed-k" => {
                fixed_k = true;
            }
            "--stop-eos" => {
                stop_eos = true;
            }
            "--tree-spec" => {
                tree_spec_opt = Some(true);
            }
            "--tree-spec-legacy" => {
                tree_spec_opt = Some(true);
                tree_spec_legacy = true;
            }
            "--taps-budget" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after --taps-budget")?;
                let b_max = match v.as_str() {
                    "small" => 4usize,
                    "medium" => 6usize,
                    "large" => 16usize,
                    other => other
                        .parse::<usize>()
                        .map_err(|_| "bad --taps-budget (use small|medium|large|4..16)")?,
                };
                tree_spec_opt = Some(true);
                taps_budget_opt = Some(b_max);
            }
            "--no-tree-spec" => {
                tree_spec_opt = Some(false);
            }
            "--tree-tau" => {
                i += 1;
                tree_tau_opt = Some(
                    args.get(i)
                        .ok_or("missing value after --tree-tau")?
                        .parse()
                        .map_err(|_| "bad --tree-tau")?,
                );
            }
            "--pctree" => {
                env::set_var("LEANSONIC_PCTREE", "1");
                tree_spec_opt = Some(true);
            }
            "--pctree-branch-tau-pct" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value after --pctree-branch-tau-pct")?;
                let _: u32 = v
                    .parse()
                    .map_err(|_| "bad --pctree-branch-tau-pct (10..95)")?;
                env::set_var("LEANSONIC_PCTREE_BRANCH_TAU_PCT", v);
            }
            "--pctree-max-depth" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing value after --pctree-max-depth")?;
                let _: u32 = v.parse().map_err(|_| "bad --pctree-max-depth (2..15)")?;
                env::set_var("LEANSONIC_PCTREE_MAX_DEPTH", v);
            }
            "--kv" => {
                i += 1;
                let kv_mode = args.get(i).ok_or("missing value after --kv")?;
                env::set_var("LEANSONIC_KV", kv_mode);
            }
            "--qsa-int-max" => {
                env::set_var("LEANSONIC_QSA_INT_MAX", "1");
            }
            "--certified-rounding" => {
                env::set_var("LEANSONIC_CERTIFIED_ROUNDING", "1");
            }
            "--cert-head-topk" => {
                env::set_var("LEANSONIC_CERT_HEAD_TOPK", "1");
            }
            "--top-k" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --top-k")?;
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            other if other.starts_with("--top-k=") => {
                let raw = &other["--top-k=".len()..];
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            "--no-graph" => {
                use_graph = false;
            }
            "--temp" | "--temperature" => {
                i += 1;
                temp = args
                    .get(i)
                    .ok_or("missing value after --temp")?
                    .parse()
                    .map_err(|_| "bad --temp")?;
            }
            "--top-p" => {
                i += 1;
                top_p = args
                    .get(i)
                    .ok_or("missing value after --top-p")?
                    .parse()
                    .map_err(|_| "bad --top-p")?;
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("missing value after --seed")?
                    .parse()
                    .map_err(|_| "bad --seed")?;
            }
            "--cpu-governor" => {
                env::set_var("LEANSONIC_CPU_GOVERNOR", "1");
            }
            other => return Err(format!("unrecognized `bench` flag `{other}`")),
        }
        i += 1;
    }
    let _ = leansonic_core::certified_head::resolve_sampling_top_k_from_env()?;

    let dir = weights_dir.ok_or("missing --weights <model_dir>")?;
    let dir_path = Path::new(&dir);
    let is_qwen = is_qwen38_weights_dir(dir_path, "");
    let is_qwen4 = is_qwen4_35b_dir(dir_path);
    let is_muse_glimmer = is_muse_glimmer_dir(dir_path);
    let is_nemochonk = is_nemochonk_dir(dir_path);
    if spec_auto && !is_qwen && !is_qwen4 && !is_muse_glimmer {
        return Err("--spec auto is Qwen3.8/Qwen4-only (use --spec <K> for Inkling)".to_string());
    }
    let tspec = tokens_spec.ok_or("missing --tokens <csv|@file|synth:N|chat:@file.txt>")?;
    let prompt_ids = if let Some(chat) = tspec
        .strip_prefix("chat_high:")
        .map(|s| (s, "high"))
        .or_else(|| tspec.strip_prefix("chat:").map(|s| (s, "none")))
    {
        let (chat_body, chat_effort) = chat;
        let text = match chat_body.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?,
            None => chat_body.to_string(),
        };
        if is_nemochonk {
            let tok = TekkenTokenizer::load_from_dir(dir_path)
                .map_err(|e| format!("chat: needs tekken.json in {dir}: {e}"))?;
            tok.encode_chat_prompt(text.trim_end(), chat_effort)
        } else if is_qwen4 {
            let tok_path = if dir_path.join("tokenizer.json").exists() {
                dir_path.join("tokenizer.json")
            } else {
                dir_path.join("tokenizer-compat").join("tokenizer.json")
            };
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("chat: needs tokenizer.json in {dir}: {e}"))?;
            tok.encode_qwen4_chat_prompt(text.trim_end(), chat_effort)
        } else if is_qwen {
            let tok_path = if dir_path.join("tokenizer.json").exists() {
                dir_path.join("tokenizer.json")
            } else {
                dir_path.join("tokenizer-compat").join("tokenizer.json")
            };
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("chat: needs tokenizer.json in {dir}: {e}"))?;
            tok.encode_chat_prompt(text.trim_end(), chat_effort)
        } else {
            let tok = TiktokenBpe::from_model_dir(dir_path)
                .map_err(|e| format!("chat: needs the Inkling tokenizer in {dir}: {e}"))?;
            tok.format_inkling2_chat(text.trim_end(), chat_effort)
        }
    } else {
        parse_bench_tokens(&tspec)?
    };
    let max_ctx = env::var("LEANSONIC_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192)
        .max(prompt_ids.len() + n_gen + 64);

    if is_nemochonk {
        let mut gpu = NemoChonkGpuEngine::load_from_dir(dir_path, max_ctx)?;
        if !use_graph {
            gpu.set_use_graph(false);
        }
        let mut last_out = Vec::new();
        let abba_mode = env::var("LEANSONIC_NC_ABBA").unwrap_or_default();
        if abba_mode == "mtp_probe" {
            // Empirical diagnostic: compare `e_first=false` ([h, e]) vs `e_first=true` ([e, h])
            // AND verify `0-ULP` greedy parity against `B=1` solo!
            gpu.reset()?;
            let first = gpu.prefill_tokens(&prompt_ids)?;
            let mut solo_ids = Vec::with_capacity(n_gen);
            let cancel = std::sync::atomic::AtomicBool::new(false);
            gpu.decode_streaming(first, n_gen, &[], &cancel, |t| solo_ids.push(t))?;
            println!("[nc-mtp-probe] solo_len={}", solo_ids.len());
            for (ef, nh) in [(true, false), (true, true)] {
                gpu.set_mtp_e_first(ef);
                gpu.set_mtp_use_normed_h(nh);
                gpu.reset()?;
                let f = gpu.prefill_tokens_with_mtp(&prompt_ids)?;
                let mut mtp_ids = Vec::with_capacity(n_gen);
                let t1 = Instant::now();
                let (_, _, st) = gpu.decode_mtp_streaming(
                    f,
                    n_gen,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| mtp_ids.push(t),
                )?;
                let dt = t1.elapsed().as_secs_f64();
                let parity = mtp_ids == solo_ids;
                let tps = (mtp_ids.len().saturating_sub(1) as f64) / dt.max(1e-6);
                println!(
                    "[nc-mtp-probe] e_first={ef} normed_h={nh} tps={tps:.1} tok/s accept={:.1}% ({}/{}) depth_acc={:?} avg_tok/step={:.2} draft={:.1}ms verify={:.1}ms commit={:.1}ms swaps={} replays={} parity={parity}",
                    st.accept_rate_pct(),
                    st.total_accepted,
                    st.total_drafted,
                    st.depth_accepts,
                    st.avg_tokens_per_step(),
                    st.draft_ms,
                    st.verify_ms,
                    st.commit_ms,
                    st.swap_commits,
                    st.replay_commits,
                );
            }
            return Ok(());
        }
        if abba_mode == "rollback" {
            // Interleaved A-B-B-A (`N = repeat`) comparing NaiveSnapshot (A) vs DualSlotReplay (B)
            // + ReadOnlyReplay verification, with bit-exact solo greedy parity check!
            let cancel = std::sync::atomic::AtomicBool::new(false);
            gpu.reset()?;
            let f_ref = gpu.prefill_tokens(&prompt_ids)?;
            let mut solo_ids = Vec::with_capacity(n_gen);
            let t_solo = Instant::now();
            gpu.decode_streaming(f_ref, n_gen, &[], &cancel, |t| solo_ids.push(t))?;
            let solo_tps = (solo_ids.len().saturating_sub(1) as f64)
                / t_solo.elapsed().as_secs_f64().max(1e-6);
            println!(
                "[nc-abba-rollback] solo_ref={solo_tps:.1} tok/s (n={})",
                solo_ids.len()
            );

            // Warmup both arms once
            for m in [
                NcRollbackMode::NaiveSnapshot,
                NcRollbackMode::DualSlotReplay,
            ] {
                gpu.reset()?;
                let f = gpu.prefill_tokens_with_mtp(&prompt_ids)?;
                let mut w = Vec::new();
                let _ = gpu.decode_mtp_streaming(f, n_gen, &[], m, &cancel, |t| w.push(t))?;
                if w != solo_ids {
                    return Err(format!("0-ULP mismatch during warmup mode={m:?}"));
                }
            }
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            for pair in 0..repeat.max(3) {
                let order = if pair % 2 == 0 {
                    [
                        NcRollbackMode::NaiveSnapshot,
                        NcRollbackMode::DualSlotReplay,
                        NcRollbackMode::DualSlotReplay,
                        NcRollbackMode::NaiveSnapshot,
                    ]
                } else {
                    [
                        NcRollbackMode::DualSlotReplay,
                        NcRollbackMode::NaiveSnapshot,
                        NcRollbackMode::NaiveSnapshot,
                        NcRollbackMode::DualSlotReplay,
                    ]
                };
                for m in order {
                    gpu.reset()?;
                    let f = gpu.prefill_tokens_with_mtp(&prompt_ids)?;
                    let mut out = Vec::with_capacity(n_gen);
                    let t1 = Instant::now();
                    let (_, _, st) =
                        gpu.decode_mtp_streaming(f, n_gen, &[], m, &cancel, |t| out.push(t))?;
                    let dt = t1.elapsed().as_secs_f64();
                    let tps = (out.len().saturating_sub(1) as f64) / dt.max(1e-6);
                    if out != solo_ids {
                        return Err(format!("0-ULP parity failure in ABBA mode={m:?}"));
                    }
                    if m == NcRollbackMode::NaiveSnapshot {
                        a_tps.push(tps);
                    } else {
                        b_tps.push(tps);
                    }
                    println!(
                        "[nc-abba-rollback] pair={pair} arm={m:?} tps={tps:.2} tok/s accept={:.1}% depth_acc={:?} avg_step={:.2} draft={:.1}ms verify={:.1}ms commit={:.1}ms swaps={} replays={} parity=true",
                        st.accept_rate_pct(),
                        st.depth_accepts,
                        st.avg_tokens_per_step(),
                        st.draft_ms,
                        st.verify_ms,
                        st.commit_ms,
                        st.swap_commits,
                        st.replay_commits,
                    );
                }
            }
            let mean_a = a_tps.iter().sum::<f64>() / (a_tps.len() as f64);
            let mean_b = b_tps.iter().sum::<f64>() / (b_tps.len() as f64);
            let delta = (mean_b - mean_a) * 100.0 / mean_a.max(1e-6);
            println!(
                "[nc-abba-rollback] SUMMARY solo={solo_tps:.2} A(Naive)={mean_a:.2} B(DualSlot)={mean_b:.2} tok/s (B vs A: {delta:+.2}%, B vs solo: {:.2}x, 0-ULP=PASS)",
                mean_b / solo_tps.max(1e-6),
            );
            return Ok(());
        }
        if abba_mode == "offload" {
            // Interleaved A-B-B-A comparing SerialPostMixer (A) vs ExactRouterLookahead (B) on offloaded GPU!
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let use_mtp_offload = spec_opt.unwrap_or(0) > 0
                || matches!(
                    env::var("LEANSONIC_NC_MTP").as_deref(),
                    Ok("1") | Ok("true")
                );
            // Warmup once so Clock-LFU cache starts in steady state for both arms
            gpu.set_offload_schedule(NcOffloadSchedule::ExactRouterLookahead);
            gpu.reset()?;
            let fw = gpu.prefill_tokens(&prompt_ids)?;
            let mut warm_ids = Vec::with_capacity(n_gen);
            if use_mtp_offload {
                gpu.decode_mtp_streaming(
                    fw,
                    n_gen,
                    &[],
                    NcRollbackMode::from_env(),
                    &cancel,
                    |t| warm_ids.push(t),
                )?;
            } else {
                gpu.decode_streaming(fw, n_gen, &[], &cancel, |t| warm_ids.push(t))?;
            }
            let ref_ids = warm_ids;

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            for pair in 0..repeat.max(3) {
                let order = if pair % 2 == 0 {
                    [
                        NcOffloadSchedule::SerialPostMixer,
                        NcOffloadSchedule::ExactRouterLookahead,
                        NcOffloadSchedule::ExactRouterLookahead,
                        NcOffloadSchedule::SerialPostMixer,
                    ]
                } else {
                    [
                        NcOffloadSchedule::ExactRouterLookahead,
                        NcOffloadSchedule::SerialPostMixer,
                        NcOffloadSchedule::SerialPostMixer,
                        NcOffloadSchedule::ExactRouterLookahead,
                    ]
                };
                for sched in order {
                    gpu.set_offload_schedule(sched);
                    gpu.reset_offload_telemetry();
                    gpu.reset()?;
                    let t0 = Instant::now();
                    let f = gpu.prefill_tokens(&prompt_ids)?;
                    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    gpu.reset_offload_telemetry();
                    let mut out = Vec::with_capacity(n_gen);
                    let t1 = Instant::now();
                    if use_mtp_offload {
                        gpu.decode_mtp_streaming(
                            f,
                            n_gen,
                            &[],
                            NcRollbackMode::from_env(),
                            &cancel,
                            |t| out.push(t),
                        )?;
                    } else {
                        gpu.decode_streaming(f, n_gen, &[], &cancel, |t| out.push(t))?;
                    }
                    let dt = t1.elapsed().as_secs_f64();
                    let tps = (out.len().saturating_sub(1) as f64) / dt.max(1e-6);
                    let parity = ref_ids == out;
                    if !parity {
                        return Err(format!("0-ULP mismatch in offload ABBA sched={sched:?}"));
                    }
                    if sched == NcOffloadSchedule::SerialPostMixer {
                        a_tps.push(tps);
                    } else {
                        b_tps.push(tps);
                    }
                    let tel = gpu.offload_telemetry().unwrap_or_default();
                    let h2d_gbps = (tel.h2d_bytes as f64) / (dt.max(1e-6) * 1e9);
                    println!(
                        "[nc-abba-offload] pair={pair} mtp={use_mtp_offload} sched={sched:?} pf={pf_ms:.1}ms decode={tps:.2} tok/s hit={:.1}% h2d={:.2}GB ({h2d_gbps:.2} GB/s) parity={parity}",
                        tel.hit_rate_pct(),
                        tel.h2d_bytes as f64 / 1e9,
                    );
                }
            }
            let mean_a = a_tps.iter().sum::<f64>() / (a_tps.len() as f64);
            let mean_b = b_tps.iter().sum::<f64>() / (b_tps.len() as f64);
            let delta = (mean_b - mean_a) * 100.0 / mean_a.max(1e-6);
            println!(
                "[nc-abba-offload] SUMMARY mtp={use_mtp_offload} slots={}/512 A(Serial)={mean_a:.2} B(Lookahead)={mean_b:.2} tok/s (B vs A: {delta:+.2}%, 0-ULP=PASS)",
                gpu.cache_slots_per_layer(),
            );
            println!("out_ids={:?}", ref_ids);
            return Ok(());
        }

        let use_nc_mtp = spec_opt.unwrap_or(0) > 0
            || matches!(
                env::var("LEANSONIC_NC_MTP").as_deref(),
                Ok("1") | Ok("true")
            );
        let rb_mode = NcRollbackMode::from_env();
        for r in 0..repeat {
            gpu.reset()?;
            gpu.reset_offload_telemetry();
            let t0 = Instant::now();
            let first = if use_nc_mtp && gpu.has_native_mtp() {
                gpu.prefill_tokens_with_mtp(&prompt_ids)?
            } else {
                gpu.prefill_tokens(&prompt_ids)?
            };
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            gpu.reset_offload_telemetry();
            let mut gen = Vec::with_capacity(n_gen);
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let t1 = Instant::now();
            let mtp_stats = if use_nc_mtp && gpu.has_native_mtp() {
                let (_, _, st) =
                    gpu.decode_mtp_streaming(first, n_gen, &[], rb_mode, &cancel, |tok_id| {
                        gen.push(tok_id);
                    })?;
                Some(st)
            } else {
                gpu.decode_streaming(first, n_gen, &[], &cancel, |tok_id| {
                    gen.push(tok_id);
                })?;
                None
            };
            let decode_s = t1.elapsed().as_secs_f64();
            let decode_toks = gen.len().saturating_sub(1);
            let decode_tps = if decode_s > 0.0 && decode_toks > 0 {
                decode_toks as f64 / decode_s
            } else {
                0.0
            };
            let extra = if let Some(st) = mtp_stats {
                format!(
                    " mtp_accept={:.1}% avg_step={:.2} swaps={} replays={}",
                    st.accept_rate_pct(),
                    st.avg_tokens_per_step(),
                    st.swap_commits,
                    st.replay_commits
                )
            } else if let Some(tel) = gpu.offload_telemetry() {
                format!(" cache_hit={:.1}%", tel.hit_rate_pct())
            } else {
                String::new()
            };
            println!(
                "[nemochonk] rep={}/{} prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.3}s, {:.2} ms/tok){extra}",
                r + 1,
                repeat,
                prefill_ms,
                (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-6),
                decode_tps,
                decode_toks,
                decode_s,
                (decode_s * 1000.0) / (decode_toks.max(1) as f64),
            );
            last_out = gen;
        }
        println!("out_ids={:?}", last_out);
        return Ok(());
    }

    if is_muse_glimmer {
        let mut gpu = MuseGlimmerGpuEngine::load_from_dir(dir_path, max_ctx)?;
        if !use_graph {
            gpu.set_use_graph(false);
        }
        let mg_conc: usize = env::var("LEANSONIC_MG_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .clamp(1, 16);
        if mg_conc > 1 {
            gpu.init_slots(mg_conc)?;
            for r in 0..repeat {
                for s in 0..mg_conc {
                    gpu.reset_slot(s);
                }
                let t0 = Instant::now();
                let mut cur_toks = Vec::with_capacity(mg_conc);
                for s in 0..mg_conc {
                    cur_toks.push(gpu.prefill_slot(s, &prompt_ids)?);
                }
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let slots: Vec<usize> = (0..mg_conc).collect();
                let mut per_slot: Vec<Vec<u32>> = cur_toks.iter().map(|&t| vec![t]).collect();
                let t1 = Instant::now();
                for _ in 1..n_gen {
                    let next = gpu.decode_batch_slots(&slots, &cur_toks)?;
                    for (i, &tok) in next.iter().enumerate() {
                        per_slot[i].push(tok);
                    }
                    cur_toks = next;
                }
                let decode_s = t1.elapsed().as_secs_f64();
                let total_toks = mg_conc * n_gen.saturating_sub(1);
                let agg_tps = if decode_s > 0.0 {
                    total_toks as f64 / decode_s
                } else {
                    0.0
                };
                let all_equal = per_slot.windows(2).all(|w| w[0] == w[1]);
                println!(
                    "[muse-glimmer C={mg_conc}] rep={}/{} prefill_all={:.2}ms decode_agg={:.1} tok/s ({:.1} tok/s/user, {:.2} ms/step, {} toks in {:.3}s, slot_parity={})",
                    r + 1,
                    repeat,
                    prefill_ms,
                    agg_tps,
                    agg_tps / (mg_conc as f64),
                    (decode_s * 1000.0) / (n_gen.saturating_sub(1).max(1) as f64),
                    total_toks,
                    decode_s,
                    all_equal
                );
                if r + 1 == repeat {
                    println!("slot0_ids={:?}", per_slot[0]);
                }
            }
            return Ok(());
        }
        let use_df2 = if spec_opt.unwrap_or(0) > 0 || spec_auto {
            gpu.load_dflash2_from_dir(dir_path)?
        } else {
            false
        };
        let mut last_out = Vec::new();
        for r in 0..repeat {
            gpu.reset();
            let t0 = Instant::now();
            let first = gpu.prefill_tokens(&prompt_ids)?;
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let (gen, acc, cyc) = if use_df2 {
                gpu.decode_dflash2_n(first, n_gen)?
            } else {
                (gpu.decode_greedy_n(first, n_gen)?, 0, 0)
            };
            let decode_s = t1.elapsed().as_secs_f64();
            let decode_toks = gen.len().saturating_sub(1);
            let decode_tps = if decode_s > 0.0 && decode_toks > 0 {
                decode_toks as f64 / decode_s
            } else {
                0.0
            };
            if use_df2 && cyc > 0 {
                println!(
                    "[muse-glimmer+df2] rep={}/{} prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.3}s, cycles={}, avg_step={:.2} tok/cyc, acc_drafts={})",
                    r + 1,
                    repeat,
                    prefill_ms,
                    (prompt_ids.len() as f64) / (prefill_ms / 1000.0),
                    decode_tps,
                    decode_toks,
                    decode_s,
                    cyc,
                    (decode_toks as f64) / (cyc as f64),
                    acc,
                );
            } else {
                println!(
                    "[muse-glimmer] rep={}/{} prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.3}s)",
                    r + 1,
                    repeat,
                    prefill_ms,
                    (prompt_ids.len() as f64) / (prefill_ms / 1000.0),
                    decode_tps,
                    decode_toks,
                    decode_s,
                );
            }
            last_out = gen;
        }
        println!("generated_ids={:?}", last_out);
        return Ok(());
    }

    if is_qwen4 {
        let mut gpu = Qwen4GpuEngine::load_from_dir(dir_path, max_ctx)?;
        if !use_graph {
            gpu.set_use_graph(false);
        }
        gpu.set_sampling(temp, top_p, seed);
        let spec_k = if gpu.loop_active() {
            0usize
        } else if spec_auto {
            15usize
        } else {
            spec_opt
                .or_else(|| {
                    env::var("LEANSONIC_SPEC_K")
                        .ok()
                        .and_then(|s| s.parse().ok())
                })
                .unwrap_or(if drafter_path.is_some() { 7 } else { 0 })
                .min(15)
        };
        if spec_k > 0 {
            let force_mtp = drafter_path
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("mtp") || s.eq_ignore_ascii_case("none"));
            let loaded_df2 = if force_mtp {
                false
            } else {
                gpu.load_dflash2(drafter_path.as_deref().map(Path::new))?
            };
            gpu.set_dflash2_curvek(use_curvek || spec_auto, fixed_k);
            if let Some(tm) = tap_mode_opt {
                if tm >= 0 {
                    gpu.set_dflash2_tap_mode(tm);
                }
            }
            if !loaded_df2 {
                let _ = gpu.load_mtp()?;
            } else {
                // Issue #767: Auto-enable rollback-free WeaverTree on `--spec auto` (gated by
                // `!(df2_wins >= 4 && df2_ema >= 3.10)` inside `qwen4_mtp.rs` so high-EMA
                // structured spans have `0.0%` tree overhead). Load optional 1-layer MTP only when
                // `>= 2.5 GiB` VRAM is free; 16 GB cards still get zero-VRAM `alt_step0` rescues.
                let want_tree = tree_spec_opt.unwrap_or(spec_auto);
                let vram_ok = gpu.spilled_layers == 0
                    && gpu
                        .ctx
                        .mem_info()
                        .is_ok_and(|(free, _)| free >= 2_500_000_000);
                if want_tree && vram_ok {
                    let _ = gpu.load_mtp();
                }
                gpu.tree_spec_enabled = want_tree;
                gpu.weaver_tree_enabled = !tree_spec_legacy;
                gpu.taps_budget_max = taps_budget_opt;
                gpu.tree_spec_tau = tree_tau_opt;
            }
        }
        let sweep_modes: Vec<Option<i32>> = if tap_mode_opt == Some(-1) {
            (0..3)
                .flat_map(|s| (0..8).map(move |r| Some(s * 10 + r)))
                .collect()
        } else {
            vec![None]
        };
        for tm_sweep in sweep_modes {
            if let Some(tm) = tm_sweep {
                gpu.set_dflash2_tap_mode(tm);
            }
            for run_idx in 0..repeat {
                gpu.reset()?;
                let t_pf = Instant::now();
                let mut next = gpu.forward_prefill(&prompt_ids, true)?;
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                let pf_logits_sha = {
                    let pf_l = gpu.read_logits()?;
                    let mut b = Vec::with_capacity(pf_l.len() * 4);
                    for &v in &pf_l {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    leansonic_core::sha256::sha256_hex(&b)
                };
                println!(
                    "[run {run_idx}] prefill {} tokens: {:.2} ms, {:.1} tok/s | prefill_logits_sha256={pf_logits_sha}",
                    prompt_ids.len(),
                    pf_ms,
                    (prompt_ids.len() as f64) * 1000.0 / pf_ms.max(1e-6)
                );
                let t_dec = Instant::now();
                let mut gen_ids = Vec::with_capacity(n_gen);
                let mut history = prompt_ids.clone();
                let mut spec_windows = 0usize;
                let mut spec_drafted = 0usize;
                let mut spec_accepted = 0usize;
                let mut suf_windows = 0usize;
                while gen_ids.len() < n_gen {
                    gen_ids.push(next);
                    if gen_ids.len() >= n_gen
                        || (stop_eos && is_qwen4 && (next == 248_044 || next == 248_046))
                    {
                        break;
                    }
                    if spec_k > 0 {
                        let rem = n_gen - gen_ids.len();
                        let burst_max = if gpu.has_dflash2()
                            && std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref() != Some("0")
                        {
                            spec_k.max(15)
                        } else {
                            spec_k
                        };
                        let (emitted, drafted, accepted, used_suf) = gpu.spec_decode_step(
                            &history,
                            next,
                            burst_max.min(rem.saturating_sub(1)),
                        )?;
                        spec_windows += 1;
                        spec_drafted += drafted;
                        spec_accepted += accepted;
                        if used_suf {
                            suf_windows += 1;
                        }
                        history.push(next);
                        let mut hit_eos = false;
                        for (ei, &etok) in emitted.iter().enumerate() {
                            if stop_eos && is_qwen4 && (etok == 248_044 || etok == 248_046) {
                                gen_ids.push(etok);
                                history.push(etok);
                                next = etok;
                                hit_eos = true;
                                break;
                            }
                            if ei + 1 < emitted.len() {
                                gen_ids.push(etok);
                                history.push(etok);
                                if gen_ids.len() >= n_gen {
                                    next = etok;
                                    break;
                                }
                            } else {
                                next = etok;
                            }
                        }
                        if hit_eos {
                            break;
                        }
                    } else {
                        history.push(next);
                        next = gpu.forward_token(next, true)?;
                    }
                }
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let logits = gpu.read_logits()?;
                let sum: f64 = logits.iter().map(|&v| v as f64).sum();
                let mut top: Vec<(usize, f32)> =
                    logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                println!(
                "tok {:>6} -> {}:{:.3} {}:{:.3} {}:{:.3} {}:{:.3} {}:{:.3} (first [{:.4} {:.4} {:.4}] sum {:.4})",
                gpu.pos,
                top[0].0, top[0].1, top[1].0, top[1].1, top[2].0, top[2].1,
                top[3].0, top[3].1, top[4].0, top[4].1,
                logits[0], logits[1], logits[2], sum
            );
                if spec_k > 0 && spec_windows > 0 {
                    let acc_pct = 100.0 * (spec_accepted as f64) / (spec_drafted.max(1) as f64);
                    let tok_per_win =
                        ((gen_ids.len().saturating_sub(1)) as f64) / (spec_windows as f64);
                    let ms_per_win = dec_ms / (spec_windows as f64);
                    let mode_tag = if gpu.has_dflash2() {
                        if let Some(tm) = tm_sweep {
                            format!("DFlash2[tm={tm:02}]")
                        } else if gpu.tree_spec_enabled {
                            "MTP+DFlash2-Tree".to_string()
                        } else {
                            "DFlash2".to_string()
                        }
                    } else {
                        "MTP".to_string()
                    };
                    let ck_info = gpu
                        .dflash2_curvek_summary()
                        .map(|s| format!(" curvek=[{s}]"))
                        .unwrap_or_default();
                    let tree_info = if gpu.tree_spec_enabled && gpu.has_dflash2() {
                        let fire_pct = 100.0 * (gpu.mtp_tree_fires as f64) / (spec_windows as f64);
                        let rescue_pct =
                            100.0 * (gpu.mtp_tree_rescues as f64) / (spec_windows as f64);
                        let rescue_of_fire = if gpu.mtp_tree_fires > 0 {
                            100.0 * (gpu.mtp_tree_rescues as f64) / (gpu.mtp_tree_fires as f64)
                        } else {
                            0.0
                        };
                        let rb_str = if gpu.weaver_rb_total > 0 {
                            format!(
                                " rb_free={}/{}",
                                gpu.weaver_rb_free_hits, gpu.weaver_rb_total
                            )
                        } else {
                            String::new()
                        };
                        format!(
                            " tree_fires={}/{} ({fire_pct:.1}%) tree_rescues={} ({rescue_pct:.1}% win, {rescue_of_fire:.1}% of fires){rb_str}",
                            gpu.mtp_tree_fires, spec_windows, gpu.mtp_tree_rescues
                        )
                    } else {
                        String::new()
                    };
                    println!(
                    "[run {run_idx}] generated {} tokens ({mode_tag} spec={}): {:.2} ms ({:.2} ms/tok, {:.1} tok/s) | windows={spec_windows} ({ms_per_win:.2} ms/win, {tok_per_win:.2} tok/win) accepted={spec_accepted}/{spec_drafted} ({acc_pct:.1}%) suffix_win={suf_windows}{ck_info}{tree_info}",
                    gen_ids.len(),
                    if spec_auto { "auto".to_string() } else { spec_k.to_string() },
                    dec_ms,
                    dec_ms / (gen_ids.len().max(1) as f64),
                    (gen_ids.len() as f64) * 1000.0 / dec_ms.max(1e-6)
                );
                } else {
                    println!(
                        "[run {run_idx}] generated {} tokens: {:.2} ms ({:.2} ms/tok, {:.1} tok/s)",
                        gen_ids.len(),
                        dec_ms,
                        dec_ms / (gen_ids.len().max(1) as f64),
                        (gen_ids.len() as f64) * 1000.0 / dec_ms.max(1e-6)
                    );
                }
                if let Some(bs) = gpu.bevy_stats() {
                    let tot = (bs.cache_hits + bs.cache_misses).max(1) as f64;
                    println!(
                        "[run {run_idx}] bevy: calls={} hits={} misses={} hit={:.1}% waves={}/{} h2d={:.1}MiB sched={:.2}ms",
                        bs.layer_calls,
                        bs.cache_hits,
                        bs.cache_misses,
                        100.0 * (bs.cache_hits as f64) / tot,
                        bs.ready_waves,
                        bs.total_waves,
                        (bs.h2d_bytes as f64) / (1024.0 * 1024.0),
                        (bs.sched_ns as f64) / 1e6
                    );
                }
                if tm_sweep.is_none() {
                    let final_logits_sha = {
                        let mut b = Vec::with_capacity(logits.len() * 4);
                        for &v in &logits {
                            b.extend_from_slice(&v.to_le_bytes());
                        }
                        leansonic_core::sha256::sha256_hex(&b)
                    };
                    let tokens_sha = {
                        let mut b = Vec::with_capacity(gen_ids.len() * 4);
                        for &id in &gen_ids {
                            b.extend_from_slice(&id.to_le_bytes());
                        }
                        leansonic_core::sha256::sha256_hex(&b)
                    };
                    println!(
                        "[run {run_idx}] sha256: tokens_sha256={tokens_sha} final_logits_sha256={final_logits_sha}"
                    );
                    println!(
                        "{}",
                        gen_ids
                            .iter()
                            .map(|id| id.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                }
            }
        }
        return Ok(());
    }

    if is_qwen {
        let max_ctx = env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096)
            .max(prompt_ids.len() + n_gen + 64);
        let mut spec_k = spec_opt
            .or_else(|| {
                env::var("LEANSONIC_SPEC_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(0)
            .min(8);
        let want_dmtp = drafter_path
            .as_deref()
            .map(Path::new)
            .filter(|p| Qwen38DmtpDrafter::is_dmtp_dir(p));
        if want_dmtp.is_some() && spec_k == 0 {
            spec_k = 7;
        }
        let mut gpu = Qwen38GpuEngine::load_from_dir_for_spec(
            dir_path,
            max_ctx,
            use_graph,
            spec_k > 0 || want_dmtp.is_some(),
        )?;
        let mut mtp_opt = if spec_k > 0
            && gpu.supports_batched_verify()
            && Qwen38MtpDrafter::has_mtp_weights(&gpu)
        {
            Some(Qwen38MtpDrafter::load_for_engine(&gpu)?)
        } else {
            None
        };
        let mut dmtp_opt = if let (Some(dp), true) = (want_dmtp, mtp_opt.is_some()) {
            Some(Qwen38DmtpDrafter::load(gpu.cuda_ctx(), dp, gpu.pdl)?)
        } else {
            None
        };
        let refs = Qwen38MtpDrafter::target_q4_refs(&gpu);
        for run_idx in 0..repeat {
            gpu.reset()?;
            if let Some(mtp) = mtp_opt.as_mut() {
                mtp.reset();
            }
            if let Some(dmtp) = dmtp_opt.as_mut() {
                dmtp.reset();
            }
            let (next, first_draft, prefill_ms) =
                if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
                    let r = q38_dmtp_spec_prefill_prompt(
                        &mut gpu,
                        mtp,
                        dmtp,
                        refs,
                        &prompt_ids,
                        n_gen > 0,
                    )?;
                    let _ = q38_spec_reserve_verify(&mut gpu, 8, false)?;
                    r
                } else if let Some(mtp) = mtp_opt.as_mut() {
                    let r = q38_spec_prefill_prompt(&mut gpu, mtp, refs, &prompt_ids, n_gen > 0)?;
                    // Verify checkpoints after the prompt; `auto` drafts as deep as they fit (#306).
                    let k_vram = q38_spec_reserve_verify(&mut gpu, spec_k, spec_auto)?;
                    if spec_auto {
                        spec_k = k_vram;
                    }
                    r
                } else {
                    let (n0, p_ms) = gpu.prefill_tokens(&prompt_ids)?;
                    (n0, 0, p_ms)
                };
            let prefill_tok_s = (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-9);
            let logits = gpu.read_last_logits()?;
            let mut top_idx: Vec<usize> = (0..logits.len()).collect();
            top_idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top5: Vec<String> = top_idx[..5]
                .iter()
                .map(|&idx| format!("{idx}:{:.3}", logits[idx]))
                .collect();
            let sum_logits: f32 = logits.iter().sum();

            println!(
                "[run {run_idx}] prefill {} tokens: {:.2} ms, {:.1} tok/s",
                prompt_ids.len(),
                prefill_ms,
                prefill_tok_s
            );
            println!(
                "tok {:>6} -> {} (first [{:.4} {:.4} {:.4}] sum {:.4})",
                prompt_ids.last().unwrap(),
                top5.join(" "),
                logits[0],
                logits[1],
                logits[2],
                sum_logits
            );

            if let Ok(dump_path) = env::var("LEANSONIC_EVAL_DUMP") {
                let forced: Vec<u32> = env::var("LEANSONIC_EVAL_FORCE")
                    .unwrap_or_default()
                    .split(',')
                    .filter_map(|t| t.trim().parse().ok())
                    .collect();
                let mut f = std::fs::File::create(&dump_path).map_err(|e| e.to_string())?;
                let write_logits = |f: &mut std::fs::File, l: &[f32]| -> Result<(), String> {
                    let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
                    f.write_all(&bytes).map_err(|e| e.to_string())
                };
                write_logits(&mut f, &logits)?;
                for &t in &forced {
                    let _ = gpu.forward_greedy_token(t)?;
                    write_logits(&mut f, &gpu.read_last_logits()?)?;
                }
                println!(
                    "[eval] dumped {} logit rows to {dump_path}",
                    1 + forced.len()
                );
                return Ok(());
            }

            if let Some(at) = env::var("LEANSONIC_BENCH_DECODE_AT")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
            {
                gpu.bench_jump_position(at)?;
                println!(
                    "[bench] decode position moved to {at} (KV rows not prefilled; timing only)"
                );
            }

            if n_gen > 0 {
                let t_dec = Instant::now();
                let mut spec_stats = Q38SpecStats::default();
                let out_ids = if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut())
                {
                    q38_dmtp_spec_decode_tokens(
                        &mut gpu,
                        mtp,
                        dmtp,
                        refs,
                        &prompt_ids,
                        next,
                        first_draft,
                        n_gen,
                        &[],
                        &mut spec_stats,
                        |_| {},
                    )?
                } else if let Some(mtp) = mtp_opt.as_mut() {
                    if spec_auto {
                        q38_spec_decode_tokens_auto(
                            &mut gpu,
                            mtp,
                            refs,
                            &prompt_ids,
                            next,
                            first_draft,
                            n_gen,
                            spec_k,
                            &[],
                            &mut spec_stats,
                            |_| {},
                        )?
                    } else {
                        q38_spec_decode_tokens(
                            &mut gpu,
                            mtp,
                            refs,
                            next,
                            first_draft,
                            n_gen,
                            spec_k,
                            &[],
                            &mut spec_stats,
                            |_| {},
                        )?
                    }
                } else {
                    gpu.generate_greedy_tokens(next, n_gen, &[], |_| {})?
                };
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let dec_tok_s = (out_ids.len() as f64) / (dec_ms / 1000.0).max(1e-9);
                if spec_stats.cycles > 0 {
                    let acc_pct =
                        100.0 * (spec_stats.accepted as f64) / (spec_stats.drafted.max(1) as f64);
                    let tok_per_win = (out_ids.len() as f64) / (spec_stats.cycles as f64);
                    let spec_label = if spec_auto {
                        "auto".to_string()
                    } else {
                        spec_k.to_string()
                    };
                    let suffix_note = if spec_auto {
                        format!(
                            " | suffix cycles={} accepted={}/{}",
                            spec_stats.suffix_cycles,
                            spec_stats.suffix_accepted,
                            spec_stats.suffix_drafted
                        )
                    } else {
                        String::new()
                    };
                    let verify_note = format!(" | verify B:n@ms {}", spec_stats.verify_summary());
                    let mode_tag = if dmtp_opt.is_some() {
                        "DMTP".to_string()
                    } else {
                        format!("MTP spec={spec_label}")
                    };
                    let dmtp_note = if let Some(dmtp) = dmtp_opt.as_ref() {
                        format!(
                            " | dmtp_cycles={} mtp_only={} dmtp_ms={:.2}",
                            dmtp.policy.dmtp_cycles,
                            dmtp.policy.mtp_only_cycles,
                            dmtp.policy.dmtp_overhead_ms
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "[run {run_idx}] generated {} tokens ({mode_tag}): {:.2} ms ({:.2} ms/tok, {:.1} tok/s) | steps={} accepted={}/{} ({acc_pct:.1}%, {tok_per_win:.2} tok/win, hist={:?}){suffix_note}{dmtp_note}{verify_note}",
                        out_ids.len(),
                        dec_ms,
                        dec_ms / (out_ids.len().max(1) as f64),
                        dec_tok_s,
                        spec_stats.cycles,
                        spec_stats.accepted,
                        spec_stats.drafted,
                        spec_stats.accept_hist
                    );
                } else {
                    println!(
                        "[run {run_idx}] generated {} tokens: {:.2} ms ({:.2} ms/tok, {:.1} tok/s)",
                        out_ids.len(),
                        dec_ms,
                        dec_ms / (out_ids.len().max(1) as f64),
                        dec_tok_s
                    );
                }
                let final_logits_sha = {
                    let fl = gpu.read_last_logits()?;
                    let mut b = Vec::with_capacity(fl.len() * 4);
                    for &v in &fl {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    leansonic_core::sha256::sha256_hex(&b)
                };
                let pf_logits_sha = {
                    let mut b = Vec::with_capacity(logits.len() * 4);
                    for &v in &logits {
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    leansonic_core::sha256::sha256_hex(&b)
                };
                let tokens_sha = {
                    let mut b = Vec::with_capacity(out_ids.len() * 4);
                    for &id in &out_ids {
                        b.extend_from_slice(&id.to_le_bytes());
                    }
                    leansonic_core::sha256::sha256_hex(&b)
                };
                println!(
                    "[run {run_idx}] sha256: prefill_logits_sha256={pf_logits_sha} tokens_sha256={tokens_sha} final_logits_sha256={final_logits_sha}"
                );
                let csv: Vec<String> = out_ids.iter().map(u32::to_string).collect();
                println!("{}", csv.join(","));
            }
        }
        return Ok(());
    }

    let default_spec = if Path::new(&dir).join("mtp.safetensors").exists() {
        7
    } else {
        0
    };
    let spec_k = spec_opt
        .or_else(|| {
            env::var("LEANSONIC_SPEC_K")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(default_spec);

    let mut gpu =
        Inkling2GpuEngine::load_for_prompt(dir, max_ctx, use_graph, spec_k, prompt_ids.len())?;
    maybe_attach_memt_from_env(&mut gpu)?;

    for run_idx in 0..repeat {
        gpu.reset()?;
        let (next, prefill_ms) = gpu.prefill_tokens(&prompt_ids)?;
        let prefill_tok_s = (prompt_ids.len() as f64) / (prefill_ms / 1000.0).max(1e-9);
        let logits = gpu.read_last_logits()?;
        let mut top_idx: Vec<usize> = (0..logits.len()).collect();
        top_idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let top5: Vec<String> = top_idx[..5]
            .iter()
            .map(|&idx| format!("{idx}:{:.3}", logits[idx]))
            .collect();
        let sum_logits: f32 = logits.iter().sum();

        println!(
            "[run {run_idx}] prefill {} tokens: {:.2} ms, {:.1} tok/s",
            prompt_ids.len(),
            prefill_ms,
            prefill_tok_s
        );
        println!(
            "tok {:>6} -> {} (first [{:.4} {:.4} {:.4}] sum {:.4})",
            prompt_ids.last().unwrap(),
            top5.join(" "),
            logits[0],
            logits[1],
            logits[2],
            sum_logits
        );

        // Teacher-forced logits dump (`LEANSONIC_EVAL_DUMP=<file>`, `LEANSONIC_EVAL_FORCE=<csv>`):
        if let Ok(dump_path) = env::var("LEANSONIC_EVAL_DUMP") {
            let forced: Vec<u32> = env::var("LEANSONIC_EVAL_FORCE")
                .unwrap_or_default()
                .split(',')
                .filter_map(|t| t.trim().parse().ok())
                .collect();
            let mut f = std::fs::File::create(&dump_path).map_err(|e| e.to_string())?;
            let write_logits = |f: &mut std::fs::File, l: &[f32]| -> Result<(), String> {
                let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
                f.write_all(&bytes).map_err(|e| e.to_string())
            };
            write_logits(&mut f, &logits)?;
            for &t in &forced {
                let _ = gpu.forward_greedy_token(t)?;
                write_logits(&mut f, &gpu.read_last_logits()?)?;
            }
            println!(
                "[eval] dumped {} logit rows to {dump_path}",
                1 + forced.len()
            );
            return Ok(());
        }

        // Benchmark-only (`LEANSONIC_BENCH_DECODE_AT=<pos>`): time decode at a long context
        // without prefilling it. The generated tokens are not meaningful; only the timing is.
        if let Some(at) = env::var("LEANSONIC_BENCH_DECODE_AT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            gpu.bench_jump_position(at)?;
            println!("[bench] decode position moved to {at} (KV rows not prefilled; timing only)");
        }

        if n_gen > 0 {
            let t_dec = Instant::now();
            let (out_ids, _) =
                gpu.generate_greedy_tokens(next, n_gen, None, &prompt_ids, |_| {})?;
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let dec_tok_s = (n_gen as f64) / (dec_ms / 1000.0).max(1e-9);
            if gpu.spec_verify_steps > 0 {
                let acc_pct = 100.0 * (gpu.spec_accepted_total as f64)
                    / (gpu.spec_drafted_total.max(1) as f64);
                let mean_step = (gpu.spec_accepted_total + gpu.spec_verify_steps) as f64
                    / (gpu.spec_verify_steps as f64);
                println!(
                    "[run {run_idx}] generated {n_gen} tokens: {:.2} ms ({:.2} ms/tok, {:.1} tok/s) [spec acc={}/{} ({:.1}%), {:.2} tok/step]",
                    dec_ms,
                    dec_ms / (n_gen as f64),
                    dec_tok_s,
                    gpu.spec_accepted_total,
                    gpu.spec_drafted_total,
                    acc_pct,
                    mean_step
                );
                if gpu.spec_copy_rounds > 0 {
                    println!(
                        "[run {run_idx}] context-copy rounds: {}/{}",
                        gpu.spec_copy_rounds, gpu.spec_verify_steps
                    );
                }
            } else {
                println!(
                    "[run {run_idx}] generated {n_gen} tokens: {:.2} ms ({:.2} ms/tok, {:.1} tok/s)",
                    dec_ms,
                    dec_ms / (n_gen as f64),
                    dec_tok_s
                );
            }
            let final_logits_sha = {
                let fl = gpu.read_last_logits()?;
                let mut b = Vec::with_capacity(fl.len() * 4);
                for &v in &fl {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                leansonic_core::sha256::sha256_hex(&b)
            };
            let pf_logits_sha = {
                let mut b = Vec::with_capacity(logits.len() * 4);
                for &v in &logits {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                leansonic_core::sha256::sha256_hex(&b)
            };
            let tokens_sha = {
                let mut b = Vec::with_capacity(out_ids.len() * 4);
                for &id in &out_ids {
                    b.extend_from_slice(&id.to_le_bytes());
                }
                leansonic_core::sha256::sha256_hex(&b)
            };
            println!(
                "[run {run_idx}] sha256: prefill_logits_sha256={pf_logits_sha} tokens_sha256={tokens_sha} final_logits_sha256={final_logits_sha}"
            );
            let csv: Vec<String> = out_ids.iter().map(u32::to_string).collect();
            println!("{}", csv.join(","));
        }
    }

    Ok(())
}

pub(crate) fn request_chat_turns_rendered_for_inkling(
    req: &GenerationRequest,
) -> Vec<(String, String)> {
    let mut tools_sys = String::new();
    req.structured_turns_with_tools(&mut tools_sys)
        .into_iter()
        .map(|t| {
            if t.tool_calls.is_empty() {
                (t.role.to_string(), t.content.to_string())
            } else {
                let mut body = t.content.to_string();
                for tc in t.tool_calls {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(&format!(
                        "<tool_call>\n{{\"name\":\"{}\",\"arguments\":{}}}\n</tool_call>",
                        leansonic_core::serving::json_escape(&tc.name),
                        if tc.arguments.trim().is_empty() {
                            "{}"
                        } else {
                            tc.arguments.trim()
                        }
                    ));
                }
                (t.role.to_string(), body)
            }
        })
        .collect()
}

#[allow(dead_code)]
fn request_chat_turns(req: &GenerationRequest) -> Vec<(&str, &str)> {
    if req.messages.is_empty() {
        vec![("user", req.prompt.as_str())]
    } else {
        req.messages
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect()
    }
}

struct InklingGpuServingBackend {
    gpu: Mutex<(
        Inkling2GpuEngine,
        leansonic_core::sticky_slot::StickySlotTable,
    )>,
    tok: TiktokenBpe,
    device_name: String,
    spec_k: usize,
    default_effort: String,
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
                if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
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
        on_event: &mut dyn FnMut(leansonic_core::serving::StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let t0 = Instant::now();
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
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
        let (next, _prefill_ms) = match gpu.prefill_tokens(delta_prompt) {
            Ok(v) => v,
            Err(e) => {
                slots.release_free(0);
                return Err(e);
            }
        };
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
            if think_cursor < dec.reasoning_bytes.len() {
                let mut chunk_buf = Vec::new();
                if let Ok(consumed) =
                    write_utf8_prefix(&mut chunk_buf, &dec.reasoning_bytes[think_cursor..])
                {
                    if consumed > 0 {
                        think_cursor += consumed;
                        if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                            on_event(leansonic_core::serving::StreamDelta::Reasoning(s));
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
                            on_event(leansonic_core::serving::StreamDelta::Visible(s));
                        }
                    }
                }
            }
        };
        let (generated, terminal_tok) = if req.reasoning_budget_tokens.is_some() {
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
                cur = gpu.forward_greedy_token(cur)?;
            }
            (generated, terminal_tok)
        } else {
            gpu.generate_greedy_tokens(
                next,
                max_new,
                Some(TOK_END_SAMPLING),
                &prompt_ids,
                emit_ink_tok,
            )?
        };
        if think_cursor < dec.reasoning_bytes.len() {
            let tail = String::from_utf8_lossy(&dec.reasoning_bytes[think_cursor..]);
            on_event(leansonic_core::serving::StreamDelta::Reasoning(&tail));
        }
        if vis_cursor < dec.text_bytes.len() {
            let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
            on_event(leansonic_core::serving::StreamDelta::Visible(&tail));
        }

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

type Qwen38ServeState = (
    Qwen38GpuEngine,
    Option<Qwen38MtpDrafter>,
    Option<Qwen38DmtpDrafter>,
    leansonic_core::sticky_slot::StickySlotTable,
    Option<leansonic_core::qwen38_gpu::Qwen38HostRecurrentSnapshot>,
);

struct QwenGpuServingBackend {
    gpu: Mutex<Qwen38ServeState>,
    tok: QwenBpeTokenizer,
    device_name: String,
    spec_k: usize,
    /// `--spec auto` (#297): per-cycle suffix-vs-MTP choice, `spec_k` = MTP depth cap.
    spec_auto: bool,
    default_effort: String,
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
                if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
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
        on_event: &mut dyn FnMut(leansonic_core::serving::StreamDelta<'_>),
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
            if think_cursor < dec.reasoning_bytes.len() {
                let mut chunk_buf = Vec::new();
                if let Ok(consumed) =
                    write_utf8_prefix(&mut chunk_buf, &dec.reasoning_bytes[think_cursor..])
                {
                    if consumed > 0 {
                        think_cursor += consumed;
                        if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                            on_event(leansonic_core::serving::StreamDelta::Reasoning(s));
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
                            on_event(leansonic_core::serving::StreamDelta::Visible(s));
                        }
                    }
                }
            }
        };
        let mut early_emitted_first = false;
        let (next, first_draft, _prefill_ms) = if let (Some(mtp), Some(dmtp)) =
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
            if let Err(e) = q38_spec_reserve_verify(gpu, 8, false) {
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
                    if max_new > 0 && !stops.contains(&tok1) {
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
                cur = gpu.forward_greedy_token(cur)?;
            }
            out
        } else if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
            q38_dmtp_spec_decode_tokens_cancellable(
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
                &mut on_tok,
            )?
        } else if let Some(mtp) = mtp_opt.as_mut() {
            if self.spec_auto {
                q38_spec_decode_tokens_auto(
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
                    &mut on_tok,
                )?
            } else {
                q38_spec_decode_tokens(
                    gpu,
                    mtp,
                    refs,
                    next,
                    first_draft,
                    max_new,
                    self.spec_k,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    &mut spec_stats,
                    &mut on_tok,
                )?
            }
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
        if think_cursor < dec.reasoning_bytes.len() {
            let tail = String::from_utf8_lossy(&dec.reasoning_bytes[think_cursor..]);
            on_event(leansonic_core::serving::StreamDelta::Reasoning(&tail));
        }
        if vis_cursor < dec.text_bytes.len() {
            let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
            on_event(leansonic_core::serving::StreamDelta::Visible(&tail));
        }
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

struct Qwen4GpuServingBackend {
    gpu: Mutex<Qwen4GpuEngine>,
    cache: Mutex<serve_qwen4::Q4SlotCacheManager>,
    tok: QwenBpeTokenizer,
    device_name: String,
    spec_k: usize,
    spec_auto: bool,
    default_effort: String,
    script_filter: leansonic_core::serving::ScriptFilterMode,
    ja_allow_bitset: Option<leansonic_core::grammar::AllowBitset>,
    prefix_token_cache: Mutex<leansonic_core::qwen_bpe::PrefixTokenCache>,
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
        let effort = if req.thinking_disabled() {
            "off"
        } else {
            req.reasoning_effort
                .as_deref()
                .unwrap_or(&self.default_effort)
        };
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
                if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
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
        on_event: &mut dyn FnMut(leansonic_core::serving::StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        self.generate_prepared_stream_cancellable(req, slot_id, cancel, None, on_event)
    }

    fn generate_prepared_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        prepared_prompt_ids: Option<Vec<u32>>,
        on_event: &mut dyn FnMut(leansonic_core::serving::StreamDelta<'_>),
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
        // Issue #1031: Finalize actually skipped prompt tokens after restore & length re-validation
        // using pure CPU slot metadata (zero extra GPU sync). Fail-closed to cold prefill on mismatch.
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
        // Issue #694: Fail-closed DFlash 2 ring alignment audit after solo prefix reuse.
        let _ = gpu.audit_dflash2_slot_alignment(slot_id);
        let eff_script_filter = req.script_filter.unwrap_or(self.script_filter);
        let mut script_guard =
            leansonic_core::serving::ScriptGuardState::new(eff_script_filter, &req.prompt);
        if let Some(ref bs) = self.ja_allow_bitset {
            if script_guard.is_mask_active() {
                gpu.set_allow_bitset(bs)?;
            } else {
                gpu.clear_allow_bitset();
            }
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
            if think_cursor < dec.reasoning_bytes.len() {
                let mut chunk_buf = Vec::new();
                if let Ok(consumed) =
                    write_utf8_prefix(&mut chunk_buf, &dec.reasoning_bytes[think_cursor..])
                {
                    if consumed > 0 {
                        think_cursor += consumed;
                        if let Ok(s) = std::str::from_utf8(&chunk_buf) {
                            on_event(leansonic_core::serving::StreamDelta::Reasoning(s));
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
                            on_event(leansonic_core::serving::StreamDelta::Visible(s));
                        }
                    }
                }
            }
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
            if let Some(ref bs) = self.ja_allow_bitset {
                if !self.tok.is_special_token(next)
                    && script_guard.observe_bytes(self.tok.decode_token_bytes(next))
                {
                    if script_guard.is_mask_active() {
                        gpu.set_allow_bitset(bs)?;
                    } else {
                        gpu.clear_allow_bitset();
                    }
                }
            }
            if generated.len() >= max_new || cancel.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            // Issue #672: Capture prompt-end checkpoint AFTER the first SSE token is delivered
            // and strictly BEFORE the first decode step advances `gpu.pos` (`0-ULP` exact).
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
                                if let Some(ref bs) = self.ja_allow_bitset {
                                    if !self.tok.is_special_token(etok)
                                        && script_guard
                                            .observe_bytes(self.tok.decode_token_bytes(etok))
                                    {
                                        if script_guard.is_mask_active() {
                                            gpu.set_allow_bitset(bs)?;
                                        } else {
                                            gpu.clear_allow_bitset();
                                        }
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
            if think_cursor < dec.reasoning_bytes.len() {
                let tail = String::from_utf8_lossy(&dec.reasoning_bytes[think_cursor..]);
                on_event(leansonic_core::serving::StreamDelta::Reasoning(&tail));
            }
            if vis_cursor < dec.text_bytes.len() {
                let tail = String::from_utf8_lossy(&dec.text_bytes[vis_cursor..]);
                on_event(leansonic_core::serving::StreamDelta::Visible(&tail));
            }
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

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model = "inkling-2-mini".to_string();
    let mut weights_dir: Option<String> = None;
    let mut effort = "none".to_string();
    let mut spec_opt: Option<usize> = None;
    let mut spec_auto = false;
    let mut prompt_park_gib: Option<usize> = None;
    let mut prompt_park_mode_opt: Option<leansonic_core::sticky_slot::PromptParkMode> = None;
    let mut prompt_park_disk_dir: Option<String> = None;
    let mut prompt_park_disk_gib: Option<usize> = None;
    let mut drafter_path: Option<String> = None;
    let mut script_filter = leansonic_core::serving::ScriptFilterMode::Off;
    let mut admission_policy = leansonic_core::serving::AdmissionPolicy::Off;
    let mut prefill_yield_chunk_opt: Option<usize> = None;
    let mut dory2_num_loops: usize = leansonic_core::generated_spec::DORY2_DEFAULT_LOOPS_1423_SSOT;
    let mut dory2_kv_mode = leansonic_core::dory2_gpu::Dory2KvMode::PerLoop;
    let mut dory2_draft_loops: usize = 1;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                host = args.get(i).cloned().ok_or("missing value after --host")?;
            }
            "--port" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --port")?;
                port = raw
                    .parse::<u16>()
                    .map_err(|_| format!("invalid --port: {raw}"))?;
            }
            "-m" | "--model" => {
                i += 1;
                model = args.get(i).cloned().ok_or("missing value after --model")?;
            }
            "-w" | "--weights" => {
                i += 1;
                weights_dir = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing value after --weights")?,
                );
            }
            "--effort" => {
                i += 1;
                effort = args.get(i).cloned().ok_or("missing value after --effort")?;
            }
            "--ctx" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --ctx")?;
                let _ = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ctx: {raw}"))?;
                env::set_var("LEANSONIC_CTX", raw);
            }
            "--kv" => {
                i += 1;
                let kv_mode = args.get(i).ok_or("missing value after --kv")?;
                env::set_var("LEANSONIC_KV", kv_mode);
            }
            "--qsa-int-max" => {
                env::set_var("LEANSONIC_QSA_INT_MAX", "1");
            }
            "--certified-rounding" => {
                env::set_var("LEANSONIC_CERTIFIED_ROUNDING", "1");
            }
            "--cert-head-topk" => {
                env::set_var("LEANSONIC_CERT_HEAD_TOPK", "1");
            }
            "--top-k" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --top-k")?;
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            other if other.starts_with("--top-k=") => {
                let raw = &other["--top-k=".len()..];
                let k = leansonic_core::certified_head::parse_sampling_top_k(raw)?;
                env::set_var("LEANSONIC_TOP_K", k.to_string());
            }
            "--spec" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --spec")?;
                if raw.eq_ignore_ascii_case("loop_draft") {
                    spec_opt = Some(4);
                    spec_auto = false;
                } else {
                    (spec_opt, spec_auto) = parse_spec_flag(raw)?;
                }
            }
            "--num-loops" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --num-loops")?;
                dory2_num_loops = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --num-loops: {raw}"))?;
            }
            "--draft-loops" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --draft-loops")?;
                dory2_draft_loops = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --draft-loops: {raw}"))?;
            }
            "--recurrent-kv-mode" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --recurrent-kv-mode")?;
                dory2_kv_mode = match raw.as_str() {
                    "per_loop" => leansonic_core::dory2_gpu::Dory2KvMode::PerLoop,
                    "last_loop" => leansonic_core::dory2_gpu::Dory2KvMode::LastLoop,
                    other => {
                        return Err(format!(
                            "invalid --recurrent-kv-mode: {other} (expected per_loop or last_loop)"
                        ))
                    }
                };
            }
            "--drafter" => {
                i += 1;
                drafter_path = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing value after --drafter")?,
                );
            }
            "--q4-dense-quant" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .ok_or("missing value after --q4-dense-quant")?;
                leansonic_core::qwen4_gpu::dense_quant::Q4DenseQuantProfile::parse_spec(
                    if spec.eq_ignore_ascii_case("auto") {
                        "bf16"
                    } else {
                        &spec
                    },
                )?;
                leansonic_core::qwen4_gpu::dense_quant::set_cli_dense_quant_override(Some(spec));
            }
            "--prompt-park-gib" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --prompt-park-gib")?;
                prompt_park_gib = Some(
                    raw.parse::<usize>()
                        .map_err(|_| format!("invalid --prompt-park-gib: {raw}"))?,
                );
            }
            "--prompt-park-mode" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --prompt-park-mode")?;
                prompt_park_mode_opt =
                    Some(leansonic_core::sticky_slot::PromptParkMode::parse(raw)?);
            }
            "--prompt-park-disk-dir" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --prompt-park-disk-dir")?;
                if raw.is_empty() {
                    return Err(
                        "invalid --prompt-park-disk-dir: path must be non-empty".to_string()
                    );
                }
                prompt_park_disk_dir = Some(raw.clone());
            }
            "--prompt-park-disk-gib" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --prompt-park-disk-gib")?;
                prompt_park_disk_gib = Some(
                    leansonic_core::sticky_slot::parse_prompt_park_disk_gib(raw)?,
                );
            }
            other if other.starts_with("--prompt-park-disk-gib=") => {
                let raw = &other["--prompt-park-disk-gib=".len()..];
                prompt_park_disk_gib = Some(
                    leansonic_core::sticky_slot::parse_prompt_park_disk_gib(raw)?,
                );
            }
            "--cpu-governor" => {
                env::set_var("LEANSONIC_CPU_GOVERNOR", "1");
            }
            "--script-filter" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --script-filter")?;
                script_filter = leansonic_core::serving::ScriptFilterMode::parse(raw)?;
            }
            "--admission-policy" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --admission-policy")?;
                admission_policy = leansonic_core::serving::AdmissionPolicy::parse(raw)?;
            }
            "--prefill-yield-chunk" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --prefill-yield-chunk")?;
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --prefill-yield-chunk: {raw}"))?;
                prefill_yield_chunk_opt = Some(val);
            }
            "--swa-checkpoints" => {
                i += 1;
                let raw = args.get(i).ok_or("missing value after --swa-checkpoints")?;
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --swa-checkpoints: {raw}"))?;
                env::set_var("LEANSONIC_MG_SWA_CHECKPOINTS", val.to_string());
            }
            other if other.starts_with("--swa-checkpoints=") => {
                let raw = &other["--swa-checkpoints=".len()..];
                let val = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --swa-checkpoints: {raw}"))?;
                env::set_var("LEANSONIC_MG_SWA_CHECKPOINTS", val.to_string());
            }
            other => return Err(format!("unrecognized `serve` option `{other}`")),
        }
        i += 1;
    }
    let _ = leansonic_core::certified_head::resolve_sampling_top_k_from_env()?;

    let park_budget_bytes =
        leansonic_core::sticky_slot::resolve_prompt_park_budget_bytes(prompt_park_gib);
    let park_mode = match prompt_park_mode_opt {
        Some(m) => m,
        None => leansonic_core::sticky_slot::PromptParkMode::from_env()?,
    };
    let park_disk_dir = prompt_park_disk_dir.or_else(|| {
        env::var("LEANSONIC_PROMPT_PARK_DISK_DIR")
            .ok()
            .filter(|s| !s.is_empty())
    });
    let park_disk_gib =
        leansonic_core::sticky_slot::resolve_prompt_park_disk_gib_from_env(prompt_park_disk_gib)?;
    let park_disk_budget_bytes = park_disk_gib.saturating_mul(1024 * 1024 * 1024);
    if let Some(ref d) = park_disk_dir {
        // Fail closed at startup on volatile tmpfs/ramfs mounts (#683, #846).
        let _probe = leansonic_core::nvme_prefix_cache::StreamingDiskParkStore::open_checked(
            d,
            park_disk_budget_bytes,
            leansonic_core::nvme_prefix_cache::MAX_EVICT_STAGING_BYTES,
            100,
            false,
        )?;
        eprintln!(
            "[leansonic serve] StreamingDiskEvictor prompt parking enabled (mode={}, dir={d}, budget={park_disk_gib} GiB, staging<=32 MiB)",
            park_mode.as_str(),
        );
    } else if park_budget_bytes > 0 {
        eprintln!(
            "[leansonic serve] Host-RAM Prompt/Recurrent State Parking enabled (mode={}, budget={} GiB, min_tokens={})",
            park_mode.as_str(),
            park_budget_bytes / (1024 * 1024 * 1024),
            leansonic_core::sticky_slot::PROMPT_PARK_MIN_TOKENS,
        );
    }

    if let Some(dir_str) = weights_dir {
        let dir = Path::new(&dir_str);
        let is_dory2_path = leansonic_core::dory2_gpu::is_dory2_gguf(dir)
            || (dir.is_dir()
                && (dir
                    .join("NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf")
                    .is_file()
                    || dir
                        .join("NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf")
                        .is_file()));
        if is_dory2_path {
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(32768);
            let gpu = leansonic_core::dory2_gpu::Dory2GpuEngine::load_from_path(dir, max_ctx)?;
            let want_spec = spec_auto || spec_opt != Some(0);
            let backend: Arc<dyn ServingBackend> = Arc::new(serve_dory2::Dory2ServingBackend::new(
                gpu,
                dory2_num_loops,
                dory2_kv_mode,
                dory2_draft_loops,
                want_spec,
            )?);
            let salt_cap = max_ctx.saturating_mul(16);
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "nvidia-nemotron-labs-dory2.0-4b",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }
        if !dir.is_dir() {
            return Err(format!(
                "weights directory not found: {} (download weights first; e.g. `hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4`)",
                dir.display()
            ));
        }
        if is_muse_glimmer_dir(dir) {
            let tok_path = dir.join("tokenizer.json");
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("load tokenizer.json from {}: {e}", tok_path.display()))?;
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(16384);
            let mut gpu = MuseGlimmerGpuEngine::load_from_dir(dir, max_ctx)?;
            let seqs: usize = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1)
                .clamp(1, 16);
            if seqs > 1 {
                gpu.init_slots(seqs)?;
            }
            let want_df2 = spec_auto || spec_opt != Some(0);
            let has_df2 = if want_df2 {
                gpu.load_dflash2_from_dir(dir)?
            } else {
                false
            };
            let backend: Arc<dyn ServingBackend> = Arc::new(
                serve_muse_glimmer::MuseGlimmerServingBackend::new(gpu, tok, effort, has_df2),
            );
            let salt_cap = max_ctx.saturating_mul(16);
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "muse-glimmer-1.5-30b-nvfp4",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }
        if is_nemochonk_dir(dir) {
            let tok = TekkenTokenizer::load_from_dir(dir)
                .map_err(|e| format!("load tekken.json from {}: {e}", dir.display()))?;
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(16384);
            if max_ctx > 2048 && env::var("LEANSONIC_NC_KV_INT8").is_err() {
                env::set_var("LEANSONIC_NC_KV_INT8", "1");
            }
            let gpu = NemoChonkGpuEngine::load_from_dir(dir, max_ctx)?;
            let want_mtp = spec_auto || spec_opt != Some(0);
            let backend: Arc<dyn ServingBackend> = Arc::new(
                serve_nemochonk::NemoChonkServingBackend::new(gpu, tok, effort, want_mtp),
            );
            let salt_cap = max_ctx.saturating_mul(16);
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "nemochonk-nano-95b-a7b-preview",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }
        if is_qwen4_35b_dir(dir) {
            let tok_path = if dir.join("tokenizer.json").exists() {
                dir.join("tokenizer.json")
            } else {
                dir.join("tokenizer-compat").join("tokenizer.json")
            };
            let tok = QwenBpeTokenizer::load_from_file(&tok_path)
                .map_err(|e| format!("load tokenizer.json from {}: {e}", tok_path.display()))?;
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192);
            let mut gpu = Qwen4GpuEngine::load_from_dir(dir, max_ctx)?;
            let n_seqs: usize = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            if n_seqs > 1 {
                gpu.init_slots(n_seqs.clamp(2, 32))?;
            }
            let spec_k = if spec_auto {
                15usize
            } else {
                spec_opt
                    .or_else(|| {
                        env::var("LEANSONIC_SPEC_K")
                            .ok()
                            .and_then(|s| s.parse().ok())
                    })
                    .unwrap_or(if drafter_path.is_some() { 7 } else { 0 })
                    .min(15)
            };
            let mut active_spec = 0usize;
            if spec_k > 0 {
                let force_mtp = drafter_path.as_deref().is_some_and(|s| {
                    s.eq_ignore_ascii_case("mtp") || s.eq_ignore_ascii_case("none")
                });
                let loaded_df2 = if force_mtp {
                    false
                } else {
                    gpu.load_dflash2(drafter_path.as_deref().map(Path::new))?
                };
                let loaded_mtp = if !loaded_df2 {
                    gpu.load_mtp()?
                } else {
                    gpu.tree_spec_enabled = false;
                    false
                };
                if loaded_df2 || loaded_mtp {
                    active_spec = spec_k;
                }
            }
            let ja_allow_bitset = if script_filter != leansonic_core::serving::ScriptFilterMode::Off
            {
                let (bs, dis) = leansonic_core::serving::build_japanese_script_allow_bitset(
                    leansonic_core::qwen4_gpu::Q4_VOCAB,
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
                );
                eprintln!(
                        "[leansonic serve] --script-filter={} enabled (precomputed {dis}/{} masked non-JIS/foreign tokens)",
                        script_filter.as_str(),
                        leansonic_core::qwen4_gpu::Q4_VOCAB,
                    );
                Some(bs)
            } else {
                None
            };
            let device_name = gpu.ctx.device_name.clone();
            let yield_cfg = leansonic_core::serving::PrefillYieldConfig::from_env_or_cli(
                prefill_yield_chunk_opt,
            );
            let n_seqs = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let backend: Arc<dyn ServingBackend> = if n_seqs > 1 {
                eprintln!(
                    "[leansonic serve] Qwen4 continuous-batching enabled (n_slots={}, prefill_yield_chunk={})",
                    n_seqs.clamp(2, 32),
                    yield_cfg.chunk_rows
                );
                serve_qwen4::Qwen4BatchServingBackend::start_with_disk_park(
                    gpu,
                    tok,
                    effort,
                    n_seqs,
                    yield_cfg,
                    prompt_park_gib,
                    park_mode,
                    park_disk_dir.as_deref(),
                    park_disk_budget_bytes,
                )?
            } else {
                let park_budget_bytes =
                    leansonic_core::sticky_slot::resolve_prompt_park_budget_bytes(prompt_park_gib);
                let mut cache = serve_qwen4::Q4SlotCacheManager::new(
                    1,
                    park_budget_bytes,
                    gpu.kv_is_nvfp4(),
                    gpu.kv_mode_label(),
                );
                cache.park_mode = park_mode;
                if let Some(ref d) = park_disk_dir {
                    cache.attach_streaming_disk_park(d, park_disk_budget_bytes, false)?;
                }
                Arc::new(Qwen4GpuServingBackend {
                    gpu: Mutex::new(gpu),
                    cache: Mutex::new(cache),
                    tok,
                    device_name,
                    spec_k: active_spec,
                    spec_auto,
                    default_effort: effort,
                    script_filter,
                    ja_allow_bitset,
                    prefix_token_cache: Mutex::new(
                        leansonic_core::qwen_bpe::PrefixTokenCache::new(64, 2_097_152),
                    ),
                })
            };
            let salt_cap = max_ctx.saturating_mul(16);
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "qwen4-35b-a3b",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }
        if is_qwen38_weights_dir(dir, &model) {
            let tok = QwenBpeTokenizer::load_from_file(dir.join("tokenizer.json"))
                .map_err(|e| format!("load tokenizer.json from {}: {e}", dir.display()))?;
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192);
            let spec_k = spec_opt
                .or_else(|| {
                    env::var("LEANSONIC_SPEC_K")
                        .ok()
                        .and_then(|s| s.parse().ok())
                })
                .unwrap_or(0)
                .min(7);
            let want_dmtp = drafter_path
                .as_deref()
                .map(Path::new)
                .filter(|p| Qwen38DmtpDrafter::is_dmtp_dir(p));
            let spec_k = if want_dmtp.is_some() && spec_k == 0 {
                7
            } else {
                spec_k
            };
            let gpu = Qwen38GpuEngine::load_from_dir_for_spec(
                dir,
                max_ctx,
                true,
                spec_k > 0 || want_dmtp.is_some(),
            )?;
            let mtp_opt = if spec_k > 0
                && gpu.supports_batched_verify()
                && Qwen38MtpDrafter::has_mtp_weights(&gpu)
            {
                Some(Qwen38MtpDrafter::load_for_engine(&gpu)?)
            } else {
                None
            };
            let dmtp_opt = if let (Some(dp), true) = (want_dmtp, mtp_opt.is_some()) {
                Some(Qwen38DmtpDrafter::load(gpu.cuda_ctx(), dp, gpu.pdl)?)
            } else {
                None
            };
            let active_spec = if mtp_opt.is_some() { spec_k } else { 0 };
            let device_name = gpu.ctx.device_name.clone();
            let backend: Arc<dyn ServingBackend> = Arc::new(QwenGpuServingBackend {
                gpu: Mutex::new((
                    gpu,
                    mtp_opt,
                    dmtp_opt,
                    leansonic_core::sticky_slot::StickySlotTable::new(1),
                    None,
                )),
                tok,
                device_name,
                spec_k: active_spec,
                spec_auto,
                default_effort: effort,
            });
            let salt_cap = max_ctx.saturating_mul(16);
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "qwen3.8-flash-next",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }

        if spec_auto {
            return Err("--spec auto is Qwen3.8-only (use --spec <K> for Inkling)".to_string());
        }
        let tok = TiktokenBpe::from_model_dir(dir)
            .map_err(|e| format!("load tiktoken from {}: {e}", dir.display()))?;
        let max_ctx = env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let default_spec = if dir.join("mtp.safetensors").exists() {
            7
        } else {
            0
        };
        let spec_k = spec_opt
            .or_else(|| {
                env::var("LEANSONIC_SPEC_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(default_spec);
        let n_seqs = env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        if n_seqs > 1 {
            // Continuous batching over C sequence slots (#12 / #107); greedy. Per-sequence DSpark
            // drafts are opt-in here (`--spec K` / `LEANSONIC_SPEC_K`): drafting runs once per
            // sequence, which only pays off for well-predicted outputs.
            let spec_k = spec_opt
                .or_else(|| {
                    env::var("LEANSONIC_SPEC_K")
                        .ok()
                        .and_then(|s| s.parse().ok())
                })
                .unwrap_or(0);
            let mut gpu = Inkling2GpuEngine::load_from_dir_with_spec(dir, max_ctx, true, spec_k)?;
            maybe_attach_memt_from_env(&mut gpu)?;
            let backend: Arc<dyn ServingBackend> =
                serve_batch::InklingBatchServingBackend::start(gpu, tok, effort, spec_k);
            let salt_cap = max_ctx.saturating_mul(n_seqs.max(16));
            return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
                &host,
                port,
                "inkling-2-mini",
                backend,
                admission_policy,
                salt_cap,
            )
            .map_err(|e| format!("server I/O error: {e}"));
        }
        let mut gpu = Inkling2GpuEngine::load_from_dir_with_spec(dir, max_ctx, true, spec_k)?;
        maybe_attach_memt_from_env(&mut gpu)?;
        let device_name = gpu.ctx.device_name.clone();
        let backend: Arc<dyn ServingBackend> = Arc::new(InklingGpuServingBackend {
            gpu: Mutex::new((gpu, leansonic_core::sticky_slot::StickySlotTable::new(1))),
            tok,
            device_name,
            spec_k,
            default_effort: effort,
        });
        let salt_cap = max_ctx.saturating_mul(16);
        return leansonic_core::serving::serve_openai_http_with_backend_and_admission(
            &host,
            port,
            "inkling-2-mini",
            backend,
            admission_policy,
            salt_cap,
        )
        .map_err(|e| format!("server I/O error: {e}"));
    }

    leansonic_core::serving::serve_openai_http_with_backend_and_admission(
        &host,
        port,
        &model,
        Arc::new(leansonic_core::serving::SyntheticServingBackend),
        admission_policy,
        65_536,
    )
    .map_err(|e| format!("server I/O error: {e}"))
}

fn maybe_attach_memt_from_env(gpu: &mut Inkling2GpuEngine) -> Result<(), String> {
    if let Ok(sidecar) = env::var("LEANSONIC_MEMT_SIDECAR") {
        let sidecar = sidecar.trim();
        if !sidecar.is_empty() {
            let state_path = env::var("LEANSONIC_MEMT_STATE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from);
            gpu.attach_memt(Path::new(sidecar), state_path.as_deref())?;
            eprintln!(
                "[MemT] attached sidecar `{}` (state: {})",
                sidecar,
                state_path
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "empty".to_string())
            );
        }
    }
    Ok(())
}

fn verify_prompt_vs_serve_parity() -> Result<(), String> {
    let req = GenerationRequest {
        model: "inkling-2-mini".into(),
        prompt: "Verify -p vs OpenAI serve 0-ULP invariance".into(),
        messages: Vec::new(),
        message_tool_calls: Vec::new(),
        message_tool_call_ids: Vec::new(),
        message_reasoning: Vec::new(),
        tools: Vec::new(),
        max_tokens: 8,
        stream: false,
        reasoning_effort: None,
        include_usage: false,
        continuous_usage_stats: false,
        reasoning_budget_tokens: None,
        tool_choice: None,
        response_format: None,
        temperature: 0.0,
        top_p: 1.0,
        seed: 42,
        script_filter: None,
        num_loops: None,
    };
    let solo = run_single_prompt(&req, |_, _| {});
    let slot_served = execute_generation_on_slot(&req, 53, |_, _| {});
    if solo.step_logit_bits != slot_served.step_logit_bits || solo.text != slot_served.text {
        return Err("`-p` solo output diverged from `serve` multi-slot execution".into());
    }
    Ok(())
}

fn cmd_tune() {
    let sku = BlackwellSkuProfile::rtx_pro_5000_300w();
    println!("=== Layer 2 Tuner: {} ===", sku.name);

    let candidates = vec![
        CandidateKnob {
            label: "q8_planar_128x128_tma_3stage".into(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 3,
            threads_per_cta: 512,
            est_regs_per_thread: 128,
            user_smem_bytes: 61_440,
            ctas_per_sm: 1,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
        CandidateKnob {
            label: "moe_fp4_256x128_2stage".into(),
            tile_m: 256,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 120,
            user_smem_bytes: 77_824,
            ctas_per_sm: 1,
            cluster_ctas: 1,
            min_required_l1_kib: 28,
        },
        CandidateKnob {
            label: "rejected_75kib_l1_starved".into(),
            tile_m: 128,
            tile_n: 128,
            tile_k: 64,
            stages: 2,
            threads_per_cta: 256,
            est_regs_per_thread: 96,
            user_smem_bytes: 75_980,
            ctas_per_sm: 1,
            cluster_ctas: 1,
            min_required_l1_kib: 64,
        },
    ];

    let ranked = rank_valid_candidates(&sku, candidates);
    for (idx, r) in ranked.iter().enumerate() {
        println!(
            "  #{idx} {:<30} | score={:>6.2} | carveout={}KiB | L1={}KiB | warps/SM={}",
            r.knob.label,
            r.composite_score,
            r.carveout_kib,
            r.remaining_l1_kib,
            r.active_warps_per_sm
        );
    }

    let inkling_128k_spec8 = ModelRooflineInput {
        dense_and_head_bytes: 0.65e9,
        total_expert_bytes: 16.0e9,
        num_experts: 128,
        top_k: 8,
        kv_bytes_per_slot: 6.43e9,
        recurrent_state_bytes_per_slot: 0.0,
        draft_bytes_per_step: 0.06e9,
        draft_steps_k: 8,
        mean_accepted_plus_one: 5.8,
        concurrency_slots: 1,
    };
    let ceil = compute_decode_ceiling_tok_s(&sku, &inkling_128k_spec8);
    println!("  Inkling-2-Mini 128K (C=1, W=8, E[acc+1]=5.8) Streaming Ceiling: {ceil:.1} tok/s");

    let (qwen_engram_tok_s, qwen_exposed_pct) = compute_spilled_engram_ceiling_tok_s(
        &sku,
        &SpilledEngramRooflineInput {
            vram_compute_bytes_per_step: 3.4e9,
            overlap_hideable_vram_fraction: 0.15,
            spilled_pcie_bytes_per_step: 0.0,
            dtod_promoted_bytes_per_step: 0.0,
            engram_pcie_bytes_per_step: 262_144.0,
            emitted_tokens_per_step: 5.2,
        },
    );
    println!(
        "  Qwen3.8-Flash-Next + 51B Host Engram Ceiling : {qwen_engram_tok_s:.1} tok/s (exposed PCIe stall: {qwen_exposed_pct:.2}%)"
    );

    let sku_spilled = BlackwellSkuProfile::rtx_5070_ti_300w();
    let (spilled_tok_s, spilled_exposed_pct) = compute_spilled_engram_ceiling_tok_s(
        &sku_spilled,
        &SpilledEngramRooflineInput {
            vram_compute_bytes_per_step: 4.8e9,
            overlap_hideable_vram_fraction: 0.72,
            spilled_pcie_bytes_per_step: 0.14e9,
            dtod_promoted_bytes_per_step: 0.35e9,
            engram_pcie_bytes_per_step: 0.0,
            emitted_tokens_per_step: 5.8,
        },
    );
    println!(
        "  RTX 5070 Ti 16GB Spilled Late-Wait Ceiling   : {spilled_tok_s:.1} tok/s (exposed PCIe stall: {spilled_exposed_pct:.2}%)"
    );
}

fn kl_div_from_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let max_p = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_p: f64 = p_logits.iter().map(|&x| (x as f64 - max_p).exp()).sum();
    let sum_q: f64 = q_logits.iter().map(|&x| (x as f64 - max_q).exp()).sum();
    let lse_p = max_p + sum_p.ln();
    let lse_q = max_q + sum_q.ln();
    let mut kl = 0.0f64;
    for (&lp, &lq) in p_logits.iter().zip(q_logits.iter()) {
        let log_p = lp as f64 - lse_p;
        let log_q = lq as f64 - lse_q;
        let p = log_p.exp();
        if p > 1e-15 {
            kl += p * (log_p - log_q);
        }
    }
    kl.max(0.0)
}

fn cmd_statetier_bench(args: &[String]) -> Result<(), String> {
    use leansonic_core::qwen4_gpu::Qwen4GpuEngine;
    use leansonic_core::sticky_slot::GdnRestQuantMode;

    let mut weights_dir: Option<String> = None;
    let mut prefix_len: usize = 16_384;
    let mut gen_tokens: usize = 32;
    let mut abba_rounds: usize = 3;
    let mut park_restore_cycles: usize = 1;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "-w" => {
                i += 1;
                weights_dir = Some(args.get(i).ok_or("missing --weights")?.clone());
            }
            "--prefix-len" => {
                i += 1;
                prefix_len = args
                    .get(i)
                    .ok_or("missing --prefix-len")?
                    .parse()
                    .map_err(|_| "bad --prefix-len")?;
            }
            "--gen" => {
                i += 1;
                gen_tokens = args
                    .get(i)
                    .ok_or("missing --gen")?
                    .parse()
                    .map_err(|_| "bad --gen")?;
            }
            "--abba" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .ok_or("missing --abba")?
                    .parse()
                    .map_err(|_| "bad --abba")?;
            }
            "--rounds" => {
                i += 1;
                abba_rounds = args
                    .get(i)
                    .ok_or("missing --rounds")?
                    .parse()
                    .map_err(|_| "bad --rounds")?;
            }
            "--cycles" => {
                i += 1;
                park_restore_cycles = args
                    .get(i)
                    .ok_or("missing --cycles")?
                    .parse::<usize>()
                    .map_err(|_| "bad --cycles")?
                    .max(1);
            }
            other => return Err(format!("unrecognized `statetier-bench` flag `{other}`")),
        }
        i += 1;
    }
    let dir = weights_dir.ok_or("statetier-bench requires --weights <qwen4_dir>")?;
    let max_ctx = (prefix_len + gen_tokens + 256).max(4096);
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&dir), max_ctx)?;

    // Build realistic 16K technical multi-turn prompt using the model's own BPE tokenizer
    let dir_path = Path::new(&dir);
    let tok_path = if dir_path.join("tokenizer.json").exists() {
        dir_path.join("tokenizer.json")
    } else {
        dir_path.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path)
        .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?;
    let para = "In modern GPU inference engines, Gated DeltaNet (GDN) layers maintain a fixed-size recurrent state matrix per attention head, while sparse full-attention (QSA) layers attend over top-k selected KV blocks. When serving concurrent multi-turn conversations, parking idle GDN states with value-axis INT8 quantization preserves active FP32 precision while cutting resting memory by 74 percent.\n";
    let mut turn1_text = String::with_capacity(prefix_len * 5);
    let mut para_idx = 0usize;
    while turn1_text.len() < prefix_len * 4 {
        turn1_text.push_str(&format!("[Section {para_idx}] {para}"));
        para_idx += 1;
    }
    let mut prefix = tok.encode_qwen4_chat_turns(&[("user", turn1_text.as_str())], "off");
    if prefix.len() > prefix_len {
        prefix.truncate(prefix_len);
    }
    let delta = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Summarize in one concise sentence how value-axis INT8 resting compression works.",
        )],
        "off",
    );

    // 1. Cold prefill prefix -> park both ExactFp32 and RestingInt8ValueAxis GDN states
    gpu.reset()?;
    let _ = gpu.forward_prefill(&prefix, false)?;
    let (fp32_blob, fp32_park_ms) = gpu.park_gdn_states_resting(GdnRestQuantMode::ExactFp32)?;
    let (i8_blob, i8_park_ms) =
        gpu.park_gdn_states_resting(GdnRestQuantMode::RestingInt8ValueAxis)?;
    let gpu_vram_dequant_ms = gpu.bench_gdn_rest_dequant_gpu_ms(50)?;
    let mem_reduction_pct = 100.0 * (1.0 - (i8_blob.len() as f64) / (fp32_blob.len() as f64));
    let slot_capacity_mult = (fp32_blob.len() as f64) / (i8_blob.len() as f64);

    // 2. Exact FP32 reference on turn-2 delta + gen_tokens greedy decode tokens
    let fp32_restore_ms =
        gpu.restore_gdn_states_resting(&fp32_blob, GdnRestQuantMode::ExactFp32)?;
    let mut next_fp32 = gpu.forward_prefill(&delta, true)?;
    let mut ref_logits_steps: Vec<Vec<f32>> = Vec::with_capacity(gen_tokens);
    ref_logits_steps.push(gpu.read_logits()?);
    let mut ref_toks = Vec::with_capacity(gen_tokens);
    ref_toks.push(next_fp32);
    for _ in 1..gen_tokens {
        next_fp32 = gpu.forward_token(next_fp32, true)?;
        ref_logits_steps.push(gpu.read_logits()?);
        ref_toks.push(next_fp32);
    }

    // 2b. Sanity check: ExactFp32 Park->Restore vs ExactFp32 must be 0.00000000 KLD!
    gpu.reset()?;
    let _ = gpu.forward_prefill(&prefix, false)?;
    let _ = gpu.restore_gdn_states_resting(&fp32_blob, GdnRestQuantMode::ExactFp32)?;
    let _ = gpu.forward_prefill(&delta, true)?;
    let fp32_check_logits = gpu.read_logits()?;
    let fp32_self_kld = kl_div_from_logits(&ref_logits_steps[0], &fp32_check_logits);

    // 3. Rewind to prefix, restore RestingInt8ValueAxis into exact FP32 Running Slot,
    //    then run turn-2 delta + teacher-forced eval-kld over the exact FP32 token sequence
    //    (plus free-running greedy agreement)!
    gpu.reset()?;
    let _ = gpu.forward_prefill(&prefix, false)?;
    let mut active_i8_blob = i8_blob.clone();
    let mut i8_restore_ms = 0.0f64;
    for c in 0..park_restore_cycles {
        i8_restore_ms = gpu
            .restore_gdn_states_resting(&active_i8_blob, GdnRestQuantMode::RestingInt8ValueAxis)?;
        if c + 1 < park_restore_cycles {
            let (re_blob, _) =
                gpu.park_gdn_states_resting(GdnRestQuantMode::RestingInt8ValueAxis)?;
            active_i8_blob = re_blob;
        }
    }
    let next_i8_0 = gpu.forward_prefill(&delta, true)?;
    let mut kl_sum = kl_div_from_logits(&ref_logits_steps[0], &gpu.read_logits()?);
    let mut tf_top1_matches = usize::from(next_i8_0 == ref_toks[0]);
    for step in 1..gen_tokens {
        let pred = gpu.forward_token(ref_toks[step - 1], true)?;
        kl_sum += kl_div_from_logits(&ref_logits_steps[step], &gpu.read_logits()?);
        if pred == ref_toks[step] {
            tf_top1_matches += 1;
        }
    }
    let delta_kld = kl_sum / (gen_tokens as f64);

    // Free-running 32-token decode after RestingInt8ValueAxis restore
    gpu.reset()?;
    let _ = gpu.forward_prefill(&prefix, false)?;
    let _ = gpu.restore_gdn_states_resting(&i8_blob, GdnRestQuantMode::RestingInt8ValueAxis)?;
    let mut next_i8 = gpu.forward_prefill(&delta, true)?;
    let mut i8_toks = Vec::with_capacity(gen_tokens);
    i8_toks.push(next_i8);
    for _ in 1..gen_tokens {
        next_i8 = gpu.forward_token(next_i8, true)?;
        i8_toks.push(next_i8);
    }
    let exact_tok_matches = ref_toks
        .iter()
        .zip(i8_toks.iter())
        .filter(|(a, b)| a == b)
        .count();

    // 4. Interleaved ABBA (N >= 3): Cold Re-Prefill (prefix + delta) vs StateTier Restore + delta
    let mut full_turn2 = prefix.clone();
    full_turn2.extend_from_slice(&delta);
    let mut cold_ms = Vec::new();
    let mut statetier_ms = Vec::new();
    for r in 0..abba_rounds {
        let order = if r % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            if arm == 0 {
                let t0 = Instant::now();
                gpu.reset()?;
                let _ = gpu.forward_prefill(&full_turn2, true)?;
                cold_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            } else {
                let t0 = Instant::now();
                let _ = gpu
                    .restore_gdn_states_resting(&i8_blob, GdnRestQuantMode::RestingInt8ValueAxis)?;
                let _ = gpu.forward_prefill(&delta, true)?;
                statetier_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len().max(1) as f64);
    let cold_mean = mean(&cold_ms);
    let st_mean = mean(&statetier_ms);
    let speedup = cold_mean / st_mean.max(1e-6);

    println!(
        "{{\"prefix_len\":{prefix_len},\"park_restore_cycles\":{park_restore_cycles},\"fp32_gdn_bytes\":{},\"int8_gdn_bytes\":{},\"mem_reduction_pct\":{mem_reduction_pct:.2},\"slot_capacity_mult\":{slot_capacity_mult:.3},\"gpu_vram_dequant_ms\":{gpu_vram_dequant_ms:.4},\"host_park_fp32_ms\":{fp32_park_ms:.3},\"host_park_i8_ms\":{i8_park_ms:.3},\"host_restore_fp32_ms\":{fp32_restore_ms:.3},\"host_restore_i8_ms\":{i8_restore_ms:.3},\"fp32_self_kld\":{fp32_self_kld:.8},\"delta_kld\":{delta_kld:.8},\"tf_top1_matches\":{tf_top1_matches},\"top1_match\":{},\"gen_tok_matches\":{exact_tok_matches},\"gen_tokens\":{gen_tokens},\"abba_rounds\":{abba_rounds},\"cold_reprefill_ms\":{cold_mean:.2},\"statetier_restore_turn_ms\":{st_mean:.2},\"turn_speedup_x\":{speedup:.2}}}",
        fp32_blob.len(),
        i8_blob.len(),
        ref_toks[0] == i8_toks[0],
    );
    Ok(())
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().collect();
    // Subcommands with their own flag namespaces (`reap-prune` uses `--top-k` as MoE router
    // active-expert count, NOT inference sampling top-k, `#1162`) MUST be dispatched BEFORE
    // global inference flag parsing consumes those flags.
    if raw_args.get(1).map(|s| s.as_str()) == Some("reap-prune") {
        return match cmd_reap_prune(&raw_args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        };
    }
    if raw_args.get(1).map(|s| s.as_str()) == Some("strategy") {
        return match cmd_strategy(&raw_args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        };
    }
    let is_dump_or_init = matches!(
        raw_args.get(1).map(|s| s.as_str()),
        Some("init-config" | "dump-config")
    );
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut global_config_path: Option<String> = None;
    let mut i = 0usize;
    while i < raw_args.len() {
        let a = &raw_args[i];
        if a == "--sparse-kv" {
            env::set_var("LEANSONIC_SPARSE_KV", "1");
        } else if a == "--bounded-kv" {
            if let Some(v) = raw_args.get(i + 1) {
                if let Err(e) = leansonic_core::bounded_kv_merge::BoundedKvMode::parse(v) {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_BOUNDED_KV", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing mode after `--bounded-kv` (expected off|merge)");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--bounded-kv=") {
            if let Err(e) = leansonic_core::bounded_kv_merge::BoundedKvMode::parse(v) {
                eprintln!("[ERROR] {e}");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_BOUNDED_KV", v);
        } else if a == "--recall-store" {
            if let Some(p) = raw_args.get(i + 1) {
                if p.trim().is_empty() {
                    eprintln!("[ERROR] `--recall-store` path must be non-empty");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_RECALL_STORE", p);
                i += 1;
            } else {
                eprintln!("[ERROR] missing directory path after `--recall-store`");
                return ExitCode::FAILURE;
            }
        } else if let Some(p) = a.strip_prefix("--recall-store=") {
            if p.trim().is_empty() {
                eprintln!("[ERROR] `--recall-store` path must be non-empty");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_RECALL_STORE", p);
        } else if a == "--replay-ssm" {
            env::set_var("LEANSONIC_REPLAY_SSM", "1");
        } else if a == "--loop-adapter" || a == "--loop" {
            if let Some(p) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_LOOP_ADAPTER", p);
                i += 1;
            } else {
                eprintln!("[ERROR] missing path after `{a}`");
                return ExitCode::FAILURE;
            }
        } else if a == "--loop-passes" || a == "--loops" {
            if let Some(m) = raw_args.get(i + 1) {
                if let Err(e) = leansonic_core::qwen4_loop::Qwen4LoopPassesMode::parse(m) {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_LOOP_PASSES", m);
                i += 1;
            } else {
                eprintln!("[ERROR] missing value (1|2|3|auto) after `{a}`");
                return ExitCode::FAILURE;
            }
        } else if a == "--memt-sidecar" {
            if let Some(p) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_MEMT_SIDECAR", p);
                i += 1;
            } else {
                eprintln!("[ERROR] missing path after `--memt-sidecar`");
                return ExitCode::FAILURE;
            }
        } else if a == "--memt-state" {
            if let Some(p) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_MEMT_STATE", p);
                i += 1;
            } else {
                eprintln!("[ERROR] missing path after `--memt-state`");
                return ExitCode::FAILURE;
            }
        } else if a == "--kv" {
            if let Some(v) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_KV", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing mode after `--kv` (expected auto|fp16|int8|nvfp4)");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--kv=") {
            env::set_var("LEANSONIC_KV", v);
        } else if a == "--qsa-int-max" {
            env::set_var("LEANSONIC_QSA_INT_MAX", "1");
        } else if a == "--certified-rounding" {
            env::set_var("LEANSONIC_CERTIFIED_ROUNDING", "1");
        } else if a == "--cert-head-topk" {
            env::set_var("LEANSONIC_CERT_HEAD_TOPK", "1");
        } else if a == "--top-k" {
            if let Some(v) = raw_args.get(i + 1) {
                match leansonic_core::certified_head::parse_sampling_top_k(v) {
                    Ok(k) => {
                        env::set_var("LEANSONIC_TOP_K", k.to_string());
                        i += 1;
                    }
                    Err(e) => {
                        eprintln!("[ERROR] {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                eprintln!("[ERROR] missing integer value (1..=64) after `--top-k`");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--top-k=") {
            match leansonic_core::certified_head::parse_sampling_top_k(v) {
                Ok(k) => {
                    env::set_var("LEANSONIC_TOP_K", k.to_string());
                }
                Err(e) => {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else if a == "--prefill-dense-nvfp4" {
            if let Some(v) = raw_args.get(i + 1) {
                match v.to_ascii_lowercase().as_str() {
                    "off" | "auto" | "1term" | "2term" => {
                        env::set_var("LEANSONIC_PREFILL_DENSE_NVFP4", v);
                        i += 1;
                    }
                    _ => {
                        eprintln!(
                            "[ERROR] invalid `--prefill-dense-nvfp4` mode `{v}` (expected off|auto|1term|2term)"
                        );
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                eprintln!(
                    "[ERROR] missing mode after `--prefill-dense-nvfp4` (expected off|auto|1term|2term)"
                );
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--prefill-dense-nvfp4=") {
            match v.to_ascii_lowercase().as_str() {
                "off" | "auto" | "1term" | "2term" => {
                    env::set_var("LEANSONIC_PREFILL_DENSE_NVFP4", v);
                }
                _ => {
                    eprintln!(
                        "[ERROR] invalid `--prefill-dense-nvfp4` mode `{v}` (expected off|auto|1term|2term)"
                    );
                    return ExitCode::FAILURE;
                }
            }
        } else if a == "--engram-ssd" {
            env::set_var("LEANSONIC_ENGRAM_SSD", "1");
        } else if a == "--engram-ssd-cache-mib" {
            if let Some(v) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_ENGRAM_SSD_CACHE_MIB", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing MiB value after `--engram-ssd-cache-mib`");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--engram-ssd-cache-mib=") {
            env::set_var("LEANSONIC_ENGRAM_SSD_CACHE_MIB", v);
        } else if a == "--engram-ssd-source" {
            if let Some(v) = raw_args.get(i + 1) {
                if let Err(e) = leansonic_core::engram_ssd::validate_engram_ssd_source_value(v) {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_ENGRAM_SSD", "1");
                env::set_var("LEANSONIC_ENGRAM_SSD_SOURCE", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing directory path after `--engram-ssd-source`");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--engram-ssd-source=") {
            if let Err(e) = leansonic_core::engram_ssd::validate_engram_ssd_source_value(v) {
                eprintln!("[ERROR] {e}");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_ENGRAM_SSD", "1");
            env::set_var("LEANSONIC_ENGRAM_SSD_SOURCE", v);
        } else if a == "--ple-quant" {
            if let Some(v) = raw_args.get(i + 1) {
                if let Err(e) = leansonic_core::ple_quant::PleQuantMode::parse(v) {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_PLE_QUANT", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing mode after `--ple-quant` (expected q8|q4|iq4_nl)");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--ple-quant=") {
            if let Err(e) = leansonic_core::ple_quant::PleQuantMode::parse(v) {
                eprintln!("[ERROR] {e}");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_PLE_QUANT", v);
        } else if a == "--basin-kv" {
            env::set_var("LEANSONIC_BASIN_KV", "1");
        } else if a == "--gdn-rest-quant" {
            if let Some(v) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_GDN_REST_QUANT", v);
                i += 1;
            } else {
                eprintln!(
                    "[ERROR] missing value after `--gdn-rest-quant` (expected on|off|int8|fp32)"
                );
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--gdn-rest-quant=") {
            env::set_var("LEANSONIC_GDN_REST_QUANT", v);
        } else if !is_dump_or_init && a == "--config" {
            if let Some(p) = raw_args.get(i + 1) {
                global_config_path = Some(p.clone());
                i += 1;
            } else {
                eprintln!("[ERROR] missing path after `--config`");
                return ExitCode::FAILURE;
            }
        } else {
            args.push(a.clone());
        }
        i += 1;
    }

    if let Some(cfg_path) = global_config_path {
        let cfg =
            match leansonic_core::config::LeanSonicConfig::load_from_file(Path::new(&cfg_path)) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
            };
        // Bridge config.json settings into runtime env defaults (CLI flags still take top precedence).
        cfg.apply_to_env(true);
        let has_flag = |f: &str| args.iter().skip(1).any(|x| x == f);
        let mut extra: Vec<String> = Vec::new();
        if !has_flag("--weights") && !has_flag("-w") {
            if let Some(w) = cfg.get_str("model", "weights") {
                extra.push("--weights".into());
                extra.push(w.to_string());
            }
        }
        if !has_flag("--spec") {
            match cfg.get("speculative", "spec_depth") {
                Some(leansonic_core::config::ConfigVal::Str(s)) => {
                    extra.push("--spec".into());
                    extra.push(s.clone());
                }
                Some(leansonic_core::config::ConfigVal::Nat(n)) if *n > 0 => {
                    extra.push("--spec".into());
                    extra.push(n.to_string());
                }
                _ => {}
            }
        }
        if !has_flag("--effort") {
            if let Some(eff) = cfg.get_str("model", "effort") {
                if eff != "none" {
                    extra.push("--effort".into());
                    extra.push(eff.to_string());
                }
            }
        }
        if matches!(args.get(1).map(|s| s.as_str()), Some("serve")) {
            if !has_flag("--host") {
                if let Some(h) = cfg.get_str("serving", "host") {
                    extra.push("--host".into());
                    extra.push(h.to_string());
                }
            }
            if !has_flag("--port") {
                if let Some(p) = cfg.get_u64("serving", "port") {
                    extra.push("--port".into());
                    extra.push(p.to_string());
                }
            }
        }
        args.extend(extra);
    }

    if args.iter().skip(1).any(|a| a == "-p" || a == "--prompt") {
        return match cmd_prompt(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        };
    }

    match args.get(1).map(|s| s.as_str()) {
        Some("prompt") => match cmd_prompt(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("bench") => match cmd_bench(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("bench-matrix") => match bench_matrix::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("hive") => match hive::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("eval-kld") => match eval_kld::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("eval-memt") => match eval_memt::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("canary") => match canary::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("multiseq") => match multiseq::run(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("serve") => match cmd_serve(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("bench-prefill-yield") => match serve_qwen4::cmd_bench_prefill_yield(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("bench-single-flight") => match serve_qwen4::cmd_bench_single_flight(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("quantize-flist") => match cmd_quantize_flist(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("reap-prune") => match cmd_reap_prune(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("collect-calib") => match cmd_collect_calib(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("init-config") => match cmd_init_config(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("dump-config") => match cmd_dump_config(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("impact" | "leansonic-impact") => match cmd_impact(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("statetier-bench") => match cmd_statetier_bench(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("--audit-sku-portability" | "audit-sku-portability") => {
            match leansonic_core::sku_portability::run_sku_portability_audit() {
                Ok(report) => {
                    println!("{report}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("[ERROR] SKU portability audit failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("info") => {
            cmd_info();
            ExitCode::SUCCESS
        }
        Some("schedules") => match cmd_schedules() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("[ERROR] {e}");
                ExitCode::FAILURE
            }
        },
        Some("verify-parity") => {
            if let Err(e) = verify_inkling2_batch_invariance(64) {
                eprintln!("[FAIL] {e}");
                return ExitCode::FAILURE;
            }
            if let Err(e) = verify_inkling2_resident_vs_spilled_0ulp(64) {
                eprintln!("[FAIL] {e}");
                return ExitCode::FAILURE;
            }
            if let Err(e) = verify_qwen38_engram_boundary_0ulp(64) {
                eprintln!("[FAIL] {e}");
                return ExitCode::FAILURE;
            }
            if let Err(e) = verify_prompt_vs_serve_parity() {
                eprintln!("[FAIL] {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "[PASS] Gate 3: All 4 0-ULP invariants passed (C=1==C=64 | Resident==Spilled | Qwen3.8 Engram Split/Rollback | -p==serve)"
            );
            ExitCode::SUCCESS
        }
        Some("tune") => {
            cmd_tune();
            ExitCode::SUCCESS
        }
        _ => {
            print_help();
            ExitCode::SUCCESS
        }
    }
}

/// Offline REAP binary direct-slice expert pruning with 100% SHA-256 verification (`#1146`).
fn cmd_reap_prune(args: &[String]) -> Result<(), String> {
    let mut src: Option<String> = None;
    let mut dst: Option<String> = None;
    let mut num_experts: Option<usize> = None;
    let mut top_k: usize = 8;
    let mut keep_csv: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--src" {
            i += 1;
            src = args.get(i).cloned();
        } else if let Some(v) = arg.strip_prefix("--src=") {
            src = Some(v.to_string());
        } else if arg == "--dst" {
            i += 1;
            dst = args.get(i).cloned();
        } else if let Some(v) = arg.strip_prefix("--dst=") {
            dst = Some(v.to_string());
        } else if arg == "--num-experts" {
            i += 1;
            num_experts = Some(
                args.get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| "invalid --num-experts".to_string())?,
            );
        } else if let Some(v) = arg.strip_prefix("--num-experts=") {
            num_experts = Some(
                v.parse::<usize>()
                    .map_err(|_| "invalid --num-experts".to_string())?,
            );
        } else if arg == "--top-k" {
            i += 1;
            top_k = args
                .get(i)
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| "invalid --top-k".to_string())?;
        } else if let Some(v) = arg.strip_prefix("--top-k=") {
            top_k = v
                .parse::<usize>()
                .map_err(|_| "invalid --top-k".to_string())?;
        } else if arg == "--keep-indices" {
            i += 1;
            keep_csv = args.get(i).cloned();
        } else if let Some(v) = arg.strip_prefix("--keep-indices=") {
            keep_csv = Some(v.to_string());
        } else {
            return Err(format!("unrecognized reap-prune flag: {arg}"));
        }
        i += 1;
    }
    let src = src.ok_or_else(|| "reap-prune requires --src <in.safetensors>".to_string())?;
    let dst = dst.ok_or_else(|| "reap-prune requires --dst <out.safetensors>".to_string())?;
    let num_experts =
        num_experts.ok_or_else(|| "reap-prune requires --num-experts <E>".to_string())?;
    let keep_csv =
        keep_csv.ok_or_else(|| "reap-prune requires --keep-indices <csv>".to_string())?;
    let mut keep_indices = Vec::new();
    for part in keep_csv.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            let idx = trimmed
                .parse::<usize>()
                .map_err(|_| format!("invalid expert index `{trimmed}` in --keep-indices"))?;
            keep_indices.push(idx);
        }
    }
    let plan = leansonic_core::reap_prune::ReapKeepPlan::new(num_experts, top_k, keep_indices)?;
    let report = leansonic_core::reap_prune::prune_safetensors_binary_slice(&src, &dst, &plan)?;
    println!(
        "[REAP #1146] Pruned {} -> {} experts | sliced={} split_kept={} split_pruned={} verbatim={} | SHA-256 verified: {} expert slices + {} verbatim tensors (100% byte-identical) | bytes: {} -> {}",
        report.num_experts_before,
        report.num_experts_after,
        report.stacked_tensors_sliced,
        report.split_expert_tensors_kept,
        report.split_expert_tensors_pruned,
        report.verbatim_tensors_preserved,
        report.verified_expert_slices_sha256,
        report.verified_verbatim_tensors_sha256,
        report.input_tensor_bytes,
        report.output_tensor_bytes,
    );
    Ok(())
}

#[cfg(test)]
mod engram_ssd_source_cli_tests_850 {
    use std::sync::Mutex;

    /// Process-wide lock serializing CLI tests that read or mutate `LEANSONIC_*` environment
    /// variables (`Issue #1052`), preventing parallel `--test-threads > 1` interference between
    /// `LEANSONIC_TOP_K`, `LEANSONIC_CERT_HEAD_TOPK`, and `LEANSONIC_PROMPT_PARK_DISK_GIB`.
    static CLI_ENV_LOCK: Mutex<()> = Mutex::new(());

    struct CliEnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl CliEnvGuard {
        fn acquire(keys: &[&'static str]) -> Self {
            let lock = CLI_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = Vec::with_capacity(keys.len());
            for &k in keys {
                saved.push((k, std::env::var(k).ok()));
                std::env::remove_var(k);
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for CliEnvGuard {
        fn drop(&mut self) {
            for (k, prev) in self.saved.drain(..) {
                match prev {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn cli_engram_ssd_source_validation_rejects_empty_and_preserves_valid_850() {
        use leansonic_core::engram_ssd::validate_engram_ssd_source_value;
        use std::path::PathBuf;

        // Both `--engram-ssd-source=` and `--engram-ssd-source ""` pass `""` -> MUST fail closed!
        assert!(validate_engram_ssd_source_value("").is_err());
        assert_eq!(
            validate_engram_ssd_source_value("sample").unwrap(),
            PathBuf::from("sample")
        );
        assert_eq!(
            validate_engram_ssd_source_value(" ").unwrap(),
            PathBuf::from(" ")
        );
    }

    #[test]
    fn serve_prompt_park_mode_and_disk_dir_fail_closed_846() {
        let _env_guard = CliEnvGuard::acquire(&[
            "LEANSONIC_PROMPT_PARK_DISK_GIB",
            "LEANSONIC_TOP_K",
            "LEANSONIC_CERT_HEAD_TOPK",
        ]);
        let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
        // Invalid --prompt-park-mode fails closed immediately
        let err = super::cmd_serve(&s(&["--prompt-park-mode", "bogus"])).unwrap_err();
        assert!(err.contains("invalid --prompt-park-mode"));
        // Empty --prompt-park-disk-dir fails closed immediately
        let err = super::cmd_serve(&s(&["--prompt-park-disk-dir", ""])).unwrap_err();
        assert!(err.contains("non-empty"));
        // Invalid --prompt-park-disk-gib fails closed immediately
        let err = super::cmd_serve(&s(&["--prompt-park-disk-gib", "abc"])).unwrap_err();
        assert!(err.contains("invalid --prompt-park-disk-gib"));

        // #864: ConfigSchema SSOT parity (`memory.prompt_park_disk_gib`: NatRange(0, 1024), default 32)
        {
            use leansonic_core::generated_config_schema::{
                ConfigDefault, ConfigDomain, CONFIG_SCHEMA,
            };
            use leansonic_core::sticky_slot::{
                parse_prompt_park_disk_gib, resolve_prompt_park_disk_gib,
                PROMPT_PARK_DISK_GIB_DEFAULT, PROMPT_PARK_DISK_GIB_MAX, PROMPT_PARK_DISK_GIB_MIN,
            };
            let meta = CONFIG_SCHEMA
                .iter()
                .find(|p| p.group == "memory" && p.name == "prompt_park_disk_gib")
                .expect("memory.prompt_park_disk_gib must exist in CONFIG_SCHEMA");
            assert_eq!(meta.cli_flag, "--prompt-park-disk-gib");
            assert_eq!(meta.legacy_env_var, "LEANSONIC_PROMPT_PARK_DISK_GIB");
            assert_eq!(
                meta.domain,
                ConfigDomain::NatRange(
                    PROMPT_PARK_DISK_GIB_MIN as u64,
                    PROMPT_PARK_DISK_GIB_MAX as u64
                )
            );
            assert_eq!(
                meta.default_val,
                ConfigDefault::Nat(PROMPT_PARK_DISK_GIB_DEFAULT as u64)
            );

            // Both CLI and env accept 0 and 1024, unset defaults to 32, CLI overrides env
            assert_eq!(parse_prompt_park_disk_gib("0").unwrap(), 0);
            assert_eq!(parse_prompt_park_disk_gib("1024").unwrap(), 1024);
            assert_eq!(resolve_prompt_park_disk_gib(None, None).unwrap(), 32);
            assert_eq!(resolve_prompt_park_disk_gib(None, Some("0")).unwrap(), 0);
            assert_eq!(
                resolve_prompt_park_disk_gib(None, Some("1024")).unwrap(),
                1024
            );
            assert_eq!(
                resolve_prompt_park_disk_gib(Some(64), Some("1025")).unwrap(),
                64
            );
            assert_eq!(
                resolve_prompt_park_disk_gib(Some(0), Some("bad")).unwrap(),
                0
            );

            // Both CLI and env reject 1025, huge values, negative, empty, non-numeric
            for bad in [
                "1025",
                "18446744073709551615",
                "99999999999999999999",
                "-1",
                "bad",
                "",
            ] {
                assert!(
                    parse_prompt_park_disk_gib(bad).is_err(),
                    "parse must reject `{bad}`"
                );
                assert!(
                    resolve_prompt_park_disk_gib(None, Some(bad)).is_err(),
                    "env resolve must reject `{bad}`"
                );
                let cli_err = super::cmd_serve(&s(&["--prompt-park-disk-gib", bad])).unwrap_err();
                assert!(
                    cli_err.contains("--prompt-park-disk-gib"),
                    "cmd_serve CLI must reject `{bad}`, got: {cli_err}"
                );
            }

            // Live env path in cmd_serve rejects out-of-range & non-numeric before opening dir
            let prev_env = std::env::var("LEANSONIC_PROMPT_PARK_DISK_GIB").ok();
            let probe_dir = std::env::temp_dir().join(format!(
                "leansonic_864_should_not_exist_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&probe_dir);
            for bad in ["1025", "18446744073709551615", "bad", ""] {
                std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", bad);
                let env_err =
                    super::cmd_serve(&s(&["--prompt-park-disk-dir", probe_dir.to_str().unwrap()]))
                        .unwrap_err();
                assert!(
                    env_err.contains("LEANSONIC_PROMPT_PARK_DISK_GIB"),
                    "cmd_serve env must reject `{bad}`, got: {env_err}"
                );
                assert!(
                    !probe_dir.exists(),
                    "cmd_serve must reject `{bad}` BEFORE opening disk dir"
                );
            }
            // Valid CLI overrides invalid env and reaches weights check
            std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", "bad");
            let ok_override = super::cmd_serve(&s(&[
                "--prompt-park-disk-gib=1024",
                "-w",
                "/nonexistent_weights_864",
            ]))
            .unwrap_err();
            assert!(
                !ok_override.contains("prompt-park-disk-gib")
                    && !ok_override.contains("unrecognized"),
                "valid CLI 1024 should override env and reach weights check, got: {ok_override}"
            );
            match prev_env {
                Some(v) => std::env::set_var("LEANSONIC_PROMPT_PARK_DISK_GIB", v),
                None => std::env::remove_var("LEANSONIC_PROMPT_PARK_DISK_GIB"),
            }
        }
        // On Linux with /dev/shm as tmpfs, `--prompt-park-disk-dir /dev/shm/...` fails closed BEFORE dir creation
        #[cfg(target_os = "linux")]
        {
            let probe = format!("/dev/shm/leansonic_serve_tmpfs_846_{}", std::process::id());
            let err = super::cmd_serve(&s(&[
                "--prompt-park-mode",
                "auto",
                "--prompt-park-disk-dir",
                &probe,
            ]))
            .unwrap_err();
            assert!(err.contains("tmpfs") || err.contains("ramfs") || err.contains("weights"));
            assert!(!std::path::Path::new(&probe).exists());
        }
    }

    #[test]
    fn cli_and_env_top_k_matches_config_schema_837() {
        use leansonic_core::certified_head::{
            parse_sampling_top_k, resolve_sampling_top_k_value, SAMPLING_TOP_K_DEFAULT,
            SAMPLING_TOP_K_MAX, SAMPLING_TOP_K_MIN,
        };
        use leansonic_core::generated_config_schema::{ConfigDefault, ConfigDomain, CONFIG_SCHEMA};

        // 1. Verify exact parity with Lean 4 SSOT CONFIG_SCHEMA (`speculative.sampling_top_k`)
        let meta = CONFIG_SCHEMA
            .iter()
            .find(|p| p.group == "speculative" && p.name == "sampling_top_k")
            .expect("speculative.sampling_top_k must exist in CONFIG_SCHEMA");
        assert_eq!(meta.cli_flag, "--top-k");
        assert_eq!(meta.legacy_env_var, "LEANSONIC_TOP_K");
        assert_eq!(
            meta.domain,
            ConfigDomain::NatRange(SAMPLING_TOP_K_MIN as u64, SAMPLING_TOP_K_MAX as u64)
        );
        assert_eq!(
            meta.default_val,
            ConfigDefault::Nat(SAMPLING_TOP_K_DEFAULT as u64)
        );

        // 2. Unit parser & env validator boundaries
        assert_eq!(parse_sampling_top_k("1").unwrap(), 1);
        assert_eq!(parse_sampling_top_k("16").unwrap(), 16);
        assert_eq!(parse_sampling_top_k("64").unwrap(), 64);
        assert!(parse_sampling_top_k("0").is_err());
        assert!(parse_sampling_top_k("65").is_err());
        assert!(parse_sampling_top_k("-1").is_err());
        assert!(parse_sampling_top_k("abc").is_err());
        assert!(parse_sampling_top_k("").is_err());
        assert_eq!(resolve_sampling_top_k_value(None).unwrap(), 64);
        assert_eq!(resolve_sampling_top_k_value(Some("")).unwrap(), 64);
        assert_eq!(resolve_sampling_top_k_value(Some("20")).unwrap(), 20);
        assert!(resolve_sampling_top_k_value(Some("0")).is_err());
        assert!(resolve_sampling_top_k_value(Some("65")).is_err());

        // 3. Direct subcommand CLI parsing (`cmd_prompt`, `cmd_bench`, `cmd_serve`)
        let _env_guard = CliEnvGuard::acquire(&[
            "LEANSONIC_TOP_K",
            "LEANSONIC_CERT_HEAD_TOPK",
            "LEANSONIC_PROMPT_PARK_DISK_GIB",
        ]);

        let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_string()).collect() };
        // Out-of-range --top-k fails closed with range error (NOT unrecognized flag!)
        for bad in ["0", "65", "nope"] {
            let e_p = super::cmd_prompt(&s(&["--top-k", bad, "-p", "hi"])).unwrap_err();
            assert!(
                e_p.contains("--top-k"),
                "cmd_prompt must validate --top-k={bad}, got: {e_p}"
            );
            assert!(!e_p.contains("unrecognized"), "got: {e_p}");

            let e_b = super::cmd_bench(&s(&["--top-k", bad])).unwrap_err();
            assert!(
                e_b.contains("--top-k"),
                "cmd_bench must validate --top-k={bad}, got: {e_b}"
            );
            assert!(!e_b.contains("unrecognized"), "got: {e_b}");

            let e_s = super::cmd_serve(&s(&["--top-k", bad])).unwrap_err();
            assert!(
                e_s.contains("--top-k"),
                "cmd_serve must validate --top-k={bad}, got: {e_s}"
            );
            assert!(!e_s.contains("unrecognized"), "got: {e_s}");
        }
        // Out-of-range LEANSONIC_TOP_K env fails closed before weights load
        std::env::set_var("LEANSONIC_TOP_K", "0");
        let env_err = super::cmd_prompt(&s(&["-w", "/nonexistent_weights_dir_837", "-p", "test"]))
            .unwrap_err();
        assert!(
            env_err.contains("out-of-range --top-k / LEANSONIC_TOP_K"),
            "invalid LEANSONIC_TOP_K env must fail closed, got: {env_err}"
        );
        std::env::remove_var("LEANSONIC_TOP_K");

        // Valid --top-k=16 / --top-k 16 reaches weights check (never unrecognized flag!)
        let ok_p = super::cmd_prompt(&s(&[
            "--cert-head-topk",
            "--top-k",
            "16",
            "-w",
            "/nonexistent_weights_dir_837",
            "-p",
            "test",
        ]))
        .unwrap_err();
        assert!(
            !ok_p.contains("unrecognized") && !ok_p.contains("--top-k"),
            "cmd_prompt should accept --top-k 16 and reach weights check, got: {ok_p}"
        );
        let ok_b = super::cmd_bench(&s(&[
            "--cert-head-topk",
            "--top-k=16",
            "-w",
            "/nonexistent_weights_dir_837",
        ]))
        .unwrap_err();
        assert!(
            !ok_b.contains("unrecognized") && !ok_b.contains("--top-k"),
            "cmd_bench should accept --top-k=16 and reach tokens/weights check, got: {ok_b}"
        );
        let ok_s = super::cmd_serve(&s(&[
            "--cert-head-topk",
            "--top-k=16",
            "-w",
            "/nonexistent_weights_dir_837",
        ]))
        .unwrap_err();
        assert!(
            !ok_s.contains("unrecognized") && !ok_s.contains("--top-k"),
            "cmd_serve should accept --top-k=16 and reach weights check, got: {ok_s}"
        );
    }
}
