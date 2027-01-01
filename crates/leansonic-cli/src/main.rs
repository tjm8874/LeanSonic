mod cmd_bench;
mod cmd_serve;
use cmd_bench::*;
use cmd_serve::*;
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
mod serve_qwen38;
mod serve_qwen4;
mod serve_solo_backends;
use serve_solo_backends::{
    InklingGpuServingBackend, Qwen4GpuServingBackend, QwenGpuServingBackend,
};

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
#[cfg(test)]
use leansonic_core::qwen_bpe::QWEN_TOK_THINK_CLOSE;
use leansonic_core::qwen_bpe::{
    is_qwen_thinking_disabled_effort, QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END,
};
use leansonic_core::serving::{
    execute_generation_on_slot, json_escape, run_single_prompt, GenerationRequest, ServingBackend,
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

/// Lean 4 SSOT `#1668` CLI boundary clamps (`--max-tokens`, `--seqs`, `--ctx`).
#[inline]
pub(crate) fn sanitize_cli_limits_1668(
    max_tokens: usize,
    seqs: usize,
    ctx: usize,
) -> Result<(usize, usize), String> {
    if !leansonic_core::generated_low_ir::cli_ctx_valid_1668_ir(ctx as u64) {
        return Err(format!(
            "invalid context length {ctx} (must lie in [64, 1_048_576])"
        ));
    }
    let mt = leansonic_core::generated_low_ir::cli_max_tokens_clamp_1668_ir(
        max_tokens as u64,
        ctx as u64,
    ) as usize;
    let sq = leansonic_core::generated_low_ir::cli_seqs_clamp_1668_ir(seqs as u64) as usize;
    Ok((mt, sq))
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
pub(crate) fn write_utf8_prefix(out: &mut impl Write, bytes: &[u8]) -> io::Result<usize> {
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

/// Issue `#1581`: Re-exported from shared `leansonic_core::serving::channel_dialects` so all
/// 6 models share verified channel decoders and `cli/main.rs` remains a thin dispatch entrypoint.
pub(crate) use leansonic_core::serving::{
    ActiveChannel, InklingChannelDecoder, QwenChannelDecoder,
};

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
    let (mut max_tokens, _) = sanitize_cli_limits_1668(64, 1, 8192)?;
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
    let mut dory2_num_loops: usize =
        leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_LOOPS_1681_SSOT;
    let mut dory2_draft_loops: usize =
        leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_DRAFT_LOOPS_1681_SSOT;
    let mut dory2_kv_mode = leansonic_core::dory2_gpu::Dory2KvMode::PerLoop;

    let mut i = 0usize;
    while leansonic_core::generated_low_ir::cli_arg_idx_lt_1668_ir(i as u64, args.len() as u64) {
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
                dory2_kv_mode = parse_dory2_kv_mode_flag(raw)?;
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
        if is_dory2_weights_path(dir) {
            let enable_thinking = !is_qwen_thinking_disabled_effort(&effort);
            let init_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(16384)
                .max(max_tokens + 1024);
            let mut gpu = leansonic_core::dory2_gpu::Dory2GpuEngine::load_from_path(dir, init_ctx)?;
            gpu.set_num_loops(dory2_num_loops)?;
            gpu.set_kv_mode(dory2_kv_mode);
            gpu.set_draft_loops(dory2_draft_loops)?;
            let formatted = gpu.tokenizer().format_chat_turns(
                &[leansonic_core::serving::ChatTurnRef {
                    role: "user",
                    content: &prompt_text,
                    reasoning_content: "",
                    tool_calls: &[],
                }],
                &[],
                None,
                enable_thinking,
            );
            let prompt_ids = gpu.tokenizer().encode(&formatted);
            if prompt_ids.len() + max_tokens >= gpu.max_ctx() {
                return Err(format!(
                    "prompt_tokens ({}) + max_tokens ({max_tokens}) exceeds LEANSONIC_CTX ({})",
                    prompt_ids.len(),
                    gpu.max_ctx()
                ));
            }
            let spec_gamma = leansonic_core::generated_low_ir::dory2_bench_spec_gamma_1681_ir(
                spec_auto,
                spec_opt.is_some(),
                spec_opt
                    .unwrap_or(leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_GAMMA_1681_SSOT)
                    as u64,
                dory2_num_loops as u64,
                dory2_draft_loops as u64,
            ) as usize;
            let use_spec = spec_gamma > 0;
            let vocab_size = gpu
                .tokenizer()
                .vocab_size()
                .min(leansonic_core::generated_spec::DORY2_VOCAB_1423_SSOT);
            let mut vocab_bytes = Vec::with_capacity(vocab_size);
            for id in 0..vocab_size {
                vocab_bytes.push(gpu.tokenizer().decode_token_bytes(id as u32).to_vec());
            }
            let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
            let (mut turn_sf, _dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
                script_filter,
                &prompt_text,
                &sf_cache,
                leansonic_core::generated_spec::DORY2_VOCAB_1423_SSOT,
                |id| leansonic_core::generated_low_ir::dory2_tok_is_special_id_1465_ir(id as u64),
                |id| {
                    vocab_bytes
                        .get(id as usize)
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                },
            );
            let sf_enabled = turn_sf.is_enabled();
            let t_pf = Instant::now();
            let mut first_tok = gpu.prefill_tokens(&prompt_ids, use_spec)?;
            if sf_enabled {
                first_tok = turn_sf.filter_and_observe_token(
                    first_tok,
                    leansonic_core::dory2_gpu::DORY2_TOK_IM_END,
                    |id| {
                        leansonic_core::generated_low_ir::dory2_tok_is_special_id_1465_ir(id as u64)
                    },
                    |id| {
                        vocab_bytes
                            .get(id as usize)
                            .map(Vec::as_slice)
                            .unwrap_or(&[])
                    },
                    || gpu.read_last_logits(),
                )?;
            }
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let t_dec = Instant::now();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut in_think = enable_thinking;
            let mut reasoning_ids = Vec::new();
            let mut visible_ids = Vec::new();
            let mut streamer = serve_dory2::Dory2ChannelStreamer1681::new(&vocab_bytes, false);
            let mut printed_think_open = false;
            let mut rf = |eng: &leansonic_core::dory2_gpu::Dory2GpuEngine,
                          row: usize,
                          cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    leansonic_core::dory2_gpu::DORY2_TOK_IM_END,
                    |id| {
                        leansonic_core::generated_low_ir::dory2_tok_is_special_id_1465_ir(id as u64)
                    },
                    |id| {
                        vocab_bytes
                            .get(id as usize)
                            .map(Vec::as_slice)
                            .unwrap_or(&[])
                    },
                    || eng.read_verify_row_logits_1685(row),
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilter1685<
                '_,
                leansonic_core::dory2_gpu::Dory2GpuEngine,
                usize,
            > = if sf_enabled { Some(&mut rf) } else { None };
            let (gen, hit_stop, _stats) = gpu.decode_loop_draft_streaming_with_filter_1685(
                first_tok,
                max_tokens,
                spec_gamma.max(1),
                &leansonic_core::dory2_gpu::DORY2_STOP_TOKENS,
                &cancel,
                use_spec,
                None,
                rf_opt,
                |tok_id| {
                    if tok_id == leansonic_core::dory2_gpu::DORY2_TOK_THINK {
                        in_think = true;
                        return;
                    }
                    if tok_id == leansonic_core::dory2_gpu::DORY2_TOK_THINK_END {
                        if in_think && !emit_json && show_thinking && printed_think_open {
                            print!("\n</think>\n\n");
                            let _ = io::stdout().flush();
                        }
                        in_think = false;
                        return;
                    }
                    if in_think {
                        reasoning_ids.push(tok_id);
                        streamer.on_reasoning_token(tok_id, &mut |ev| {
                            if !emit_json && show_thinking {
                                if let leansonic_core::serving::StreamDelta::Reasoning(s) = ev {
                                    if !printed_think_open {
                                        println!("<think>");
                                        printed_think_open = true;
                                    }
                                    print!("{s}");
                                    let _ = io::stdout().flush();
                                }
                            }
                        });
                    } else {
                        visible_ids.push(tok_id);
                        streamer.on_visible_token(tok_id, &mut |ev| {
                            if !emit_json {
                                if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
                                    print!("{s}");
                                    let _ = io::stdout().flush();
                                }
                            }
                        });
                    }
                },
            )?;
            let (r_txt, v_txt, _) = streamer.finalize(&[], false, &mut |ev| match ev {
                leansonic_core::serving::StreamDelta::Reasoning(s)
                    if !emit_json && show_thinking =>
                {
                    if !printed_think_open {
                        println!("<think>");
                        printed_think_open = true;
                    }
                    print!("{s}");
                    let _ = io::stdout().flush();
                }
                leansonic_core::serving::StreamDelta::Visible(s) if !emit_json => {
                    print!("{s}");
                    let _ = io::stdout().flush();
                }
                _ => {}
            });
            let dec_s = t_dec.elapsed().as_secs_f64();
            let emitted = gen.len();
            let dec_toks = emitted.saturating_sub(1);
            let dec_tps = if dec_s > 0.0 && dec_toks > 0 {
                dec_toks as f64 / dec_s
            } else {
                0.0
            };
            if emit_json {
                let finish = if hit_stop { "stop" } else { "length" };
                println!(
                    "{{\"model\":\"nvidia-nemotron-labs-dory2.0-4b\",\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_ms\":{:.2},\"decode_tok_s\":{:.1},\"finish_reason\":\"{}\",\"reasoning_content\":{:?},\"content\":{:?}}}",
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
                    "[dory2] K={} spec={} prompt={} tok prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.2}s, stop={})",
                    dory2_num_loops,
                    if use_spec { "loop_draft" } else { "0" },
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
            let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
            let (mut turn_sf, _dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
                script_filter,
                &prompt_text,
                &sf_cache,
                leansonic_core::generated_spec::NC_VOCAB_SSOT,
                |id| id < 1000,
                |id| tok.decode_token_bytes(id),
            );
            let sf_enabled = turn_sf.is_enabled();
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
            let mut rf = |eng: &mut NemoChonkGpuEngine, row_opt: Option<usize>, cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    TEKKEN_STOP_TOKENS[0],
                    |id| id < 1000,
                    |id| tok.decode_token_bytes(id),
                    || eng.compute_verify_row_logits_1685(row_opt.unwrap_or(0)),
                )
            };
            let rf_opt: leansonic_core::serving::RowScriptFilterMut1685<
                '_,
                NemoChonkGpuEngine,
                Option<usize>,
            > = if sf_enabled { Some(&mut rf) } else { None };
            let (emitted, hit_stop) = gpu.decode_streaming_with_filter_1685(
                first_tok,
                max_tokens,
                &TEKKEN_STOP_TOKENS,
                &cancel,
                rf_opt,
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
            let want_df2 = spec_auto || spec_opt != Some(0);
            let mut gpu =
                MuseGlimmerGpuEngine::load_from_dir_with_hints(dir, max_ctx, want_df2, 1)?;
            let has_df2 = if want_df2 {
                gpu.load_dflash2_from_dir(dir)?
            } else {
                false
            };
            let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
            let (mut turn_sf, _dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
                script_filter,
                &prompt_text,
                &sf_cache,
                leansonic_core::generated_spec::MG_VOCAB_SSOT,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
            );
            let sf_enabled = turn_sf.is_enabled();
            let t_pf = Instant::now();
            let first_tok = gpu.prefill_tokens(&prompt_ids)?;
            let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let t_dec = Instant::now();
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let mut dec = serve_muse_glimmer::MgChannelDecoder::new();
            let mut in_think_hdr = false;
            let mut printed_visible = false;
            let mut rf = |eng: &MuseGlimmerGpuEngine, row_opt: Option<usize>, cand: u32| {
                turn_sf.filter_and_observe_token(
                    cand,
                    serve_muse_glimmer::MG_STOP_TOKENS[0],
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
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
            let (emitted, hit_stop, acc_drafts, cycles) = gpu.decode_streaming_with_filter_1685(
                first_tok,
                max_tokens,
                has_df2,
                &serve_muse_glimmer::MG_STOP_TOKENS,
                &cancel,
                rf_opt,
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
                                leansonic_core::serving::StreamDelta::Keepalive
                                | leansonic_core::serving::StreamDelta::ToolCallStart { .. }
                                | leansonic_core::serving::StreamDelta::ToolCallArgs { .. } => {}
                            }
                        }
                    });
                    true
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
            let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
            let (mut turn_sf, dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
                script_filter,
                &prompt_text,
                &sf_cache,
                leansonic_core::qwen4_gpu::Q4_VOCAB,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
            );
            if script_filter != leansonic_core::serving::ScriptFilterMode::Off {
                eprintln!(
                    "[leansonic -p] --script-filter={} variant={} active={} (masked {dis}/{} tokens)",
                    script_filter.as_str(),
                    turn_sf.guard.target_variant().as_str(),
                    turn_sf.is_mask_active(),
                    leansonic_core::qwen4_gpu::Q4_VOCAB,
                );
                if let Some(bs) = turn_sf.active_bitset() {
                    gpu.set_allow_bitset(bs)?;
                }
            }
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
                if turn_sf.observe_emitted_token(
                    next,
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
                ) {
                    if let Some(bs) = turn_sf.active_bitset() {
                        gpu.set_allow_bitset(bs)?;
                    } else {
                        gpu.clear_allow_bitset();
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
                            if turn_sf.observe_emitted_token(
                                etok,
                                |id| tok.is_special_token(id),
                                |id| tok.decode_token_bytes(id),
                            ) {
                                if let Some(bs) = turn_sf.active_bitset() {
                                    gpu.set_allow_bitset(bs)?;
                                } else {
                                    gpu.clear_allow_bitset();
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
            let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
            let (mut turn_sf, _dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
                script_filter,
                &prompt_text,
                &sf_cache,
                leansonic_core::qwen38_gpu::Q38_VOCAB,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
            );
            let sf_enabled = turn_sf.is_enabled();
            let mut early_emitted_first = false;
            let (mut next, first_draft, prefill_ms) =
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
                            if !sf_enabled && max_tokens > 0 && !stops.contains(&tok1) {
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
            if sf_enabled && max_tokens > 0 {
                next = turn_sf.filter_and_observe_token(
                    next,
                    QWEN_TOK_IM_END,
                    |id| tok.is_special_token(id),
                    |id| tok.decode_token_bytes(id),
                    || gpu.read_last_logits(),
                )?;
            }
            let t_gen = Instant::now();
            let mut on_tok = |tok_id: u32| {
                if early_emitted_first {
                    early_emitted_first = false;
                    return;
                }
                emit_tok(tok_id);
            };
            let cancel_flag = std::sync::atomic::AtomicBool::new(false);
            let generated = if let (Some(mtp), Some(dmtp)) = (mtp_opt.as_mut(), dmtp_opt.as_mut()) {
                let mut rf = |eng: &Qwen38GpuEngine, row: usize, cand: u32| {
                    turn_sf.filter_and_observe_token(
                        cand,
                        QWEN_TOK_IM_END,
                        |id| tok.is_special_token(id),
                        |id| tok.decode_token_bytes(id),
                        || {
                            let mut logits = vec![0.0f32; leansonic_core::qwen38_gpu::Q38_VOCAB];
                            eng.copy_verify_logits_row(row, &mut logits)?;
                            Ok(logits)
                        },
                    )
                };
                let rf_opt: leansonic_core::serving::RowScriptFilter1685<
                    '_,
                    Qwen38GpuEngine,
                    usize,
                > = if sf_enabled { Some(&mut rf) } else { None };
                leansonic_core::qwen38_dmtp::dmtp_spec_decode_tokens_cancellable_with_filter_1685(
                    &mut gpu,
                    mtp,
                    dmtp,
                    refs,
                    &prompt_ids,
                    next,
                    first_draft,
                    max_tokens,
                    &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    Some(&cancel_flag),
                    &mut spec_stats,
                    rf_opt,
                    &mut on_tok,
                )?
            } else if let Some(mtp) = mtp_opt.as_mut() {
                let mut rf = |eng: &Qwen38GpuEngine, row: usize, cand: u32| {
                    turn_sf.filter_and_observe_token(
                        cand,
                        QWEN_TOK_IM_END,
                        |id| tok.is_special_token(id),
                        |id| tok.decode_token_bytes(id),
                        || {
                            let mut logits = vec![0.0f32; leansonic_core::qwen38_gpu::Q38_VOCAB];
                            eng.copy_verify_logits_row(row, &mut logits)?;
                            Ok(logits)
                        },
                    )
                };
                let rf_opt: leansonic_core::serving::RowScriptFilter1685<
                    '_,
                    Qwen38GpuEngine,
                    usize,
                > = if sf_enabled { Some(&mut rf) } else { None };
                if spec_auto {
                    leansonic_core::qwen38_mtp::spec_decode_tokens_auto_with_filter_1685(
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
                        rf_opt,
                        &mut on_tok,
                    )?
                } else {
                    leansonic_core::qwen38_mtp::spec_decode_tokens_with_filter_1685(
                        &mut gpu,
                        mtp,
                        refs,
                        next,
                        first_draft,
                        max_tokens,
                        spec_k,
                        &[QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                        &mut spec_stats,
                        rf_opt,
                        &mut on_tok,
                    )?
                }
            } else if sf_enabled {
                let mut cur = next;
                let mut out = Vec::with_capacity(max_tokens);
                while out.len() < max_tokens && !stops.contains(&cur) {
                    out.push(cur);
                    on_tok(cur);
                    if out.len() >= max_tokens {
                        break;
                    }
                    let raw_cur = gpu.forward_greedy_token(cur)?;
                    cur = turn_sf.filter_and_observe_token(
                        raw_cur,
                        QWEN_TOK_IM_END,
                        |id| tok.is_special_token(id),
                        |id| tok.decode_token_bytes(id),
                        || gpu.read_last_logits(),
                    )?;
                }
                out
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

        let tok = TiktokenBpe::from_model_dir(dir)
            .map_err(|e| format!("load tiktoken from {}: {e}", dir.display()))?;
        let prompt_ids = tok.format_inkling2_chat(&prompt_text, &effort);
        let max_ctx = env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let has_neural_drafter = dir.join("mtp.safetensors").exists()
            || leansonic_core::blocks::spec::dflash2_compact_host::find_dflash2(dir).is_some();
        let default_spec = if has_neural_drafter {
            leansonic_core::generated_spec::INK2_SPEC_AUTO_C1_MAX_K_1709_SSOT
        } else {
            0
        };
        let explicit_spec = if spec_auto {
            None
        } else {
            spec_opt.or_else(|| {
                env::var("LEANSONIC_SPEC_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
        };
        let spec_k = leansonic_core::generated_low_ir::ink2_cli_spec_auto_k_1709_ir(
            spec_auto,
            has_neural_drafter,
            1,
            explicit_spec.unwrap_or(default_spec) as u64,
        ) as usize;
        let mut gpu =
            Inkling2GpuEngine::load_for_prompt(dir, max_ctx, true, spec_k, prompt_ids.len())?;
        maybe_attach_memt_from_env(&mut gpu)?;

        let sf_cache = leansonic_core::serving::CjkScriptBitsetCache::new();
        let (mut turn_sf, _dis) = leansonic_core::serving::TurnScriptFilter::for_prompt(
            script_filter,
            &prompt_text,
            &sf_cache,
            leansonic_core::inkling2_gpu::VOCAB,
            |id| tok.is_special_token(id),
            |id| tok.decode_token_bytes(id),
        );
        let sf_enabled = turn_sf.is_enabled();
        let (mut next, prefill_ms) = gpu.prefill_tokens(&prompt_ids)?;
        if sf_enabled && max_tokens > 0 {
            next = turn_sf.filter_and_observe_token(
                next,
                TOK_END_SAMPLING,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
                || gpu.read_last_logits(),
            )?;
        }
        let t_gen = Instant::now();
        let mut dec = InklingChannelDecoder::new();
        let mut vis_stream_cursor = 0usize;
        let mut think_stream_cursor = 0usize;
        let mut stdout = io::stdout();
        let mut stderr = io::stderr();
        let mut stream_status = Ok(());
        let mut rf = |eng: &Inkling2GpuEngine, row: Option<usize>, cand: u32| {
            turn_sf.filter_and_observe_token(
                cand,
                TOK_END_SAMPLING,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
                || eng.read_batch_row_logits_1685(row),
            )
        };
        let rf_opt: leansonic_core::serving::RowScriptFilter1685<
            '_,
            Inkling2GpuEngine,
            Option<usize>,
        > = if sf_enabled { Some(&mut rf) } else { None };
        let (generated, terminal_tok) = gpu.generate_greedy_tokens_with_filter_1685(
            next,
            max_tokens,
            Some(TOK_END_SAMPLING),
            &prompt_ids,
            rf_opt,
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
        script_filter: if script_filter == leansonic_core::serving::ScriptFilterMode::Off {
            None
        } else {
            Some(script_filter)
        },
        num_loops: None,
        cache_salt: None,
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
        cache_salt: None,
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
    while leansonic_core::generated_low_ir::cli_arg_idx_lt_1668_ir(i as u64, args.len() as u64) {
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
        } else if a == "--basin-kv-tier" {
            if let Some(v) = raw_args.get(i + 1) {
                if let Err(e) = leansonic_core::basin_kv::BasinKvTier::parse(v) {
                    eprintln!("[ERROR] {e}");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_BASIN_KV_TIER", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing tier after `--basin-kv-tier` (expected ram|nvme)");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--basin-kv-tier=") {
            if let Err(e) = leansonic_core::basin_kv::BasinKvTier::parse(v) {
                eprintln!("[ERROR] {e}");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_BASIN_KV_TIER", v);
        } else if a == "--basin-kv-lookahead" {
            if let Some(v) = raw_args.get(i + 1) {
                if v.parse::<usize>().is_err() {
                    eprintln!("[ERROR] invalid `--basin-kv-lookahead` `{v}` (expected 0|1|2)");
                    return ExitCode::FAILURE;
                }
                env::set_var("LEANSONIC_BASIN_KV_LOOKAHEAD", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing value after `--basin-kv-lookahead` (expected 0|1|2)");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--basin-kv-lookahead=") {
            if v.parse::<usize>().is_err() {
                eprintln!("[ERROR] invalid `--basin-kv-lookahead` `{v}` (expected 0|1|2)");
                return ExitCode::FAILURE;
            }
            env::set_var("LEANSONIC_BASIN_KV_LOOKAHEAD", v);
        } else if a == "--basin-kv-nvme-dir" {
            if let Some(v) = raw_args.get(i + 1) {
                env::set_var("LEANSONIC_BASIN_KV_NVME_DIR", v);
                i += 1;
            } else {
                eprintln!("[ERROR] missing directory path after `--basin-kv-nvme-dir`");
                return ExitCode::FAILURE;
            }
        } else if let Some(v) = a.strip_prefix("--basin-kv-nvme-dir=") {
            env::set_var("LEANSONIC_BASIN_KV_NVME_DIR", v);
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
    while leansonic_core::generated_low_ir::cli_arg_idx_lt_1668_ir(i as u64, args.len() as u64) {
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
#[path = "main_cli_tests.rs"]
mod engram_ssd_source_cli_tests_850;
