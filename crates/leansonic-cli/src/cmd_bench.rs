//! `leansonic bench` CLI subcommand and benchmark flag parsers.

use super::*;

/// `--spec <K>` (`0..=31`), `--spec loop_draft` (Dory2.0-4B `gamma = 4`), or `--spec auto`.
pub(crate) fn parse_spec_flag(raw: &str) -> Result<(Option<usize>, bool), String> {
    if raw == "auto" {
        // MTP depth cap for `auto`: `W = 8` for MTP models; Inkling-2 promotes `spec_auto` to `31` (#1709).
        return Ok((Some(8), true));
    }
    if raw.eq_ignore_ascii_case("loop_draft") {
        return Ok((
            Some(leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_GAMMA_1681_SSOT),
            false,
        ));
    }
    raw.parse::<usize>()
        .map(|k| (Some(k), false))
        .map_err(|_| format!("invalid --spec: {raw} (expected 0..=31, `loop_draft`, or `auto`)"))
}

pub(crate) fn is_dory2_weights_path(dir: &Path) -> bool {
    leansonic_core::dory2_gpu::is_dory2_gguf(dir)
        || (dir.is_dir()
            && (dir
                .join("NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf")
                .is_file()
                || dir
                    .join("NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf")
                    .is_file()))
}

pub(crate) fn parse_dory2_kv_mode_flag(
    raw: &str,
) -> Result<leansonic_core::dory2_gpu::Dory2KvMode, String> {
    match raw {
        "per_loop" => Ok(leansonic_core::dory2_gpu::Dory2KvMode::PerLoop),
        "last_loop" => Ok(leansonic_core::dory2_gpu::Dory2KvMode::LastLoop),
        other => Err(format!(
            "invalid --recurrent-kv-mode: {other} (expected per_loop or last_loop)"
        )),
    }
}

pub(crate) fn parse_bench_tokens(spec: &str) -> Result<Vec<u32>, String> {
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

pub(crate) fn cmd_bench(args: &[String]) -> Result<(), String> {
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
    let mut dory2_num_loops: usize =
        leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_LOOPS_1681_SSOT;
    let mut dory2_draft_loops: usize =
        leansonic_core::generated_spec::DORY2_BENCH_DEFAULT_DRAFT_LOOPS_1681_SSOT;
    let mut dory2_kv_mode = leansonic_core::dory2_gpu::Dory2KvMode::PerLoop;

    let mut i = 0usize;
    while leansonic_core::generated_low_ir::cli_arg_idx_lt_1668_ir(i as u64, args.len() as u64) {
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
            other => return Err(format!("unrecognized `bench` flag `{other}`")),
        }
        i += 1;
    }
    let _ = leansonic_core::certified_head::resolve_sampling_top_k_from_env()?;

    let dir = weights_dir.ok_or("missing --weights <model_dir>")?;
    let dir_path = Path::new(&dir);
    let is_dory2 = is_dory2_weights_path(dir_path);
    let is_qwen = !is_dory2 && is_qwen38_weights_dir(dir_path, "");
    let is_qwen4 = !is_dory2 && is_qwen4_35b_dir(dir_path);
    let is_muse_glimmer = !is_dory2 && is_muse_glimmer_dir(dir_path);
    let is_nemochonk = !is_dory2 && is_nemochonk_dir(dir_path);
    let tspec = tokens_spec.ok_or("missing --tokens <csv|@file|synth:N|chat:@file.txt>")?;
    if is_dory2 {
        let chat_spec = tspec
            .strip_prefix("chat_high:")
            .map(|s| (s, true))
            .or_else(|| tspec.strip_prefix("chat:").map(|s| (s, false)));
        let pre_ids = if chat_spec.is_none() {
            Some(parse_bench_tokens(&tspec)?)
        } else {
            None
        };
        let max_ctx = env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384)
            .max(pre_ids.as_ref().map_or(4096, Vec::len) + n_gen + 64);
        let mut gpu = leansonic_core::dory2_gpu::Dory2GpuEngine::load_from_path(dir_path, max_ctx)?;
        gpu.set_num_loops(dory2_num_loops)?;
        gpu.set_kv_mode(dory2_kv_mode);
        gpu.set_draft_loops(dory2_draft_loops)?;
        gpu.set_use_cuda_graphs(use_graph);
        let prompt_ids = match pre_ids {
            Some(ids) => ids,
            None => {
                let (chat_body, enable_thinking) = chat_spec.unwrap();
                let text = match chat_body.strip_prefix('@') {
                    Some(path) => {
                        std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?
                    }
                    None => chat_body.to_string(),
                };
                let formatted = gpu.tokenizer().format_chat_turns(
                    &[leansonic_core::serving::ChatTurnRef {
                        role: "user",
                        content: text.trim_end(),
                        reasoning_content: "",
                        tool_calls: &[],
                    }],
                    &[],
                    None,
                    enable_thinking,
                );
                let ids = gpu.tokenizer().encode(&formatted);
                if ids.len() + n_gen >= gpu.max_ctx() {
                    return Err(format!(
                        "chat prompt_tokens ({}) + gen ({n_gen}) exceeds LEANSONIC_CTX ({})",
                        ids.len(),
                        gpu.max_ctx()
                    ));
                }
                ids
            }
        };
        let spec_gamma = leansonic_core::generated_low_ir::dory2_bench_spec_gamma_1681_ir(
            spec_auto,
            spec_opt.is_some(),
            spec_opt.unwrap_or(0) as u64,
            dory2_num_loops as u64,
            dory2_draft_loops as u64,
        ) as usize;
        let use_spec = spec_gamma > 0;
        let stop_slice: &[u32] = if stop_eos {
            &leansonic_core::dory2_gpu::DORY2_STOP_TOKENS
        } else {
            &[]
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut last_out = Vec::new();
        for r in 0..repeat {
            gpu.reset()?;
            let t0 = Instant::now();
            let first = gpu.prefill_tokens(&prompt_ids, use_spec)?;
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let (gen, _hit_stop, st) = if n_gen <= 1 {
                (
                    vec![first],
                    false,
                    leansonic_core::dory2_gpu::Dory2SpecStats::default(),
                )
            } else {
                gpu.decode_loop_draft_streaming_with_options_1473(
                    first,
                    n_gen,
                    spec_gamma.max(1),
                    stop_slice,
                    &cancel,
                    use_spec,
                    None,
                    |_| {},
                )?
            };
            let decode_s = t1.elapsed().as_secs_f64();
            let decode_toks = gen.len().saturating_sub(1);
            let decode_tps = if decode_s > 0.0 && decode_toks > 0 {
                decode_toks as f64 / decode_s
            } else {
                0.0
            };
            let extra = if use_spec && st.verify_rounds > 0 {
                let rounds = st.verify_rounds as f64;
                let step_ms = (decode_s * 1000.0) / rounds;
                let accepted_len = (decode_toks as f64) / rounds;
                let accept_pct = if st.total_drafted > 0 {
                    (st.total_accepted as f64 * 100.0) / (st.total_drafted as f64)
                } else {
                    0.0
                };
                format!(
                    " step_ms={step_ms:.2} accepted_len={accepted_len:.2} accept={accept_pct:.1}% rounds={} suffix_rounds={}",
                    st.verify_rounds, st.suffix_rounds
                )
            } else {
                String::new()
            };
            println!(
                "[dory2] rep={}/{} K={} spec={} prefill={:.2}ms ({:.1} tok/s) decode={:.1} tok/s ({} toks in {:.3}s, {:.2} ms/tok){extra}",
                r + 1,
                repeat,
                dory2_num_loops,
                if use_spec {
                    format!("loop_draft(g={spec_gamma})")
                } else {
                    "0".to_string()
                },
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
        let mg_conc: usize = env::var("LEANSONIC_MG_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
            .clamp(1, 16);
        let want_df2 = spec_opt.unwrap_or(0) > 0 || spec_auto;
        let mut gpu =
            MuseGlimmerGpuEngine::load_from_dir_with_hints(dir_path, max_ctx, want_df2, mg_conc)?;
        if !use_graph {
            gpu.set_use_graph(false);
        }
        if mg_conc > 1 {
            gpu.init_slots(mg_conc)?;
            let use_df2 = if want_df2 {
                gpu.load_dflash2_from_dir(dir_path)?
            } else {
                false
            };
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
                let mut steps = 0usize;
                if use_df2 && gpu.can_decode_batch_df2(&slots) {
                    while per_slot.iter().any(|v| v.len() < n_gen)
                        && gpu.can_decode_batch_df2(&slots)
                    {
                        let acc_all = gpu.decode_batch_slots_df2(&slots, &cur_toks)?;
                        steps += 1;
                        for (i, acc) in acc_all.into_iter().enumerate() {
                            for tid in acc {
                                if per_slot[i].len() < n_gen {
                                    per_slot[i].push(tid);
                                }
                                cur_toks[i] = tid;
                            }
                        }
                    }
                } else {
                    for _ in 1..n_gen {
                        let next = gpu.decode_batch_slots(&slots, &cur_toks)?;
                        steps += 1;
                        for (i, &tok) in next.iter().enumerate() {
                            per_slot[i].push(tok);
                        }
                        cur_toks = next;
                    }
                }
                let decode_s = t1.elapsed().as_secs_f64();
                let total_toks: usize = per_slot.iter().map(|v| v.len().saturating_sub(1)).sum();
                let agg_tps = if decode_s > 0.0 {
                    total_toks as f64 / decode_s
                } else {
                    0.0
                };
                let all_equal = per_slot.windows(2).all(|w| w[0] == w[1]);
                println!(
                    "[muse-glimmer C={mg_conc} df2={use_df2}] rep={}/{} prefill_all={:.2}ms decode_agg={:.1} tok/s ({:.1} tok/s/user, {:.2} ms/step, {} toks in {:.3}s, steps={}, slot_parity={})",
                    r + 1,
                    repeat,
                    prefill_ms,
                    agg_tps,
                    agg_tps / (mg_conc as f64),
                    (decode_s * 1000.0) / (steps.max(1) as f64),
                    total_toks,
                    decode_s,
                    steps,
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
                // Issue #1663: Keep `--spec auto` purely linear `5L DFlash-2` when `DFlash-2` is loaded
                // (matching `run` and `serve`, saving `1.6 GiB` VRAM and avoiding `1L MTP` KV commit +
                // tree verify drag unless `--tree-spec` or `linear_dmtp_mode_1663 > 0` is explicit).
                let want_tree = leansonic_core::generated_low_ir::q4_bench_want_mtp_tree_1663_ir(
                    loaded_df2,
                    tree_spec_opt.is_some(),
                    tree_spec_opt.unwrap_or(false),
                    gpu.linear_dmtp_mode_1663 as u64,
                );
                let vram_ok = gpu.spilled_layers == 0
                    && gpu
                        .ctx
                        .mem_info()
                        .is_ok_and(|(free, _)| free >= 2_500_000_000);
                if want_tree && vram_ok {
                    let _ = gpu.load_mtp();
                }
                gpu.tree_spec_enabled = want_tree && gpu.linear_dmtp_mode_1663 == 0;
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
                        let burst_max =
                            leansonic_core::generated_low_ir::q4_bench_spec_burst_max_1663_ir(
                                gpu.has_dflash2(),
                                spec_auto,
                                std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref()
                                    != Some("0"),
                                spec_k as u64,
                            ) as usize;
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
        let explicit_spec = if spec_auto {
            None
        } else {
            spec_opt.or_else(|| {
                env::var("LEANSONIC_SPEC_K")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
        };
        let want_dmtp = drafter_path
            .as_deref()
            .map(Path::new)
            .filter(|p| Qwen38DmtpDrafter::is_dmtp_dir(p));
        let mut spec_k = leansonic_core::generated_low_ir::q38_cli_spec_auto_k_1712_ir(
            spec_auto,
            want_dmtp.is_some(),
            explicit_spec.unwrap_or(0) as u64,
        ) as usize;
        let mut gpu = Qwen38GpuEngine::load_from_dir_for_spec_and_dmtp(
            dir_path,
            max_ctx,
            use_graph,
            spec_k > 0 || want_dmtp.is_some(),
            want_dmtp.is_some(),
        )?;
        let mtp_extra_reserve = if want_dmtp.is_some() {
            leansonic_core::generated_spec::Q38_DMTP_EXTRA_VRAM_RESERVE_BYTES_1712_SSOT
        } else {
            128 << 20
        };
        let mut mtp_opt = if spec_k > 0
            && gpu.supports_batched_verify()
            && Qwen38MtpDrafter::has_mtp_weights(&gpu)
        {
            Some(Qwen38MtpDrafter::load_for_engine_with_reserve(
                &gpu,
                mtp_extra_reserve,
            )?)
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
                    let _ = q38_spec_reserve_verify(
                        &mut gpu,
                        leansonic_core::generated_spec::Q38_SPEC_AUTO_MAX_K_1712_SSOT,
                        true,
                    )?;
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

    let has_neural_drafter = Path::new(&dir).join("mtp.safetensors").exists()
        || leansonic_core::blocks::spec::dflash2_compact_host::find_dflash2(Path::new(&dir))
            .is_some();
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
                let step_ms = dec_ms / (gpu.spec_verify_steps as f64);
                println!(
                    "[run {run_idx}] generated {n_gen} tokens: {:.2} ms ({:.2} ms/tok, {:.1} tok/s) [spec steps={} step_ms={:.2} acc={}/{} ({:.1}%), {:.2} tok/step]",
                    dec_ms,
                    dec_ms / (n_gen as f64),
                    dec_tok_s,
                    gpu.spec_verify_steps,
                    step_ms,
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
