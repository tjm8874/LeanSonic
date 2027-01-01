//! `leansonic serve` CLI subcommand and MemT sidecar attachment helper.

use super::*;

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

pub(crate) fn cmd_serve(args: &[String]) -> Result<(), String> {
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
    while leansonic_core::generated_low_ir::cli_arg_idx_lt_1668_ir(i as u64, args.len() as u64) {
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
        let is_dory2_path = is_dory2_weights_path(dir);
        if is_dory2_path {
            let seqs = leansonic_core::generated_low_ir::dory2_multislot_clamp_seqs_1682_ir(
                env::var("LEANSONIC_SEQS")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(1),
            ) as usize;
            let default_ctx = if seqs > 1 {
                leansonic_core::generated_spec::DORY2_MULTISLOT_DEFAULT_CTX_1682_SSOT
            } else {
                32768
            };
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(default_ctx);
            let mut gpu = leansonic_core::dory2_gpu::Dory2GpuEngine::load_from_path(dir, max_ctx)?;
            if seqs > 1 {
                gpu.init_slots(seqs)?;
            }
            let effective_ctx = gpu.max_ctx();
            let want_spec = spec_auto || spec_opt != Some(0);
            let backend: Arc<dyn ServingBackend> = Arc::new(
                serve_dory2::Dory2ServingBackend::new(
                    gpu,
                    dory2_num_loops,
                    dory2_kv_mode,
                    dory2_draft_loops,
                    want_spec,
                )?
                .with_script_filter(script_filter),
            );
            let salt_cap = effective_ctx.saturating_mul(16);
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
            let seqs: usize = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1)
                .clamp(1, 16);
            let want_df2 = spec_auto || spec_opt != Some(0);
            let mut gpu =
                MuseGlimmerGpuEngine::load_from_dir_with_hints(dir, max_ctx, want_df2, seqs)?;
            if seqs > 1 {
                gpu.init_slots(seqs)?;
            }
            let has_df2 = if want_df2 {
                gpu.load_dflash2_from_dir(dir)?
            } else {
                false
            };
            let backend: Arc<dyn ServingBackend> = Arc::new(
                serve_muse_glimmer::MuseGlimmerServingBackend::new(gpu, tok, effort, has_df2)
                    .with_script_filter(script_filter),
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
            let seqs = leansonic_core::generated_low_ir::nc_multislot_clamp_seqs_1680_ir(
                env::var("LEANSONIC_SEQS")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(1),
            ) as usize;
            let default_ctx = if seqs > 1 {
                leansonic_core::generated_spec::NC_MULTISLOT_DEFAULT_CTX_1680_SSOT
            } else {
                16384
            };
            let max_ctx = env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(default_ctx);
            if (max_ctx > 2048 || seqs > 1) && env::var("LEANSONIC_NC_KV_INT8").is_err() {
                env::set_var("LEANSONIC_NC_KV_INT8", "1");
            }
            let mut gpu = NemoChonkGpuEngine::load_from_dir(dir, max_ctx)?;
            if seqs > 1 {
                gpu.init_slots(seqs)?;
            }
            let effective_ctx = gpu.max_ctx();
            let want_mtp = spec_auto || spec_opt != Some(0);
            let backend: Arc<dyn ServingBackend> = Arc::new(
                serve_nemochonk::NemoChonkServingBackend::new(gpu, tok, effort, want_mtp)
                    .with_script_filter(script_filter),
            );
            let salt_cap = effective_ctx.saturating_mul(16);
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
            let n_seqs: usize = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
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
            let mut gpu = Qwen4GpuEngine::load_from_dir_for_slots(
                dir,
                max_ctx,
                n_seqs.clamp(1, 32),
                spec_k > 0,
            )?;
            if n_seqs > 1 {
                gpu.init_slots(n_seqs.clamp(2, 32))?;
            }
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
            let script_bitsets = Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new());
            script_bitsets.prewarm_for_mode(
                script_filter,
                leansonic_core::qwen4_gpu::Q4_VOCAB,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
            );
            if script_filter != leansonic_core::serving::ScriptFilterMode::Off {
                eprintln!(
                    "[leansonic serve] --script-filter={} prewarmed for Qwen4",
                    script_filter.as_str(),
                );
            }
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
                serve_qwen4::Qwen4BatchServingBackend::start_with_disk_park_and_script_filter(
                    gpu,
                    tok,
                    effort,
                    n_seqs,
                    yield_cfg,
                    prompt_park_gib,
                    park_mode,
                    park_disk_dir.as_deref(),
                    park_disk_budget_bytes,
                    script_filter,
                    script_bitsets,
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
                    script_bitsets,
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
            let n_seqs = env::var("LEANSONIC_SEQS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            let script_bitsets = Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new());
            script_bitsets.prewarm_for_mode(
                script_filter,
                leansonic_core::qwen38_gpu::Q38_VOCAB,
                |id| tok.is_special_token(id),
                |id| tok.decode_token_bytes(id),
            );
            if n_seqs > 1 {
                let gpu = Qwen38GpuEngine::load_from_dir_for_spec(dir, max_ctx, true, false)?;
                let backend: Arc<dyn ServingBackend> =
                    crate::serve_qwen38::Qwen38BatchServingBackend::start(
                        gpu,
                        tok,
                        effort,
                        n_seqs,
                        script_filter,
                        script_bitsets,
                    )?;
                let salt_cap = max_ctx.saturating_mul(n_seqs.max(16));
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
            let spec_k = leansonic_core::generated_low_ir::q38_cli_spec_auto_k_1712_ir(
                spec_auto,
                want_dmtp.is_some(),
                explicit_spec.unwrap_or(0) as u64,
            ) as usize;
            let gpu = Qwen38GpuEngine::load_from_dir_for_spec_and_dmtp(
                dir,
                max_ctx,
                true,
                spec_k > 0 || want_dmtp.is_some(),
                want_dmtp.is_some(),
            )?;
            let mtp_extra_reserve = if want_dmtp.is_some() {
                leansonic_core::generated_spec::Q38_DMTP_EXTRA_VRAM_RESERVE_BYTES_1712_SSOT
            } else {
                128 << 20
            };
            let mtp_opt = if spec_k > 0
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
                script_filter,
                script_bitsets,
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

        let tok = TiktokenBpe::from_model_dir(dir)
            .map_err(|e| format!("load tiktoken from {}: {e}", dir.display()))?;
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
        let n_seqs = env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        if n_seqs > 1 {
            // Continuous batching over C sequence slots (#12 / #107 / #1710); greedy.
            // Under `--spec auto`, enables batched multi-slot DFlash-2 (`spec_k = 7`) when present.
            let spec_k = leansonic_core::generated_low_ir::ink2_cli_spec_auto_k_1709_ir(
                spec_auto,
                has_neural_drafter,
                n_seqs as u64,
                explicit_spec.unwrap_or(0) as u64,
            ) as usize;
            let mut gpu = Inkling2GpuEngine::load_from_dir_with_spec(dir, max_ctx, true, spec_k)?;
            maybe_attach_memt_from_env(&mut gpu)?;
            let backend: Arc<dyn ServingBackend> =
                serve_batch::InklingBatchServingBackend::start_with_script_filter(
                    gpu,
                    tok,
                    effort,
                    spec_k,
                    script_filter,
                );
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
        let script_bitsets = Arc::new(leansonic_core::serving::CjkScriptBitsetCache::new());
        script_bitsets.prewarm_for_mode(
            script_filter,
            leansonic_core::inkling2_gpu::VOCAB,
            |id| tok.is_special_token(id),
            |id| tok.decode_token_bytes(id),
        );
        let device_name = gpu.ctx.device_name.clone();
        let backend: Arc<dyn ServingBackend> = Arc::new(InklingGpuServingBackend {
            gpu: Mutex::new((gpu, leansonic_core::sticky_slot::StickySlotTable::new(1))),
            tok,
            device_name,
            spec_k,
            default_effort: effort,
            script_filter,
            script_bitsets,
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

pub(crate) fn maybe_attach_memt_from_env(gpu: &mut Inkling2GpuEngine) -> Result<(), String> {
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
