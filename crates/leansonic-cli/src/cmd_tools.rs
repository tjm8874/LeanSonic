//! CLI tooling subcommands (`quantize-flist`, `collect-calib`, `init-config`, `dump-config`, `impact`, `strategy`, split in Issue #458).

use std::path::Path;

pub(crate) fn cmd_quantize_flist(args: &[String]) -> Result<(), String> {
    use leansonic_core::flist_quant::{
        quantize_inkling2_bf16_to_flist, quantize_qwen38_bf16_to_flist, FlistQuantConfig,
        FlistQuantDevice,
    };

    let mut input: Option<String> = None;
    let mut base: Option<String> = None;
    let mut output: Option<String> = None;
    let mut cfg = FlistQuantConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input = args.get(i).cloned();
            }
            "--base" => {
                i += 1;
                base = args.get(i).cloned();
            }
            "--output" | "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--bpw" => {
                i += 1;
                cfg.target_bpw = args
                    .get(i)
                    .ok_or("missing --bpw value")?
                    .parse::<f64>()
                    .map_err(|_| "invalid --bpw float")?;
            }
            "--beam" => {
                i += 1;
                cfg.beam_width = args
                    .get(i)
                    .ok_or("missing --beam value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --beam integer")?;
            }
            "--cd-iters" => {
                i += 1;
                cfg.cd_iters = args
                    .get(i)
                    .ok_or("missing --cd-iters value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --cd-iters integer")?;
            }
            "--hq" => {
                cfg.beam_width = 64;
                cfg.cd_iters = 4;
                cfg.u8_group_scales = true;
            }
            "--calib" => {
                i += 1;
                cfg.calib_path = Some(std::path::PathBuf::from(
                    args.get(i).ok_or("missing --calib <path.fcal> value")?,
                ));
            }
            "--max-layers" => {
                i += 1;
                cfg.max_layers = Some(
                    args.get(i)
                        .ok_or("missing --max-layers value")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --max-layers integer")?,
                );
            }
            "--threads" => {
                i += 1;
                cfg.threads = args
                    .get(i)
                    .ok_or("missing --threads value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads integer")?;
            }
            "--device" => {
                i += 1;
                cfg.device = match args
                    .get(i)
                    .ok_or("missing --device value (auto|cuda|cpu)")?
                    .as_str()
                {
                    "auto" => FlistQuantDevice::Auto,
                    "cuda" | "gpu" => FlistQuantDevice::Cuda,
                    "cpu" => FlistQuantDevice::Cpu,
                    other => {
                        return Err(format!(
                            "invalid --device `{other}` (expected auto, cuda, or cpu)"
                        ));
                    }
                };
            }
            "--scale-mode" => {
                i += 1;
                cfg.u8_group_scales = match args
                    .get(i)
                    .ok_or("missing --scale-mode value (u8|shift2)")?
                    .as_str()
                {
                    "u8" | "v2" => true,
                    "shift2" | "v1" => false,
                    other => {
                        return Err(format!(
                            "invalid --scale-mode `{other}` (expected u8 or shift2)"
                        ));
                    }
                };
            }
            "--profile" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or("missing --profile value (e.g. 16gb-jp-en-code)")?;
                match p.as_str() {
                    "16gb-jp-en-code" => {
                        cfg.profile = Some(p.clone());
                        cfg.target_bpw = 3.0;
                        cfg.u8_group_scales = true;
                    }
                    other => {
                        return Err(format!(
                            "unknown --profile `{other}` (expected 16gb-jp-en-code)"
                        ));
                    }
                }
            }
            other => return Err(format!("unknown quantize-flist argument `{other}`")),
        }
        i += 1;
    }

    let in_dir = input.ok_or("missing required --input <bf16_dir>")?;
    let out_dir = output.ok_or("missing required --output <out_dir>")?;
    let report = if let Some(base_dir) = base {
        quantize_qwen38_bf16_to_flist(
            Path::new(&in_dir),
            Path::new(&base_dir),
            Path::new(&out_dir),
            &cfg,
        )?
    } else {
        quantize_inkling2_bf16_to_flist(Path::new(&in_dir), Path::new(&out_dir), &cfg)?
    };
    let fmt_tag = if cfg.u8_group_scales {
        "flist_v2"
    } else {
        "flist_v1"
    };
    println!(
        "{{\"format\":\"{}\",\"layers\":{},\"avg_bpw\":{:.4},\"beam\":{},\"cd_iters\":{},\"calibrated\":{},\"moe_gib\":{:.3},\"snr_db\":{:.3},\"sha256\":\"{}\",\"elapsed_s\":{:.2}}}",
        fmt_tag,
        report.layers_quantized,
        report.avg_bpw,
        cfg.beam_width,
        cfg.cd_iters,
        cfg.calib_path.is_some(),
        report.total_moe_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        report.snr_db,
        report.output_sha256,
        report.elapsed_secs
    );
    Ok(())
}

/// Collects per-layer pre-MoE activations and top-k router selections into a portable `.fcal`
/// file for opt-in Per-Expert Hessian-LDLQ-H quantization (`quantize-flist --calib`, #436).
pub(crate) fn cmd_collect_calib(args: &[String]) -> Result<(), String> {
    use leansonic_core::flist_quant::FlistCalibData;
    use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
    use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine};
    use leansonic_core::qwen_bpe::QwenBpeTokenizer;
    use leansonic_core::tiktoken::TiktokenBpe;

    let mut weights: Option<String> = None;
    let mut output: Option<String> = None;
    let mut text_path: Option<String> = None;
    let mut calib_preset: String = "default".to_string();
    let mut max_tokens: usize = 2048;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "-w" => {
                i += 1;
                weights = args.get(i).cloned();
            }
            "--output" | "-o" => {
                i += 1;
                output = args.get(i).cloned();
            }
            "--text" => {
                i += 1;
                text_path = args.get(i).cloned();
            }
            "--calib-preset" => {
                i += 1;
                calib_preset = args
                    .get(i)
                    .ok_or("missing --calib-preset value (default|jp-en-code)")?
                    .clone();
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .ok_or("missing --max-tokens value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --max-tokens integer")?;
            }
            other => return Err(format!("unknown collect-calib argument `{other}`")),
        }
        i += 1;
    }

    let weights_dir = weights.ok_or("missing required --weights <model_dir>")?;
    let out_path = output.ok_or("missing required --output <calib.fcal>")?;
    let is_qwen4 = is_qwen4_35b_dir(Path::new(&weights_dir));

    // Built-in diverse multi-domain calibration corpus (permissive original text, disjoint from
    // evaluation fixtures). `--calib-preset jp-en-code` balances ~33% Japanese, ~33% English STEM,
    // and ~34% multi-language systems/web code (#622).
    let corpus = if let Some(tp) = text_path {
        std::fs::read_to_string(&tp).map_err(|e| format!("read {tp}: {e}"))?
    } else if calib_preset.eq_ignore_ascii_case("jp-en-code") {
        const JP_EN_CODE_SECTIONS: &[&str] = &[
            // ~33% Japanese (technical docs, explanations, JSON/tool calls, dialogue)
            "量子化推論エンジンにおける混合ビット配分では、各層のヘッセ行列トレースとルーティング活性頻度に基づき、重要なエキスパートへ4.0 bpw、低頻度エキスパートへ2.5 bpwを割り当てることで、16 GB VRAM内に40層すべてをゼロスピルで常駐させつつ出力分布のKLダイバージェンスを最小化できる。\n\n",
            "GPUメモリアーキテクチャでは、グローバルメモリ帯域とオンチップ共有メモリ（SRAM）のトレードオフを厳密に制御する必要がある。特にBlackwell世代では共有メモリ確保量が64 KiBを超えるとL1データキャッシュ容量が急減するため、タイル設計の段階で境界条件を形式検証しておくことが重要である。\n\n",
            "ユーザー: サーバーのレスポンス遅延が急増したときの切り分け手順を簡潔に教えてください。\nアシスタント: まず負荷平均・CPU使用率・メモリ不足（OOMやスワップ発生）を確認し、次にディスクI/O待ちとネットワーク再送率を計測します。最後にアプリケーション側のプロファイラでボトルネック関数とロック競合を特定してください。\n\n",
            "{\"tool\":\"search_metrics\",\"arguments\":{\"service\":\"inference-gateway\",\"window\":\"15m\",\"percentiles\":[50,95,99],\"region\":\"ap-northeast-1\",\"note\":\"日本語クエリおよび構造化ツール呼び出しの検証\"}}\n\n",
            // ~33% English (STEM, reasoning, systems documentation)
            "In numerical linear algebra, the Cholesky decomposition factors a Hermitian positive-definite matrix H into the product of a lower triangular matrix L and its conjugate transpose. Adding a small positive Tikhonov damping term lambda times the identity matrix ensures strict positive definiteness even when the empirical sample covariance is rank-deficient.\n\n",
            "The Fast Walsh-Hadamard Transform applies a recursive butterfly of additions and subtractions over power-of-two blocks. Because the normalized Hadamard matrix is orthogonal and symmetric, rotating weight vectors spreads isolated coordinate outliers uniformly across all channels before scalar or trellis quantization.\n\n",
            "Consider a continuous function f on a closed interval [a, b] that is differentiable on (a, b). By the Mean Value Theorem, there exists c in (a, b) such that f'(c) = (f(b) - f(a)) / (b - a). Extending this to multivariate convex optimization yields gradient descent convergence bounds under Lipschitz smoothness.\n\n",
            "Modern GPU memory hierarchies separate high-bandwidth DRAM from on-chip SRAM shared memory and register files. Achieving peak throughput requires coalesced 128-byte cache-line loads, bank-conflict-free shared memory layouts, and overlapping asynchronous memory transfers with tensor core matrix multiply-accumulate instructions.\n\n",
            // ~34% Code (Rust, Python, CUDA C++, TypeScript, SQL/JSON)
            "fn binary_search<T: Ord>(slice: &[T], target: &T) -> Result<usize, usize> {\n    let (mut lo, mut hi) = (0usize, slice.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match slice[mid].cmp(target) {\n            std::cmp::Ordering::Equal => return Ok(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    Err(lo)\n}\n\n",
            "def weighted_quant_error(weights: list[float], scales: list[float], hessian_diag: list[float]) -> float:\n    err = 0.0\n    for w, s, h in zip(weights, scales, hessian_diag):\n        q = round(w / s) * s if s > 0.0 else 0.0\n        diff = w - q\n        err += h * diff * diff\n    return err\n\n",
            "__device__ __forceinline__ float warp_reduce_sum(float val) {\n    for (int offset = 16; offset > 0; offset >>= 1) {\n        val += __shfl_xor_sync(0xffffffffu, val, offset);\n    }\n    return val;\n}\n\n",
            "export interface BatchStats { readonly slots: number; readonly tokensPerSec: number; readonly zeroUlp: boolean; }\nexport function summarize(items: readonly BatchStats[]): number {\n  return items.reduce((acc, x) => acc + (x.zeroUlp ? x.tokensPerSec : 0), 0) / Math.max(1, items.length);\n}\n\n",
        ];
        let mut s = String::new();
        let mut iter = 0usize;
        while s.len() < max_tokens * 8 {
            for (idx, sec) in JP_EN_CODE_SECTIONS.iter().enumerate() {
                s.push_str(&format!("[Seq {} #{}] ", iter, idx));
                s.push_str(sec);
            }
            iter += 1;
        }
        s
    } else if calib_preset.eq_ignore_ascii_case("default") {
        const BUILTIN_CALIB_SECTIONS: &[&str] = &[
            "In numerical linear algebra, the Cholesky decomposition factors a Hermitian positive-definite matrix H into the product of a lower triangular matrix L and its conjugate transpose. Adding a small positive Tikhonov damping term lambda times the identity matrix ensures strict positive definiteness even when the empirical sample covariance is rank-deficient.\n\n",
            "fn binary_search<T: Ord>(slice: &[T], target: &T) -> Result<usize, usize> {\n    let (mut lo, mut hi) = (0usize, slice.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match slice[mid].cmp(target) {\n            std::cmp::Ordering::Equal => return Ok(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    Err(lo)\n}\n\n",
            "The Fast Walsh-Hadamard Transform applies a recursive butterfly of additions and subtractions over power-of-two blocks. Because the normalized Hadamard matrix is orthogonal and symmetric, rotating weight vectors spreads isolated coordinate outliers uniformly across all channels before scalar or trellis quantization.\n\n",
            "{\"service\":\"scheduler\",\"region\":\"us-west\",\"nodes\":[{\"id\":1,\"memory_gib\":72,\"active\":true},{\"id\":2,\"memory_gib\":16,\"active\":true}],\"policy\":{\"max_batch\":32,\"timeout_ms\":5000,\"retry_backoff\":\"exponential\"}}\n\n",
            "Consider a continuous function f on a closed interval [a, b] that is differentiable on (a, b). By the Mean Value Theorem, there exists c in (a, b) such that f'(c) = (f(b) - f(a)) / (b - a). Extending this to multivariate convex optimization yields gradient descent convergence bounds under Lipschitz smoothness.\n\n",
            "Modern GPU memory hierarchies separate high-bandwidth DRAM from on-chip SRAM shared memory and register files. Achieving peak throughput requires coalesced 128-byte cache-line loads, bank-conflict-free shared memory layouts, and overlapping asynchronous memory transfers with tensor core matrix multiply-accumulate instructions.\n\n",
            "SELECT department, COUNT(*) AS headcount, AVG(salary) AS mean_salary FROM employees WHERE hire_date >= '2022-01-01' GROUP BY department HAVING COUNT(*) >= 5 ORDER BY mean_salary DESC;\n\n",
            "During atmospheric reentry, a spacecraft converts orbital kinetic energy into thermal energy via a detached bow shock wave. Ablative heat shields protect the primary structure by pyrolyzing resin into a protective boundary layer of cooler gas while radiating heat back into space.\n\n",
        ];
        let mut s = String::new();
        while s.len() < max_tokens * 6 {
            for (idx, sec) in BUILTIN_CALIB_SECTIONS.iter().enumerate() {
                s.push_str(&format!("[Section {}] ", (s.len() / 128) + idx));
                s.push_str(sec);
            }
        }
        s
    } else {
        return Err(format!(
            "unknown --calib-preset `{calib_preset}` (expected default or jp-en-code)"
        ));
    };

    let mut ids: Vec<u32> = if is_qwen4 {
        let dir_p = Path::new(&weights_dir);
        let tok_path = if dir_p.join("tokenizer.json").exists() {
            dir_p.join("tokenizer.json")
        } else {
            dir_p.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path).map_err(|e| e.to_string())?;
        tok.encode(&corpus)
    } else {
        let tok =
            TiktokenBpe::from_model_dir(Path::new(&weights_dir)).map_err(|e| e.to_string())?;
        tok.encode_ordinary(&corpus)
    };
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 64 {
        return Err(format!(
            "calibration corpus too short ({} tokens)",
            ids.len()
        ));
    }

    let chunk_size = 512usize;
    let t0 = std::time::Instant::now();
    let mut processed = 0usize;
    let calib = if is_qwen4 {
        let mut engine = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), chunk_size + 16)?;
        *engine.moe_calib_capture.borrow_mut() = Some(FlistCalibData::new(40, 256, 2048, 8));
        for chunk in ids.chunks(chunk_size) {
            if chunk.len() < 16 {
                break;
            }
            engine.reset()?;
            let _ = engine.forward_prefill(chunk, false)?;
            processed += chunk.len();
        }
        engine
            .moe_calib_capture
            .take()
            .ok_or("calibration capture missing")?
    } else {
        let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(
            Path::new(&weights_dir),
            chunk_size + 16,
            false,
            0,
        )?;
        *engine.moe_calib_capture.borrow_mut() = Some(FlistCalibData::new(24, 128, 2304, 8));
        for chunk in ids.chunks(chunk_size) {
            if chunk.len() < 16 {
                break;
            }
            engine.reset()?;
            let _ = engine.prefill_tokens(chunk)?;
            processed += chunk.len();
        }
        engine
            .moe_calib_capture
            .take()
            .ok_or("calibration capture missing")?
    };
    calib.write_to_file(Path::new(&out_path))?;
    let elapsed = t0.elapsed().as_secs_f64();
    let file_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    println!(
        "{{\"calib_file\":\"{}\",\"preset\":\"{}\",\"tokens\":{},\"layers\":{},\"size_mib\":{:.2},\"elapsed_s\":{:.2}}}",
        out_path, calib_preset, processed, calib.n_layers, file_mb, elapsed
    );
    Ok(())
}

/// Emits a canonical Self-Documented `config.json` (`schema_version: "2.0"`) from a preset
/// (`16gb-qwen4`, `16gb-inkling`, `16gb-dory2`, `32gb-inkling`, `32gb-muse-glimmer`, `32gb-mistral5`, `72gb-qwen38`, `72gb-mistral5`) or Lean-verified defaults (Issue #410, #1428).
pub(crate) fn cmd_init_config(args: &[String]) -> Result<(), String> {
    use leansonic_core::config::LeanSonicConfig;

    let mut preset: Option<String> = None;
    let mut output: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                preset = Some(
                    args.get(i)
                        .ok_or("missing --preset value (16gb-qwen4|16gb-inkling|16gb-dory2|32gb-inkling|32gb-muse-glimmer|32gb-mistral5|72gb-qwen38|72gb-mistral5)")?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                output = Some(args.get(i).ok_or("missing --output <path> value")?.clone());
            }
            other => return Err(format!("unknown init-config argument `{other}`")),
        }
        i += 1;
    }

    let cfg = match preset.as_deref() {
        Some(p) => LeanSonicConfig::from_preset(p)?,
        None => LeanSonicConfig::from_defaults(),
    };
    let json = cfg.to_self_documented_json();
    let sha = cfg.sha256_hex();

    if let Some(path) = output {
        std::fs::write(&path, &json).map_err(|e| format!("write `{path}`: {e}"))?;
        eprintln!("[init-config] Wrote Self-Documented v2.0 config to `{path}` (sha256: {sha})");
    } else {
        print!("{json}");
    }
    Ok(())
}

/// Prints the resolved canonical Self-Documented `config.json` and deterministic SHA-256
/// receipt (Issue #410), suitable for attaching to benchmark receipts.
pub(crate) fn cmd_dump_config(args: &[String]) -> Result<(), String> {
    use leansonic_core::config::LeanSonicConfig;

    let mut cfg_path: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut sha_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                cfg_path = Some(args.get(i).ok_or("missing --config <path> value")?.clone());
            }
            "--preset" => {
                i += 1;
                preset = Some(args.get(i).ok_or("missing --preset value")?.clone());
            }
            "--sha256-only" => sha_only = true,
            other => return Err(format!("unknown dump-config argument `{other}`")),
        }
        i += 1;
    }

    let cfg = if let Some(path) = cfg_path {
        LeanSonicConfig::load_from_file(Path::new(&path))?
    } else if let Some(p) = preset {
        LeanSonicConfig::from_preset(&p)?
    } else {
        LeanSonicConfig::from_defaults()
    };

    let sha = cfg.sha256_hex();
    if sha_only {
        println!("{sha}");
    } else {
        print!("{}", cfg.to_self_documented_json());
        eprintln!("[dump-config] effective_config_sha256={sha}");
    }
    Ok(())
}

/// `leansonic impact [--diff <base>..HEAD | --files <f1,f2,...> | --trace-kernel <name>] [--audit] [--repo <dir>] [--json]` (`Issue #499` / `#505`).
pub(crate) fn cmd_impact(args: &[String]) -> Result<(), String> {
    use leansonic_core::non_interference::{
        audit_workspace_non_interference, component_spec, select_tests_for_paths, trace_kernel,
    };
    use leansonic_core::serving::json_escape;
    use std::process::Command;

    let mut diff_range: Option<String> = None;
    let mut files_csv: Option<String> = None;
    let mut trace_query: Option<String> = None;
    let mut repo_dir = ".".to_string();
    let mut run_audit = false;
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--diff" => {
                i += 1;
                diff_range = Some(args.get(i).cloned().ok_or("missing value after --diff")?);
            }
            "--files" => {
                i += 1;
                files_csv = Some(args.get(i).cloned().ok_or("missing value after --files")?);
            }
            "--trace-kernel" => {
                i += 1;
                trace_query = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing kernel name after --trace-kernel")?,
                );
            }
            "--repo" => {
                i += 1;
                repo_dir = args.get(i).cloned().ok_or("missing value after --repo")?;
            }
            "--audit" => {
                run_audit = true;
            }
            "--json" => {
                emit_json = true;
            }
            other => return Err(format!("unrecognized `impact` option `{other}`")),
        }
        i += 1;
    }

    let root = Path::new(&repo_dir);
    let fmt_str_array = |items: &[String]| -> String {
        let quoted: Vec<String> = items
            .iter()
            .map(|s| format!("\"{}\"", json_escape(s)))
            .collect();
        format!("[{}]", quoted.join(","))
    };

    if let Some(q) = trace_query {
        let entries = trace_kernel(root, &q)?;
        if emit_json {
            let mut objs = Vec::with_capacity(entries.len());
            for e in &entries {
                let comp = component_spec(e.component);
                let untouched: Vec<String> = e
                    .non_interfering_models
                    .iter()
                    .map(|m| m.as_str().to_string())
                    .collect();
                let thms: Vec<String> = e.lean_theorems.iter().map(|s| (*s).to_string()).collect();
                let obs: Vec<String> = e
                    .selected_obligations
                    .iter()
                    .map(|o| o.as_str().to_string())
                    .collect();
                objs.push(format!(
                    "{{\"kernel\":\"{}\",\"cuda_def\":\"{}:{}\",\"matched_prefix\":\"{}\",\"component\":\"{}\",\"domain\":\"{}\",\"zero_ulp_non_interfering_models\":{},\"stage\":\"{}\",\"cuda_unit\":\"{}\",\"rust_callers_ssot\":\"{}\",\"rust_loader_sites\":{},\"rust_call_sites\":{},\"lean_theorems\":{},\"selected_obligations\":{},\"min_test_cmd\":\"{}\",\"min_bench_cmd\":\"{}\"}}",
                    json_escape(&e.kernel_name),
                    json_escape(&e.cuda_file),
                    e.cuda_line,
                    json_escape(e.matched_prefix),
                    json_escape(comp.name),
                    e.domain.as_str(),
                    fmt_str_array(&untouched),
                    json_escape(e.stage),
                    json_escape(e.cuda_unit),
                    json_escape(e.rust_callers_ssot),
                    fmt_str_array(&e.rust_loader_sites),
                    fmt_str_array(&e.rust_call_sites),
                    fmt_str_array(&thms),
                    fmt_str_array(&obs),
                    json_escape(e.min_test_cmd),
                    json_escape(e.min_bench_cmd),
                ));
            }
            println!(
                "{{\"query\":\"{}\",\"matches\":[{}]}}",
                json_escape(&q),
                objs.join(",")
            );
        } else {
            for (idx, e) in entries.iter().enumerate() {
                if idx > 0 {
                    println!("---");
                }
                let comp = component_spec(e.component);
                let untouched: Vec<&str> = e
                    .non_interfering_models
                    .iter()
                    .map(|m| m.as_str())
                    .collect();
                let obs: Vec<&str> = e.selected_obligations.iter().map(|o| o.as_str()).collect();
                println!(
                    "Kernel                  : {} (prefix `{}`*)",
                    e.kernel_name, e.matched_prefix
                );
                println!("CUDA Definition         : {}:{}", e.cuda_file, e.cuda_line);
                println!(
                    "Component / Domain      : {} ({})",
                    comp.name,
                    e.domain.as_str()
                );
                println!("Execution Stage / NVTX  : {}", e.stage);
                println!(
                    "0-ULP Non-Interfering   : {}",
                    if untouched.is_empty() {
                        "(none — shared common kernel)".to_string()
                    } else {
                        untouched.join(", ")
                    }
                );
                println!("Rust Callers (SSOT)     : {}", e.rust_callers_ssot);
                if !e.rust_loader_sites.is_empty() {
                    println!(
                        "Rust Symbol Loaders     : {}",
                        e.rust_loader_sites.join(", ")
                    );
                }
                if !e.rust_call_sites.is_empty() {
                    println!("Rust Dispatch Sites     : {}", e.rust_call_sites.join(", "));
                }
                println!("Lean 4 Formal Proofs    : {}", e.lean_theorems.join(" | "));
                println!("Required Obligations    : {}", obs.join(", "));
                println!("Minimal Regression Test : {}", e.min_test_cmd);
                println!("Minimal Benchmark Cmd   : {}", e.min_bench_cmd);
            }
        }
        return Ok(());
    }

    let audit_opt = if run_audit || (diff_range.is_none() && files_csv.is_none()) {
        let rep = audit_workspace_non_interference(root)?;
        if !rep.is_clean() {
            return Err(format!(
                "non-interference audit FAILED: unclassified={:?}, unresolved={:?}, violations={:#?}",
                rep.unclassified_files, rep.unresolved_includes, rep.violations
            ));
        }
        Some((rep.scanned_files, rep.verified_edges))
    } else {
        None
    };

    let changed_paths: Vec<String> = if let Some(csv) = files_csv {
        csv.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    } else if let Some(range) = diff_range {
        let out = Command::new("git")
            .current_dir(root)
            .args(["diff", "--name-only", &range])
            .output()
            .map_err(|e| format!("git diff failed: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "git diff --name-only {range} exited with {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    } else {
        Vec::new()
    };

    let plan = select_tests_for_paths(&changed_paths);
    let touched_strs: Vec<String> = plan
        .touched_domains
        .iter()
        .map(|d| d.as_str().to_string())
        .collect();
    let untouched_strs: Vec<String> = plan
        .non_interfering_models
        .iter()
        .map(|d| d.as_str().to_string())
        .collect();
    let comp_strs: Vec<String> = plan
        .changed_components
        .iter()
        .map(|&c| component_spec(c).name.to_string())
        .collect();
    let ob_strs: Vec<String> = plan
        .selected_obligations
        .iter()
        .map(|o| o.as_str().to_string())
        .collect();

    if emit_json {
        let audit_json = match audit_opt {
            Some((nf, ne)) => {
                format!(",\"audit\":{{\"status\":\"PASS\",\"scanned_files\":{nf},\"verified_edges\":{ne}}}")
            }
            None => String::new(),
        };
        println!(
            "{{\"changed_files\":{},\"changed_components\":{},\"touched_domains\":{},\"zero_ulp_non_interfering_models\":{},\"fallback_all_models\":{},\"selected_obligations\":{}{audit_json}}}",
            fmt_str_array(&changed_paths),
            fmt_str_array(&comp_strs),
            fmt_str_array(&touched_strs),
            fmt_str_array(&untouched_strs),
            plan.fallback_all_models,
            fmt_str_array(&ob_strs),
        );
    } else {
        if let Some((nf, ne)) = audit_opt {
            println!(
                "[PASS] Non-Interference Static Graph Audit: {nf} files classified (0 unclassified), {ne} edges verified (0 cross-model violations)"
            );
        }
        if !changed_paths.is_empty() {
            println!(
                "Changed Files ({})          : {}",
                changed_paths.len(),
                changed_paths.join(", ")
            );
            println!("Changed Components          : {}", comp_strs.join(", "));
            println!("Touched Model Domains       : {}", touched_strs.join(", "));
            println!(
                "0-ULP Non-Interfering Models: {}",
                if untouched_strs.is_empty() {
                    "(none — common shared domain touched, full suite required)".to_string()
                } else {
                    untouched_strs.join(", ")
                }
            );
            println!("Required Test Obligations   : {}", ob_strs.join(", "));
        }
    }
    Ok(())
}

/// `leansonic strategy --model <dir|config.json|slug> [--sku <5070ti|pro4500|pro5000|gb10> | --vram-gib <N>] [--geforce] [--kv <bf16|int8|nvfp4>] [--non-greedy] [--grammar-conflict] [--json]` (`Issue #1374`).
pub(crate) fn cmd_strategy(args: &[String]) -> Result<(), String> {
    use leansonic_core::opt_strategy::{
        synthesize_strategy_with_canonical, KvPrecisionMode, ModelArchTraits, SkuTarget,
    };

    let mut model_arg: Option<String> = None;
    let mut sku_slug: Option<String> = None;
    let mut vram_gib: Option<u64> = None;
    let mut is_geforce: Option<bool> = None;
    let mut kv_mode = KvPrecisionMode::Bf16;
    let mut is_greedy = true;
    let mut has_grammar_conflict = false;
    let mut emit_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" | "--weights" | "-w" => {
                i += 1;
                model_arg = Some(args.get(i).cloned().ok_or(
                    "missing value after --model (expected dir, config.json, or canonical slug)",
                )?);
            }
            "--sku" => {
                i += 1;
                sku_slug =
                    Some(args.get(i).cloned().ok_or(
                        "missing value after --sku (expected 5070ti|pro4500|pro5000|gb10)",
                    )?);
            }
            "--vram-gib" => {
                i += 1;
                let raw = args.get(i).ok_or("missing integer GiB after --vram-gib")?;
                let gib = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --vram-gib integer `{raw}`"))?;
                if gib == 0 {
                    return Err("--vram-gib must be >= 1".to_string());
                }
                vram_gib = Some(gib);
            }
            "--geforce" => {
                is_geforce = Some(true);
            }
            "--pro" => {
                is_geforce = Some(false);
            }
            "--kv" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or("missing value after --kv (expected bf16|int8|nvfp4)")?;
                kv_mode = KvPrecisionMode::parse(raw)?;
            }
            "--non-greedy" => {
                is_greedy = false;
            }
            "--grammar-conflict" => {
                has_grammar_conflict = true;
            }
            "--json" => {
                emit_json = true;
            }
            "--help" | "-h" => {
                println!("Usage: leansonic strategy --model <dir|config.json|slug> [--sku <5070ti|pro4500|pro5000|gb10> | --vram-gib <N>] [--geforce|--pro] [--kv <bf16|int8|nvfp4>] [--non-greedy] [--grammar-conflict] [--json]");
                return Ok(());
            }
            other => return Err(format!("unrecognized `strategy` option `{other}`")),
        }
        i += 1;
    }

    let model_spec = model_arg.ok_or(
        "missing required `--model <dir|config.json|slug>` (canonical slugs: qwen4, qwen38, inkling2, muse-glimmer, mistral-5-nano)",
    )?;
    let (traits, canonical, _source) = ModelArchTraits::from_model_arg(&model_spec)?;

    let mut sku = if let Some(slug) = sku_slug {
        SkuTarget::from_sku_slug(&slug).ok_or_else(|| {
            format!("unknown --sku `{slug}` (expected 5070ti|pro4500|pro5000|gb10)")
        })?
    } else if let Some(gib) = vram_gib {
        SkuTarget::from_vram_gib(gib, is_geforce.unwrap_or(false))
    } else {
        SkuTarget::detect_host_or_default()
    };
    if let Some(gf) = is_geforce {
        sku.is_half_rate_geforce = gf;
    }

    let strategy = synthesize_strategy_with_canonical(
        &traits,
        canonical,
        &sku,
        kv_mode,
        is_greedy,
        has_grammar_conflict,
    );
    if !strategy.conflict_free {
        return Err("synthesized strategy failed Lean 4 conflict-free invariant".to_string());
    }
    if emit_json {
        println!("{}", strategy.to_json());
    } else {
        println!("{}", strategy.to_human_report());
    }
    Ok(())
}

#[cfg(test)]
mod prompt_text_tests {
    use crate::{
        write_utf8_prefix, ActiveChannel, InklingChannelDecoder, QwenChannelDecoder,
        QWEN_TOK_IM_END, QWEN_TOK_THINK_CLOSE, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING,
        TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
    };

    fn fake_vocab(id: u32) -> &'static [u8] {
        match id {
            1 => b"maybe ",
            2 => b"RAVEN-731",
            3 => b"half thought",
            4 => b"partial ans",
            _ => b"",
        }
    }

    #[test]
    fn streamed_text_matches_whole_response_for_every_byte_split() {
        let bytes = [
            b"ASCII ".as_slice(),
            "𠮷野家🍣".as_bytes(),
            &[0x80, 0xe3, b'!', 0xf0, 0x9f],
        ]
        .concat();
        for split in 0..=bytes.len() {
            let mut out = Vec::new();
            let mut pending = bytes[..split].to_vec();
            let written = write_utf8_prefix(&mut out, &pending).unwrap();
            pending.drain(..written);
            pending.extend_from_slice(&bytes[split..]);
            let written = write_utf8_prefix(&mut out, &pending).unwrap();
            out.extend_from_slice(String::from_utf8_lossy(&pending[written..]).as_bytes());
            assert_eq!(
                out,
                String::from_utf8_lossy(&bytes).as_bytes(),
                "split at {split}"
            );
        }
    }

    #[test]
    fn inkling_channel_answer_mentioned_only_in_thinking_never_leaks_to_text() {
        let mut dec = InklingChannelDecoder::new();
        for &tok in &[TOK_MSG_MODEL, TOK_CONTENT_THINKING, 1, 2, TOK_END_MESSAGE] {
            let ch = dec.push_token_with(tok, fake_vocab);
            assert_ne!(ch, ActiveChannel::VisibleText);
        }
        assert_eq!(dec.text_bytes, b"");
        assert_eq!(dec.reasoning_bytes, b"maybe RAVEN-731");
        assert!(!dec.answer_complete);
    }

    #[test]
    fn inkling_channel_completed_visible_answer_after_thinking() {
        let mut dec = InklingChannelDecoder::new();
        let seq = [
            TOK_MSG_MODEL,
            TOK_CONTENT_THINKING,
            1,
            2,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            2,
            TOK_END_MESSAGE,
            TOK_END_SAMPLING,
        ];
        for &tok in &seq {
            dec.push_token_with(tok, fake_vocab);
        }
        assert_eq!(dec.text_bytes, b"RAVEN-731");
        assert_eq!(dec.reasoning_bytes, b"maybe RAVEN-731");
        assert!(dec.answer_complete);
    }

    #[test]
    fn inkling_channel_truncated_inside_thinking_and_visible_channels() {
        // 1. Truncated mid-thinking
        let mut d_think = InklingChannelDecoder::new();
        for &tok in &[TOK_MSG_MODEL, TOK_CONTENT_THINKING, 3] {
            d_think.push_token_with(tok, fake_vocab);
        }
        assert_eq!(d_think.text_bytes, b"");
        assert_eq!(d_think.reasoning_bytes, b"half thought");
        assert!(!d_think.answer_complete);

        // 2. Truncated mid-visible-text (before TOK_END_MESSAGE)
        let mut d_vis = InklingChannelDecoder::new();
        for &tok in &[
            TOK_MSG_MODEL,
            TOK_CONTENT_THINKING,
            3,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            4,
        ] {
            d_vis.push_token_with(tok, fake_vocab);
        }
        assert_eq!(d_vis.text_bytes, b"partial ans");
        assert_eq!(d_vis.reasoning_bytes, b"half thought");
        assert!(!d_vis.answer_complete);
    }

    #[test]
    fn qwen_channel_separates_think_block_from_visible_answer() {
        // Truncated inside `<think>`
        let mut qt = QwenChannelDecoder::new(true);
        qt.push_token_with(2, false, fake_vocab);
        qt.finish(false);
        assert_eq!(qt.text_bytes, b"");
        assert_eq!(qt.reasoning_bytes, b"RAVEN-731");
        assert!(!qt.answer_complete);

        // Completed after `</think>`
        let mut qc = QwenChannelDecoder::new(true);
        qc.push_token_with(1, false, fake_vocab);
        qc.push_token_with(QWEN_TOK_THINK_CLOSE, true, fake_vocab);
        qc.push_token_with(2, false, fake_vocab);
        qc.push_token_with(QWEN_TOK_IM_END, true, fake_vocab);
        qc.finish(true);
        assert_eq!(qc.reasoning_bytes, b"maybe ");
        assert_eq!(qc.text_bytes, b"RAVEN-731");
        assert!(qc.answer_complete);

        // Quasar v0.18.0 edge-case audit (Issue #543): EOS (`<|im_end|>` / `<|endoftext|>`)
        // arriving mid-reasoning (before `</think>`) must terminate cleanly without leaking
        // partial reasoning into visible `text_bytes`.
        for eos_tok in [QWEN_TOK_IM_END, crate::QWEN_TOK_ENDOFTEXT] {
            let mut qe = QwenChannelDecoder::new(true);
            assert_eq!(
                qe.push_token_with(1, false, fake_vocab),
                ActiveChannel::Thinking
            );
            assert_eq!(
                qe.push_token_with(eos_tok, true, fake_vocab),
                ActiveChannel::None
            );
            qe.finish(true);
            assert!(
                qe.text_bytes.is_empty(),
                "mid-reasoning EOS must never leak reasoning into visible content"
            );
            assert_eq!(qe.reasoning_bytes, b"maybe ");
        }

        // Issue #1276 (`Strata#10440`): normal BPE tokens spelling `</think>` in reasoning prose
        // must NEVER prematurely close thinking; only explicit `QWEN_TOK_THINK_CLOSE` closes it.
        let literal_vocab = |id: u32| -> &'static [u8] {
            match id {
                10 => b"Tags <think> et ",
                11 => b"</",
                12 => b"think",
                13 => b">, more.",
                14 => b"OK",
                _ => b"",
            }
        };
        let mut ql = QwenChannelDecoder::new(true);
        for tok in [10u32, 11, 12, 13] {
            assert_eq!(
                ql.push_token_with(tok, false, literal_vocab),
                ActiveChannel::Thinking
            );
        }
        assert!(ql.text_bytes.is_empty());
        assert_eq!(
            ql.push_token_with(QWEN_TOK_THINK_CLOSE, true, literal_vocab),
            ActiveChannel::None
        );
        assert_eq!(
            ql.push_token_with(14, false, literal_vocab),
            ActiveChannel::VisibleText
        );
        ql.push_token_with(QWEN_TOK_IM_END, true, literal_vocab);
        ql.finish(true);
        assert_eq!(ql.reasoning_bytes, b"Tags <think> et </think>, more.");
        assert_eq!(ql.text_bytes, b"OK");
        assert!(ql.answer_complete);
    }

    #[test]
    fn inkling_channel_blocks_double_json_concatenation_and_forbid_thinking() {
        let json_vocab = |id: u32| -> &'static [u8] {
            match id {
                10 => b"{\"ok\":1}",
                11 => b"secret thought",
                12 => b"{\"ok\":2}",
                _ => b"",
            }
        };
        // Issue #333: once `<|content_text|>{"ok":1}<|end_message|>` completes, a subsequent
        // `<|message_model|><|content_thinking|>...<|content_text|>{"ok":2}` MUST NOT concatenate.
        let mut dec = InklingChannelDecoder::new_for_effort("low");
        for tok in [
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            10,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_THINKING,
            11,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            12,
            TOK_END_MESSAGE,
            TOK_END_SAMPLING,
        ] {
            dec.push_token_with(tok, json_vocab);
        }
        assert_eq!(dec.text_bytes, b"{\"ok\":1}");
        assert!(dec.reasoning_bytes.is_empty());
        assert!(dec.answer_complete);

        // Issue #333: `effort == "none"` (`enable_thinking: false`) fail-closed thinking guard.
        let mut no_think = InklingChannelDecoder::new_for_effort("none");
        for tok in [
            TOK_MSG_MODEL,
            TOK_CONTENT_THINKING,
            11,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            10,
            TOK_END_MESSAGE,
            TOK_END_SAMPLING,
        ] {
            no_think.push_token_with(tok, json_vocab);
        }
        assert!(no_think.thinking_violated);
        assert!(no_think.reasoning_bytes.is_empty());
        assert_eq!(no_think.text_bytes, b"{\"ok\":1}");
    }

    #[test]
    fn red_green_1172_inkling_omitted_boundaries_and_tool_json_200005() {
        use leansonic_core::serving::parse_inkling_json_tool_calls;
        use leansonic_core::tiktoken::{is_inkling2_control_token, TOK_CONTENT_TOOL_JSON};

        assert_eq!(TOK_CONTENT_TOOL_JSON, 200_005);
        assert!(is_inkling2_control_token(TOK_CONTENT_TOOL_JSON));

        let tool_vocab = |id: u32| -> &'static [u8] {
            match id {
                10 => b"plan first",
                11 => b"{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}",
                12 => b"{\"name\":\"run_tests\",\"arguments\":{\"filter\":\"1172\"}}",
                13 => b"checking now",
                _ => b"CONTROL_TAG_SHOULD_NEVER_LEAK",
            }
        };

        // 1. Omitted `<|message_model|>` directly before `<|content_invoke_tool_json|>` (200_005)
        //    and omitted `<|end_message|>` before `<|end_sampling|>`.
        let mut d_omit_header = InklingChannelDecoder::new_for_effort("low");
        for tok in [TOK_CONTENT_TOOL_JSON, 11, TOK_END_SAMPLING] {
            let ch = d_omit_header.push_token_with(tok, tool_vocab);
            if tok >= 199_998 {
                assert_eq!(
                    ch,
                    ActiveChannel::None,
                    "control token {tok} must never emit"
                );
            }
        }
        assert!(d_omit_header.text_bytes.is_empty());
        assert!(d_omit_header.reasoning_bytes.is_empty());
        let calls1 = parse_inkling_json_tool_calls(&d_omit_header.tool_calls_json());
        assert_eq!(calls1.len(), 1);
        assert_eq!(calls1[0].name, "read_file");
        assert_eq!(calls1[0].arguments_json, r#"{"path":"Cargo.toml"}"#);

        // 2. Omitted `<|end_message|>` directly transitioning `<|content_thinking|>` -> `200_005`
        //    followed by a second consecutive `200_005` without `<|end_message|>`.
        let mut d_omit_end = InklingChannelDecoder::new_for_effort("low");
        for tok in [
            TOK_CONTENT_THINKING,
            10,
            TOK_CONTENT_TOOL_JSON,
            11,
            TOK_CONTENT_TOOL_JSON,
            12,
            TOK_END_SAMPLING,
        ] {
            d_omit_end.push_token_with(tok, tool_vocab);
        }
        assert_eq!(d_omit_end.reasoning_bytes, b"plan first");
        assert!(d_omit_end.text_bytes.is_empty());
        let calls2 = parse_inkling_json_tool_calls(&d_omit_end.tool_calls_json());
        assert_eq!(calls2.len(), 2);
        assert_eq!(calls2[0].name, "read_file");
        assert_eq!(calls2[1].name, "run_tests");

        // 3. Omitted `<|message_model|>` with `forbid_thinking = true` still blocks thinking
        //    while allowing visible text + follow-up `200_005` tool call (and blocking 2nd text).
        let mut d_no_think = InklingChannelDecoder::new_for_effort("none");
        for tok in [
            TOK_CONTENT_THINKING,
            10,
            TOK_CONTENT_TEXT,
            13,
            TOK_CONTENT_TOOL_JSON,
            11,
            TOK_CONTENT_TEXT,
            13,
            TOK_END_SAMPLING,
        ] {
            d_no_think.push_token_with(tok, tool_vocab);
        }
        assert!(d_no_think.thinking_violated);
        assert!(d_no_think.reasoning_bytes.is_empty());
        assert_eq!(d_no_think.text_bytes, b"checking now");
        assert!(d_no_think.answer_complete);
        let calls3 = parse_inkling_json_tool_calls(&d_no_think.tool_calls_json());
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].name, "read_file");
    }
}
