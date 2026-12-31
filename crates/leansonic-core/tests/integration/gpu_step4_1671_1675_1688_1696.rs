//! Physical Blackwell (`RTX PRO 5000 72 GB`, `RTX PRO 4500 32 GB`)
//! Gate 3 (`0-ULP` differential parity) & Gate 4 (`N = 10` / `N = 6` interleaved `ABBA`)
//! verification suite for Step 4 (`#1671`, `#1675`, `#1696`).
#![allow(clippy::type_complexity)]

use leansonic_core::generated_spec::MG_STOP_TOKENS_SSOT;
use leansonic_core::grammar::{CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab};
use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;
use leansonic_core::qwen4_gpu::{Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use leansonic_core::sha256::sha256_hex;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn median_f64(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn p95_f64(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let idx = (((xs.len() as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(xs.len() - 1);
    xs[idx]
}

/// Exact 95% confidence interval (`[lo, hi]`) on the mean paired delta (`cand - ctl`) via normal/t_9=2.262.
fn paired_ci95(deltas: &[f64]) -> (f64, f64, f64) {
    let n = deltas.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = deltas.iter().sum::<f64>() / (n as f64);
    if n < 2 {
        return (mean, mean, mean);
    }
    let var = deltas
        .iter()
        .map(|d| {
            let x = d - mean;
            x * x
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    let t_crit = if n <= 6 {
        2.571
    } else if n <= 10 {
        2.262
    } else if n <= 20 {
        2.093
    } else {
        1.960
    };
    (mean, mean - t_crit * se, mean + t_crit * se)
}

fn logits_sha256(logits: &[f32]) -> String {
    let mut raw = Vec::with_capacity(logits.len() * 4);
    for &x in logits {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    sha256_hex(&raw)
}

// ============================================================================
// 1. Issue `#1671`: Qwen4 JSON Enum 1-Alt, 1-Byte Parent-Hoist ABBA (`N = 10` pairs)
// ============================================================================

fn make_8field_enum_1671(m: usize) -> JsonSchema {
    let alts: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    let props = (0..8)
        .map(|f| (format!("m{f}"), JsonSchema::Enum(alts.clone()), true))
        .collect();
    JsonSchema::Object {
        properties: props,
        additional_properties: false,
    }
}

fn make_1field_enum_1671(m: usize) -> JsonSchema {
    let alts: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    JsonSchema::Object {
        properties: vec![("mode".into(), JsonSchema::Enum(alts), true)],
        additional_properties: false,
    }
}

fn make_ctrl_2ch_1671() -> JsonSchema {
    JsonSchema::Object {
        properties: vec![
            (
                "mode".into(),
                JsonSchema::Enum(vec!["\"air cargo 001\"".into(), "\"air cargo 002\"".into()]),
                true,
            ),
            ("ok".into(), JsonSchema::Boolean, true),
            ("n".into(), JsonSchema::Integer, true),
            ("note".into(), JsonSchema::String, true),
        ],
        additional_properties: false,
    }
}

fn make_ctrl_opt_8f_1671() -> JsonSchema {
    let alts: Vec<String> = (0..64).map(|i| format!("\"air cargo {i:03}\"")).collect();
    let props = (0..8)
        .map(|f| (format!("m{f}"), JsonSchema::Enum(alts.clone()), f == 7))
        .collect();
    JsonSchema::Object {
        properties: props,
        additional_properties: false,
    }
}

fn make_ctrl_nested_1671() -> JsonSchema {
    let inner = JsonSchema::Object {
        properties: vec![
            (
                "a".into(),
                JsonSchema::Enum((0..32).map(|i| format!("\"air cargo {i:03}\"")).collect()),
                true,
            ),
            ("b".into(), JsonSchema::Integer, true),
        ],
        additional_properties: false,
    };
    JsonSchema::Object {
        properties: vec![
            ("item".into(), inner, true),
            ("ok".into(), JsonSchema::Boolean, true),
        ],
        additional_properties: false,
    }
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Qwen4-35B-A3B NVFP4 + DFlash-2"]
fn gpu_1671_qwen4_lit_union_1byte_hoist_abba() -> Result<(), String> {
    let model_dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_TEST_DF2_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let pairs: usize = std::env::var("BENCH_1671_PAIRS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let tok_path = if Path::new(&model_dir).join("tokenizer.json").exists() {
        Path::new(&model_dir).join("tokenizer.json")
    } else {
        Path::new(&model_dir)
            .join("tokenizer-compat")
            .join("tokenizer.json")
    };
    let tok =
        QwenBpeTokenizer::load_from_file(&tok_path).map_err(|e| format!("tokenizer load: {e}"))?;
    let mut vocab_bytes = Vec::with_capacity(Q4_VOCAB);
    for id in 0..Q4_VOCAB as u32 {
        if tok.is_special_token(id) {
            vocab_bytes.push(Vec::new());
        } else {
            vocab_bytes.push(tok.decode_token_bytes(id).to_vec());
        }
    }
    let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes);
    let eos_ids = vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&model_dir), 4096)?;
    gpu.init_slots(1)?;
    assert!(gpu.load_dflash2(Some(Path::new(&df2_dir)))?, "load DFlash2");

    let p_single = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON setting mode to \"air cargo 037\". Output JSON only.",
        )],
        "off",
    );
    let p_8field = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON setting m0 through m7 to \"air cargo 037\", \"air cargo 012\", \"air cargo 005\", \"air cargo 042\", \"air cargo 019\", \"air cargo 008\", \"air cargo 055\", \"air cargo 001\". Output JSON only.",
        )],
        "off",
    );
    let p_ctrl = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with mode \"air cargo 001\", ok true, n 10, note \"express\". Output JSON only.",
        )],
        "off",
    );
    let p_nested = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with item {\"a\": \"air cargo 005\", \"b\": 42} and ok true. Output JSON only.",
        )],
        "off",
    );

    let workloads: Vec<(&str, Option<JsonSchema>, &[u32])> = vec![
        ("8field_M256", Some(make_8field_enum_1671(256)), &p_8field),
        ("8field_M64", Some(make_8field_enum_1671(64)), &p_8field),
        ("8field_M512", Some(make_8field_enum_1671(512)), &p_8field),
        ("1field_M64", Some(make_1field_enum_1671(64)), &p_single),
        ("ctrl_optional_8f", Some(make_ctrl_opt_8f_1671()), &p_8field),
        ("ctrl_nested_obj", Some(make_ctrl_nested_1671()), &p_nested),
        ("ctrl_free_string", Some(make_ctrl_2ch_1671()), &p_ctrl),
        ("ctrl_unconstrained", None, &p_8field),
    ];

    let run_one = |gpu: &mut Qwen4GpuEngine,
                   opt_schema: &Option<JsonSchema>,
                   pids: &[u32],
                   spec_cap: usize,
                   mode_1671: u8,
                   check_logits: bool|
     -> Result<(Vec<u32>, f64, f64, f64, f64, String), String> {
        gpu.reset_slot(0)?;
        gpu.set_forbid_thinking(true);
        let t_e2e = Instant::now();
        let mut g_opt = if let Some(schema) = opt_schema {
            let rf = ResponseFormat::JsonSchema {
                name: "w1671".into(),
                schema: schema.clone(),
            };
            let mut g = CompiledGrammar::from_response_format_shared(
                &rf,
                &shared_vocab,
                eos_ids.clone(),
                512,
            )
            .ok_or_else(|| "compile grammar failed".to_string())?;
            g.set_literal_union_bsearch_mode_1574(2);
            g.set_literal_union_unique_mode_1574(2);
            g.set_literal_union_1byte_mode_1671(mode_1671);
            let bs0 = g.allow_bitset().clone();
            gpu.set_allow_bitset(&bs0)?;
            Some(g)
        } else {
            gpu.clear_allow_bitset();
            None
        };
        let first = gpu.prefill_slot(0, pids)?;
        let ttft_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
        if let Some(ref mut g) = g_opt {
            g.advance_token(first);
        }
        let mut hist = pids.to_vec();
        let mut out = vec![first];
        let mut cur = first;
        let mut itls = Vec::new();
        while out.len() < 128 && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let ts = Instant::now();
            let emitted = if let Some(ref mut g) = g_opt {
                if spec_cap == 0 {
                    let bs = g.allow_bitset().clone();
                    gpu.set_allow_bitset(&bs)?;
                    let nt = gpu.forward_token(cur, true)?;
                    g.advance_token(nt);
                    vec![nt]
                } else {
                    let rem = (128 - out.len()).min(spec_cap);
                    let (em, _, _, _) = gpu.spec_decode_step_guided(&hist, cur, rem, g)?;
                    em
                }
            } else if spec_cap == 0 {
                vec![gpu.forward_token(cur, true)?]
            } else {
                let rem = (128 - out.len()).min(spec_cap);
                let (em, _, _, _) = gpu.spec_decode_step(&hist, cur, rem)?;
                em
            };
            let dt = ts.elapsed().as_secs_f64() * 1e3 / (emitted.len().max(1) as f64);
            for _ in 0..emitted.len() {
                itls.push(dt);
            }
            for nt in emitted {
                hist.push(cur);
                out.push(nt);
                cur = nt;
                if out.len() >= 128 || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
        let tps = (out.len() as f64) * 1e3 / e2e_ms.max(1e-6);
        let lsha = if check_logits {
            logits_sha256(&gpu.read_logits()?)
        } else {
            String::new()
        };
        Ok((out, tps, e2e_ms, ttft_ms, p95_f64(itls), lsha))
    };

    // 1. Exhaustive 248,320-ID vocabulary replay & 0-ULP parity across modes 0, 1, 2
    let (free_before, total_vram) = gpu.ctx.mem_info()?;
    for &spec_cap in &[0usize, 7] {
        for (label, opt_schema, pids) in &workloads {
            let (out0, _, _, _, _, sha0) = run_one(&mut gpu, opt_schema, pids, spec_cap, 0, true)?;
            let (out1, _, _, _, _, sha1) = run_one(&mut gpu, opt_schema, pids, spec_cap, 1, true)?;
            let (out2, _, _, _, _, sha2) = run_one(&mut gpu, opt_schema, pids, spec_cap, 2, true)?;
            assert_eq!(
                out1, out0,
                "0-ULP token mismatch A vs B on {label} spec={spec_cap}"
            );
            assert_eq!(
                out2, out0,
                "0-ULP token mismatch A vs C on {label} spec={spec_cap}"
            );
            assert_eq!(
                sha1, sha0,
                "0-ULP logits mismatch A vs B on {label} spec={spec_cap}"
            );
            assert_eq!(
                sha2, sha0,
                "0-ULP logits mismatch A vs C on {label} spec={spec_cap}"
            );
            if let Some(schema) = opt_schema {
                let rf = ResponseFormat::JsonSchema {
                    name: "replay".into(),
                    schema: schema.clone(),
                };
                let mut ga = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &shared_vocab,
                    eos_ids.clone(),
                    8,
                )
                .unwrap();
                ga.set_literal_union_1byte_mode_1671(0);
                let mut gb = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &shared_vocab,
                    eos_ids.clone(),
                    8,
                )
                .unwrap();
                gb.set_literal_union_1byte_mode_1671(1);
                let mut gc = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &shared_vocab,
                    eos_ids.clone(),
                    8,
                )
                .unwrap();
                gc.set_literal_union_1byte_mode_1671(2);
                for &tid in &out0 {
                    if tid == QWEN_TOK_IM_END || tid == QWEN_TOK_ENDOFTEXT {
                        break;
                    }
                    assert_eq!(gb.allow_bitset(), ga.allow_bitset());
                    assert_eq!(gc.allow_bitset(), ga.allow_bitset());
                    assert_eq!(
                        gc.unique_allowed_token_in_state(gc.state(), false),
                        ga.unique_allowed_token_in_state(ga.state(), false)
                    );
                    assert!(
                        ga.advance_token(tid) && gb.advance_token(tid) && gc.advance_token(tid)
                    );
                }
            }
        }
    }
    let (free_after, _) = gpu.ctx.mem_info()?;
    println!(
        "[#1671 VRAM] total={total_vram} free_before={free_before} free_after={free_after} delta={} B",
        (free_before as isize) - (free_after as isize)
    );

    // 2. Interleaved ABBA: A vs B, B vs C, A vs C on primary `8field_M256` (`spec=0` & `spec=7`),
    //    plus A vs C on all controls (`N = pairs / 2` ABBA cycles = `pairs` paired runs!).
    let abba_cycles = (pairs / 2).max(1);
    for &(m_ctl, m_cand, cmp_tag) in &[
        (0u8, 1u8, "A_vs_B"),
        (1u8, 2u8, "B_vs_C"),
        (0u8, 2u8, "A_vs_C"),
    ] {
        for &spec_cap in &[0usize, 7] {
            for (wi, (label, opt_schema, pids)) in workloads.iter().enumerate() {
                if cmp_tag != "A_vs_C" && wi > 0 {
                    continue;
                }
                let cyc_n = if wi == 0 { abba_cycles } else { 3 };
                let mut tps_ctl = Vec::with_capacity(cyc_n * 2);
                let mut tps_cand = Vec::with_capacity(cyc_n * 2);
                let mut e2e_ctl = Vec::with_capacity(cyc_n * 2);
                let mut e2e_cand = Vec::with_capacity(cyc_n * 2);
                let mut ttft_ctl = Vec::with_capacity(cyc_n * 2);
                let mut ttft_cand = Vec::with_capacity(cyc_n * 2);
                let mut p95_ctl = Vec::with_capacity(cyc_n * 2);
                let mut p95_cand = Vec::with_capacity(cyc_n * 2);
                let mut pair_diffs = Vec::with_capacity(cyc_n * 2);

                for _ in 0..cyc_n {
                    let (oa1, ta1, ea1, tta1, pa1, _) =
                        run_one(&mut gpu, opt_schema, pids, spec_cap, m_ctl, false)?;
                    let (ob1, tb1, eb1, ttb1, pb1, _) =
                        run_one(&mut gpu, opt_schema, pids, spec_cap, m_cand, false)?;
                    let (ob2, tb2, eb2, ttb2, pb2, _) =
                        run_one(&mut gpu, opt_schema, pids, spec_cap, m_cand, false)?;
                    let (oa2, ta2, ea2, tta2, pa2, _) =
                        run_one(&mut gpu, opt_schema, pids, spec_cap, m_ctl, false)?;
                    assert_eq!(oa1, ob1);
                    assert_eq!(oa2, ob2);
                    tps_ctl.extend([ta1, ta2]);
                    tps_cand.extend([tb1, tb2]);
                    e2e_ctl.extend([ea1, ea2]);
                    e2e_cand.extend([eb1, eb2]);
                    ttft_ctl.extend([tta1, tta2]);
                    ttft_cand.extend([ttb1, ttb2]);
                    p95_ctl.extend([pa1, pa2]);
                    p95_cand.extend([pb1, pb2]);
                    pair_diffs.push(tb1 - ta1);
                    pair_diffs.push(tb2 - ta2);
                }
                let med_a = median_f64(tps_ctl);
                let med_b = median_f64(tps_cand);
                let pct = (med_b / med_a - 1.0) * 100.0;
                let (mean_d, ci_lo, ci_hi) = paired_ci95(&pair_diffs);
                println!(
                    "ABBA_1671 cmp={cmp_tag} spec={spec_cap} workload={label} pairs={} ctl_tps={med_a:.2} cand_tps={med_b:.2} delta_pct={pct:+.2}% mean_diff={mean_d:+.2} ci95=[{ci_lo:+.2},{ci_hi:+.2}] ctl_e2e={:.2}ms cand_e2e={:.2}ms ctl_ttft={:.2}ms cand_ttft={:.2}ms ctl_p95={:.2}ms cand_p95={:.2}ms",
                    pair_diffs.len(),
                    median_f64(e2e_ctl),
                    median_f64(e2e_cand),
                    median_f64(ttft_ctl),
                    median_f64(ttft_cand),
                    median_f64(p95_ctl),
                    median_f64(p95_cand),
                );
            }
        }
    }
    Ok(())
}

// ============================================================================
// 2. Issue `#1675`: Muse-Glimmer 4-Period `0..999` Decimal-Series `B=32` ABBA
// ============================================================================

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2"]
fn gpu_1675_muse_glimmer_decimal_series_abba() -> Result<(), String> {
    let model_dir = std::env::var("MG_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
    let pairs: usize = std::env::var("BENCH_1675_PAIRS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let tok = QwenBpeTokenizer::load_from_file(Path::new(&model_dir).join("tokenizer.json"))
        .map_err(|e| format!("load MG tokenizer: {e}"))?;
    let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 8192)?;
    assert!(
        eng.load_dflash2_from_dir(Path::new(&model_dir))?,
        "DFlash-2 assistant must load"
    );

    let encode_chat = |reasoning: u32, user_text: &str| -> Vec<u32> {
        let mut ids = Vec::with_capacity(512);
        ids.push(leansonic_core::generated_spec::MG_TOK_BOS_SSOT);
        ids.push(leansonic_core::generated_spec::MG_TOK_START_SSOT);
        ids.extend(tok.encode_plain("system"));
        ids.push(leansonic_core::generated_spec::MG_TOK_MESSAGE_SSOT);
        ids.extend(tok.encode_plain(&format!(
            "You are a concise assistant.\n\nReasoning strength: {reasoning}.\n\n# Valid recipients: \"self\", \"user\"."
        )));
        ids.push(leansonic_core::generated_spec::MG_TOK_EOT_SSOT);
        ids.push(leansonic_core::generated_spec::MG_TOK_START_SSOT);
        ids.extend(tok.encode_plain("user"));
        ids.push(leansonic_core::generated_spec::MG_TOK_MESSAGE_SSOT);
        ids.extend(tok.encode_plain(user_text));
        ids.push(leansonic_core::generated_spec::MG_TOK_EOT_SSOT);
        ids.push(leansonic_core::generated_spec::MG_TOK_START_SSOT);
        ids.extend(tok.encode_plain("assistant to=user"));
        ids.push(leansonic_core::generated_spec::MG_TOK_MESSAGE_SSOT);
        ids
    };

    let struct_prompt = encode_chat(
        8,
        "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ].",
    );
    let conv_prompt = encode_chat(
        8,
        "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
    );
    let prose_prompt = encode_chat(
        8,
        "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
    );
    let code_edit_prompt = encode_chat(
        0,
        "Return the entire Rust module below verbatim except change `MAX_RETRIES` from `3` to `5`, with no markdown fences and no commentary:\npub mod transport {\n    pub const MAX_RETRIES: usize = 3;\n    pub const BACKOFF_BASE_MS: u64 = 25;\n    pub const MAX_FRAME_BYTES: usize = 65536;\n\n    #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n    pub struct RetryPolicy {\n        pub max_retries: usize,\n        pub backoff_base_ms: u64,\n        pub jitter_enabled: bool,\n    }\n\n    impl RetryPolicy {\n        pub const fn standard() -> Self {\n            Self {\n                max_retries: MAX_RETRIES,\n                backoff_base_ms: BACKOFF_BASE_MS,\n                jitter_enabled: true,\n            }\n        }\n    }\n}\n",
    );
    let nonperiodic_prompt = encode_chat(
        0,
        "Output a JSON array of 12 objects with keys \"id\" (prime numbers 2,3,5,7,11,13,17,19,23,29,31,37) and \"sq\" (id*id), no prose, no fence.",
    );

    let cancel = AtomicBool::new(false);

    // 1. 0-ULP parity: Solo greedy vs Arm A (#1672) vs Arm B (#1675) across BOTH `decode_dflash2_n`
    //    and `decode_streaming` (1024 tokens so `<|thought|>` + >= 16 JSON objects = 4*120 tokens run!),
    //    plus `row_filter` non-firing check!
    {
        eng.reset();
        eng.set_decimal_series_1675(false);
        let f_solo = eng.prefill_tokens(&struct_prompt)?;
        let mut solo_ids = Vec::new();
        eng.decode_streaming(f_solo, 1024, false, &MG_STOP_TOKENS_SSOT, &cancel, |t| {
            solo_ids.push(t);
        })?;

        eng.reset();
        eng.set_decimal_series_1675(false);
        let fa = eng.prefill_tokens(&struct_prompt)?;
        let (df2_a, _, _) = eng.decode_dflash2_n(fa, 1024)?;

        eng.reset();
        eng.set_decimal_series_1675(true);
        let fb = eng.prefill_tokens(&struct_prompt)?;
        let (df2_b, _, _) = eng.decode_dflash2_n(fb, 1024)?;
        assert!(
            eng.last_decimal_series_skip_cycles_1675() > 0,
            "#1675 must fire on 1024-tok struct prefix in decode_dflash2_n"
        );
        assert_eq!(df2_a, solo_ids, "0-ULP mismatch Solo vs Arm A (1024 tok)");
        assert_eq!(
            df2_b, solo_ids,
            "0-ULP mismatch Solo vs Arm B #1675 (1024 tok)"
        );

        // Filtered streaming (`row_filter = Some`) MUST fire 0 times:
        eng.reset();
        eng.set_decimal_series_1675(true);
        let ff = eng.prefill_tokens(&struct_prompt)?;
        let mut nop_filter = |_e: &MuseGlimmerGpuEngine,
                              _row: Option<usize>,
                              tok: u32|
         -> Result<u32, String> { Ok(tok) };
        let mut filt_ids = Vec::new();
        eng.decode_streaming_with_filter_1685(
            ff,
            1024,
            true,
            &MG_STOP_TOKENS_SSOT,
            &cancel,
            Some(&mut nop_filter),
            |t| {
                filt_ids.push(t);
                true
            },
        )?;
        assert_eq!(
            eng.last_decimal_series_skip_cycles_1675(),
            0,
            "filtered decode must fire #1675 zero times"
        );
        assert_eq!(filt_ids, solo_ids);
    }

    let suites: Vec<(&str, Vec<u32>, usize, bool)> = vec![
        ("struct_full_200obj", struct_prompt.clone(), 7456, true),
        ("struct_256", struct_prompt, 256, false),
        ("code_edit_200", code_edit_prompt, 200, false),
        ("conv_256", conv_prompt, 256, false),
        ("prose_256", prose_prompt, 256, false),
        ("nonperiodic_primes", nonperiodic_prompt, 256, true),
    ];

    let run_mg = |eng: &mut MuseGlimmerGpuEngine,
                  prompt: &[u32],
                  n_gen: usize,
                  stop_eos: bool,
                  dec_1675: bool|
     -> Result<(Vec<u32>, f64, f64, f64, usize, usize, usize, usize), String> {
        eng.reset();
        eng.set_hybrid_suffix_1662(true);
        eng.set_decimal_series_1675(dec_1675);
        let t_e2e = Instant::now();
        let f = eng.prefill_tokens(prompt)?;
        let t_dec = Instant::now();
        let mut ids = Vec::with_capacity(n_gen);
        let mut itls = Vec::new();
        let mut last_ts = Instant::now();
        let mut win_toks = 0usize;
        let stops: &[u32] = if stop_eos { &MG_STOP_TOKENS_SSOT } else { &[] };
        let (_em, _hit, acc, cyc) = eng.decode_streaming(f, n_gen, true, stops, &cancel, |t| {
            ids.push(t);
            win_toks += 1;
            let el = last_ts.elapsed().as_secs_f64() * 1e3;
            if el >= 0.25 {
                let per = el / (win_toks as f64);
                for _ in 0..win_toks {
                    itls.push(per);
                }
                win_toks = 0;
                last_ts = Instant::now();
            }
        })?;
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
        let dec_tps = (ids.len() as f64) * 1e3 / dec_ms.max(1e-6);
        Ok((
            ids,
            dec_tps,
            e2e_ms,
            p95_f64(itls),
            cyc,
            eng.last_pattern_skip_cycles(),
            eng.last_decimal_series_skip_cycles_1675(),
            acc,
        ))
    };

    let (free_vram0, _) = eng.vram_mem_info()?;
    let abba_cycles = (pairs / 2).max(1);
    for (si, (label, prompt, n_gen, stop_eos)) in suites.iter().enumerate() {
        // Warmup both A and B (captures verify32 & verify16 graphs cleanly before timing)
        let (wa, _, _, _, _, _, _, _) = run_mg(&mut eng, prompt, *n_gen, *stop_eos, false)?;
        let (wb, _, _, _, _, _, _, _) = run_mg(&mut eng, prompt, *n_gen, *stop_eos, true)?;
        assert_eq!(wb, wa, "0-ULP mismatch warmup on {label}");
        if si == 0 {
            // Replay real `wa` token stream across all offsets `128..wa.len()-31` to log exact
            // period distribution, 31/31 full-match rate, first mismatch index, and CPU µs/probe!
            let tbl = leansonic_core::pattern_extrap::DecimalTokenTable1675::from_qwen_bpe(
                &tok,
                202_048,
                &MG_STOP_TOKENS_SSOT,
            );
            let mut hits = 0usize;
            let mut full31 = 0usize;
            let mut first_mm_sum = 0usize;
            let mut mm_cnt = 0usize;
            let mut p_hist = std::collections::BTreeMap::<usize, usize>::new();
            let t_scan = Instant::now();
            let total_pos = wa.len().saturating_sub(128 + 31);
            for end in 128..wa.len().saturating_sub(31) {
                if let Some((p, pred)) =
                    leansonic_core::pattern_extrap::extrapolate_decimal_series_1675(
                        &wa[..end],
                        &tbl,
                    )
                {
                    hits += 1;
                    *p_hist.entry(p).or_insert(0) += 1;
                    let truth = &wa[end..end + 31];
                    if &pred[..] == truth {
                        full31 += 1;
                    } else {
                        let mm = pred
                            .iter()
                            .zip(truth.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        first_mm_sum += mm;
                        mm_cnt += 1;
                    }
                }
            }
            let scan_us_per_pos =
                (t_scan.elapsed().as_secs_f64() * 1e6) / (total_pos.max(1) as f64);
            println!(
                "REPLAY_1675 reg_nums={} heap_bytes={} offsets={} hits={} full31={} ({:.2}%) partial={} avg_mm_idx={:.2} periods={:?} avg_probe_us={scan_us_per_pos:.2}",
                tbl.registered_count(),
                tbl.approx_heap_bytes(),
                total_pos,
                hits,
                full31,
                100.0 * (full31 as f64) / (hits.max(1) as f64),
                mm_cnt,
                (first_mm_sum as f64) / (mm_cnt.max(1) as f64),
                p_hist,
            );
        }

        let cyc_n = if si == 0 { abba_cycles } else { 3 };
        let mut tps_a = Vec::new();
        let mut tps_b = Vec::new();
        let mut e2e_a = Vec::new();
        let mut e2e_b = Vec::new();
        let mut p95_a = Vec::new();
        let mut p95_b = Vec::new();
        let mut pair_diffs = Vec::new();
        let (mut last_ca, mut last_sa, mut last_cb, mut last_sb, mut last_db, mut last_accb) =
            (0, 0, 0, 0, 0, 0);

        for _ in 0..cyc_n {
            let (ia1, ta1, ea1, pa1, ca1, sa1, _, _) =
                run_mg(&mut eng, prompt, *n_gen, *stop_eos, false)?;
            let (ib1, tb1, eb1, pb1, cb1, sb1, db1, accb1) =
                run_mg(&mut eng, prompt, *n_gen, *stop_eos, true)?;
            let (ib2, tb2, eb2, pb2, _, _, _, _) =
                run_mg(&mut eng, prompt, *n_gen, *stop_eos, true)?;
            let (ia2, ta2, ea2, pa2, _, _, _, _) =
                run_mg(&mut eng, prompt, *n_gen, *stop_eos, false)?;
            assert_eq!(ia1, ib1, "0-ULP mismatch on {label}");
            assert_eq!(ia2, ib2, "0-ULP mismatch on {label}");
            tps_a.extend([ta1, ta2]);
            tps_b.extend([tb1, tb2]);
            e2e_a.extend([ea1, ea2]);
            e2e_b.extend([eb1, eb2]);
            p95_a.extend([pa1, pa2]);
            p95_b.extend([pb1, pb2]);
            pair_diffs.push(tb1 - ta1);
            pair_diffs.push(tb2 - ta2);
            last_ca = ca1;
            last_sa = sa1;
            last_cb = cb1;
            last_sb = sb1;
            last_db = db1;
            last_accb = accb1;
        }
        let med_a = median_f64(tps_a);
        let med_b = median_f64(tps_b);
        let pct = (med_b / med_a - 1.0) * 100.0;
        let (mean_d, ci_lo, ci_hi) = paired_ci95(&pair_diffs);
        println!(
            "ABBA_1675 suite={label} n_tok={} pairs={} armA_tps={med_a:.2} armB_tps={med_b:.2} delta_pct={pct:+.2}% mean_diff={mean_d:+.2} ci95=[{ci_lo:+.2},{ci_hi:+.2}] armA_e2e={:.1}ms armB_e2e={:.1}ms armA_p95={:.2}ms armB_p95={:.2}ms cycA={last_ca}(df2={}) cycB={last_cb}(df2={},skip={last_sb},dec1675={last_db},acc={last_accb})",
            wa.len(),
            pair_diffs.len(),
            median_f64(e2e_a),
            median_f64(e2e_b),
            median_f64(p95_a),
            median_f64(p95_b),
            last_ca.saturating_sub(last_sa),
            last_cb.saturating_sub(last_sb),
        );
    }
    let (free_vram1, _) = eng.vram_mem_info()?;
    println!(
        "[#1675 VRAM] free_before={free_vram0} free_after={free_vram1} delta={} B",
        (free_vram0 as isize) - (free_vram1 as isize)
    );
    Ok(())
}

// ============================================================================
// 3. Issue `#1696`: Qwen4 Cold-Prefill `64K` / `128K` Track 1 vs Track 2 Parity & ABBA
// ============================================================================

#[test]
#[ignore = "requires RTX PRO 5000 72GB / RTX PRO 4500 32GB + Qwen4-35B-A3B"]
fn gpu_1696_qwen4_qsa_tile_first_bm128_cold_prefill() -> Result<(), String> {
    let mod_dir = std::env::var("Q4_TEST_MODEL_DIR")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let seq_len: usize = std::env::var("BENCH_1696_SEQ_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(65_536);

    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&mod_dir), seq_len + 128)?;
    let make_prompt = |salt: u32| -> Vec<u32> {
        let mut v = Vec::with_capacity(seq_len);
        v.push(100 + (salt % 900));
        for i in 1..seq_len {
            v.push(200 + (((i as u32).wrapping_mul(2654435761) ^ salt) % 8000));
        }
        v
    };

    // 0-ULP Cold-Prefill logits parity between Mode 1 (BM=32 tile-first ldmatrix.x4) and Mode 2 (BM=128 >= 256Q)
    let p0 = make_prompt(17);
    gpu.reset()?;
    gpu.set_qsa_score_mode_1696(1);
    let t1 = gpu.forward_prefill(&p0, true)?;
    let sha1 = logits_sha256(&gpu.read_logits()?);

    gpu.reset()?;
    gpu.set_qsa_score_mode_1696(2);
    let t2 = gpu.forward_prefill(&p0, true)?;
    let sha2 = logits_sha256(&gpu.read_logits()?);
    assert_eq!(
        t1, t2,
        "0-ULP token mismatch BM=32 vs BM=128 at seq_len={seq_len}"
    );
    assert_eq!(
        sha1, sha2,
        "0-ULP logits mismatch BM=32 vs BM=128 at seq_len={seq_len}"
    );

    let mut ms_m1 = Vec::new();
    let mut ms_m2 = Vec::new();
    for c in 0..3u32 {
        let pa = make_prompt(100 + c * 2);
        let pb = make_prompt(101 + c * 2);
        gpu.reset()?;
        gpu.set_qsa_score_mode_1696(1);
        let ts = Instant::now();
        let _ = gpu.forward_prefill(&pa, true)?;
        ms_m1.push(ts.elapsed().as_secs_f64() * 1e3);

        gpu.reset()?;
        gpu.set_qsa_score_mode_1696(2);
        let ts = Instant::now();
        let _ = gpu.forward_prefill(&pa, true)?;
        ms_m2.push(ts.elapsed().as_secs_f64() * 1e3);

        gpu.reset()?;
        gpu.set_qsa_score_mode_1696(2);
        let ts = Instant::now();
        let _ = gpu.forward_prefill(&pb, true)?;
        ms_m2.push(ts.elapsed().as_secs_f64() * 1e3);

        gpu.reset()?;
        gpu.set_qsa_score_mode_1696(1);
        let ts = Instant::now();
        let _ = gpu.forward_prefill(&pb, true)?;
        ms_m1.push(ts.elapsed().as_secs_f64() * 1e3);
    }
    let m1 = median_f64(ms_m1);
    let m2 = median_f64(ms_m2);
    println!(
        "ABBA_1696_MODES seq_len={seq_len} mode1_bm32_ms={m1:.2} ({:.1} tok/s) mode2_bm128_ms={m2:.2} ({:.1} tok/s) delta={:+.2}% 0ULP_sha={sha2}",
        (seq_len as f64) * 1e3 / m1,
        (seq_len as f64) * 1e3 / m2,
        (m2 / m1 - 1.0) * 100.0,
    );
    Ok(())
}
