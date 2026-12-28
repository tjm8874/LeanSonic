//! Issue `#1595` Real Blackwell Verification: Qwen4-35B-A3B JSON Optional `ObjectFields`
//! Direct First-Byte (Arm B) & Single-Step Bucket Scan (Arm C).
//!
//! Run on `RTX PRO 5000 72 GB` (`cuda01`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! Q4_1595_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
//! Q4_1595_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
//!   cargo test --release -p leansonic-core --test gpu_1595_qwen4_optional_fields -- --ignored --nocapture
//! ```

use leansonic_core::grammar::{
    CompiledGrammar, GrammarState, JsonSchema, ResponseFormat, SharedGrammarVocab,
};
use leansonic_core::qwen4_gpu::{Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use std::path::Path;
use std::time::Instant;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn p95(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let idx = (((xs.len() as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(xs.len() - 1);
    xs[idx]
}

fn paired_ci95_lower(deltas: &[f64]) -> f64 {
    let n = deltas.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mean = deltas.iter().sum::<f64>() / n;
    let var = deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let se = (var / n).sqrt();
    mean - 2.262 * se
}

fn make_invoice_schema(n: usize, mode: &str) -> JsonSchema {
    let props: Vec<String> = (0..n)
        .map(|i| format!(r#""f{i:02}":{{"type":"string"}}"#))
        .collect();
    let (req_json, addl) = match mode {
        "all_opt" => (String::new(), "false"),
        "last_req" => (format!(r#""f{:02}""#, n - 1), "false"),
        "all_req" => {
            let r: Vec<String> = (0..n).map(|i| format!(r#""f{i:02}""#)).collect();
            (r.join(","), "false")
        }
        "addl_true" => (String::new(), "true"),
        _ => panic!("unknown mode {mode}"),
    };
    JsonSchema::from_json_str(&format!(
        r#"{{"type":"object","properties":{{{}}},"required":[{}],"additionalProperties":{addl}}}"#,
        props.join(","),
        req_json
    ))
    .expect("invoice schema")
}

fn make_ctrl_array_schema() -> JsonSchema {
    JsonSchema::from_json_str(r#"{"type":"array","items":{"type":"string"}}"#).expect("array")
}

fn make_ctrl_anyof_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"anyOf":[{"type":"object","properties":{"kind":{"enum":["A"]},"code":{"type":"string"}},"required":["kind"],"additionalProperties":false},{"type":"object","properties":{"kind":{"enum":["B"]},"port":{"type":"string"}},"required":["kind"],"additionalProperties":false}]}"#,
    )
    .expect("anyof")
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Qwen4-35B-A3B-NVFP4 + DFlash2"]
fn gpu_1595_qwen4_optional_fields_pro5000() -> Result<(), String> {
    let weights_dir = std::env::var("Q4_1595_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_1595_DF2")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let pairs: usize = std::env::var("Q4_1595_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let tok_path = {
        let p1 = format!("{weights_dir}/tokenizer.json");
        if Path::new(&p1).exists() {
            p1
        } else {
            format!("{weights_dir}/tokenizer-compat/tokenizer.json")
        }
    };
    let tok = QwenBpeTokenizer::load_from_file(Path::new(&tok_path))
        .map_err(|e| format!("tokenizer load ({tok_path}): {e}"))?;
    let vocab_bytes: Vec<Vec<u8>> = (0..Q4_VOCAB as u32)
        .map(|id| {
            if tok.is_special_token(id) {
                Vec::new()
            } else {
                tok.decode_token_bytes(id).to_vec()
            }
        })
        .collect();
    let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes);
    let eos_ids = vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    // =========================================================================
    // PART 1: Real 248,320-ID Oracle Parity + Fixed-Replay Cold-Mask / Unique Timings
    // =========================================================================
    eprintln!(
        "=== [#1595 PART 1] Real 248,320-ID Qwen4 Vocab Oracle & Fixed Replay (A / B / C) ==="
    );
    let mut total_pairs_checked = 0usize;
    for &(n, mode) in &[
        (8usize, "all_opt"),
        (32, "all_opt"),
        (64, "all_opt"),
        (64, "last_req"),
    ] {
        let schema = make_invoice_schema(n, mode);
        let rf = ResponseFormat::JsonSchema {
            name: format!("inv_{n}_{mode}"),
            schema: schema.clone(),
        };
        let mut ga =
            CompiledGrammar::from_response_format_shared(&rf, &shared_vocab, eos_ids.clone(), 16)
                .unwrap();
        ga.set_opt_fields_arm_b_enabled_1595(false);
        ga.set_opt_fields_arm_c_enabled_1595(false);
        let mut gb =
            CompiledGrammar::from_response_format_shared(&rf, &shared_vocab, eos_ids.clone(), 16)
                .unwrap();
        gb.set_opt_fields_arm_b_enabled_1595(true);
        gb.set_opt_fields_arm_c_enabled_1595(false);
        let mut gc =
            CompiledGrammar::from_response_format_shared(&rf, &shared_vocab, eos_ids.clone(), 16)
                .unwrap();
        gc.set_opt_fields_arm_b_enabled_1595(true);
        gc.set_opt_fields_arm_c_enabled_1595(true);

        // Build exact states at every optional property position i = 0..n
        let mut states = Vec::with_capacity(n);
        let mut st = GrammarState::from_json_schema(schema.clone())
            .advance_byte(b'{')
            .unwrap();
        for i in 0..n {
            states.push(st.clone());
            let frag = if i == 0 {
                format!(r#""f{i:02}": "v{i:02}""#)
            } else {
                format!(r#", "f{i:02}": "v{i:02}""#)
            };
            for &b in frag.as_bytes() {
                st = st.advance_byte(b).unwrap();
            }
        }
        // Exhaustive bit-exact oracle check across all 248,320 vocab IDs at every position
        for (i, s) in states.iter().enumerate() {
            assert_eq!(
                s.allowed_bytes_with_opt_fields_1595(false),
                s.allowed_bytes_with_opt_fields_1595(true),
                "allowed_bytes diff at n={n} mode={mode} i={i}"
            );
            let ba = ga.allow_bitset_for_state(s, false).clone();
            let bb = gb.allow_bitset_for_state(s, false).clone();
            let bc = gc.allow_bitset_for_state(s, false).clone();
            assert_eq!(ba, bb, "bitset A vs B diff at n={n} mode={mode} i={i}");
            assert_eq!(ba, bc, "bitset A vs C diff at n={n} mode={mode} i={i}");
            let ua = ga.unique_allowed_token_in_state(s, false);
            let ub = gb.unique_allowed_token_in_state(s, false);
            let uc = gc.unique_allowed_token_in_state(s, false);
            assert_eq!(ua, ub, "unique A vs B diff at n={n} mode={mode} i={i}");
            assert_eq!(ua, uc, "unique A vs C diff at n={n} mode={mode} i={i}");
            total_pairs_checked += Q4_VOCAB;
        }
        // Fixed-replay timing (all n positions cold mask + unique, N=5 reps)
        let mut ma_ms = Vec::new();
        let mut mb_ms = Vec::new();
        let mut mc_ms = Vec::new();
        let mut ua_ms = Vec::new();
        let mut ub_ms = Vec::new();
        let mut uc_ms = Vec::new();
        for _ in 0..5 {
            let mut ga2 = CompiledGrammar::from_response_format_shared(
                &rf,
                &shared_vocab,
                eos_ids.clone(),
                1,
            )
            .unwrap();
            ga2.set_opt_fields_arm_b_enabled_1595(false);
            ga2.set_opt_fields_arm_c_enabled_1595(false);
            let t0 = Instant::now();
            for s in &states {
                let _ = ga2.allow_bitset_for_state(s, false);
            }
            ma_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = Instant::now();
            for s in &states {
                let _ = ga2.unique_allowed_token_in_state(s, false);
            }
            ua_ms.push(t1.elapsed().as_secs_f64() * 1e3);

            let mut gb2 = CompiledGrammar::from_response_format_shared(
                &rf,
                &shared_vocab,
                eos_ids.clone(),
                1,
            )
            .unwrap();
            gb2.set_opt_fields_arm_b_enabled_1595(true);
            gb2.set_opt_fields_arm_c_enabled_1595(false);
            let t2 = Instant::now();
            for s in &states {
                let _ = gb2.allow_bitset_for_state(s, false);
            }
            mb_ms.push(t2.elapsed().as_secs_f64() * 1e3);
            let t3 = Instant::now();
            for s in &states {
                let _ = gb2.unique_allowed_token_in_state(s, false);
            }
            ub_ms.push(t3.elapsed().as_secs_f64() * 1e3);

            let mut gc2 = CompiledGrammar::from_response_format_shared(
                &rf,
                &shared_vocab,
                eos_ids.clone(),
                1,
            )
            .unwrap();
            gc2.set_opt_fields_arm_b_enabled_1595(true);
            gc2.set_opt_fields_arm_c_enabled_1595(true);
            let t4 = Instant::now();
            for s in &states {
                let _ = gc2.allow_bitset_for_state(s, false);
            }
            mc_ms.push(t4.elapsed().as_secs_f64() * 1e3);
            let t5 = Instant::now();
            for s in &states {
                let _ = gc2.unique_allowed_token_in_state(s, false);
            }
            uc_ms.push(t5.elapsed().as_secs_f64() * 1e3);
        }
        let ma = median(ma_ms);
        let mb = median(mb_ms);
        let mc = median(mc_ms);
        let mua = median(ua_ms);
        let mub = median(ub_ms);
        let muc = median(uc_ms);
        eprintln!(
            "[#1595 REPLAY n={n:2} {mode:<8}] cold_mask: A={ma:>7.3}ms B={mb:>6.3}ms ({:+.1}%) C={mc:>6.3}ms ({:+.1}% vs A, {:+.1}% vs B) | uniq: A={mua:>7.3}ms B={mub:>6.3}ms C={muc:>6.3}ms ({:+.1}% vs A)",
            (mb - ma) / ma * 100.0,
            (mc - ma) / ma * 100.0,
            (mc - mb) / mb * 100.0,
            (muc - mua) / mua * 100.0,
        );
    }
    eprintln!("[#1595 ORACLE] Verified {total_pairs_checked} (state, vocab_id) pairs across 248,320 Qwen4 IDs -> 0 diffs");

    // =========================================================================
    // PART 2: Real Blackwell GPU E2E 0-ULP & N=10 ABBA (A vs B, B vs C)
    // =========================================================================
    eprintln!("=== [#1595 PART 2] Loading Qwen4-35B-A3B NVFP4 + DFlash2 on RTX PRO 5000 72GB ===");
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 4096)?;
    gpu.init_slots(1)?;
    let has_df2 = gpu.load_dflash2(Some(Path::new(&df2_dir)))?;
    assert!(has_df2, "DFlash2 must load on RTX PRO 5000");

    struct RunOutcome {
        out: Vec<u32>,
        tps: f64,
        p95_ms: f64,
        ttft_ms: f64,
        mask_ms: f64,
        misses: u64,
        hits: u64,
        logits: Vec<f32>,
    }

    let run_one = |gpu: &mut Qwen4GpuEngine,
                   rf: &ResponseFormat,
                   prompt_ids: &[u32],
                   arm_b: bool,
                   arm_c: bool,
                   spec_cap: usize|
     -> Result<RunOutcome, String> {
        gpu.reset_slot(0)?;
        gpu.set_forbid_thinking(true);
        let mut g_opt =
            CompiledGrammar::from_response_format_shared(rf, &shared_vocab, eos_ids.clone(), 512);
        let mut mask_ms = 0.0f64;
        if let Some(g) = g_opt.as_mut() {
            g.set_opt_fields_arm_b_enabled_1595(arm_b);
            g.set_opt_fields_arm_c_enabled_1595(arm_c);
            let tm0 = Instant::now();
            let bs0 = g.allow_bitset().clone();
            mask_ms += tm0.elapsed().as_secs_f64() * 1e3;
            gpu.set_allow_bitset(&bs0)?;
        } else {
            gpu.clear_allow_bitset();
        }
        let t_pf = Instant::now();
        let mut cur = gpu.prefill_slot(0, prompt_ids)?;
        let ttft_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        if let Some(g) = g_opt.as_mut() {
            g.advance_token(cur);
        }

        let mut hist = prompt_ids.to_vec();
        let mut out = vec![cur];
        let mut itls = Vec::new();
        let max_new = 1024usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let ts = Instant::now();
            let emitted = if let Some(g) = g_opt.as_mut() {
                if spec_cap == 0 {
                    let tm = Instant::now();
                    let bs = g.allow_bitset().clone();
                    mask_ms += tm.elapsed().as_secs_f64() * 1e3;
                    gpu.set_allow_bitset(&bs)?;
                    let nt = gpu.forward_token(cur, true)?;
                    g.advance_token(nt);
                    vec![nt]
                } else {
                    let rem = (max_new - out.len()).min(spec_cap);
                    let (em, _, _, _) = gpu.spec_decode_step_guided(&hist, cur, rem, g)?;
                    em
                }
            } else if spec_cap == 0 {
                vec![gpu.forward_token(cur, true)?]
            } else {
                let rem = (max_new - out.len()).min(spec_cap);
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
                if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        assert!(
            out.len() < max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT,
            "generation truncated at max_new={max_new}"
        );
        let e2e_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let tps = (out.len() as f64) / e2e_s;
        let logits = gpu.read_logits()?;
        let (misses, hits) = g_opt
            .as_ref()
            .map(|g| (g.cache_misses, g.cache_hits))
            .unwrap_or((0, 0));
        Ok(RunOutcome {
            out,
            tps,
            p95_ms: p95(itls),
            ttft_ms,
            mask_ms,
            misses,
            hits,
            logits,
        })
    };

    let build_invoice_prompt = |n: usize, early: bool| -> Vec<u32> {
        let user = if early {
            format!(
                "Output a valid JSON invoice object with ONLY f00=\"INV-01\" and f01=\"JPY\" (omit all other optional fields f02..f{:02}). Output JSON only.",
                n - 1
            )
        } else {
            let mut kvs = Vec::with_capacity(n);
            for i in 0..n {
                kvs.push(format!("f{i:02}=V{i:02}"));
            }
            format!(
                "Transcribe ALL {n} invoice string fields in exact order into JSON: {}. Output JSON only.",
                kvs.join(", ")
            )
        };
        let turns = vec![("user", user.as_str())];
        tok.encode_qwen4_chat_turns(&turns, "off")
    };

    let cases: Vec<(&str, ResponseFormat, Vec<u32>, bool)> = vec![
        (
            "64f_all_opt_full",
            ResponseFormat::JsonSchema {
                name: "inv64_opt".into(),
                schema: make_invoice_schema(64, "all_opt"),
            },
            build_invoice_prompt(64, false),
            true,
        ),
        (
            "64f_last_req_full",
            ResponseFormat::JsonSchema {
                name: "inv64_lreq".into(),
                schema: make_invoice_schema(64, "last_req"),
            },
            build_invoice_prompt(64, false),
            true,
        ),
        (
            "32f_all_opt_full",
            ResponseFormat::JsonSchema {
                name: "inv32_opt".into(),
                schema: make_invoice_schema(32, "all_opt"),
            },
            build_invoice_prompt(32, false),
            true,
        ),
        (
            "8f_all_opt_full",
            ResponseFormat::JsonSchema {
                name: "inv8_opt".into(),
                schema: make_invoice_schema(8, "all_opt"),
            },
            build_invoice_prompt(8, false),
            false,
        ),
        (
            "ctrl_64f_early_close",
            ResponseFormat::JsonSchema {
                name: "inv64_early".into(),
                schema: make_invoice_schema(64, "all_opt"),
            },
            build_invoice_prompt(64, true),
            false,
        ),
        (
            "ctrl_32f_all_req",
            ResponseFormat::JsonSchema {
                name: "inv32_req".into(),
                schema: make_invoice_schema(32, "all_req"),
            },
            build_invoice_prompt(32, false),
            false,
        ),
        (
            "ctrl_16f_addl_true",
            ResponseFormat::JsonSchema {
                name: "inv16_addl".into(),
                schema: make_invoice_schema(16, "addl_true"),
            },
            build_invoice_prompt(16, false),
            false,
        ),
        (
            "ctrl_array",
            ResponseFormat::JsonSchema {
                name: "arr".into(),
                schema: make_ctrl_array_schema(),
            },
            tok.encode_qwen4_chat_turns(
                &[(
                    "user",
                    "Return a JSON array of 10 city codes like \"TYO\", \"OSA\". JSON only.",
                )],
                "off",
            ),
            false,
        ),
        (
            "ctrl_anyof",
            ResponseFormat::JsonSchema {
                name: "anyof".into(),
                schema: make_ctrl_anyof_schema(),
            },
            tok.encode_qwen4_chat_turns(
                &[(
                    "user",
                    "Return JSON with kind=\"A\" and code=\"JP01\". JSON only.",
                )],
                "off",
            ),
            false,
        ),
        (
            "ctrl_free_text",
            ResponseFormat::Text,
            tok.encode_qwen4_chat_turns(
                &[("user", "Write 4 short sentences about maritime logistics.")],
                "off",
            ),
            false,
        ),
    ];

    for &spec_cap in &[0usize, 7usize] {
        eprintln!(
            "\n=== [#1595 GPU ABBA] spec_cap={spec_cap} (N={pairs} pairs A-B-B-A & B-C-C-B) ==="
        );
        for (name, rf, prompt_ids, do_b_vs_c) in &cases {
            // Warmup + 0-ULP parity across A, B, C
            let wa = run_one(&mut gpu, rf, prompt_ids, false, false, spec_cap)?;
            let wb = run_one(&mut gpu, rf, prompt_ids, true, false, spec_cap)?;
            let wc = run_one(&mut gpu, rf, prompt_ids, true, true, spec_cap)?;
            assert_eq!(
                wa.out, wb.out,
                "token mismatch A vs B on {name} spec={spec_cap}"
            );
            assert_eq!(
                wa.out, wc.out,
                "token mismatch A vs C on {name} spec={spec_cap}"
            );
            assert_eq!(
                wa.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                wb.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "0-ULP logit mismatch A vs B on {name} spec={spec_cap}"
            );
            assert_eq!(
                wa.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                wc.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "0-ULP logit mismatch A vs C on {name} spec={spec_cap}"
            );

            // A vs C (full) and for primary cases also A vs B and B vs C
            let run_abba = |gpu: &mut Qwen4GpuEngine,
                            p1: (bool, bool),
                            p2: (bool, bool),
                            tag: &str|
             -> Result<(), String> {
                let mut tps1 = Vec::with_capacity(pairs);
                let mut tps2 = Vec::with_capacity(pairs);
                let mut ttft1 = Vec::with_capacity(pairs);
                let mut ttft2 = Vec::with_capacity(pairs);
                let mut p95_1 = Vec::with_capacity(pairs);
                let mut p95_2 = Vec::with_capacity(pairs);
                let mut m1 = Vec::with_capacity(pairs);
                let mut m2 = Vec::with_capacity(pairs);
                let mut deltas = Vec::with_capacity(pairs);
                let mut wins = 0usize;
                for r in 0..pairs {
                    let (r1, r2) = if r % 2 == 0 {
                        let a = run_one(gpu, rf, prompt_ids, p1.0, p1.1, spec_cap)?;
                        let b = run_one(gpu, rf, prompt_ids, p2.0, p2.1, spec_cap)?;
                        (a, b)
                    } else {
                        let b = run_one(gpu, rf, prompt_ids, p2.0, p2.1, spec_cap)?;
                        let a = run_one(gpu, rf, prompt_ids, p1.0, p1.1, spec_cap)?;
                        (a, b)
                    };
                    if r2.tps > r1.tps {
                        wins += 1;
                    }
                    deltas.push((r2.tps - r1.tps) / r1.tps * 100.0);
                    tps1.push(r1.tps);
                    tps2.push(r2.tps);
                    ttft1.push(r1.ttft_ms);
                    ttft2.push(r2.ttft_ms);
                    p95_1.push(r1.p95_ms);
                    p95_2.push(r2.p95_ms);
                    m1.push(r1.mask_ms);
                    m2.push(r2.mask_ms);
                }
                let mt1 = median(tps1);
                let mt2 = median(tps2);
                let pct = (mt2 - mt1) / mt1 * 100.0;
                let ci_lo = paired_ci95_lower(&deltas);
                let mtt1 = median(ttft1);
                let mtt2 = median(ttft2);
                let mp1 = median(p95_1);
                let mp2 = median(p95_2);
                let mm1 = median(m1);
                let mm2 = median(m2);
                eprintln!(
                    "[#1595 spec={spec_cap} {name:<20} {tag:<5} tok={:<3} miss={:<3} hit={:<3}] tok/s: {mt1:>7.2} -> {mt2:>7.2} ({pct:>+6.2}%, CI95_lo={ci_lo:>+6.2}%, wins={wins}/{pairs}) | TTFT {mtt1:.2}->{mtt2:.2}ms | p95 {mp1:.2}->{mp2:.2}ms | mask {mm1:.2}->{mm2:.2}ms",
                    wa.out.len(),
                    wa.misses,
                    wa.hits,
                );
                Ok(())
            };

            if *do_b_vs_c {
                run_abba(&mut gpu, (false, false), (true, false), "A->B")?;
                run_abba(&mut gpu, (true, false), (true, true), "B->C")?;
                run_abba(&mut gpu, (false, false), (true, true), "A->C")?;
            } else {
                run_abba(&mut gpu, (false, false), (true, true), "A->C")?;
            }
        }
    }
    Ok(())
}
