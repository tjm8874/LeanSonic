//! Physical Blackwell GPU Verification & N=10 ABBA Benchmark for Issue `#1574`:
//! Qwen4-35B-A3B Multi-Value JSON `LiteralUnion` Enum Binary Search (Arm B) & 2nd-Byte Index (Arm C).
//!
//! Run on RTX PRO 5000 72 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! Q4_1574_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
//! Q4_1574_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
//!   cargo test --release -p leansonic-core --test gpu_1574_qwen4_lit_union_bsearch -- --ignored --nocapture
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
    // t_{0.975, df=9} = 2.262 (conservative for n >= 10)
    mean - 2.262 * se
}

fn make_single_enum_schema(m: usize) -> JsonSchema {
    let vals: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    JsonSchema::from_json_str(&format!(
        r#"{{"type":"object","properties":{{"mode":{{"enum":[{}]}}}},"required":["mode"],"additionalProperties":false}}"#,
        vals.join(",")
    ))
    .expect("single enum schema")
}

fn make_8field_enum_schema(m: usize) -> JsonSchema {
    let vals: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    let arr = vals.join(",");
    let props: Vec<String> = (0..8)
        .map(|f| format!(r#""m{f}":{{"enum":[{arr}]}}"#))
        .collect();
    let reqs: Vec<String> = (0..8).map(|f| format!(r#""m{f}""#)).collect();
    JsonSchema::from_json_str(&format!(
        r#"{{"type":"object","properties":{{{}}},"required":[{}],"additionalProperties":false}}"#,
        props.join(","),
        reqs.join(",")
    ))
    .expect("8field enum schema")
}

fn make_ctrl_2choice_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"mode":{"enum":["air cargo 001","air cargo 002"]},"ok":{"type":"boolean"},"n":{"enum":[1,10,2,3,4,5,6,7,8]},"note":{"type":"string"}},"required":["mode","ok","n","note"],"additionalProperties":false}"#,
    )
    .expect("ctrl schema")
}

fn make_ctrl_anyof_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"anyOf":[{"type":"object","properties":{"mode":{"enum":["SEA"]},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false},{"type":"object","properties":{"mode":{"enum":["AIR"]},"airport":{"type":"string"}},"required":["mode","airport"],"additionalProperties":false}]}"#,
    )
    .expect("anyof schema")
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Qwen4-35B-A3B-NVFP4 + DFlash2"]
fn gpu_1574_qwen4_lit_union_bsearch_pro5000() -> Result<(), String> {
    let weights_dir = std::env::var("Q4_1574_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_1574_DF2")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let pairs: usize = std::env::var("Q4_1574_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let tok_path = std::env::var("Q4_1574_TOK").unwrap_or_else(|_| {
        let p1 = format!("{weights_dir}/tokenizer.json");
        if Path::new(&p1).exists() {
            p1
        } else {
            format!("{weights_dir}/tokenizer-compat/tokenizer.json")
        }
    });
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
    let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes.clone());
    let eos_ids = vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    // =========================================================================
    // PART 1: Exhaustive 248,320-ID Oracle Parity + Cold-Mask & Unique N=10 ABBA (A vs B vs C)
    // =========================================================================
    eprintln!("=== [#1574] Real Qwen4 248,320-ID Oracle Parity & Cold-Mask N={pairs} ABBA ===");
    for &m in &[8usize, 64, 256] {
        let st_root = GrammarState::from_json_schema(make_single_enum_schema(m));
        for (pos_lbl, consumed) in [
            ("unconsumed", &b"{\"mode\": "[..]),
            ("open_quote", &b"{\"mode\": \""[..]),
            ("after_air", &b"{\"mode\": \"air"[..]),
            ("after_spc", &b"{\"mode\": \"air cargo "[..]),
        ] {
            let st = st_root.advance_bytes(consumed).expect("advance consumed");

            let mut cg_a0 =
                CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
            cg_a0.set_literal_union_bsearch_mode_1574(0);
            cg_a0.set_literal_union_unique_mode_1574(0);
            let mut cg_b0 =
                CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
            cg_b0.set_literal_union_bsearch_mode_1574(1);
            cg_b0.set_literal_union_unique_mode_1574(1);
            let mut cg_c0 =
                CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
            cg_c0.set_literal_union_bsearch_mode_1574(2);
            cg_c0.set_literal_union_unique_mode_1574(2);

            let ba = cg_a0.allow_bitset_for_state(&st, false).clone();
            let bb = cg_b0.allow_bitset_for_state(&st, false).clone();
            let bc = cg_c0.allow_bitset_for_state(&st, false).clone();
            assert_eq!(ba.as_u32_slice(), bb.as_u32_slice(), "M={m} {pos_lbl} A!=B");
            assert_eq!(ba.as_u32_slice(), bc.as_u32_slice(), "M={m} {pos_lbl} A!=C");
            assert_eq!(ba.count_allowed(), bc.count_allowed());
            let ua = cg_a0.unique_forced_span();
            let ub = cg_b0.unique_forced_span();
            let uc = cg_c0.unique_forced_span();
            assert_eq!(ua, ub, "M={m} {pos_lbl} uniq A!=B");
            assert_eq!(ua, uc, "M={m} {pos_lbl} uniq A!=C");

            if m == 64 {
                for (tid, bytes) in vocab_bytes.iter().enumerate() {
                    let want = !bytes.is_empty() && st.advance_bytes(bytes).is_some();
                    assert_eq!(
                        bc.is_allowed(tid),
                        want,
                        "M=64 {pos_lbl} tid={tid} oracle mismatch"
                    );
                }
            }

            let mut a_us = Vec::new();
            let mut b_us = Vec::new();
            let mut c_us = Vec::new();
            let mut ua_us = Vec::new();
            let mut ub_us = Vec::new();
            let mut uc_us = Vec::new();
            for _ in 0..pairs {
                for mode in [0u8, 1, 2, 2, 1, 0] {
                    let mut cg = CompiledGrammar::with_shared_vocab(
                        st.clone(),
                        &shared_vocab,
                        eos_ids.clone(),
                        16,
                    );
                    cg.set_literal_union_bsearch_mode_1574(mode);
                    let t0 = Instant::now();
                    let _ = cg.allow_bitset_for_state(&st, false);
                    let us = t0.elapsed().as_secs_f64() * 1e6;
                    match mode {
                        0 => a_us.push(us),
                        1 => b_us.push(us),
                        _ => c_us.push(us),
                    }

                    let mut cgu = CompiledGrammar::with_shared_vocab(
                        st.clone(),
                        &shared_vocab,
                        eos_ids.clone(),
                        16,
                    );
                    cgu.set_literal_union_unique_mode_1574(mode);
                    let tu = Instant::now();
                    let _ = cgu.unique_forced_span();
                    let uus = tu.elapsed().as_secs_f64() * 1e6;
                    match mode {
                        0 => ua_us.push(uus),
                        1 => ub_us.push(uus),
                        _ => uc_us.push(uus),
                    }
                }
            }
            let ma = median(a_us);
            let mb = median(b_us);
            let mc = median(c_us);
            let mua = median(ua_us);
            let mub = median(ub_us);
            let muc = median(uc_us);
            eprintln!(
                "[#1574 MASK M={m:>3} {pos_lbl:<10} allowed={:<6}] A={ma:>9.1}us  B={mb:>8.1}us ({:+.1}%)  C={mc:>7.1}us ({:+.1}%) | uniq A={mua:>6.1}us B={mub:>6.1}us C={muc:>6.1}us",
                bc.count_allowed(),
                (mb - ma) / ma * 100.0,
                (mc - ma) / ma * 100.0,
            );
        }
    }

    // =========================================================================
    // PART 2: Real Blackwell GPU E2E 0-ULP & N=10 ABBA (Qwen4-35B-A3B spec=0 & DFlash2 spec=7)
    // =========================================================================
    eprintln!("=== [#1574] Loading Qwen4-35B-A3B NVFP4 + DFlash2 on RTX PRO 5000 72GB ===");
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
        misses: usize,
        logits: Vec<f32>,
    }

    let run_one = |gpu: &mut Qwen4GpuEngine,
                   rf: &ResponseFormat,
                   prompt_ids: &[u32],
                   mask_mode: u8,
                   uniq_mode: u8,
                   spec_cap: usize|
     -> Result<RunOutcome, String> {
        gpu.reset_slot(0)?;
        gpu.set_forbid_thinking(true);
        let mut g =
            CompiledGrammar::from_response_format_shared(rf, &shared_vocab, eos_ids.clone(), 512)
                .ok_or_else(|| "compile grammar failed".to_string())?;
        g.set_literal_union_bsearch_mode_1574(mask_mode);
        g.set_literal_union_unique_mode_1574(uniq_mode);
        let tm0 = Instant::now();
        let bs0 = g.allow_bitset().clone();
        let mut mask_ms = tm0.elapsed().as_secs_f64() * 1e3;
        gpu.set_allow_bitset(&bs0)?;
        let t_pf = Instant::now();
        let mut cur = gpu.prefill_slot(0, prompt_ids)?;
        let ttft_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        g.advance_token(cur);

        let mut hist = prompt_ids.to_vec();
        let mut out = vec![cur];
        let mut itls = Vec::new();
        let max_new = 128usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let ts = Instant::now();
            let emitted = if spec_cap == 0 {
                let tm = Instant::now();
                let bs = g.allow_bitset().clone();
                mask_ms += tm.elapsed().as_secs_f64() * 1e3;
                gpu.set_allow_bitset(&bs)?;
                let nt = gpu.forward_token(cur, true)?;
                g.advance_token(nt);
                vec![nt]
            } else {
                let rem = (max_new - out.len()).min(spec_cap);
                let (em, _, _, _) = gpu.spec_decode_step_guided(&hist, cur, rem, &mut g)?;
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
        let e2e_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let tps = (out.len() as f64) / e2e_s;
        let logits = gpu.read_logits()?;
        Ok(RunOutcome {
            out,
            tps,
            p95_ms: p95(itls),
            ttft_ms,
            mask_ms,
            misses: g.cache_misses as usize,
            logits,
        })
    };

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
    let p_anyof = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON for sea freight mode \"SEA\" and port \"Yokohama\". Output JSON only.",
        )],
        "off",
    );

    let workloads: Vec<(&str, JsonSchema, &[u32])> = vec![
        ("1field_M64", make_single_enum_schema(64), &p_single),
        ("8field_M64", make_8field_enum_schema(64), &p_8field),
        ("8field_M256", make_8field_enum_schema(256), &p_8field),
        ("ctrl_2ch_bool_num", make_ctrl_2choice_schema(), &p_ctrl),
        ("ctrl_anyOf", make_ctrl_anyof_schema(), &p_anyof),
    ];

    for &spec_cap in &[0usize, 7] {
        eprintln!("=== [#1574] GPU E2E 0-ULP & N={pairs} ABBA (spec={spec_cap}) ===");
        for (label, schema, pids) in &workloads {
            let rf = ResponseFormat::JsonSchema {
                name: (*label).to_string(),
                schema: schema.clone(),
            };
            // Warmup & 0-ULP token + logits verification (A vs B vs C, mask-only & mask+uniq)
            let ra = run_one(&mut gpu, &rf, pids, 0, 0, spec_cap)?;
            let rb = run_one(&mut gpu, &rf, pids, 1, 0, spec_cap)?;
            let rc = run_one(&mut gpu, &rf, pids, 2, 0, spec_cap)?;
            let rcu = run_one(&mut gpu, &rf, pids, 2, 2, spec_cap)?;
            let (ref_ids, misses_a) = (ra.out, ra.misses);
            assert_eq!(ref_ids, rb.out, "{label} spec={spec_cap} A!=B");
            assert_eq!(ref_ids, rc.out, "{label} spec={spec_cap} A!=C");
            assert_eq!(ref_ids, rcu.out, "{label} spec={spec_cap} A!=C+uniq");
            for i in 0..ra.logits.len() {
                assert_eq!(
                    ra.logits[i].to_bits(),
                    rb.logits[i].to_bits(),
                    "{label} logits A!=B @{i}"
                );
                assert_eq!(
                    ra.logits[i].to_bits(),
                    rc.logits[i].to_bits(),
                    "{label} logits A!=C @{i}"
                );
                assert_eq!(
                    ra.logits[i].to_bits(),
                    rcu.logits[i].to_bits(),
                    "{label} logits A!=Cu @{i}"
                );
            }

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut c_tps = Vec::new();
            let mut a_ttft = Vec::new();
            let mut c_ttft = Vec::new();
            let mut a_p95 = Vec::new();
            let mut c_p95 = Vec::new();
            let mut a_msk = Vec::new();
            let mut c_msk = Vec::new();
            let mut diff_b = Vec::new();
            let mut diff_c = Vec::new();

            for pair in 0..pairs {
                let order = if pair % 2 == 0 {
                    [0u8, 1, 2]
                } else {
                    [2u8, 1, 0]
                };
                let mut ta = 0.0;
                let mut tb = 0.0;
                let mut tc = 0.0;
                for mode in order {
                    // Measure mask optimization with uniq=0 first (separated as requested)
                    let r = run_one(&mut gpu, &rf, pids, mode, 0, spec_cap)?;
                    assert_eq!(r.out, ref_ids);
                    match mode {
                        0 => {
                            ta = r.tps;
                            a_tps.push(r.tps);
                            a_ttft.push(r.ttft_ms);
                            a_p95.push(r.p95_ms);
                            a_msk.push(r.mask_ms);
                        }
                        1 => {
                            tb = r.tps;
                            b_tps.push(r.tps);
                        }
                        _ => {
                            tc = r.tps;
                            c_tps.push(r.tps);
                            c_ttft.push(r.ttft_ms);
                            c_p95.push(r.p95_ms);
                            c_msk.push(r.mask_ms);
                        }
                    }
                }
                diff_b.push((tb - ta) / ta * 100.0);
                diff_c.push((tc - ta) / ta * 100.0);
            }
            let ma = median(a_tps);
            let mb = median(b_tps);
            let mc = median(c_tps);
            eprintln!(
                "[#1574 spec={spec_cap} {label:<18} tok={:>3} misses={:>2}] tok/s A={ma:>6.2} B={mb:>6.2} ({:+.2}% CI_lo={:+.2}%) C={mc:>6.2} ({:+.2}% CI_lo={:+.2}%) | TTFT A={:.2} C={:.2}ms | p95 A={:.2} C={:.2}ms | msk A={:.2} C={:.2}ms",
                ref_ids.len(),
                misses_a,
                (mb - ma) / ma * 100.0,
                paired_ci95_lower(&diff_b),
                (mc - ma) / ma * 100.0,
                paired_ci95_lower(&diff_c),
                median(a_ttft),
                median(c_ttft),
                median(a_p95),
                median(c_p95),
                median(a_msk),
                median(c_msk),
            );
        }
    }

    Ok(())
}
