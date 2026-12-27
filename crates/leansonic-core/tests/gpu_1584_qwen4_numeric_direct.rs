//! Physical Blackwell GPU Verification & N=10 ABBA Benchmark for Issue `#1584`:
//! Qwen4-35B-A3B JSON 13-State Direct Numeric Mask (Arm B) & Unique-ID Early Stop (Arm C).
//!
//! Run on RTX PRO 5000 72 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! Q4_1584_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
//! Q4_1584_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
//!   cargo test --release -p leansonic-core --test gpu_1584_qwen4_numeric_direct -- --ignored --nocapture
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

fn make_nfield_schema(n: usize, ty: &str) -> JsonSchema {
    let props: Vec<String> = (0..n)
        .map(|i| format!(r#""v{i}":{{"type":"{ty}"}}"#))
        .collect();
    let reqs: Vec<String> = (0..n).map(|i| format!(r#""v{i}""#)).collect();
    JsonSchema::from_json_str(&format!(
        r#"{{"type":"object","properties":{{{}}},"required":[{}],"additionalProperties":false}}"#,
        props.join(","),
        reqs.join(",")
    ))
    .expect("nfield schema")
}

fn make_ctrl_enum_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"mode":{"enum":["SEA","AIR","RAIL","ROAD"]},"ok":{"type":"boolean"}},"required":["mode","ok"],"additionalProperties":false}"#,
    )
    .expect("ctrl enum")
}

fn make_ctrl_anyof_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"anyOf":[{"type":"object","properties":{"kind":{"enum":["A"]},"code":{"type":"string"}},"required":["kind","code"],"additionalProperties":false},{"type":"object","properties":{"kind":{"enum":["B"]},"port":{"type":"string"}},"required":["kind","port"],"additionalProperties":false}]}"#,
    )
    .expect("ctrl anyof")
}

fn make_ctrl_array_schema() -> JsonSchema {
    JsonSchema::from_json_str(r#"{"type":"array","items":{"type":"number"}}"#).expect("ctrl array")
}

fn make_ctrl_string_schema() -> JsonSchema {
    JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"s0":{"type":"string"},"s1":{"type":"string"},"s2":{"type":"string"},"s3":{"type":"string"}},"required":["s0","s1","s2","s3"],"additionalProperties":false}"#,
    )
    .expect("ctrl string")
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + Qwen4-35B-A3B-NVFP4 + DFlash2"]
fn gpu_1584_qwen4_numeric_direct_pro5000() -> Result<(), String> {
    let weights_dir = std::env::var("Q4_1584_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("Q4_1584_DF2")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let pairs: usize = std::env::var("Q4_1584_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let tok_path = std::env::var("Q4_1584_TOK").unwrap_or_else(|_| {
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
    // PART 1: Exhaustive 248,320-ID Real Qwen4 Vocab Oracle Parity (13 states x multiple parents)
    //         + Forced 13-State Cold-Mask & Unique N=10 ABBA (Arm A vs Arm B vs Arm C)
    // =========================================================================
    eprintln!(
        "=== [#1584] Exhaustive 248,320-ID Qwen4 Oracle Parity & 13-State Cold-Mask N={pairs} ABBA ==="
    );
    let schema_32int = make_nfield_schema(32, "integer");
    let schema_32num = make_nfield_schema(32, "number");
    let st_32int_root = GrammarState::from_json_schema(schema_32int.clone());
    let st_32num_root = GrammarState::from_json_schema(schema_32num.clone());
    let st_standalone_int = GrammarState::from_json_schema(JsonSchema::Integer);
    let st_standalone_num = GrammarState::from_json_schema(JsonSchema::Number);

    let probe_states: Vec<(String, GrammarState)> = vec![
        (
            "IntStart(mid)".into(),
            st_32int_root.advance_bytes(b"{\"v0\": ").unwrap(),
        ),
        (
            "IntAfterMinus(mid)".into(),
            st_32int_root.advance_bytes(b"{\"v0\": -").unwrap(),
        ),
        (
            "IntZero(mid)".into(),
            st_32int_root.advance_bytes(b"{\"v0\": 0").unwrap(),
        ),
        (
            "IntDigits(mid)".into(),
            st_32int_root.advance_bytes(b"{\"v0\": 1").unwrap(),
        ),
        (
            "NumStart(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": ").unwrap(),
        ),
        (
            "NumAfterMinus(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": -").unwrap(),
        ),
        (
            "NumZero(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 0").unwrap(),
        ),
        (
            "NumDigits(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1").unwrap(),
        ),
        (
            "NumFracFirst(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1.").unwrap(),
        ),
        (
            "NumFracDigits(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1.2").unwrap(),
        ),
        (
            "NumExpStart(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1e").unwrap(),
        ),
        (
            "NumExpFirst(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1e+").unwrap(),
        ),
        (
            "NumExpDigits(mid)".into(),
            st_32num_root.advance_bytes(b"{\"v0\": 1e1").unwrap(),
        ),
        (
            "IntZero(empty)".into(),
            st_standalone_int.advance_bytes(b"0").unwrap(),
        ),
        (
            "NumDigits(empty)".into(),
            st_standalone_num.advance_bytes(b"1").unwrap(),
        ),
        ("NumDigits(close})".into(), {
            let s1 = GrammarState::from_json_schema(make_nfield_schema(1, "number"));
            s1.advance_bytes(b"{\"v0\": 1").unwrap()
        }),
    ];

    let mut total_checked: u64 = 0;
    for (lbl, st) in &probe_states {
        let mut cg_a0 =
            CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
        cg_a0.set_num_direct_mask_enabled_1584(false);
        cg_a0.set_num_direct_unique_enabled_1584(false);

        let mut cg_b0 =
            CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
        cg_b0.set_num_direct_mask_enabled_1584(true);
        cg_b0.set_num_direct_unique_enabled_1584(false);

        let mut cg_c0 =
            CompiledGrammar::with_shared_vocab(st.clone(), &shared_vocab, eos_ids.clone(), 16);
        cg_c0.set_num_direct_mask_enabled_1584(true);
        cg_c0.set_num_direct_unique_enabled_1584(true);

        let ba = cg_a0.allow_bitset_for_state(st, false).clone();
        let bb = cg_b0.allow_bitset_for_state(st, false).clone();
        assert_eq!(ba.as_u32_slice(), bb.as_u32_slice(), "{lbl}: A != B bitset");
        assert_eq!(
            cg_a0.unique_forced_span(),
            cg_c0.unique_forced_span(),
            "{lbl}: A != C uniq"
        );

        // Exhaustive 248,320-ID oracle check against `GrammarState::advance_bytes`
        let accepting = st.is_accepting();
        for (tid, bytes) in vocab_bytes.iter().enumerate() {
            let want = if accepting && eos_ids.contains(&(tid as u32)) {
                true
            } else {
                !bytes.is_empty() && st.advance_bytes(bytes).is_some()
            };
            assert_eq!(bb.is_allowed(tid), want, "{lbl}: tid={tid} oracle mismatch");
            total_checked += 1;
        }

        // N=10 ABBA cold mask & unique timing
        let mut a_us = Vec::new();
        let mut b_us = Vec::new();
        let mut ua_us = Vec::new();
        let mut uc_us = Vec::new();
        for _ in 0..pairs {
            for fast in [false, true, true, false] {
                let mut cg = CompiledGrammar::with_shared_vocab(
                    st.clone(),
                    &shared_vocab,
                    eos_ids.clone(),
                    16,
                );
                cg.set_num_direct_mask_enabled_1584(fast);
                let t0 = Instant::now();
                let _ = cg.allow_bitset_for_state(st, false);
                let us = t0.elapsed().as_secs_f64() * 1e6;
                if fast {
                    b_us.push(us);
                } else {
                    a_us.push(us);
                }

                let mut cgu = CompiledGrammar::with_shared_vocab(
                    st.clone(),
                    &shared_vocab,
                    eos_ids.clone(),
                    16,
                );
                cgu.set_num_direct_unique_enabled_1584(fast);
                let tu = Instant::now();
                let _ = cgu.unique_forced_span();
                let uus = tu.elapsed().as_secs_f64() * 1e6;
                if fast {
                    uc_us.push(uus);
                } else {
                    ua_us.push(uus);
                }
            }
        }
        let ma = median(a_us);
        let mb = median(b_us);
        let mua = median(ua_us);
        let muc = median(uc_us);
        eprintln!(
            "[#1584 STATE {lbl:<18} allowed={:<6}] mask A={ma:>7.1}us B={mb:>6.1}us ({:+.1}%) | uniq A={mua:>6.1}us C={muc:>5.1}us ({:+.1}%)",
            bb.count_allowed(),
            (mb - ma) / ma * 100.0,
            (muc - mua) / mua * 100.0,
        );
    }
    eprintln!("[#1584 ORACLE] Verified {total_checked} (state, vocab_id) pairs across 248,320 Qwen4 IDs -> 0 diffs");

    // =========================================================================
    // PART 2: Real Blackwell GPU E2E 0-ULP & N=10 ABBA (Qwen4-35B-A3B spec=0 & DFlash2 spec=7)
    // =========================================================================
    eprintln!("=== [#1584] Loading Qwen4-35B-A3B NVFP4 + DFlash2 on RTX PRO 5000 72GB ===");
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
        hits: usize,
        logits: Vec<f32>,
    }

    let run_one = |gpu: &mut Qwen4GpuEngine,
                   rf: &ResponseFormat,
                   prompt_ids: &[u32],
                   mask_fast: bool,
                   uniq_fast: bool,
                   spec_cap: usize|
     -> Result<RunOutcome, String> {
        gpu.reset_slot(0)?;
        gpu.set_forbid_thinking(true);
        let mut g_opt =
            CompiledGrammar::from_response_format_shared(rf, &shared_vocab, eos_ids.clone(), 512);
        let mut mask_ms = 0.0f64;
        if let Some(g) = g_opt.as_mut() {
            g.set_num_direct_mask_enabled_1584(mask_fast);
            g.set_num_direct_unique_enabled_1584(uniq_fast);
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
        let max_new = 512usize;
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
        let e2e_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let tps = (out.len() as f64) / e2e_s;
        let logits = gpu.read_logits()?;
        let (misses, hits) = g_opt
            .as_ref()
            .map(|g| (g.cache_misses as usize, g.cache_hits as usize))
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

    let p_8int = tok.encode_qwen4_chat_turns(
        &[("user", "Return an invoice JSON with integers v0=0, v1=-17, v2=420, v3=-9081, v4=0, v5=15, v6=-3, v7=88421. Output JSON only.")],
        "off",
    );
    let p_32int = tok.encode_qwen4_chat_turns(
        &[("user", "Return an invoice JSON with 32 required integer fields v0..v31 alternating 0, -1, 42, -908, 12345, -7, 0, 999 across all 32 keys. Output JSON only.")],
        "off",
    );
    let p_8num = tok.encode_qwen4_chat_turns(
        &[("user", "Return a scientific invoice JSON with numbers v0=0, v1=-0.25, v2=3.14159, v3=1.5e-4, v4=-2.75e+6, v5=0.001, v6=42.0, v7=-9.81e0. Output JSON only.")],
        "off",
    );
    let p_32num = tok.encode_qwen4_chat_turns(
        &[("user", "Return a scientific invoice JSON with 32 required number fields v0..v31 using exact values including 0, -0.5, 3.1415, 1.25e-4, -6.02e+23, 0.0007, -128.75, 4.2e+3 repeating across v0 through v31. Output JSON only.")],
        "off",
    );
    let p_ctrl_enum = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with mode \"SEA\" and ok true. Output JSON only.",
        )],
        "off",
    );
    let p_ctrl_anyof = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with kind \"B\" and port \"Yokohama\". Output JSON only.",
        )],
        "off",
    );
    let p_ctrl_arr = tok.encode_qwen4_chat_turns(
        &[("user", "Return a JSON array of 8 numbers: [0, -1.5, 2.25, 1e-3, -4.5e2, 0.0, 99, -7.1]. Output JSON only.")],
        "off",
    );
    let p_ctrl_str = tok.encode_qwen4_chat_turns(
        &[("user", "Return JSON with s0=\"alpha\", s1=\"beta\", s2=\"gamma\", s3=\"delta\". Output JSON only.")],
        "off",
    );
    let p_ctrl_free = tok.encode_qwen4_chat_turns(
        &[("user", "List 5 prime numbers in one short sentence.")],
        "off",
    );

    let workloads: Vec<(&str, ResponseFormat, &[u32], bool)> = vec![
        (
            "8field_int",
            ResponseFormat::JsonSchema {
                name: "i8".into(),
                schema: make_nfield_schema(8, "integer"),
            },
            &p_8int,
            true,
        ),
        (
            "32field_int",
            ResponseFormat::JsonSchema {
                name: "i32".into(),
                schema: make_nfield_schema(32, "integer"),
            },
            &p_32int,
            true,
        ),
        (
            "8field_num",
            ResponseFormat::JsonSchema {
                name: "n8".into(),
                schema: make_nfield_schema(8, "number"),
            },
            &p_8num,
            true,
        ),
        (
            "32field_num",
            ResponseFormat::JsonSchema {
                name: "n32".into(),
                schema: make_nfield_schema(32, "number"),
            },
            &p_32num,
            true,
        ),
        (
            "ctrl_enum",
            ResponseFormat::JsonSchema {
                name: "ce".into(),
                schema: make_ctrl_enum_schema(),
            },
            &p_ctrl_enum,
            true,
        ),
        (
            "ctrl_anyOf",
            ResponseFormat::JsonSchema {
                name: "ca".into(),
                schema: make_ctrl_anyof_schema(),
            },
            &p_ctrl_anyof,
            true,
        ),
        (
            "ctrl_array",
            ResponseFormat::JsonSchema {
                name: "cr".into(),
                schema: make_ctrl_array_schema(),
            },
            &p_ctrl_arr,
            true,
        ),
        (
            "ctrl_string",
            ResponseFormat::JsonSchema {
                name: "cs".into(),
                schema: make_ctrl_string_schema(),
            },
            &p_ctrl_str,
            true,
        ),
        (
            "ctrl_unconstrained",
            ResponseFormat::Text,
            &p_ctrl_free,
            false,
        ),
    ];

    for &spec_cap in &[0usize, 7] {
        eprintln!("=== [#1584] GPU E2E 0-ULP & N={pairs} ABBA (spec={spec_cap}) ===");
        for (label, rf, pids, must_complete) in &workloads {
            let ra = run_one(&mut gpu, rf, pids, false, false, spec_cap)?;
            let rb = run_one(&mut gpu, rf, pids, true, false, spec_cap)?;
            let rc = run_one(&mut gpu, rf, pids, true, true, spec_cap)?;
            if *must_complete {
                assert!(
                    ra.out.len() < 512,
                    "{label} spec={spec_cap} truncated at 512 tokens!"
                );
            }
            assert_eq!(ra.out, rb.out, "{label} spec={spec_cap} A!=B");
            assert_eq!(ra.out, rc.out, "{label} spec={spec_cap} A!=C");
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
            }
            let ref_ids = ra.out;
            let (misses, hits) = (ra.misses, ra.hits);

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut c_tps = Vec::new();
            let mut a_ttft = Vec::new();
            let mut b_ttft = Vec::new();
            let mut a_p95 = Vec::new();
            let mut b_p95 = Vec::new();
            let mut a_msk = Vec::new();
            let mut b_msk = Vec::new();
            let mut diff_b = Vec::new();
            let mut diff_c = Vec::new();
            let mut diff_cb = Vec::new();

            for pair in 0..pairs {
                let order = if pair % 2 == 0 {
                    [0u8, 1, 2]
                } else {
                    [2u8, 1, 0]
                };
                let (mut ta, mut tb, mut tc) = (0.0, 0.0, 0.0);
                for arm in order {
                    let (mf, uf) = match arm {
                        0 => (false, false),
                        1 => (true, false),
                        _ => (true, true),
                    };
                    let r = run_one(&mut gpu, rf, pids, mf, uf, spec_cap)?;
                    assert_eq!(r.out, ref_ids);
                    match arm {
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
                            b_ttft.push(r.ttft_ms);
                            b_p95.push(r.p95_ms);
                            b_msk.push(r.mask_ms);
                        }
                        _ => {
                            tc = r.tps;
                            c_tps.push(r.tps);
                        }
                    }
                }
                diff_b.push((tb - ta) / ta * 100.0);
                diff_c.push((tc - ta) / ta * 100.0);
                diff_cb.push((tc - tb) / tb * 100.0);
            }
            let ma = median(a_tps);
            let mb = median(b_tps);
            let mc = median(c_tps);
            let mma = median(a_msk);
            let mmb = median(b_msk);
            let msk_pct = if mma > 0.0 {
                (mmb - mma) / mma * 100.0
            } else {
                0.0
            };
            eprintln!(
                "[#1584 spec={spec_cap} {label:<18} tok={:>3} m/h={:>3}/{:<3}] tok/s A={ma:>6.2} B={mb:>6.2} ({:+.2}% CI_lo={:+.2}%) C={mc:>6.2} ({:+.2}% vsB={:+.2}% CI_lo={:+.2}%) | TTFT A={:.2} B={:.2}ms | p95 A={:.2} B={:.2}ms | msk A={mma:.2} B={mmb:.2}ms ({msk_pct:+.1}%)",
                ref_ids.len(),
                misses,
                hits,
                (mb - ma) / ma * 100.0,
                paired_ci95_lower(&diff_b),
                (mc - ma) / ma * 100.0,
                (mc - mb) / mb * 100.0,
                paired_ci95_lower(&diff_cb),
                median(a_ttft),
                median(b_ttft),
                median(a_p95),
                median(b_p95),
            );
        }
    }

    Ok(())
}
