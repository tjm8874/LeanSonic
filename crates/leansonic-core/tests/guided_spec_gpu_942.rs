use leansonic_core::grammar::{
    CompiledGrammar, ForcedDraftPlan, JsonSchema, ResponseFormat, SharedGrammarVocab,
};
use leansonic_core::serving::parse_openai_generation_request;

const MULTI_FIELD_SCHEMA_JSON: &str = r#"{
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "country": {"type": "string"},
        "continent": {"type": "string"},
        "population": {"type": "integer"},
        "area_km2": {"type": "integer"},
        "is_capital": {"type": "boolean"},
        "currency_code": {"type": "string"},
        "timezone": {"type": "string"},
        "language": {"type": "string"},
        "founded_year": {"type": "integer"}
    },
    "required": [
        "city", "country", "continent", "population", "area_km2",
        "is_capital", "currency_code", "timezone", "language", "founded_year"
    ],
    "additionalProperties": false
}"#;

#[test]
fn guided_spec_multi_span_forced_cursor_and_serving_request_942() {
    // End-to-end HTTP `response_format` -> `CompiledGrammar` -> multi-span `walk_forced_spec_drafts`
    // vs single-span truncation (CPU Gate 3 & Gate 5 verification for Issue #942).
    let req_body = format!(
        r#"{{"model":"qwen4-35b-a3b","messages":[{{"role":"user","content":"Return Tokyo facts as JSON"}}],"response_format":{{"type":"json_schema","json_schema":{{"name":"city_profile","strict":true,"schema":{MULTI_FIELD_SCHEMA_JSON}}}}}}}"#
    );
    let req = parse_openai_generation_request(&req_body, "qwen4-35b-a3b")
        .expect("strict json_schema request must parse");
    let rf = req
        .response_format
        .as_ref()
        .expect("response_format must be populated");

    // Unique-token vocabulary where each forced JSON key span satisfies `hUnique` (`count_allowed() == 1`, #952):
    let mut vocab: Vec<Vec<u8>> = vec![
        b"\"".to_vec(),
        b"Tokyo".to_vec(),
        b"Japan".to_vec(),
        b"Asia".to_vec(),
    ];
    let tok_quote = 0u32;
    let tok_tokyo = 1u32;
    let tok_japan = 2u32;
    let tok_asia = 3u32;
    let tok_city_key = vocab.len() as u32;
    vocab.push(b"{\"city\": \"".to_vec());
    let tok_after_q_country = vocab.len() as u32;
    vocab.push(b", \"country\": \"".to_vec());
    let tok_after_q_cont = vocab.len() as u32;
    vocab.push(b", \"continent\": \"".to_vec());
    let eos = vocab.len() as u32;
    vocab.push(Vec::new());

    let shared2 = SharedGrammarVocab::from_vocab_bytes(vocab);
    let cg2 = CompiledGrammar::from_response_format_shared(rf, &shared2, vec![eos], 64)
        .expect("CompiledGrammar must compile");

    let drafts = vec![
        tok_city_key,
        tok_tokyo,
        tok_quote,
        tok_after_q_country,
        tok_japan,
        tok_quote,
        tok_after_q_cont,
        tok_asia,
    ];
    let plan = cg2.walk_forced_spec_drafts(&drafts, 8);
    assert_eq!(plan.tokens, drafts);
    assert_eq!(
        plan.is_forced,
        vec![true, false, false, true, false, false, true, false],
        "all 3 strictly-unique forced key spans MUST align draft cursor without halting at span 1"
    );
    // Forced tokens MUST be excluded from non-forced acceptance counts (`CurveK` / `DraftPolicy`).
    assert_eq!(plan.count_non_forced_drafted(), 5);
    assert_eq!(plan.count_non_forced_accepted(8), 5);
    assert_eq!(plan.count_non_forced_accepted(4), 2);
}

#[test]
#[ignore]
fn gpu_qwen4_guided_spec_0ulp_and_abba_942() {
    use leansonic_core::qwen4_gpu::{Qwen4GpuEngine, Q4_VOCAB};
    use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
    use std::path::Path;
    use std::time::Instant;

    let weights_dir = std::env::var("Q4_TEST_WEIGHTS_DIR")
        .expect("set Q4_TEST_WEIGHTS_DIR to Qwen4-35B-A3B NVFP4 directory");
    let df2_dir = std::env::var("Q4_TEST_DFLASH2_DIR")
        .expect("set Q4_TEST_DFLASH2_DIR to Qwen4 DFlash2 directory");
    let tok_path = std::env::var("Q4_TEST_TOKENIZER_PATH")
        .unwrap_or_else(|_| format!("{weights_dir}/tokenizer.json"));
    let san_only = std::env::var("Q4_SAN_ONLY").ok().as_deref() == Some("1");
    let max_new: usize = if san_only { 64 } else { 320 };

    const MULTI_CITY_SCHEMA_JSON: &str = r#"{
        "type": "object",
        "properties": {
            "tokyo": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "continent": {"type": "string"},
                    "population": {"type": "integer"},
                    "is_capital": {"type": "boolean"},
                    "currency": {"type": "string"},
                    "timezone": {"type": "string"}
                },
                "required": ["country", "continent", "population", "is_capital", "currency", "timezone"],
                "additionalProperties": false
            },
            "paris": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "continent": {"type": "string"},
                    "population": {"type": "integer"},
                    "is_capital": {"type": "boolean"},
                    "currency": {"type": "string"},
                    "timezone": {"type": "string"}
                },
                "required": ["country", "continent", "population", "is_capital", "currency", "timezone"],
                "additionalProperties": false
            },
            "cairo": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "continent": {"type": "string"},
                    "population": {"type": "integer"},
                    "is_capital": {"type": "boolean"},
                    "currency": {"type": "string"},
                    "timezone": {"type": "string"}
                },
                "required": ["country", "continent", "population", "is_capital", "currency", "timezone"],
                "additionalProperties": false
            }
        },
        "required": ["tokyo", "paris", "cairo"],
        "additionalProperties": false
    }"#;

    let tok = QwenBpeTokenizer::load_from_file(Path::new(&tok_path)).expect("load tokenizer");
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
    let sb_bytes = shared_vocab.second_byte_index_bytes();
    println!(
        "[#957] SharedGrammarVocab::second_byte_index_bytes = {} B ({:.1} KiB)",
        sb_bytes,
        sb_bytes as f64 / 1024.0
    );
    assert!(
        sb_bytes <= 1024 * 1024,
        "second_byte_index_bytes ({sb_bytes} B) must stay <= 1 MiB (#957)"
    );
    let schema = JsonSchema::from_json_str(MULTI_CITY_SCHEMA_JSON).expect("parse schema");
    let rf = ResponseFormat::JsonSchema {
        name: "world_cities".to_string(),
        schema,
    };

    let prompt_text = "Output a JSON object with accurate profiles for tokyo, paris, and cairo. \
        For each city include country, continent, population, is_capital, currency, and timezone.";
    let prompt_ids = tok.encode_qwen4_chat_turns(&[("user", prompt_text)], "off");

    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 4096).expect("load gpu");
    gpu.init_slots(2).expect("init slots");
    assert!(
        gpu.load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load dflash2"),
        "DFlash2 must load"
    );

    let make_grammar = || {
        CompiledGrammar::from_response_format_shared(
            &rf,
            &shared_vocab,
            vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
            512,
        )
        .expect("compile grammar")
    };

    // Single-span baseline (pre-#942 / pre-tessera#3325) with strict `#952` `hUnique` guard:
    let walk_single_span =
        |g: &CompiledGrammar, drafts: &[u32], max_window: usize| -> ForcedDraftPlan {
            let mut plan = ForcedDraftPlan::default();
            let mut sim = g.clone_state_snapshot();
            let mut di = 0usize;
            while plan.tokens.len() < max_window {
                let forced_span = sim.unique_forced_span();
                if !forced_span.is_empty() {
                    let take = forced_span.len().min(max_window - plan.tokens.len());
                    plan.tokens.extend_from_slice(&forced_span[..take]);
                    plan.is_forced.extend(std::iter::repeat_n(true, take));
                    break;
                }
                let Some(&dt) = drafts.get(di) else {
                    break;
                };
                if !sim.advance_token(dt) {
                    break;
                }
                plan.tokens.push(dt);
                plan.is_forced.push(false);
                di += 1;
                if sim.is_accepting() && (dt == QWEN_TOK_IM_END || dt == QWEN_TOK_ENDOFTEXT) {
                    break;
                }
            }
            plan
        };

    // Helper: PURE grammar-masked `--spec 0` Reference (NO `forced_continuation()`, `#952` ground truth!).
    let run_ref_solo = |gpu: &mut Qwen4GpuEngine| -> (Vec<u32>, usize, f64) {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        let mut g = make_grammar();
        let bs0 = g.allow_bitset().clone();
        gpu.set_allow_bitset(&bs0).unwrap();
        let mut cur = gpu.prefill_slot(0, &prompt_ids).unwrap();
        g.advance_token(cur);
        let mut out = vec![cur];
        let t0 = Instant::now();
        let mut steps = 0usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let bs = g.allow_bitset().clone();
            gpu.set_allow_bitset(&bs).unwrap();
            cur = gpu.forward_token(cur, true).unwrap();
            g.advance_token(cur);
            out.push(cur);
            steps += 1;
        }
        let secs = t0.elapsed().as_secs_f64();
        let tps = (out.len().saturating_sub(1) as f64) / secs.max(1e-9);
        (out, steps, tps)
    };

    // Helper: Arm A (pre-#942 single-span forced splicing + DFlash2, halts at first forced span).
    let run_arm_a = |gpu: &mut Qwen4GpuEngine| -> (Vec<u32>, usize, f64) {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        let mut g = make_grammar();
        let bs0 = g.allow_bitset().clone();
        gpu.set_allow_bitset(&bs0).unwrap();
        let mut cur = gpu.prefill_slot(0, &prompt_ids).unwrap();
        g.advance_token(cur);
        let mut out = vec![cur];
        let t0 = Instant::now();
        let mut steps = 0usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let rem = (max_new - out.len()).min(7);
            let raw_drafts = gpu.draft_dflash2_tokens_for_test(cur, rem).unwrap();
            let plan = walk_single_span(&g, &raw_drafts, rem);
            let (emitted, _acc) = gpu.verify_spec_tokens_guided(cur, &plan, &mut g).unwrap();
            steps += 1;
            for nt in emitted {
                out.push(nt);
                cur = nt;
                if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let tps = (out.len().saturating_sub(1) as f64) / secs.max(1e-9);
        (out, steps, tps)
    };

    // Helper: Arm B (`#942` multi-span forced cursor alignment `spec_decode_step_guided`).
    let run_arm_b = |gpu: &mut Qwen4GpuEngine| -> (Vec<u32>, usize, f64, usize, usize) {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        let mut g = make_grammar();
        let bs0 = g.allow_bitset().clone();
        gpu.set_allow_bitset(&bs0).unwrap();
        let mut cur = gpu.prefill_slot(0, &prompt_ids).unwrap();
        g.advance_token(cur);
        let mut hist = prompt_ids.clone();
        let mut out = vec![cur];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut tot_nf_acc = 0usize;
        let mut tot_forced_acc = 0usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let rem = (max_new - out.len()).min(7);
            let (emitted, _nf_d, nf_a, f_a) = gpu
                .spec_decode_step_guided(&hist, cur, rem, &mut g)
                .unwrap();
            steps += 1;
            tot_nf_acc += nf_a;
            tot_forced_acc += f_a;
            for nt in emitted {
                hist.push(cur);
                out.push(nt);
                cur = nt;
                if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let tps = (out.len().saturating_sub(1) as f64) / secs.max(1e-9);
        (out, steps, tps, tot_nf_acc, tot_forced_acc)
    };

    // 1. Strict `0-ULP` parity check: Ref (`--spec 0`) == Arm A == Arm B!
    let (toks_ref, steps_ref, tps_ref) = run_ref_solo(&mut gpu);
    let (toks_a, steps_a, tps_a) = run_arm_a(&mut gpu);
    let (toks_b, steps_b, tps_b, nf_acc_b, forced_acc_b) = run_arm_b(&mut gpu);

    let decoded: Vec<u8> = toks_b
        .iter()
        .filter(|&&id| !tok.is_special_token(id))
        .flat_map(|&id| tok.decode_token_bytes(id).iter().copied())
        .collect();
    let json_text = String::from_utf8_lossy(&decoded);
    println!("[#942] Decoded JSON ({} toks): {}", toks_b.len(), json_text);
    println!(
        "[#942] 0-ULP check: Ref==A:{} Ref==B:{} | Ref: {} steps ({:.2} tok/s) | Arm A: {} steps ({:.2} tok/s) | Arm B: {} steps ({:.2} tok/s, nf_acc={}, forced_acc={})",
        toks_ref == toks_a,
        toks_ref == toks_b,
        steps_ref,
        tps_ref,
        steps_a,
        tps_a,
        steps_b,
        tps_b,
        nf_acc_b,
        forced_acc_b
    );
    assert_eq!(
        toks_a, toks_ref,
        "Arm A MUST match pure masked --spec 0 0-ULP (#952)"
    );
    assert_eq!(
        toks_b, toks_ref,
        "Arm B MUST match pure masked --spec 0 0-ULP (#952)"
    );

    // 1b. Issue #953 full-vocab `read_logits()` verification across `non_forced = 2, 3, 4`
    //     for BOTH full acceptance AND mid-window rejection against Solo FP32 masked `forward_token`
    //     at the exact same committed row!
    //     Find a position in `toks_ref` where 4 consecutive states are ALL non-forced (`count_allowed() >= 2`)
    //     so `d_len = 1, 2, 3` yields exact `non_forced = 2, 3, 4` AND valid alternative tokens exist!
    let anchor_idx = {
        let mut g_scan = make_grammar();
        let mut found = None;
        for i in 0..toks_ref.len().saturating_sub(5) {
            assert!(g_scan.advance_token(toks_ref[i]));
            let mut g_win = g_scan.clone_state_snapshot();
            let mut all_multi = true;
            for &t in &toks_ref[i + 1..=i + 4] {
                if g_win
                    .unique_allowed_token_in_state(
                        g_win.state(),
                        g_win.is_awaiting_control_opener(),
                    )
                    .is_some()
                {
                    all_multi = false;
                    break;
                }
                if !g_win.advance_token(t) {
                    all_multi = false;
                    break;
                }
            }
            if all_multi {
                found = Some(i);
                break;
            }
        }
        found.expect("must find 4 consecutive non-forced positions in toks_ref")
    };
    let mut prefix_plus_anchor = prompt_ids.clone();
    prefix_plus_anchor.extend_from_slice(&toks_ref[..anchor_idx]);

    for &non_forced_rows in &[2usize, 3usize, 4usize] {
        let d_len = non_forced_rows - 1;
        for &mid_reject in &[false, true] {
            let mut drafts: Vec<u32> = toks_ref[anchor_idx + 1..anchor_idx + 1 + d_len].to_vec();
            if mid_reject {
                let rej_idx = if d_len >= 2 { 1 } else { 0 };
                let mut g_pick = make_grammar();
                for &t in &toks_ref[..anchor_idx + 1 + rej_idx] {
                    assert!(g_pick.advance_token(t));
                }
                let bs = g_pick.allow_bitset().clone();
                let alt = (0..Q4_VOCAB as u32)
                    .find(|&id| id != drafts[rej_idx] && bs.is_allowed(id as usize))
                    .expect("alternative grammar-valid token must exist");
                drafts[rej_idx] = alt;
            }
            let plan = ForcedDraftPlan {
                is_forced: vec![false; d_len],
                tokens: drafts,
            };

            // Production guided verify (`certified_rounding = false`: `CertHead` lazy `read_logits()`
            // for `non_forced = 2, 3`; dense `lm_head_launch` + mask for `non_forced = 4`).
            gpu.reset_slot(0).unwrap();
            gpu.set_forbid_thinking(true);
            gpu.set_certified_rounding(false);
            let mut g_fast = make_grammar();
            for &t in &toks_ref[..anchor_idx] {
                assert!(g_fast.advance_token(t));
            }
            let bs_anchor = g_fast.allow_bitset().clone();
            gpu.set_allow_bitset(&bs_anchor).unwrap();
            let cur_f = gpu.prefill_slot(0, &prefix_plus_anchor).unwrap();
            assert_eq!(cur_f, toks_ref[anchor_idx]);
            g_fast.advance_token(cur_f);
            let (em_f, acc_f) = gpu
                .verify_spec_tokens_guided(cur_f, &plan, &mut g_fast)
                .unwrap();
            let lg_fast = gpu.read_logits().unwrap();

            if mid_reject {
                assert!(acc_f < d_len, "mid_reject case must reject before d_len");
            } else {
                assert_eq!(
                    acc_f, d_len,
                    "full-accept case must accept all d_len drafts"
                );
            }

            // Solo FP32 masked `--spec 0` reference advancing to the EXACT same committed row (`acc_f`)!
            gpu.reset_slot(0).unwrap();
            gpu.set_forbid_thinking(true);
            gpu.set_certified_rounding(false);
            let mut g_solo = make_grammar();
            for &t in &toks_ref[..anchor_idx] {
                assert!(g_solo.advance_token(t));
            }
            gpu.set_allow_bitset(&bs_anchor).unwrap();
            let mut cur_s = gpu.prefill_slot(0, &prefix_plus_anchor).unwrap();
            assert_eq!(cur_s, toks_ref[anchor_idx]);
            g_solo.advance_token(cur_s);
            let mut solo_em = Vec::with_capacity(acc_f + 1);
            for _ in 0..=acc_f {
                let bs = g_solo.allow_bitset().clone();
                gpu.set_allow_bitset(&bs).unwrap();
                cur_s = gpu.forward_token(cur_s, true).unwrap();
                g_solo.advance_token(cur_s);
                solo_em.push(cur_s);
            }
            let lg_solo = gpu.read_logits().unwrap();

            assert_eq!(
                em_f, solo_em,
                "emitted mismatch vs solo (non_forced={non_forced_rows}, mid_reject={mid_reject})"
            );
            assert_eq!(lg_fast.len(), Q4_VOCAB);
            let mut mask_mismatches = 0usize;
            let mut max_abs_diff = 0.0f32;
            let mut bit_mismatches = 0usize;
            for (v, (&a, &b_val)) in lg_fast.iter().zip(lg_solo.iter()).enumerate() {
                if a.is_infinite() != b_val.is_infinite() || a.is_nan() || b_val.is_nan() {
                    if mask_mismatches < 5 {
                        eprintln!(
                            "[#953 MASK MISMATCH] nf={non_forced_rows} rej={mid_reject} v={v}: fast={a} solo={b_val}"
                        );
                    }
                    mask_mismatches += 1;
                } else if a.is_finite() {
                    let d = (a - b_val).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                    if a.to_bits() != b_val.to_bits() {
                        bit_mismatches += 1;
                    }
                }
            }
            assert_eq!(
                mask_mismatches, 0,
                "every disallowed vocab token MUST be -inf identically across all {Q4_VOCAB} entries (nf={non_forced_rows}, rej={mid_reject}, #953)"
            );
            assert_eq!(
                bit_mismatches, 0,
                "allowed-token logits MUST match Solo FP32 masked logits bit-exact 0-ULP across all {Q4_VOCAB} entries (nf={non_forced_rows}, rej={mid_reject}, max_abs_diff={max_abs_diff}, #953)"
            );
            println!(
                "[#953] read_logits() PASS: non_forced={non_forced_rows}, mid_reject={mid_reject}, acc={acc_f}/{d_len}, mask_mismatches=0/{Q4_VOCAB}, max_abs_diff={max_abs_diff:.6}, bit_diffs={bit_mismatches}"
            );
        }
    }

    if san_only {
        return;
    }

    // 2. Interleaved N=6 ABBA (Arm A vs Arm B) on real Blackwell GPU!
    let _ = run_arm_a(&mut gpu);
    let _ = run_arm_b(&mut gpu);
    let pairs = 6usize;
    let mut a_tps = Vec::with_capacity(pairs);
    let mut b_tps = Vec::with_capacity(pairs);
    let mut wins = 0usize;
    for _ in 0..pairs {
        let (ta1, _, v_a1) = run_arm_a(&mut gpu);
        let (tb1, _, v_b1, _, _) = run_arm_b(&mut gpu);
        let (tb2, _, v_b2, _, _) = run_arm_b(&mut gpu);
        let (ta2, _, v_a2) = run_arm_a(&mut gpu);
        assert_eq!(ta1, toks_ref);
        assert_eq!(tb1, toks_ref);
        assert_eq!(tb2, toks_ref);
        assert_eq!(ta2, toks_ref);
        let ma = 0.5 * (v_a1 + v_a2);
        let mb = 0.5 * (v_b1 + v_b2);
        if mb > ma {
            wins += 1;
        }
        a_tps.push(ma);
        b_tps.push(mb);
    }
    a_tps.sort_by(|x, y| x.total_cmp(y));
    b_tps.sort_by(|x, y| x.total_cmp(y));
    let med_a = 0.5 * (a_tps[pairs / 2 - 1] + a_tps[pairs / 2]);
    let med_b = 0.5 * (b_tps[pairs / 2 - 1] + b_tps[pairs / 2]);
    let delta_pct = (med_b - med_a) / med_a * 100.0;
    let tok_per_step_a = (toks_ref.len().saturating_sub(1) as f64) / (steps_a.max(1) as f64);
    let tok_per_step_b = (toks_ref.len().saturating_sub(1) as f64) / (steps_b.max(1) as f64);
    println!(
        "[#942 ABBA N={pairs}] Arm A={med_a:.2} tok/s ({steps_a} steps, {tok_per_step_a:.3} tok/step) | Arm B={med_b:.2} tok/s ({steps_b} steps, {tok_per_step_b:.3} tok/step) | delta={delta_pct:+.2}% | wins={wins}/{pairs}"
    );
}
