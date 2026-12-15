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

    let mut vocab: Vec<Vec<u8>> = (0u8..128u8).map(|b| vec![b]).collect();
    let tok_city_key = vocab.len() as u32;
    vocab.push(b"{\"city\": \"".to_vec());
    let tok_tokyo = vocab.len() as u32;
    vocab.push(b"Tokyo".to_vec());
    let tok_country_key = vocab.len() as u32;
    vocab.push(b"\", \"country\": \"".to_vec());
    let tok_japan = vocab.len() as u32;
    vocab.push(b"Japan".to_vec());
    let tok_cont_key = vocab.len() as u32;
    vocab.push(b"\", \"continent\": \"".to_vec());
    let tok_asia = vocab.len() as u32;
    vocab.push(b"Asia".to_vec());
    let tok_pop_key = vocab.len() as u32;
    vocab.push(b"\", \"population\": ".to_vec());
    let eos = vocab.len() as u32;
    vocab.push(Vec::new());

    let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
    let _cg = CompiledGrammar::from_response_format_shared(rf, &shared, vec![eos], 64)
        .expect("CompiledGrammar must compile");

    // Draft sequence spanning multiple forced JSON key spans:
    // `{"city": "` (forced) -> `Tokyo` -> `"` -> `, "country": "` (forced!) -> `Japan` -> `"` -> `, "continent": "` (forced!)
    let tok_colon_country = shared.vocab_bytes.len() as u32;
    let _ = (
        tok_country_key,
        tok_cont_key,
        tok_pop_key,
        tok_colon_country,
    );

    let mut vocab2 = (*shared.vocab_bytes).clone();
    let tok_after_q_country = vocab2.len() as u32;
    vocab2.push(b", \"country\": \"".to_vec());
    let tok_after_q_cont = vocab2.len() as u32;
    vocab2.push(b", \"continent\": \"".to_vec());
    let shared2 = SharedGrammarVocab::from_vocab_bytes(vocab2);
    let cg2 = CompiledGrammar::from_response_format_shared(rf, &shared2, vec![eos], 64).unwrap();

    let drafts = vec![
        tok_city_key,
        tok_tokyo,
        b'"' as u32,
        tok_after_q_country,
        tok_japan,
        b'"' as u32,
        tok_after_q_cont,
        tok_asia,
    ];
    let plan = cg2.walk_forced_spec_drafts(&drafts, 8);
    assert_eq!(plan.tokens, drafts);
    assert_eq!(
        plan.is_forced,
        vec![true, false, false, true, false, false, true, false],
        "all 3 forced key spans MUST align draft cursor without halting at span 1"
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

    // Single-span baseline (pre-#942 / pre-tessera#3325): splices at most ONE forced span
    // and halts immediately without advancing `di += forced_span.len()` across it!
    let walk_single_span =
        |g: &CompiledGrammar, drafts: &[u32], max_window: usize| -> ForcedDraftPlan {
            let mut plan = ForcedDraftPlan::default();
            let mut sim = g.clone_state_snapshot();
            let mut di = 0usize;
            while plan.tokens.len() < max_window {
                let forced_span = sim.forced_continuation();
                if !forced_span.is_empty() {
                    let take = forced_span.len().min(max_window - plan.tokens.len());
                    plan.tokens.extend_from_slice(&forced_span[..take]);
                    plan.is_forced.extend(std::iter::repeat_n(true, take));
                    // Pre-#942 behavior: halt after splicing the first forced span without aligning `di`!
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

    // Helper: Reference (`--spec 0` + Jump-Forward forced_continuation, ground truth `0-ULP`).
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
            let forced = g.forced_continuation();
            if !forced.is_empty() {
                for ft in forced {
                    let _ = gpu.forward_token(cur, false).unwrap();
                    steps += 1;
                    out.push(ft);
                    cur = ft;
                    if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                        break;
                    }
                }
                continue;
            }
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
    assert_eq!(toks_a, toks_ref, "Arm A MUST match --spec 0 0-ULP");
    assert_eq!(toks_b, toks_ref, "Arm B MUST match --spec 0 0-ULP");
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
