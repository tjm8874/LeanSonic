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

#[test]
#[ignore = "Requires Blackwell GPU + Qwen4-35B-A3B NVFP4 + DFlash2 weights (Issue #958)"]
fn gpu_qwen4_guided_verify_graph_mask_overlap_958() {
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

    struct RunMetrics {
        toks: Vec<u32>,
        steps: usize,
        tps: f64,
        ttft_ms: f64,
        p95_itl_ms: f64,
        nf_acc: usize,
        forced_acc: usize,
        final_grammar_accepting: bool,
    }

    let percentile_95 = |vals: &[f64]| -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let idx = (((s.len() as f64) * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(s.len() - 1);
        s[idx]
    };

    let run_guided_mode = |gpu: &mut Qwen4GpuEngine, mode: u8, cap_lim: usize| -> RunMetrics {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        gpu.set_guided_verify_overlap_mode_958(mode);
        let mut g = make_grammar();
        let bs0 = g.allow_bitset().clone();
        gpu.set_allow_bitset(&bs0).unwrap();
        let t_prefill = Instant::now();
        let mut cur = gpu.prefill_slot(0, &prompt_ids).unwrap();
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        g.advance_token(cur);
        let mut hist = prompt_ids.clone();
        let mut out = vec![cur];
        let mut itls_ms = Vec::with_capacity(64);
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut nf_acc = 0usize;
        let mut forced_acc = 0usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let rem = (max_new - out.len()).min(cap_lim);
            let ts = Instant::now();
            let (emitted, _nf_d, nfa, fa) = gpu
                .spec_decode_step_guided(&hist, cur, rem, &mut g)
                .unwrap();
            let dt_ms = ts.elapsed().as_secs_f64() * 1000.0;
            let per_tok_ms = dt_ms / (emitted.len().max(1) as f64);
            for _ in 0..emitted.len() {
                itls_ms.push(per_tok_ms);
            }
            steps += 1;
            nf_acc += nfa;
            forced_acc += fa;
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
        RunMetrics {
            toks: out,
            steps,
            tps,
            ttft_ms,
            p95_itl_ms: percentile_95(&itls_ms),
            nf_acc,
            forced_acc,
            final_grammar_accepting: g.is_accepting(),
        }
    };

    // 1. Strict 0-ULP parity across Arm A (mode=0), Arm B (mode=1), Arm C (mode=2), and pure masked --spec 0!
    gpu.reset_slot(0).unwrap();
    gpu.set_forbid_thinking(true);
    let mut g_ref = make_grammar();
    let bs0 = g_ref.allow_bitset().clone();
    gpu.set_allow_bitset(&bs0).unwrap();
    let mut cur_r = gpu.prefill_slot(0, &prompt_ids).unwrap();
    g_ref.advance_token(cur_r);
    let mut toks_ref = vec![cur_r];
    while toks_ref.len() < max_new && cur_r != QWEN_TOK_IM_END && cur_r != QWEN_TOK_ENDOFTEXT {
        let bs = g_ref.allow_bitset().clone();
        gpu.set_allow_bitset(&bs).unwrap();
        cur_r = gpu.forward_token(cur_r, true).unwrap();
        g_ref.advance_token(cur_r);
        toks_ref.push(cur_r);
    }

    let m_a = run_guided_mode(&mut gpu, 0, 7);
    let m_b = run_guided_mode(&mut gpu, 1, 7);
    let m_c = run_guided_mode(&mut gpu, 2, 7);
    assert_eq!(
        m_a.toks, toks_ref,
        "Arm A must match pure masked --spec 0 0-ULP"
    );
    assert_eq!(
        m_b.toks, toks_ref,
        "Arm B must match pure masked --spec 0 0-ULP"
    );
    assert_eq!(
        m_c.toks, toks_ref,
        "Arm C must match pure masked --spec 0 0-ULP"
    );
    assert_eq!(m_a.steps, m_c.steps);
    assert_eq!(m_a.nf_acc, m_c.nf_acc);
    assert_eq!(m_a.forced_acc, m_c.forced_acc);
    assert_eq!(m_a.final_grammar_accepting, m_c.final_grammar_accepting);
    println!(
        "[#958] 0-ULP PASS ({} toks, {} steps, nf_acc={}, forced_acc={}, accept={}): A={:.2} | B={:.2} | C={:.2} tok/s",
        toks_ref.len(),
        m_c.steps,
        m_c.nf_acc,
        m_c.forced_acc,
        m_c.final_grammar_accepting,
        m_a.tps,
        m_b.tps,
        m_c.tps
    );

    // 2. Full-vocab `read_logits()` 0-ULP check under Arm C (overlap mode=2) after warm Graph capture!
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
        found.expect("must find 4 consecutive non-forced positions")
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

            // Warmup once so Graph for `b = 1 + d_len` is already captured, then verify Arm C overlap!
            for pass in 0..2 {
                gpu.reset_slot(0).unwrap();
                gpu.set_forbid_thinking(true);
                gpu.set_certified_rounding(false);
                gpu.set_guided_verify_overlap_mode_958(2);
                let mut g_fast = make_grammar();
                for &t in &toks_ref[..anchor_idx] {
                    assert!(g_fast.advance_token(t));
                }
                let bs_anchor = g_fast.allow_bitset().clone();
                gpu.set_allow_bitset(&bs_anchor).unwrap();
                let cur_f = gpu.prefill_slot(0, &prefix_plus_anchor).unwrap();
                g_fast.advance_token(cur_f);
                let (em_f, acc_f) = gpu
                    .verify_spec_tokens_guided(cur_f, &plan, &mut g_fast)
                    .unwrap();
                if pass == 0 {
                    continue;
                }
                let lg_fast = gpu.read_logits().unwrap();

                // Compare against Solo FP32 masked `--spec 0` reference!
                gpu.reset_slot(0).unwrap();
                gpu.set_forbid_thinking(true);
                gpu.set_certified_rounding(false);
                let mut g_solo = make_grammar();
                for &t in &toks_ref[..anchor_idx] {
                    assert!(g_solo.advance_token(t));
                }
                gpu.set_allow_bitset(&bs_anchor).unwrap();
                let mut cur_s = gpu.prefill_slot(0, &prefix_plus_anchor).unwrap();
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
                assert_eq!(em_f, solo_em);
                let mut mask_mm = 0usize;
                let mut bit_mm = 0usize;
                for (&a, &b_val) in lg_fast.iter().zip(lg_solo.iter()) {
                    if a.is_infinite() != b_val.is_infinite() || a.is_nan() || b_val.is_nan() {
                        mask_mm += 1;
                    } else if a.is_finite() && a.to_bits() != b_val.to_bits() {
                        bit_mm += 1;
                    }
                }
                assert_eq!(mask_mm, 0, "nf={non_forced_rows} rej={mid_reject}");
                assert_eq!(bit_mm, 0, "nf={non_forced_rows} rej={mid_reject}");
                println!(
                    "[#958] Arm C read_logits() PASS: nf={non_forced_rows} rej={mid_reject} acc={acc_f}/{d_len} mask_mm=0 bit_diffs=0"
                );
            }
        }
    }

    if san_only {
        // Also exercise Graph-disabled fallback under sanitizer!
        gpu.set_use_graph(false);
        let m_ng = run_guided_mode(&mut gpu, 2, 7);
        assert_eq!(m_ng.toks, toks_ref);
        gpu.set_use_graph(true);
        println!("[#958] Q4_SAN_ONLY PASS (Arm C overlap + Graph-disabled fallback)");
        return;
    }

    // Helper: paired ABBA stats (median + 95% t-CI for N=10, t_{0.975,9}=2.262; N=6, t=2.571; N=4, t=3.182)
    let abba_report = |label: &str,
                       a_vals: &[f64],
                       b_vals: &[f64],
                       a_itls: &[f64],
                       b_itls: &[f64],
                       a_ttft: &[f64],
                       b_ttft: &[f64]| {
        let n = a_vals.len();
        let mut sa = a_vals.to_vec();
        let mut sb = b_vals.to_vec();
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let med_a = if n.is_multiple_of(2) {
            0.5 * (sa[n / 2 - 1] + sa[n / 2])
        } else {
            sa[n / 2]
        };
        let med_b = if n.is_multiple_of(2) {
            0.5 * (sb[n / 2 - 1] + sb[n / 2])
        } else {
            sb[n / 2]
        };
        let diffs: Vec<f64> = a_vals
            .iter()
            .zip(b_vals.iter())
            .map(|(a, b)| (b - a) / a * 100.0)
            .collect();
        let mean_d = diffs.iter().sum::<f64>() / (n as f64);
        let var_d = if n > 1 {
            diffs
                .iter()
                .map(|d| (d - mean_d) * (d - mean_d))
                .sum::<f64>()
                / ((n - 1) as f64)
        } else {
            0.0
        };
        let se = (var_d / (n as f64)).sqrt();
        let t_crit = match n {
            10 => 2.262,
            6 => 2.571,
            4 => 3.182,
            _ => 2.262,
        };
        let ci_lo = mean_d - t_crit * se;
        let ci_hi = mean_d + t_crit * se;
        let wins = a_vals
            .iter()
            .zip(b_vals.iter())
            .filter(|(a, b)| b > a)
            .count();
        let med_delta = (med_b - med_a) / med_a * 100.0;
        let avg_itl_a = a_itls.iter().sum::<f64>() / (n as f64);
        let avg_itl_b = b_itls.iter().sum::<f64>() / (n as f64);
        let avg_ttft_a = a_ttft.iter().sum::<f64>() / (n as f64);
        let avg_ttft_b = b_ttft.iter().sum::<f64>() / (n as f64);
        println!(
            "[#958 {label} N={n}] Base={med_a:.2} tok/s (p95_ITL={avg_itl_a:.2}ms TTFT={avg_ttft_a:.2}ms) | Cand={med_b:.2} tok/s (p95_ITL={avg_itl_b:.2}ms TTFT={avg_ttft_b:.2}ms) | med_delta={med_delta:+.2}% | mean_delta={mean_d:+.2}% (95% CI [{ci_lo:+.2}%, {ci_hi:+.2}%]) | wins={wins}/{n}"
        );
    };

    // 3. Warmup + Graph capture baseline check
    let _ = run_guided_mode(&mut gpu, 0, 7);
    let _ = run_guided_mode(&mut gpu, 1, 7);
    let _ = run_guided_mode(&mut gpu, 2, 7);
    let captures_before = gpu.verify_prefix_graph_capture_count();

    // 4. N=10 Interleaved ABBA: Arm A (mode=0) vs Arm B (mode=1)
    let mut ab_a = Vec::with_capacity(10);
    let mut ab_b = Vec::with_capacity(10);
    let mut ab_ia = Vec::with_capacity(10);
    let mut ab_ib = Vec::with_capacity(10);
    let mut ab_ta = Vec::with_capacity(10);
    let mut ab_tb = Vec::with_capacity(10);
    for _ in 0..10 {
        let r_a1 = run_guided_mode(&mut gpu, 0, 7);
        let r_b1 = run_guided_mode(&mut gpu, 1, 7);
        let r_b2 = run_guided_mode(&mut gpu, 1, 7);
        let r_a2 = run_guided_mode(&mut gpu, 0, 7);
        assert_eq!(r_a1.toks, toks_ref);
        assert_eq!(r_b1.toks, toks_ref);
        assert_eq!(r_b2.toks, toks_ref);
        assert_eq!(r_a2.toks, toks_ref);
        ab_a.push(0.5 * (r_a1.tps + r_a2.tps));
        ab_b.push(0.5 * (r_b1.tps + r_b2.tps));
        ab_ia.push(0.5 * (r_a1.p95_itl_ms + r_a2.p95_itl_ms));
        ab_ib.push(0.5 * (r_b1.p95_itl_ms + r_b2.p95_itl_ms));
        ab_ta.push(0.5 * (r_a1.ttft_ms + r_a2.ttft_ms));
        ab_tb.push(0.5 * (r_b1.ttft_ms + r_b2.ttft_ms));
    }
    abba_report("A_vs_B", &ab_a, &ab_b, &ab_ia, &ab_ib, &ab_ta, &ab_tb);

    // 5. N=10 Interleaved ABBA: Arm A (mode=0) vs Arm C (mode=2, Graph+Mask Overlap!)
    let mut ac_a = Vec::with_capacity(10);
    let mut ac_c = Vec::with_capacity(10);
    let mut ac_ia = Vec::with_capacity(10);
    let mut ac_ic = Vec::with_capacity(10);
    let mut ac_ta = Vec::with_capacity(10);
    let mut ac_tc = Vec::with_capacity(10);
    for _ in 0..10 {
        let r_a1 = run_guided_mode(&mut gpu, 0, 7);
        let r_c1 = run_guided_mode(&mut gpu, 2, 7);
        let r_c2 = run_guided_mode(&mut gpu, 2, 7);
        let r_a2 = run_guided_mode(&mut gpu, 0, 7);
        assert_eq!(r_a1.toks, toks_ref);
        assert_eq!(r_c1.toks, toks_ref);
        assert_eq!(r_c2.toks, toks_ref);
        assert_eq!(r_a2.toks, toks_ref);
        ac_a.push(0.5 * (r_a1.tps + r_a2.tps));
        ac_c.push(0.5 * (r_c1.tps + r_c2.tps));
        ac_ia.push(0.5 * (r_a1.p95_itl_ms + r_a2.p95_itl_ms));
        ac_ic.push(0.5 * (r_c1.p95_itl_ms + r_c2.p95_itl_ms));
        ac_ta.push(0.5 * (r_a1.ttft_ms + r_a2.ttft_ms));
        ac_tc.push(0.5 * (r_c1.ttft_ms + r_c2.ttft_ms));
    }
    let captures_after = gpu.verify_prefix_graph_capture_count();
    assert_eq!(
        captures_after, captures_before,
        "Arm C overlap MUST cause 0 extra Graph re-captures!"
    );
    abba_report("A_vs_C_MAIN", &ac_a, &ac_c, &ac_ia, &ac_ic, &ac_ta, &ac_tc);
    println!("[#958] Graph captures before={captures_before}, after={captures_after} (delta=0)");

    // 6. Controls: (a) Short window cap=1 (b=2), (b) Unguided DFlash2, (c) Graph-disabled fallback
    let _ = run_guided_mode(&mut gpu, 0, 1);
    let _ = run_guided_mode(&mut gpu, 2, 1);
    let mut sw_a = Vec::with_capacity(6);
    let mut sw_c = Vec::with_capacity(6);
    let mut sw_ia = Vec::with_capacity(6);
    let mut sw_ic = Vec::with_capacity(6);
    let mut sw_ta = Vec::with_capacity(6);
    let mut sw_tc = Vec::with_capacity(6);
    for _ in 0..6 {
        let a1 = run_guided_mode(&mut gpu, 0, 1);
        let c1 = run_guided_mode(&mut gpu, 2, 1);
        let c2 = run_guided_mode(&mut gpu, 2, 1);
        let a2 = run_guided_mode(&mut gpu, 0, 1);
        assert_eq!(a1.toks, toks_ref);
        assert_eq!(c1.toks, toks_ref);
        assert_eq!(c2.toks, toks_ref);
        assert_eq!(a2.toks, toks_ref);
        sw_a.push(0.5 * (a1.tps + a2.tps));
        sw_c.push(0.5 * (c1.tps + c2.tps));
        sw_ia.push(0.5 * (a1.p95_itl_ms + a2.p95_itl_ms));
        sw_ic.push(0.5 * (c1.p95_itl_ms + c2.p95_itl_ms));
        sw_ta.push(0.5 * (a1.ttft_ms + a2.ttft_ms));
        sw_tc.push(0.5 * (c1.ttft_ms + c2.ttft_ms));
    }
    abba_report(
        "CTRL_SHORT_WIN_CAP1",
        &sw_a,
        &sw_c,
        &sw_ia,
        &sw_ic,
        &sw_ta,
        &sw_tc,
    );

    let run_unguided = |gpu: &mut Qwen4GpuEngine, mode: u8| -> (Vec<u32>, f64, f64, f64) {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        gpu.clear_allow_bitset();
        gpu.set_guided_verify_overlap_mode_958(mode);
        let tp = Instant::now();
        let mut cur = gpu.prefill_slot(0, &prompt_ids).unwrap();
        let ttft_ms = tp.elapsed().as_secs_f64() * 1000.0;
        let mut hist = prompt_ids.clone();
        let mut out = vec![cur];
        let mut itls = Vec::with_capacity(64);
        let t0 = Instant::now();
        while out.len() < 128 && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let rem = (128 - out.len()).min(7);
            let ts = Instant::now();
            let (em, _, _, _) = gpu.spec_decode_step(&hist, cur, rem).unwrap();
            let per = ts.elapsed().as_secs_f64() * 1000.0 / (em.len().max(1) as f64);
            for _ in 0..em.len() {
                itls.push(per);
            }
            for nt in em {
                hist.push(cur);
                out.push(nt);
                cur = nt;
                if out.len() >= 128 || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        let tps = (out.len().saturating_sub(1) as f64) / t0.elapsed().as_secs_f64().max(1e-9);
        (out, tps, percentile_95(&itls), ttft_ms)
    };
    let (ug_ref, _, _, _) = run_unguided(&mut gpu, 0);
    let _ = run_unguided(&mut gpu, 2);
    let mut ug_a = Vec::with_capacity(6);
    let mut ug_c = Vec::with_capacity(6);
    let mut ug_ia = Vec::with_capacity(6);
    let mut ug_ic = Vec::with_capacity(6);
    let mut ug_ta = Vec::with_capacity(6);
    let mut ug_tc = Vec::with_capacity(6);
    for _ in 0..6 {
        let (t1, v1, i1, f1) = run_unguided(&mut gpu, 0);
        let (t2, v2, i2, f2) = run_unguided(&mut gpu, 2);
        let (t3, v3, i3, f3) = run_unguided(&mut gpu, 2);
        let (t4, v4, i4, f4) = run_unguided(&mut gpu, 0);
        assert_eq!(t1, ug_ref);
        assert_eq!(t2, ug_ref);
        assert_eq!(t3, ug_ref);
        assert_eq!(t4, ug_ref);
        ug_a.push(0.5 * (v1 + v4));
        ug_c.push(0.5 * (v2 + v3));
        ug_ia.push(0.5 * (i1 + i4));
        ug_ic.push(0.5 * (i2 + i3));
        ug_ta.push(0.5 * (f1 + f4));
        ug_tc.push(0.5 * (f2 + f3));
    }
    abba_report(
        "CTRL_UNGUIDED",
        &ug_a,
        &ug_c,
        &ug_ia,
        &ug_ic,
        &ug_ta,
        &ug_tc,
    );

    gpu.set_use_graph(false);
    let _ = run_guided_mode(&mut gpu, 0, 7);
    let _ = run_guided_mode(&mut gpu, 2, 7);
    let mut ng_a = Vec::with_capacity(4);
    let mut ng_c = Vec::with_capacity(4);
    let mut ng_ia = Vec::with_capacity(4);
    let mut ng_ic = Vec::with_capacity(4);
    let mut ng_ta = Vec::with_capacity(4);
    let mut ng_tc = Vec::with_capacity(4);
    for _ in 0..4 {
        let a1 = run_guided_mode(&mut gpu, 0, 7);
        let c1 = run_guided_mode(&mut gpu, 2, 7);
        let c2 = run_guided_mode(&mut gpu, 2, 7);
        let a2 = run_guided_mode(&mut gpu, 0, 7);
        assert_eq!(a1.toks, toks_ref);
        assert_eq!(c1.toks, toks_ref);
        assert_eq!(c2.toks, toks_ref);
        assert_eq!(a2.toks, toks_ref);
        ng_a.push(0.5 * (a1.tps + a2.tps));
        ng_c.push(0.5 * (c1.tps + c2.tps));
        ng_ia.push(0.5 * (a1.p95_itl_ms + a2.p95_itl_ms));
        ng_ic.push(0.5 * (c1.p95_itl_ms + c2.p95_itl_ms));
        ng_ta.push(0.5 * (a1.ttft_ms + a2.ttft_ms));
        ng_tc.push(0.5 * (c1.ttft_ms + c2.ttft_ms));
    }
    abba_report(
        "CTRL_NO_GRAPH",
        &ng_a,
        &ng_c,
        &ng_ia,
        &ng_ic,
        &ng_ta,
        &ng_tc,
    );
}

#[test]
#[ignore = "Requires Blackwell GPU + Qwen4-35B-A3B NVFP4 + DFlash2 weights (Issue #1033)"]
fn gpu_qwen4_mixed_anyof_0ulp_and_abba_1033() {
    use leansonic_core::grammar::GrammarState;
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
    let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes.clone());

    let make_mixed_schema = |n_branches: usize| -> JsonSchema {
        let mut branches = vec![
            r#"{"type":"object","properties":{"mode":{"type":"string"}},"required":["mode"],"additionalProperties":false}"#.to_string(),
            r#"{"type":"object","properties":{"mode":{"enum":["SEA","AIR"]},"port":{"type":"string"}},"required":["mode","port"],"additionalProperties":false}"#.to_string(),
        ];
        let extras = [
            ("RAIL", "station"),
            ("ROAD", "depot"),
            ("PIPE", "valve"),
            ("DRONE", "pad"),
            ("BARGE", "dock"),
            ("COURIER", "hub"),
        ];
        for (tag, key) in extras.iter().take(n_branches.saturating_sub(2)) {
            branches.push(format!(
                r#"{{"type":"object","properties":{{"mode":{{"enum":["{tag}"]}},"{key}":{{"type":"string"}}}},"required":["mode","{key}"],"additionalProperties":false}}"#
            ));
        }
        JsonSchema::from_json_str(&format!(r#"{{"anyOf":[{}]}}"#, branches.join(","))).unwrap()
    };

    let median = |vals: &[f64]| -> f64 {
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        if n == 0 {
            0.0
        } else if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        }
    };

    // 1. Real 248,320-ID exhaustive parity + cold-mask latency across 4 states x {2,4,8} branches
    println!("=== [#1033] Real 248,320-ID Vocab Parity & Cold-Mask Latency ===");
    for &nb in &[2usize, 4, 8] {
        let root = GrammarState::from_json_schema(make_mixed_schema(nb));
        for &(label, pfx) in &[
            ("empty", b"{\"mode\": \"".as_slice()),
            ("S", b"{\"mode\": \"S".as_slice()),
            ("SE", b"{\"mode\": \"SE".as_slice()),
            ("SEA", b"{\"mode\": \"SEA".as_slice()),
        ] {
            let st = root.advance_bytes(pfx).expect("advance prefix");
            assert!(
                st.union_mixed_unescaped_string_body_and_literals()
                    .is_some(),
                "nb={nb} {label} must trigger #1033"
            );
            let mut a_us = Vec::new();
            let mut b_us = Vec::new();
            let mut bs_a_out = None;
            let mut bs_b_out = None;
            let trials = if san_only { 1 } else { 5 };
            for _ in 0..trials {
                let mut cg_a = CompiledGrammar::with_shared_vocab(
                    st.clone(),
                    &shared_vocab,
                    vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    16,
                );
                cg_a.set_union_mixed_string_body_enabled_1033(false);
                let ta = Instant::now();
                let bsa = cg_a.allow_bitset_for_state(&st, false).clone();
                a_us.push(ta.elapsed().as_secs_f64() * 1e6);
                bs_a_out = Some(bsa);

                let mut cg_b = CompiledGrammar::with_shared_vocab(
                    st.clone(),
                    &shared_vocab,
                    vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                    16,
                );
                cg_b.set_union_mixed_string_body_enabled_1033(true);
                let tb = Instant::now();
                let bsb = cg_b.allow_bitset_for_state(&st, false).clone();
                b_us.push(tb.elapsed().as_secs_f64() * 1e6);
                bs_b_out = Some(bsb);
            }
            let bsa = bs_a_out.unwrap();
            let bsb = bs_b_out.unwrap();
            assert_eq!(
                bsa.as_u32_slice(),
                bsb.as_u32_slice(),
                "nb={nb} {label} bitset mismatch"
            );
            assert_eq!(
                bsa.count_allowed(),
                bsb.count_allowed(),
                "nb={nb} {label} count mismatch"
            );
            // Full brute-force advance_bytes oracle on 2-branch all 4 states
            if nb == 2 {
                for (tid, bytes) in vocab_bytes.iter().enumerate() {
                    let want = !bytes.is_empty() && st.advance_bytes(bytes).is_some();
                    assert_eq!(
                        bsb.is_allowed(tid),
                        want,
                        "nb={nb} {label} tid={tid} oracle mismatch"
                    );
                }
            }
            let ma = median(&a_us);
            let mb = median(&b_us);
            let red = (1.0 - mb / ma.max(1e-9)) * 100.0;
            println!(
                "  nb={nb} state={label:<5} allowed={:<6} A={:>9.1} us  B={:>7.1} us  delta={:+.2}% ({:.1}x)",
                bsb.count_allowed(),
                ma,
                mb,
                -red,
                ma / mb.max(1e-9)
            );
        }
    }

    // 2. Real Blackwell GPU Natural Generation + 0-ULP + ABBA
    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&weights_dir), 4096).expect("load gpu");
    gpu.init_slots(2).expect("init slots");
    assert!(
        gpu.load_dflash2(Some(Path::new(&df2_dir)))
            .expect("load dflash2"),
        "DFlash2 must load"
    );

    let percentile_95 = |vals: &[f64]| -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        let mut s = vals.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let idx = (((s.len() as f64) * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(s.len() - 1);
        s[idx]
    };

    let run_one = |gpu: &mut Qwen4GpuEngine,
                   rf: &ResponseFormat,
                   prompt_ids: &[u32],
                   enabled_1033: bool,
                   spec_cap: usize|
     -> (Vec<u32>, f64, f64, f64, usize, usize, Vec<f32>) {
        gpu.reset_slot(0).unwrap();
        gpu.set_forbid_thinking(true);
        let mut g = CompiledGrammar::from_response_format_shared(
            rf,
            &shared_vocab,
            vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
            512,
        )
        .expect("compile grammar");
        g.set_union_mixed_string_body_enabled_1033(enabled_1033);
        let bs0 = g.allow_bitset().clone();
        gpu.set_allow_bitset(&bs0).unwrap();
        let t_pf = Instant::now();
        let mut cur = gpu.prefill_slot(0, prompt_ids).unwrap();
        let ttft_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        let mut mixed_hits = 0usize;
        if g.state()
            .union_mixed_unescaped_string_body_and_literals()
            .is_some()
        {
            mixed_hits += 1;
        }
        g.advance_token(cur);
        if g.state()
            .union_mixed_unescaped_string_body_and_literals()
            .is_some()
        {
            mixed_hits += 1;
        }
        let mut hist = prompt_ids.to_vec();
        let mut out = vec![cur];
        let mut itls = Vec::new();
        let t0 = Instant::now();
        let max_new = 256usize;
        while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
            let ts = Instant::now();
            let emitted = if spec_cap == 0 {
                let bs = g.allow_bitset().clone();
                gpu.set_allow_bitset(&bs).unwrap();
                let nt = gpu.forward_token(cur, true).unwrap();
                g.advance_token(nt);
                vec![nt]
            } else {
                let rem = (max_new - out.len()).min(spec_cap);
                let (em, _, _, _) = gpu
                    .spec_decode_step_guided(&hist, cur, rem, &mut g)
                    .unwrap();
                em
            };
            let dt = ts.elapsed().as_secs_f64() * 1000.0 / (emitted.len().max(1) as f64);
            for _ in 0..emitted.len() {
                itls.push(dt);
            }
            for nt in emitted {
                hist.push(cur);
                out.push(nt);
                cur = nt;
                if g.state()
                    .union_mixed_unescaped_string_body_and_literals()
                    .is_some()
                {
                    mixed_hits += 1;
                }
                if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                    break;
                }
            }
        }
        let e2e_s = t_pf.elapsed().as_secs_f64().max(1e-9);
        let tps = (out.len() as f64) / e2e_s;
        let _dec_s = t0.elapsed().as_secs_f64();
        let logits = gpu.read_logits().unwrap();
        (
            out,
            tps,
            percentile_95(&itls),
            ttft_ms,
            mixed_hits,
            g.cache_misses as usize,
            logits,
        )
    };

    let workloads: [(&str, usize, &str); 5] = [
        (
            "2br_SEA_port",
            2,
            "Return a JSON object for sea freight to port Yokohama. Use mode \"SEA\" and port \"Yokohama\". Output JSON only.",
        ),
        (
            "2br_AIR_port",
            2,
            "Return a JSON object for air freight to port Narita. Use mode \"AIR\" and port \"Narita\". Output JSON only.",
        ),
        (
            "2br_FREE_only",
            2,
            "Return a JSON object for walking courier mode \"WALK\" with no extra fields. Output JSON only.",
        ),
        (
            "4br_SEA_port",
            4,
            "Return a JSON object for sea freight to port Yokohama. Use mode \"SEA\" and port \"Yokohama\". Output JSON only.",
        ),
        (
            "8br_SEA_port",
            8,
            "Return a JSON object for sea freight to port Yokohama. Use mode \"SEA\" and port \"Yokohama\". Output JSON only.",
        ),
    ];

    println!("=== [#1033] Blackwell GPU Natural Mixed anyOf 0-ULP & ABBA ===");
    for &(wname, nb, prompt_text) in &workloads {
        let rf = ResponseFormat::JsonSchema {
            name: wname.to_string(),
            schema: make_mixed_schema(nb),
        };
        let pids = tok.encode_qwen4_chat_turns(&[("user", prompt_text)], "off");

        // 4-way 0-ULP parity (spec=0 A/B == spec=7 A/B) + final logits bit-exact!
        let (t_s0a, _, _, _, mh_a, cm_a, lg_s0a) = run_one(&mut gpu, &rf, &pids, false, 0);
        let (t_s0b, _, _, _, _, _, lg_s0b) = run_one(&mut gpu, &rf, &pids, true, 0);
        let (t_s7a, _, _, _, _, _, lg_s7a) = run_one(&mut gpu, &rf, &pids, false, 7);
        let (t_s7b, _, _, _, mh_b, cm_b, lg_s7b) = run_one(&mut gpu, &rf, &pids, true, 7);
        assert_eq!(t_s0a, t_s0b, "{wname}: spec=0 A!=B");
        assert_eq!(t_s0a, t_s7a, "{wname}: spec=0!=spec=7 A");
        assert_eq!(t_s7a, t_s7b, "{wname}: spec=7 A!=B");
        assert_eq!(lg_s0a.len(), lg_s0b.len());
        for i in 0..lg_s0a.len() {
            assert_eq!(
                lg_s0a[i].to_bits(),
                lg_s0b[i].to_bits(),
                "{wname}: spec=0 logits drift @{i}"
            );
            assert_eq!(
                lg_s7a[i].to_bits(),
                lg_s7b[i].to_bits(),
                "{wname}: spec=7 logits drift @{i}"
            );
        }
        let decoded_bytes: Vec<u8> = t_s7b
            .iter()
            .filter(|&&id| !tok.is_special_token(id))
            .flat_map(|&id| tok.decode_token_bytes(id).iter().copied())
            .collect();
        let decoded = String::from_utf8_lossy(&decoded_bytes).into_owned();
        println!(
            "  [{wname}] 0-ULP PASS len={} mixed_states={}/{} cache_misses={}/{} out={:?}",
            t_s7b.len(),
            mh_a,
            mh_b,
            cm_a,
            cm_b,
            decoded
        );
        if san_only {
            continue;
        }
        // Warmup + 10-pair ABBA on spec=7
        let _ = run_one(&mut gpu, &rf, &pids, false, 7);
        let _ = run_one(&mut gpu, &rf, &pids, true, 7);
        let mut a_tps = Vec::with_capacity(10);
        let mut b_tps = Vec::with_capacity(10);
        let mut a_itl = Vec::with_capacity(10);
        let mut b_itl = Vec::with_capacity(10);
        let mut a_ttft = Vec::with_capacity(10);
        let mut b_ttft = Vec::with_capacity(10);
        let mut diffs = Vec::with_capacity(10);
        let mut wins = 0usize;
        for _ in 0..10 {
            let (ta1, va1, ia1, fa1, _, _, _) = run_one(&mut gpu, &rf, &pids, false, 7);
            let (tb1, vb1, ib1, fb1, _, _, _) = run_one(&mut gpu, &rf, &pids, true, 7);
            let (tb2, vb2, ib2, fb2, _, _, _) = run_one(&mut gpu, &rf, &pids, true, 7);
            let (ta2, va2, ia2, fa2, _, _, _) = run_one(&mut gpu, &rf, &pids, false, 7);
            assert_eq!(ta1, t_s7a);
            assert_eq!(tb1, t_s7a);
            assert_eq!(tb2, t_s7a);
            assert_eq!(ta2, t_s7a);
            let pa = 0.5 * (va1 + va2);
            let pb = 0.5 * (vb1 + vb2);
            a_tps.push(pa);
            b_tps.push(pb);
            a_itl.push(0.5 * (ia1 + ia2));
            b_itl.push(0.5 * (ib1 + ib2));
            a_ttft.push(0.5 * (fa1 + fa2));
            b_ttft.push(0.5 * (fb1 + fb2));
            let d = (pb - pa) / pa.max(1e-9) * 100.0;
            diffs.push(d);
            if pb > pa {
                wins += 1;
            }
        }
        let ma = median(&a_tps);
        let mb = median(&b_tps);
        let mean_d = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let var_d =
            diffs.iter().map(|x| (x - mean_d).powi(2)).sum::<f64>() / ((diffs.len() - 1) as f64);
        let half_ci = 2.262 * (var_d / diffs.len() as f64).sqrt();
        println!(
            "    ABBA10 {wname:<15}: A={ma:.2} -> B={mb:.2} tok/s (med {:+.2}%, 95%CI [{:+.2}%, {:+.2}%], wins={wins}/10) | p95_itl {:.2}->{:.2} ms | ttft {:.2}->{:.2} ms",
            (mb - ma) / ma.max(1e-9) * 100.0,
            mean_d - half_ci,
            mean_d + half_ci,
            median(&a_itl),
            median(&b_itl),
            median(&a_ttft),
            median(&b_ttft),
        );
    }
}
