//! Wave 6 Hardening & Self-SSOT % Audits #35/#36 Real Red->Green Integration Tests
//! (`#1728`, `#1730`, `#1738`, `#1739`).

use std::collections::VecDeque;

use leansonic_core::blocks::swa_gqa_dense_nvfp4::alt_linear_1726::{MG_LOGIT_SOFTCAP, MG_OUT_MULT};
use leansonic_core::config::{parse_json, JsonVal};
use leansonic_core::generated_spec::{
    DORY2_W8_BN_PER_TILE_1738_SSOT, INK2_ARENA_SMALL_SPEC_1738_SSOT, INK2_EXP_W13_BYTES_1633_SSOT,
    INK2_POOL_EXP_U128_1738_SSOT, MG_ALT_LOGIT_SOFTCAP_1738_SSOT,
    MG_ALT_OUT_MULT_DENOM_SQ_1738_SSOT, RF_TOOL_PHASE_AUTO_DECIDE_1730_SSOT,
    RF_TOOL_PHASE_AUTO_JSON_LOCKED_1730_SSOT, RF_TOOL_PHASE_AUTO_TOOL_ACTIVE_1730_SSOT,
    RF_TOOL_PHASE_DISABLED_1730_SSOT, RF_TOOL_PHASE_STRICT_JSON_1730_SSOT,
    SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
};
use leansonic_core::grammar::SharedGrammarVocab;
use leansonic_core::serving::channel_dialects::{TekkenChannelDecoder, TekkenDialect};
use leansonic_core::serving::prefill_yield::pop_next_starvation_bounded_multislot_job_1739;
use leansonic_core::serving::turn_pipeline::{
    ReasoningNgramWatch1739, ServingTurnPipeline, TurnStepDecision,
};
use leansonic_core::serving::{
    compile_request_response_format_1730, parse_openai_generation_request, OpenAiToolDef,
    StreamDelta,
};
use leansonic_core::tekken::{TekkenTokenizer, TOK_ARGS, TOK_TOOL_CALLS};

fn build_toy_shared_vocab() -> (SharedGrammarVocab, u32, u32, u32, u32) {
    // 0: EOS (special), 1: `<tool_call>` (special), 2: `{`, 3: `"ok"`, 4: `:`, 5: `true`, 6: `}`
    let pieces: Vec<Vec<u8>> = vec![
        b"<eos>".to_vec(),
        b"<tool_call>".to_vec(),
        b"{".to_vec(),
        b"\"ok\"".to_vec(),
        b":".to_vec(),
        b"true".to_vec(),
        b"}".to_vec(),
    ];
    let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
        pieces.len(),
        |tid| tid <= 1,
        |tid| tid == 0,
        |tid| pieces[tid as usize].as_slice(),
    );
    (gvocab, 0, 1, 2, 6)
}

fn build_synthetic_tekken_json_1730() -> String {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut vocab_items = Vec::with_capacity(256);
    for b in 0u16..256u16 {
        let c0 = B64[(b >> 2) as usize] as char;
        let c1 = B64[((b & 3) << 4) as usize] as char;
        vocab_items.push(format!(r#"{{"rank": {b}, "token_bytes": "{c0}{c1}=="}}"#));
    }
    format!(
        r#"{{
      "config": {{
        "default_vocab_size": 1256,
        "default_num_special_tokens": 1000
      }},
      "special_tokens": [
        {{"rank": 0, "token_str": "<unk>"}},
        {{"rank": 1, "token_str": "<s>"}},
        {{"rank": 2, "token_str": "</s>"}},
        {{"rank": 3, "token_str": "[INST]"}},
        {{"rank": 4, "token_str": "[/INST]"}},
        {{"rank": 9, "token_str": "[TOOL_CALLS]"}},
        {{"rank": 32, "token_str": "[ARGS]"}},
        {{"rank": 34, "token_str": "[THINK]"}},
        {{"rank": 35, "token_str": "[/THINK]"}}
      ],
      "vocab": [{}]
    }}"#,
        vocab_items.join(",")
    )
}

#[test]
fn issue_1730_gap_a_tools_tool_choice_response_format_precedence() {
    let (gvocab, tok_eos, tok_tool_open, tok_lbrace, _tok_rbrace) = build_toy_shared_vocab();

    // 1. `tool_choice: "required"` + `response_format` MUST NOT compile top-level JSON grammar!
    let body_req = r#"{
        "model": "test",
        "messages": [{"role": "user", "content": "call lookup"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "required",
        "response_format": {"type": "json_object"}
    }"#;
    let req_forced = parse_openai_generation_request(body_req, "test").expect("parse required");
    let (cg_req, arb_req) =
        compile_request_response_format_1730(&req_forced, &gvocab, vec![tok_eos], 32);
    assert!(
        cg_req.is_none(),
        "forced tool_choice=required must suppress top-level response_format grammar"
    );
    assert_eq!(arb_req.phase(), RF_TOOL_PHASE_DISABLED_1730_SSOT);
    assert!(!arb_req.grammar_masks_step(false, true));
    assert!(!arb_req.grammar_masks_step(false, false));

    // 2. Named function `tool_choice` + `response_format` MUST ALSO disable top-level JSON grammar!
    let body_named = r#"{
        "model": "test",
        "messages": [{"role": "user", "content": "call lookup"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "response_format": {"type": "json_schema", "json_schema": {"name": "ans", "strict": true, "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}}}
    }"#;
    let req_named = parse_openai_generation_request(body_named, "test").expect("parse named");
    let (cg_named, arb_named) =
        compile_request_response_format_1730(&req_named, &gvocab, vec![tok_eos], 32);
    assert!(cg_named.is_none());
    assert_eq!(arb_named.phase(), RF_TOOL_PHASE_DISABLED_1730_SSOT);

    // 3. `tool_choice: "none"` + `response_format` compiles strict JSON without tool opener union.
    let body_none = r#"{
        "model": "test",
        "messages": [{"role": "user", "content": "answer in json"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "none",
        "response_format": {"type": "json_object"}
    }"#;
    let req_none = parse_openai_generation_request(body_none, "test").expect("parse none");
    let (mut cg_none, arb_none) =
        compile_request_response_format_1730(&req_none, &gvocab, vec![tok_eos], 32);
    assert!(cg_none.is_some());
    assert_eq!(arb_none.phase(), RF_TOOL_PHASE_STRICT_JSON_1730_SSOT);
    assert!(!arb_none.unions_tool_opener(false, false));
    let bs_strict = arb_none
        .effective_allow_bitset(cg_none.as_mut().unwrap(), false, false, &[tok_tool_open])
        .expect("strict allow bitset");
    assert!(bs_strict.is_allowed(tok_lbrace as usize));
    assert!(!bs_strict.is_allowed(tok_tool_open as usize));

    // 4. `tool_choice: "auto"` + `tools` + `response_format`:
    //    - Initial visible step unions `tok_tool_open` with JSON `{`.
    //    - Branch 4a: emitting `tok_tool_open` drops `grammar = None` (`AutoToolActive`).
    //    - Branch 4b: emitting `{` locks `AutoJsonLocked` (`unions_tool_opener == false`).
    let body_auto = r#"{
        "model": "test",
        "messages": [{"role": "user", "content": "either call tool or answer json"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "auto",
        "response_format": {"type": "json_object"}
    }"#;
    let req_auto = parse_openai_generation_request(body_auto, "test").expect("parse auto");

    // Branch 4a: Tool opener chosen on visible step 0 (after thinking tokens ignored)
    let (mut cg_auto_tool, mut arb_auto_tool) =
        compile_request_response_format_1730(&req_auto, &gvocab, vec![tok_eos], 32);
    assert_eq!(arb_auto_tool.phase(), RF_TOOL_PHASE_AUTO_DECIDE_1730_SSOT);
    arb_auto_tool.observe_committed_token(&mut cg_auto_tool, 99, true, &[tok_tool_open]);
    assert_eq!(
        arb_auto_tool.phase(),
        RF_TOOL_PHASE_AUTO_DECIDE_1730_SSOT,
        "thinking tokens must not exit AutoDecide"
    );
    let bs_auto = arb_auto_tool
        .effective_allow_bitset(
            cg_auto_tool.as_mut().unwrap(),
            false,
            false,
            &[tok_tool_open],
        )
        .expect("auto allow bitset");
    assert!(bs_auto.is_allowed(tok_lbrace as usize));
    assert!(
        bs_auto.is_allowed(tok_tool_open as usize),
        "AutoDecide must allow tool opener alongside JSON starter"
    );
    arb_auto_tool.observe_committed_token(
        &mut cg_auto_tool,
        tok_tool_open,
        false,
        &[tok_tool_open],
    );
    assert_eq!(
        arb_auto_tool.phase(),
        RF_TOOL_PHASE_AUTO_TOOL_ACTIVE_1730_SSOT
    );
    assert!(
        cg_auto_tool.is_none(),
        "choosing tool opener under tool_choice=auto must drop top-level response_format grammar"
    );

    // Branch 4b: JSON `{` chosen on visible step 0 -> locks strict JSON!
    let (mut cg_auto_json, mut arb_auto_json) =
        compile_request_response_format_1730(&req_auto, &gvocab, vec![tok_eos], 32);
    arb_auto_json.observe_committed_token(&mut cg_auto_json, tok_lbrace, false, &[tok_tool_open]);
    assert_eq!(
        arb_auto_json.phase(),
        RF_TOOL_PHASE_AUTO_JSON_LOCKED_1730_SSOT
    );
    assert!(cg_auto_json.is_some());
    assert!(!arb_auto_json.unions_tool_opener(false, false));
    let bs_locked = arb_auto_json
        .effective_allow_bitset(
            cg_auto_json.as_mut().unwrap(),
            false,
            false,
            &[tok_tool_open],
        )
        .expect("locked json bitset");
    assert!(!bs_locked.is_allowed(tok_tool_open as usize));
}

#[test]
fn issue_1730_gap_b_tekken_incomplete_header_without_args_never_fabricates_call() {
    let tekken = TekkenTokenizer::from_json_str(&build_synthetic_tekken_json_1730())
        .expect("parse synthetic tekken");
    let tools = vec![
        OpenAiToolDef {
            name: "my_tool".to_string(),
            description: String::new(),
            parameters_json: "{}".to_string(),
        },
        OpenAiToolDef {
            name: "other_tool".to_string(),
            description: String::new(),
            parameters_json: "{}".to_string(),
        },
    ];

    let push_ascii = |dec: &mut TekkenChannelDecoder,
                      s: &str,
                      out_gen: &mut Vec<u32>,
                      sink: &mut dyn FnMut(StreamDelta<'_>)| {
        for &b in s.as_bytes() {
            dec.push_tok(1000 + u32::from(b), &tekken, out_gen, sink);
        }
    };

    // Case 1: Stuttered `[TOOL_CALLS] my_tool [TOOL_CALLS] other_tool [ARGS] {"k":1}`
    let mut dec = TekkenChannelDecoder::new_with_tools(true, TOK_TOOL_CALLS, TOK_ARGS, &tools);
    let mut out_gen = Vec::new();
    let mut starts: Vec<String> = Vec::new();
    {
        let mut sink = |ev: StreamDelta<'_>| {
            if let StreamDelta::ToolCallStart { name, .. } = ev {
                starts.push(name.to_string());
            }
        };
        dec.push_tok(TOK_TOOL_CALLS, &tekken, &mut out_gen, &mut sink);
        push_ascii(&mut dec, "my_tool", &mut out_gen, &mut sink);
        dec.push_tok(TOK_TOOL_CALLS, &tekken, &mut out_gen, &mut sink);
        push_ascii(&mut dec, "other_tool", &mut out_gen, &mut sink);
        dec.push_tok(TOK_ARGS, &tekken, &mut out_gen, &mut sink);
        push_ascii(&mut dec, r#"{"k":1}"#, &mut out_gen, &mut sink);
    }
    let mut finish_sink = |_ev: StreamDelta<'_>| {};
    dec.finish(&mut finish_sink);
    assert_eq!(
        starts,
        vec!["other_tool".to_string()],
        "incomplete [TOOL_CALLS]my_tool without [ARGS] must never stream ToolCallStart"
    );
    assert_eq!(
        dec.tool_calls_json.len(),
        1,
        "incomplete [TOOL_CALLS]my_tool must not fabricate an empty {{}} call: {:?}",
        dec.tool_calls_json
    );
    assert!(
        dec.tool_calls_json[0].contains("\"other_tool\"")
            && dec.tool_calls_json[0].contains("{\\\"k\\\":1}")
    );

    // Case 2: Aborted `[TOOL_CALLS] my_tool` followed directly by finish/EOS without `[ARGS]`
    let mut dec_abort =
        TekkenChannelDecoder::new_with_tools(true, TOK_TOOL_CALLS, TOK_ARGS, &tools);
    let mut out_gen2 = Vec::new();
    let mut sink2 = |_ev: StreamDelta<'_>| {};
    dec_abort.push_tok(TOK_TOOL_CALLS, &tekken, &mut out_gen2, &mut sink2);
    push_ascii(&mut dec_abort, "my_tool", &mut out_gen2, &mut sink2);
    dec_abort.finish(&mut sink2);
    assert!(
        dec_abort.tool_calls_json.is_empty(),
        "aborted [TOOL_CALLS]my_tool without [ARGS] must emit 0 tool calls, got {:?}",
        dec_abort.tool_calls_json
    );
}

#[test]
fn issue_1739_item1_multislot_long_prompt_starvation_bounded() {
    #[derive(Debug)]
    struct Job {
        id: usize,
        len: usize,
        wait_rounds: usize,
    }

    let mut pending: VecDeque<Job> = VecDeque::new();
    pending.push_back(Job {
        id: 0,
        len: 4096,
        wait_rounds: 0,
    });

    let mut admitted_order: Vec<usize> = Vec::new();
    // Simulate continuous arrival of short prompts (`len = 64`) every scheduler round while
    // `active_nonempty = true` and `defer_first_long = true`.
    for round in 0..5 {
        pending.push_back(Job {
            id: 100 + round,
            len: 64,
            wait_rounds: 0,
        });
        pending.push_back(Job {
            id: 200 + round,
            len: 64,
            wait_rounds: 0,
        });
        let mut aged_head = false;
        // Two free slots available in this round -> must age `pending[0]` at most ONCE!
        for _slot_pick in 0..2 {
            if let Some(j) = pop_next_starvation_bounded_multislot_job_1739(
                &mut pending,
                false,
                true,
                true,
                512,
                SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
                &mut aged_head,
                |j| j.len,
                |j| j.wait_rounds,
                |j| &mut j.wait_rounds,
            ) {
                admitted_order.push(j.id);
                if j.id == 0 {
                    assert_eq!(
                        round, SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT,
                        "long job must enter after exactly SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT={SHORT_FOLD_MAX_LONG_WAIT_ROUNDS_SSOT} deferred rounds"
                    );
                }
            }
        }
    }
    assert!(
        admitted_order.contains(&0),
        "long prompt was starved under continuous short-prompt arrivals: {admitted_order:?}"
    );
}

#[test]
fn issue_1739_item2_config_json_parser_decodes_utf16_surrogate_pairs() {
    let parsed = parse_json(r#"{"emoji":"\uD83D\uDE00","han":"\uD842\uDFB7","bmp":"\u3042"}"#)
        .expect("RFC 8259 surrogate pairs must parse cleanly in config::parse_json");
    let JsonVal::Object(entries) = parsed else {
        panic!("expected JsonVal::Object");
    };
    let lookup = |key: &str| -> Option<&str> {
        entries.iter().find(|(k, _)| k == key).and_then(|(_, v)| {
            if let JsonVal::Str(s) = v {
                Some(s.as_str())
            } else {
                None
            }
        })
    };
    assert_eq!(lookup("emoji"), Some("😀"));
    assert_eq!(lookup("han"), Some("𠮷"));
    assert_eq!(lookup("bmp"), Some("あ"));

    // Unpaired high or low surrogates MUST fail closed.
    assert!(parse_json(r#"{"bad":"\uD83D"}"#).is_err());
    assert!(parse_json(r#"{"bad":"\uD83D\u0041"}"#).is_err());
    assert!(parse_json(r#"{"bad":"\uDE00"}"#).is_err());
}

#[test]
fn issue_1739_item3_reasoning_ngram_watch_and_ssot36_constants() {
    // Verify SSOT #35/#36 constant invariants (`#1728`, `#1738`).
    assert_eq!(
        INK2_POOL_EXP_U128_1738_SSOT * 16,
        INK2_EXP_W13_BYTES_1633_SSOT
    );
    assert_eq!(DORY2_W8_BN_PER_TILE_1738_SSOT, 8);
    assert_eq!(INK2_ARENA_SMALL_SPEC_1738_SSOT, 16);
    assert_eq!(MG_LOGIT_SOFTCAP as usize, MG_ALT_LOGIT_SOFTCAP_1738_SSOT);
    let exact_mult = 1.0f32 / (MG_ALT_OUT_MULT_DENOM_SQ_1738_SSOT as f32).sqrt();
    assert!((MG_OUT_MULT - exact_mult).abs() < 1e-7);

    // 1. Unspaced CJK thinking loop triggers graceful `ForceCloseThinking` once enabled.
    let cjk_loop_toks: &[(u32, &[u8])] = &[
        (501, "つまり".as_bytes()),
        (502, "最適".as_bytes()),
        (503, "解を".as_bytes()),
        (504, "再検討".as_bytes()),
        (505, "すると".as_bytes()),
        (506, "やはり".as_bytes()),
    ];
    let mut pipe = ServingTurnPipeline::with_optional_controls(
        TekkenDialect::new(true, 10, 11),
        None,
        None,
        false,
        512,
        None,
    );
    pipe.reasoning_watch = ReasoningNgramWatch1739::new(true);

    let mut closed_at = None;
    for step in 0..80usize {
        let (tid, bytes) = cjk_loop_toks[step % cjk_loop_toks.len()];
        let dec = pipe.observe_token_with_bytes(tid, bytes);
        if dec == TurnStepDecision::ForceCloseThinking {
            closed_at = Some(step);
            break;
        }
    }
    let closed_step = closed_at.expect("unspaced CJK 6-token loop must trigger ForceCloseThinking");
    assert!(
        (31..=50).contains(&closed_step),
        "expected ForceCloseThinking at or after 32nd thinking token (0-indexed >= 31), got step {closed_step}"
    );

    // 2. Repetitive fenced code, JSON braces, and Markdown tables inside `<think>` NEVER false-trigger!
    let mut watch_struct = ReasoningNgramWatch1739::new(true);
    // Enter ```rust code fence and repeat identical 5-token array initializers 60 times
    assert!(!watch_struct.observe_thinking_token(700, b"```rust\n"));
    for i in 0..120u32 {
        let tok = 701 + (i % 5);
        assert!(
            !watch_struct.observe_thinking_token(tok, b"0, "),
            "fenced code block inside thinking must be immune to n-gram loop watch"
        );
    }
    assert!(!watch_struct.observe_thinking_token(799, b"\n```\n"));
    // Enter `{ ... }` JSON brace block and repeat identical fields
    assert!(!watch_struct.observe_thinking_token(800, b"{\"arr\":["));
    for i in 0..120u32 {
        let tok = 801 + (i % 5);
        assert!(
            !watch_struct.observe_thinking_token(tok, b"\"x\","),
            "JSON/brace span inside thinking must be immune to n-gram loop watch"
        );
    }
    assert!(!watch_struct.observe_thinking_token(899, b"]}\n"));
    // Markdown table lines (`| ... |`)
    for _row in 0..20 {
        assert!(!watch_struct.observe_thinking_token(900, b"| col |"));
        for tok in 901..906 {
            assert!(
                !watch_struct.observe_thinking_token(tok, b" 0.00 |"),
                "Markdown table row inside thinking must be immune to n-gram loop watch"
            );
        }
        assert!(!watch_struct.observe_thinking_token(907, b"\n"));
    }
}
