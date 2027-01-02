use leansonic_core::gguf_tokenizer::parse_dory2_xml_tool_calls_for_tools;
use leansonic_core::grammar::{GrammarState, JsonSchema};
use leansonic_core::serving::channel_dialects::{
    MarkdownFenceTracker, MgChannelDecoder, MG_TOK_EOM, MG_TOK_EOT, MG_TOK_MESSAGE,
};
use leansonic_core::serving::{
    argmax_f32_det_checked_1765, parse_qwen4_xml_tool_calls, validate_selected_token_logits_1765,
    OpenAiToolDef, ThinkTagStreamParser, ToolChoice,
};

#[test]
fn drift_audit_1770_json_schema_ref_const_enum_conjunction_soundness() {
    // All 5 cases from Issue #1770 in BOTH argument orders (`$ref` -> sibling and vice versa).
    let reject_cases = [
        r##"{"$defs":{"A":{"const":"a"}},"$ref":"#/$defs/A","const":"b"}"##,
        r##"{"$defs":{"A":{"const":"b"}},"$ref":"#/$defs/A","const":"a"}"##,
        r##"{"$defs":{"A":{"type":"integer"}},"$ref":"#/$defs/A","enum":["a","b"]}"##,
        r##"{"$defs":{"A":{"enum":["a","b"]}},"$ref":"#/$defs/A","type":"integer"}"##,
        r##"{"$defs":{"A":{"const":"a"}},"$ref":"#/$defs/A","enum":["b"]}"##,
        r##"{"$defs":{"A":{"enum":["b"]}},"$ref":"#/$defs/A","const":"a"}"##,
    ];
    for raw in reject_cases {
        assert!(
            JsonSchema::from_json_str(raw).is_err(),
            "#1770 unsatisfiable conjunction must fail closed at compile time: {raw}"
        );
    }

    // Matching const ∩ const succeeds and accepts ONLY `"a"`.
    let same = JsonSchema::from_json_str(
        r##"{"$defs":{"A":{"const":"a"}},"$ref":"#/$defs/A","const":"a"}"##,
    )
    .expect("matching const ∩ const must compile");
    let st_ok = GrammarState::from_json_schema(same.clone());
    assert!(st_ok
        .advance_bytes(b"\"a\"")
        .is_some_and(|n| n.is_accepting()));
    let st_bad = GrammarState::from_json_schema(same);
    assert!(!st_bad
        .advance_bytes(b"\"b\"")
        .is_some_and(|n| n.is_accepting()));

    // Mixed enum ∩ type:integer filters strictly to integer literals (keeps `1`, rejects `"a"`).
    let mixed = JsonSchema::from_json_str(
        r##"{"$defs":{"A":{"type":"integer"}},"$ref":"#/$defs/A","enum":["a",1]}"##,
    )
    .expect("non-empty integer ∩ enum must compile");
    let st_int = GrammarState::from_json_schema(mixed.clone());
    assert!(st_int.advance_bytes(b"1").is_some_and(|n| n.is_accepting()));
    let st_str = GrammarState::from_json_schema(mixed);
    assert!(!st_str
        .advance_bytes(b"\"a\"")
        .is_some_and(|n| n.is_accepting()));
}

#[test]
fn hardening_1765_vuln1_token0_all_nan_and_constant_logits_fail_closed() {
    // 1. All-NaN logits -> tok=0 MUST fail closed.
    let all_nan = [f32::NAN; 16];
    assert!(argmax_f32_det_checked_1765(&all_nan).is_err());
    assert!(validate_selected_token_logits_1765(0, &all_nan).is_err());

    // 2. All-equal / constant logits (all 0.0, all -inf, all 1.5) -> tok=0 MUST fail closed.
    assert!(argmax_f32_det_checked_1765(&[0.0f32; 16]).is_err());
    assert!(argmax_f32_det_checked_1765(&[f32::NEG_INFINITY; 16]).is_err());
    assert!(argmax_f32_det_checked_1765(&[1.5f32; 16]).is_err());

    // 3. Partial NaN with tok=0 -> MUST fail closed.
    let partial_nan = [5.0f32, f32::NAN, 1.0, 2.0];
    assert!(validate_selected_token_logits_1765(0, &partial_nan).is_err());

    // 4. Legitimate non-constant finite logits with argmax == 0 MUST succeed.
    let valid_tok0 = [3.5f32, 1.0, -0.5, 0.0];
    assert_eq!(argmax_f32_det_checked_1765(&valid_tok0).unwrap(), 0);

    // 5. Normal tok != 0 bypasses readback/scan cleanly.
    assert!(validate_selected_token_logits_1765(42, &[]).is_ok());
}

#[test]
fn hardening_1765_vuln2_commonmark_multi_backticks_and_dotnet_arity() {
    let run_think = |input: &[u8], byte_by_byte: bool| -> (String, String) {
        let mut p = ThinkTagStreamParser::new(true);
        let mut rea = Vec::new();
        let mut vis = Vec::new();
        if byte_by_byte {
            for b in input {
                p.push_bytes(&[*b], &mut rea, &mut vis);
            }
        } else {
            p.push_bytes(input, &mut rea, &mut vis);
        }
        p.finish(&mut rea, &mut vis);
        (
            String::from_utf8(rea).unwrap(),
            String::from_utf8(vis).unwrap(),
        )
    };

    // Case A: 2-backtick span wrapping `</think>` (`` `` `</think>` `` ``) MUST stay in reasoning,
    // and the real `</think>` AFTER the closing `` `` `` MUST close thinking!
    let case_a = b"Check `` `</think>` `` carefully.</think>Visible A";
    for bbb in [false, true] {
        let (r, v) = run_think(case_a, bbb);
        assert_eq!(r, "Check `` `</think>` `` carefully.", "bbb={bbb}");
        assert_eq!(v, "Visible A", "bbb={bbb}");
    }

    // Case B: `` ``</think>`` `` MUST stay in reasoning; trailing `</think>` closes thinking.
    let case_b = b"Literal ``</think>`` here.</think>Visible B";
    for bbb in [false, true] {
        let (r, v) = run_think(case_b, bbb);
        assert_eq!(r, "Literal ``</think>`` here.", "bbb={bbb}");
        assert_eq!(v, "Visible B", "bbb={bbb}");
    }

    // Case C: `.NET` generic arity backtick (`System.Action`3<T1,T2,T3>`) MUST NOT lock inline code!
    let case_c = b"Use System.Action`3<T1,T2,T3> for callbacks.</think>Visible C";
    for bbb in [false, true] {
        let (r, v) = run_think(case_c, bbb);
        assert_eq!(
            r, "Use System.Action`3<T1,T2,T3> for callbacks.",
            "bbb={bbb}"
        );
        assert_eq!(v, "Visible C", "bbb={bbb}");
    }

    // Case D: `MarkdownFenceTracker` also ignores `.NET` generic arity backticks.
    let mut mf = MarkdownFenceTracker::new();
    mf.step_str("In C# System.Action`3<A,B,C> ");
    assert!(
        !mf.is_inside_code_before('<'),
        "#1765 MarkdownFenceTracker must not treat .NET arity backtick as open inline code"
    );
}

#[test]
fn hardening_1765_vuln3_missing_tool_call_closer_recovery_and_param_safety() {
    // 1. Consecutive calls where call #1 omits `</tool_call>` before call #2.
    let two_calls = "<tool_call><function=a><parameter=x>1</parameter></function>\n<tool_call><function=b><parameter=y>2</parameter></function></tool_call>";
    let q_calls = parse_qwen4_xml_tool_calls(two_calls);
    assert_eq!(q_calls.len(), 2, "must not drop call #2: {q_calls:?}");
    assert_eq!(q_calls[0].name, "a");
    assert_eq!(q_calls[1].name, "b");

    // 2. Single call ending with `</function>` at EOF (omitted trailing `</tool_call>`).
    let eof_call = "Preface\n<tool_call><function=a><parameter=x>1</parameter></function>";
    let q_eof = parse_qwen4_xml_tool_calls(eof_call);
    assert_eq!(q_eof.len(), 1);
    assert_eq!(q_eof[0].name, "a");

    // 3. Dory2 parser recovers both consecutive and EOF calls and strips XML cleanly.
    let tools = vec![
        OpenAiToolDef {
            name: "a".into(),
            description: String::new(),
            parameters_json: r#"{"type":"object","properties":{"x":{"type":"integer"}}}"#.into(),
        },
        OpenAiToolDef {
            name: "b".into(),
            description: String::new(),
            parameters_json: r#"{"type":"object","properties":{"y":{"type":"integer"}}}"#.into(),
        },
    ];
    let (clean2, d2_calls) = parse_dory2_xml_tool_calls_for_tools(two_calls, &tools);
    assert_eq!(d2_calls.len(), 2);
    assert!(clean2.is_empty(), "must strip both XML blocks: {clean2:?}");
    let (clean_eof, d2_eof) = parse_dory2_xml_tool_calls_for_tools(eof_call, &tools);
    assert_eq!(d2_eof.len(), 1);
    assert_eq!(clean_eof, "Preface");

    // 4. Non-interference: literal `</tool_call>` and `</function><tool_call>` INSIDE `<parameter=...>` remain literal!
    let quoted = "<tool_call><function=a><parameter=p>raw </function><tool_call> and </tool_call> text</parameter></function></tool_call>";
    let q_quoted = parse_qwen4_xml_tool_calls(quoted);
    assert_eq!(q_quoted.len(), 1);
    assert_eq!(q_quoted[0].name, "a");
    assert_eq!(
        q_quoted[0].raw_params[0].1,
        "raw </function><tool_call> and </tool_call> text"
    );
}

#[test]
fn hardening_1765_vuln4_muse_glimmer_tool_choice_none_suppresses_markup_leak() {
    let tools = vec![OpenAiToolDef {
        name: "run".into(),
        description: "Run cmd".into(),
        parameters_json: r#"{"type":"object","properties":{"cmd":{"type":"string"}}}"#.into(),
    }];
    let normal_tok = 42u32;

    // Case 1: Inline `<atem:function_calls>` + fenced example + `to=run<|message|>...<|eom|>`
    let seq: Vec<(u32, &[u8])> = vec![
        (normal_tok, b" to=user"),
        (MG_TOK_MESSAGE, b""),
        (normal_tok, b"Keep\n```xml\n<atem:function_calls><atem:invoke name=\"run\"></atem:invoke></atem:function_calls>\n```\n"),
        (normal_tok, b"<atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"cmd\">secret_atem</atem:parameter></atem:invoke></atem:function_calls>"),
        (normal_tok, b" to=run"),
        (MG_TOK_MESSAGE, b""),
        (normal_tok, b"{\"cmd\":\"secret_recip\"}"),
        (MG_TOK_EOM, b""),
        (normal_tok, b" to=user"),
        (MG_TOK_MESSAGE, b""),
        (normal_tok, b"Final safe text."),
        (MG_TOK_EOT, b""),
    ];

    for byte_by_byte in [false, true] {
        let mut dec = MgChannelDecoder::with_tools(&tools, Some(&ToolChoice::None));
        let mut streamed_vis = String::new();
        for &(id, bytes) in &seq {
            if byte_by_byte && id == normal_tok {
                for i in 0..bytes.len() {
                    dec.push_token_bytes(id, &bytes[i..i + 1], |ev| {
                        if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
                            streamed_vis.push_str(s);
                        }
                    });
                }
            } else {
                dec.push_token_bytes(id, bytes, |ev| {
                    if let leansonic_core::serving::StreamDelta::Visible(s) = ev {
                        streamed_vis.push_str(s);
                    }
                });
            }
        }
        assert!(
            dec.tool_calls_json.is_empty(),
            "tool_choice=none must emit 0 tool_calls"
        );
        assert_eq!(streamed_vis, dec.visible, "stream == non-stream parity");
        assert!(
            dec.visible.contains("Keep\n```xml"),
            "fenced example preserved"
        );
        assert!(
            dec.visible.contains("Final safe text."),
            "normal user text preserved"
        );
        assert!(
            !dec.visible.contains("secret_atem"),
            "raw ATEM payload must not leak under tool_choice=none: {:?}",
            dec.visible
        );
        assert!(
            !dec.visible.contains("secret_recip"),
            "raw to=<tool> payload must not leak under tool_choice=none: {:?}",
            dec.visible
        );
    }
}
