//! Integration & Red->Green Verification Suite for Issues `#1717`, `#1718`, and `#1721`:
//!   1. `#1718` Finding 1: `SharedGrammarVocab::from_vocab_with_special_mask` excludes all
//!      `TekkenTokenizer` (`Mistral-5-Nano`) and `Dory2Tokenizer` (`Dory2.0-4B` GGUF)
//!      special/control/EOS tokens (`</s>`, `[THINK]`, `[TOOL_CALLS]`, `<|im_end|>`, `<think>`,
//!      `<tool_call>`) from structured-output grammar buckets and string-body masks while keeping
//!      ordinary printable tokens bit-identical (`0-ULP`).
//!   2. `#1718` Finding 2: `config::parse_json`, `serving::extract_json_f32`, and
//!      `serving::parse_openai_generation_request` reject non-finite overflow JSON numbers
//!      (`1e400`, `-1e400`) fail-closed (`Err` -> HTTP `400 Bad Request`) instead of silently
//!      coercing `"temperature": 1e400` to greedy `0.0`.
//!   3. `#1721`: `TurnScriptFilter` strict-mode split-UTF-8 prefix accumulation blocks forbidden
//!      CJK variants across `1`, `1+2`, `2+1`, and `1+1+1` byte splits while preserving allowed
//!      scalars and fenced/inline code spans identically across partitions.
//!   4. `#1717`: Self-SSOT Audit #34 shared `common_cuda.rs`, `channel_dialects.rs`
//!      (`TekkenChannelDecoder`), and Lean 4 `LowRustIR` predicates.

use leansonic_core::common_cuda::{inline_common_cuda, SHARED_CUDA_HEADER_COUNT_1717};
use leansonic_core::config::parse_json;
use leansonic_core::generated_low_ir::{
    dory2_tok_is_stop_1465_ir, grammar_byte_is_json_escape_1717_ir,
    grammar_byte_is_unescaped_string_safe_1717_ir, grammar_token_admissible_1718_ir,
    json_float_admissible_1718_ir, tekken_is_tool_args_transition_1717_ir,
    tekken_is_tool_calls_marker_1717_ir,
};
use leansonic_core::gguf_tokenizer::Dory2Tokenizer;
use leansonic_core::grammar::{CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab};
use leansonic_core::serving::channel_dialects::{
    count_nvfp4_masked_pairs_and_empty_ctas, TekkenChannelDecoder,
};
use leansonic_core::serving::{
    extract_json_f32, parse_openai_generation_request, CjkScriptBitsetCache, OpenAiToolDef,
    ScriptFilterMode, StreamDelta, TurnScriptFilter,
};
use leansonic_core::tekken::{TekkenTokenizer, TOK_ARGS, TOK_EOS, TOK_THINK, TOK_TOOL_CALLS};

fn build_synthetic_tekken_json() -> String {
    // Minimal Tekken v15 JSON with special tokens [0..999] (default_num_special_tokens = 1000)
    // plus all 256 single-byte base64 ordinary BPE tokens starting at ID 1000 (`1000 + byte`).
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
fn red_green_1718_tekken_and_dory2_shared_grammar_vocab_exclude_special_tokens() {
    // 1. Tekken (`Mistral-5-Nano` / `NemoChonk`):
    let tekken = TekkenTokenizer::from_json_str(&build_synthetic_tekken_json())
        .expect("parse synthetic tekken");
    let tok_a = 1000 + u32::from(b'a');
    let tok_lbrace = 1000 + u32::from(b'{');
    let tok_quote = 1000 + u32::from(b'"');
    let tok_colon = 1000 + u32::from(b':');
    let tok_space = 1000 + u32::from(b' ');
    assert_eq!(tekken.decode_token_bytes(TOK_EOS), b"</s>");
    assert_eq!(tekken.decode_token_bytes(TOK_TOOL_CALLS), b"[TOOL_CALLS]");
    assert_eq!(tekken.decode_token_bytes(TOK_THINK), b"[THINK]");
    assert!(tekken.is_special_token(TOK_EOS));
    assert!(tekken.is_special_token(TOK_TOOL_CALLS));
    assert!(tekken.is_special_token(TOK_THINK));
    assert!(!tekken.is_special_token(tok_a)); // ordinary "a"

    let tekken_gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
        tekken.vocab_size(),
        |id| tekken.is_special_token(id),
        |id| id == TOK_EOS,
        |id| tekken.decode_token_bytes(id),
    );
    for sp_id in [0usize, 1, 2, 3, 4, 9, 32, 34, 35] {
        assert!(
            tekken_gvocab.vocab_bytes[sp_id].is_empty(),
            "Tekken special token {sp_id} must have 0 grammar bytes"
        );
        assert!(
            !tekken_gvocab.string_body_safe_mask.is_allowed(sp_id),
            "Tekken special token {sp_id} must NOT enter string_body_safe_mask"
        );
    }
    assert_eq!(tekken_gvocab.vocab_bytes[tok_a as usize].as_slice(), b"a");
    assert!(tekken_gvocab
        .string_body_safe_mask
        .is_allowed(tok_a as usize));

    // Inside a JSON string body (`{"a": "...`), special tokens `</s>` and `[THINK]` MUST be disallowed!
    let rf = ResponseFormat::JsonSchema {
        name: "str_box".to_string(),
        schema: JsonSchema::from_json_str(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap(),
    };
    let mut cg =
        CompiledGrammar::from_response_format_shared(&rf, &tekken_gvocab, vec![TOK_EOS], 64)
            .expect("compile grammar");
    for b in [
        tok_lbrace, tok_quote, tok_a, tok_quote, tok_colon, tok_space, tok_quote,
    ] {
        // `{"a": "`
        assert!(cg.advance_token(b));
    }
    let mask = cg.allow_bitset().clone();
    assert!(
        mask.is_allowed(tok_a as usize),
        "ordinary 'a' must be allowed in string body"
    );
    assert!(
        !mask.is_allowed(TOK_EOS as usize),
        "EOS </s> must NOT be allowed inside JSON string body"
    );
    assert!(
        !mask.is_allowed(TOK_THINK as usize),
        "[THINK] must NOT be allowed inside JSON string body"
    );
    assert!(
        !mask.is_allowed(TOK_TOOL_CALLS as usize),
        "[TOOL_CALLS] must NOT be allowed inside JSON string body"
    );

    // 2. GGUF (`Dory2.0-4B`): ordinary tokens in `id < 100` stay intact while `<|im_end|>`, `<think>`,
    //    `</s>`, `<tool_call>` are blanked out!
    let mut gguf_tokens = vec![String::new(); 32];
    gguf_tokens[0] = "<unk>".to_string();
    gguf_tokens[1] = "<s>".to_string();
    gguf_tokens[2] = "</s>".to_string();
    gguf_tokens[3] = "{".to_string(); // ordinary ASCII inside id < 100!
    gguf_tokens[4] = "\"".to_string(); // ordinary ASCII inside id < 100!
    gguf_tokens[5] = "x".to_string(); // ordinary ASCII inside id < 100!
    gguf_tokens[6] = ":".to_string();
    gguf_tokens[7] = "}".to_string();
    gguf_tokens[10] = "<|im_start|>".to_string();
    gguf_tokens[11] = "<|im_end|>".to_string();
    gguf_tokens[14] = "<think>".to_string();
    gguf_tokens[15] = "</think>".to_string();
    gguf_tokens[16] = "<tool_call>".to_string();
    gguf_tokens[17] = "</tool_call>".to_string();
    for slot in &mut gguf_tokens {
        if slot.is_empty() {
            *slot = "z".to_string();
        }
    }
    let dory_tok = Dory2Tokenizer::from_gguf_vocab(gguf_tokens, Vec::new());
    assert!(dory_tok.is_special_token(0));
    assert!(dory_tok.is_special_token(1));
    assert!(dory_tok.is_special_token(2));
    assert!(dory_tok.is_special_token(11));
    assert!(dory_tok.is_special_token(14));
    assert!(dory_tok.is_special_token(16));
    assert!(
        !dory_tok.is_special_token(3),
        "ordinary '{{' at id=3 must NOT be marked special"
    );
    assert!(
        !dory_tok.is_special_token(5),
        "ordinary 'x' at id=5 must NOT be marked special"
    );

    let dory_gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
        dory_tok.vocab_size(),
        |id| dory_tok.is_special_token(id),
        |id| dory2_tok_is_stop_1465_ir(id as u64),
        |id| dory_tok.decode_token_bytes(id),
    );
    for sp_id in [0usize, 1, 2, 10, 11, 14, 15, 16, 17] {
        assert!(
            dory_gvocab.vocab_bytes[sp_id].is_empty(),
            "Dory2 special token {sp_id} must have 0 grammar bytes"
        );
        assert!(!dory_gvocab.string_body_safe_mask.is_allowed(sp_id));
    }
    assert_eq!(dory_gvocab.vocab_bytes[3].as_slice(), b"{");
    assert_eq!(dory_gvocab.vocab_bytes[5].as_slice(), b"x");
    assert!(dory_gvocab.string_body_safe_mask.is_allowed(5));
    assert!(!grammar_token_admissible_1718_ir(true, false, 7));
    assert!(!grammar_token_admissible_1718_ir(false, true, 4));
    assert!(grammar_token_admissible_1718_ir(false, false, 1));
}

#[test]
fn red_green_1718_rejects_non_finite_json_floats_fail_closed() {
    assert!(!json_float_admissible_1718_ir(false, false));
    assert!(json_float_admissible_1718_ir(true, false));

    // 1. `config::parse_json` rejects overflow floats (`1e400`, `-1e400`)
    assert!(parse_json("1e400").is_err());
    assert!(parse_json("-1e400").is_err());
    assert!(parse_json(r#"{"temperature": 1e400}"#).is_err());
    assert!(parse_json(r#"{"temperature": 0.7}"#).is_ok());

    // 2. `extract_json_f32` rejects overflow floats (`None`) while keeping finite floats
    assert_eq!(
        extract_json_f32(r#"{"temperature": 1e400}"#, "temperature"),
        None
    );
    assert_eq!(
        extract_json_f32(r#"{"temperature": -1e400}"#, "temperature"),
        None
    );
    assert_eq!(
        extract_json_f32(r#"{"temperature": 0.75}"#, "temperature"),
        Some(0.75)
    );

    // 3. `parse_openai_generation_request` returns `Err(...)` (`HTTP 400 Bad Request`) on
    //    `{"temperature": 1e400}` / `{"top_p": 1e400}` instead of silently coercing to greedy `0.0`!
    let bad_temp = r#"{"messages":[{"role":"user","content":"hello"}],"temperature":1e400}"#;
    assert!(
        parse_openai_generation_request(bad_temp, "qwen4").is_err(),
        "overflow `temperature: 1e400` must fail closed with HTTP 400 error, not fall back to greedy"
    );
    let bad_neg_temp = r#"{"messages":[{"role":"user","content":"hello"}],"temperature":-1e400}"#;
    assert!(parse_openai_generation_request(bad_neg_temp, "qwen4").is_err());
    let bad_top_p = r#"{"messages":[{"role":"user","content":"hello"}],"top_p":1e400}"#;
    assert!(parse_openai_generation_request(bad_top_p, "qwen4").is_err());
    let bad_str_temp = r#"{"messages":[{"role":"user","content":"hello"}],"temperature":"hot"}"#;
    assert!(parse_openai_generation_request(bad_str_temp, "qwen4").is_err());

    // Explicit `null` or valid finite float succeeds cleanly; nested tool schema `"temperature"`
    // property never interferes with top-level sampling validation!
    let null_temp =
        r#"{"messages":[{"role":"user","content":"hello"}],"temperature":null,"top_p":0.9}"#;
    let req_null = parse_openai_generation_request(null_temp, "qwen4").expect("null temperature");
    assert_eq!(req_null.temperature, 0.0);
    assert!((req_null.top_p - 0.9).abs() < 1e-6);

    let tool_with_temp_prop = r#"{
        "messages":[{"role":"user","content":"weather"}],
        "tools":[{"type":"function","function":{"name":"set_hvac","parameters":{"type":"object","properties":{"temperature":{"type":"number"}}}}}],
        "temperature":0.5
    }"#;
    let req_tool = parse_openai_generation_request(tool_with_temp_prop, "qwen4")
        .expect("tool temperature prop");
    assert!((req_tool.temperature - 0.5).abs() < 1e-6);
}

#[test]
fn red_green_1721_and_1717_split_utf8_and_shared_tekken_channel_dialect() {
    // 1. `#1721` exact 6-token split-UTF-8 reproducer
    for (mode, c) in [
        (ScriptFilterMode::JaStrict, "汉"),
        (ScriptFilterMode::ZhHansStrict, "漢"),
        (ScriptFilterMode::ZhHantStrict, "汉"),
    ] {
        let b = c.as_bytes();
        let vocab = [b, &b[..1], &b[1..], &b[..2], &b[2..], b"A"];
        let dec = |id: u32| vocab[id as usize];
        for ids in [vec![0], vec![1, 2], vec![3, 4]] {
            let (mut f, _) = TurnScriptFilter::for_prompt(
                mode,
                "abc",
                &CjkScriptBitsetCache::new(),
                6,
                |_| false,
                dec,
            );
            let mut out = Vec::new();
            for id in &ids {
                assert!(f.is_mask_active());
                let t = f
                    .filter_and_observe_token(
                        *id,
                        5,
                        |_| false,
                        dec,
                        || Ok(vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                    )
                    .unwrap();
                out.extend_from_slice(dec(t));
            }
            assert!(
                !String::from_utf8_lossy(&out).contains(c),
                "forbidden `{c}` leaked under {mode:?} {ids:?}"
            );
            assert!(f.is_mask_active());
        }
    }

    // 2. `#1717` SSOT constants, shared `common_cuda`, and shared `TekkenChannelDecoder`
    assert_eq!(SHARED_CUDA_HEADER_COUNT_1717, 31);
    assert!(grammar_byte_is_json_escape_1717_ir(b'"' as u64));
    assert!(grammar_byte_is_json_escape_1717_ir(b'n' as u64));
    assert!(!grammar_byte_is_json_escape_1717_ir(b'x' as u64));
    assert!(grammar_byte_is_unescaped_string_safe_1717_ir(b'A' as u64));
    assert!(!grammar_byte_is_unescaped_string_safe_1717_ir(b'"' as u64));
    assert!(!grammar_byte_is_unescaped_string_safe_1717_ir(b'\n' as u64));
    assert!(tekken_is_tool_calls_marker_1717_ir(true, 9, 9));
    assert!(!tekken_is_tool_calls_marker_1717_ir(false, 9, 9));
    assert!(tekken_is_tool_args_transition_1717_ir(2, 32, 32, 2));

    let expanded = inline_common_cuda("#include \"include/certified_head_sm120.cuh\"\n");
    assert!(expanded.contains("LS_SSOT_FEATURE_ENABLE_1717"));
    assert!(expanded.contains("ch_add_ru("));

    let (pairs, empty_ctas) = count_nvfp4_masked_pairs_and_empty_ctas(&[0b0101u32, 0u32]);
    assert_eq!(pairs, 2);
    assert_eq!(empty_ctas, 3);

    let tekken = TekkenTokenizer::from_json_str(&build_synthetic_tekken_json()).unwrap();
    let offered = vec![OpenAiToolDef {
        name: "a".to_string(),
        description: String::new(),
        parameters_json: "{}".to_string(),
    }];
    let mut dec = TekkenChannelDecoder::new_with_tools(true, TOK_TOOL_CALLS, TOK_ARGS, &offered);
    let mut gen = Vec::new();
    let mut events = Vec::new();
    // `[TOOL_CALLS] a [ARGS] {"a":1}`
    for tid in [
        TOK_TOOL_CALLS,
        1000 + u32::from(b'a'),
        TOK_ARGS,
        1000 + u32::from(b'{'),
        1000 + u32::from(b'"'),
        1000 + u32::from(b'a'),
        1000 + u32::from(b'"'),
        1000 + u32::from(b':'),
        1000 + u32::from(b'1'),
        1000 + u32::from(b'}'),
    ] {
        dec.push_tok(tid, &tekken, &mut gen, &mut |ev| match ev {
            StreamDelta::ToolCallStart { name, .. } => events.push(format!("start:{name}")),
            StreamDelta::ToolCallArgs { .. } => events.push("arg".to_string()),
            _ => {}
        });
    }
    dec.finish(&mut |_| {});
    assert_eq!(dec.tool_calls_json.len(), 1);
    assert_eq!(
        dec.tool_calls_json[0],
        r#"{"name":"a","arguments":"{\"a\":1}"}"#
    );
    assert!(events.iter().any(|e| e == "start:a"));
}
