//! Wave 8 Gate 3 Differential Parity, Gate 4 ABBA Perf & Gate 5 Red->Green Tests
//! covering Issues `#1755` (Self-SSOT #37 + live `ReasoningNgramWatch1739`),
//! `#1756` (XML/ATEM call-closer inside `<parameter=...>` + JSON Schema Draft 2020-12 `$ref`
//! sibling keyword conjunction), and `#1757` (`MADV_NOHUGEPAGE` backing slabs for large host
//! snapshots + piece-boundary-aligned parallel cold BPE encoding).

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use leansonic_core::generated_low_ir::{
    bpe_parallel_chunk_count_1757_ir, bpe_parallel_eligible_1757_ir,
    grammar_schema_merge_addl_props_1755_ir, host_park_madvise_disjoint_1757_ir,
    host_park_page_align_up_1757_ir, host_park_use_nohugepage_1757_ir,
    json_schema_has_ref_siblings_1756_ir, serving_live_reasoning_watch_active_1755_ir,
    xml_closer_masked_by_open_param_1756_ir, xml_closer_scan_next_cursor_1756_ir,
};
use leansonic_core::generated_spec::{
    BPE_PARALLEL_MAX_WORKERS_1757_SSOT, BPE_PARALLEL_MIN_BYTES_1757_SSOT,
    BPE_PARALLEL_MIN_PIECES_1757_SSOT, HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT,
    HOST_PARK_PAGE_SIZE_1757_SSOT, POSIX_MADV_HUGEPAGE_1615_SSOT, POSIX_MADV_NOHUGEPAGE_1757_SSOT,
};
use leansonic_core::gguf_tokenizer::parse_dory2_xml_tool_calls;
use leansonic_core::grammar::{GrammarState, JsonSchema};
use leansonic_core::host_ram::{advise_nohugepage_slice_1757, NoHugepageHostBuf};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::serving::channel_dialects::{
    parse_atem_block_tool_calls, MgChannelDecoder, QwenDialect, MG_TOK_MESSAGE,
};
use leansonic_core::serving::{
    find_tag_closer_outside_params_ci_1756, find_xml_closer_outside_params_1756,
    parse_qwen4_xml_tool_calls, OpenAiToolDef, ServingTurnPipeline, StreamDelta, ToolChoice,
};
use leansonic_core::sticky_slot::{
    GdnRestQuantMode, ParkedPromptSnapshot, PromptParkKey, PromptParkPool,
};

fn accept_full_bytes(schema: &JsonSchema, json_text: &str) -> bool {
    let mut g = GrammarState::from_json_schema(schema.clone());
    for &b in json_text.as_bytes() {
        let Some(next) = g.advance_byte(b) else {
            return false;
        };
        g = next;
    }
    g.is_accepting()
}

fn make_test_bpe_tokenizer(llama3_pretok: bool) -> QwenBpeTokenizer {
    fn gpt2_byte_to_char(b: u8) -> char {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&x| x as u32).collect();
        let mut n: u32 = 0;
        for x in 0u16..=255 {
            let xb = x as u8;
            if !bs.contains(&xb) {
                bs.push(xb);
                cs.push(256 + n);
                n += 1;
            }
        }
        let pos = bs.iter().position(|&x| x == b).unwrap();
        char::from_u32(cs[pos]).unwrap()
    }
    fn enc_token(bytes: &[u8]) -> String {
        bytes.iter().map(|&b| gpt2_byte_to_char(b)).collect()
    }
    fn esc_json(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    let mut vocab: Vec<(String, u32)> = Vec::new();
    for b in 0u8..=255 {
        vocab.push((gpt2_byte_to_char(b).to_string(), b as u32));
    }
    let mut next_id = 256u32;
    let merge_pairs: &[(&[u8], &[u8])] = &[
        (b" ", b"t"),
        (b" t", b"h"),
        (b" th", b"e"),
        (b"i", b"n"),
        (b"in", b"t"),
        (b"int", b"e"),
        (b"inte", b"r"),
        (b"n", b"a"),
        (b"na", b"t"),
        (b"nat", b"i"),
        (b"nati", b"o"),
        (b"natio", b"n"),
        (b"inter", b"nation"),
        (b"a", b"l"),
        (b"f", b"n"),
        (b" ", b"f"),
        (b" f", b"n"),
        (b"r", b"e"),
        (b"re", b"t"),
        (b"ret", b"u"),
        (b"retu", b"r"),
        (b"retur", b"n"),
        (b"l", b"e"),
        (b"le", b"t"),
        (b" ", b"s"),
        (b" s", b"t"),
        (b" st", b"r"),
        (b"0", b"0"),
        (b"1", b"2"),
        (b"12", b"3"),
        (b"\"", b":"),
        (b",", b" "),
        (b"->", b" "),
        (b"\xe6", b"\x97"),
        (b"\xe6\x97", b"\xa5"), // 日
        (b"\xe6", b"\x9c"),
        (b"\xe6\x9c", b"\xac"), // 本
        (b"\xe8", b"\xaa"),
        (b"\xe8\xaa", b"\x9e"), // 語
        (b"\xe6\x97\xa5", b"\xe6\x9c\xac"),
    ];
    let mut merges_json: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> =
        vocab.iter().map(|(s, _)| s.clone()).collect();
    {
        let extra = b"->".as_slice();
        let a = enc_token(&extra[..1]);
        let b = enc_token(&extra[1..]);
        let ab = format!("{a}{b}");
        if seen.insert(ab.clone()) {
            vocab.push((ab, next_id));
            next_id += 1;
            merges_json.push(esc_json(&format!("{a} {b}")));
        }
    }
    for &(l, r) in merge_pairs {
        let ls = enc_token(l);
        let rs = enc_token(r);
        let combined = format!("{ls}{rs}");
        if seen.contains(&ls) && seen.contains(&rs) && seen.insert(combined.clone()) {
            vocab.push((combined, next_id));
            next_id += 1;
            merges_json.push(esc_json(&format!("{ls} {rs}")));
        }
    }

    let vocab_entries: Vec<String> = vocab
        .iter()
        .map(|(k, id)| format!("{}: {}", esc_json(k), id))
        .collect();
    let pre_tok = if llama3_pretok {
        r#"{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}"#
    } else {
        r#"{"type":"ByteLevel"}"#
    };
    let json = format!(
        r#"{{"pre_tokenizer":{pre_tok},"added_tokens":[],"model":{{"type":"BPE","vocab":{{{}}},"merges":[{}]}}}}"#,
        vocab_entries.join(","),
        merges_json.join(",")
    );
    QwenBpeTokenizer::from_tokenizer_json(&json).expect("build synthetic BPE tokenizer")
}

#[test]
fn wave8_1756_qwen4_and_dory2_xml_closer_inside_parameter_payload() {
    // Lean IR contract check: open parameter masks premature call closer.
    assert!(xml_closer_masked_by_open_param_1756_ir(true, 10, 25));
    assert!(!xml_closer_masked_by_open_param_1756_ir(true, 40, 25));
    assert!(!xml_closer_masked_by_open_param_1756_ir(false, 10, 25));
    assert_eq!(xml_closer_scan_next_cursor_1756_ir(10, 25, 100), 25);
    assert_eq!(xml_closer_scan_next_cursor_1756_ir(10, 250, 100), 100);

    let payload = "<tool_call><function=write_doc><parameter=body>Example syntax:\n\
        Use </function> and </tool_call> tags to close a tool call.\n\
        End of example.</parameter><parameter=title>guide</parameter></function></tool_call>\
        <tool_call><function=ping><parameter=msg>ok</parameter></function></tool_call>";

    // Red control: naive `.find("</tool_call>")` WOULD truncate inside `<parameter=body>`.
    let naive_pos = payload.find("</tool_call>").unwrap();
    let safe_pos =
        find_xml_closer_outside_params_1756(payload, "<parameter=", "</parameter>", "</tool_call>")
            .unwrap();
    assert!(
        safe_pos > naive_pos,
        "safe closer ({safe_pos}) must skip past inner closer inside <parameter=body> ({naive_pos})"
    );

    // Qwen4 XML parser recovers both calls cleanly with intact inner `</tool_call>` text.
    let qwen_calls = parse_qwen4_xml_tool_calls(payload);
    assert_eq!(qwen_calls.len(), 2, "expected 2 Qwen4 tool calls");
    assert_eq!(qwen_calls[0].name, "write_doc");
    assert_eq!(qwen_calls[0].raw_params.len(), 2);
    assert!(
        qwen_calls[0].raw_params[0].1.contains("</tool_call>"),
        "parameter body must retain literal </tool_call>: {:?}",
        qwen_calls[0].raw_params[0]
    );
    assert!(qwen_calls[0].raw_params[0].1.contains("End of example."));
    assert_eq!(qwen_calls[0].raw_params[1].0, "title");
    assert_eq!(qwen_calls[0].raw_params[1].1, "guide");
    assert_eq!(qwen_calls[1].name, "ping");
    assert_eq!(qwen_calls[1].raw_params[0].1, "ok");

    // Dory2 XML parser also preserves literal `</function>` & `</tool_call>` inside parameters
    // and strips the full tool block cleanly with zero trailing leak into visible text.
    let dory_input = format!("Here is your doc:\n{payload}");
    let (vis, dory_calls) = parse_dory2_xml_tool_calls(&dory_input);
    assert_eq!(vis, "Here is your doc:");
    assert_eq!(dory_calls.len(), 2, "expected 2 Dory2 tool calls");
    assert!(dory_calls[0].contains("write_doc"));
    assert!(dory_calls[0].contains("End of example."));
    assert!(dory_calls[0].contains("</tool_call>"));
    assert!(dory_calls[1].contains("ping"));
}

#[test]
fn wave8_1756_atem_batch_and_streaming_closer_inside_param_plus_1467_unclosed_recovery() {
    let tools = vec![OpenAiToolDef {
        name: "save_note".to_string(),
        description: "Save note".to_string(),
        parameters_json:
            r#"{"type":"object","properties":{"content":{"type":"string"},"tag":{"type":"string"}},"required":["content"]}"#
                .to_string(),
    }];

    // Case 1: literal `</atem:invoke>` & `</atem:function_calls>` inside `<atem:parameter>`.
    let atem_block = "<atem:function_calls>\
        <atem:invoke name=\"save_note\">\
        <atem:parameter name=\"content\">Doc mentions </atem:invoke> and </atem:function_calls> literally!</atem:parameter>\
        <atem:parameter name=\"tag\">docs</atem:parameter>\
        </atem:invoke>\
        </atem:function_calls>";

    // Case-insensitive scanner skips inner closer inside open `<atem:parameter ...>`.
    let naive_end = atem_block.find("</atem:function_calls>").unwrap();
    let safe_end = find_tag_closer_outside_params_ci_1756(
        atem_block,
        "<atem:parameter",
        "</atem:parameter>",
        "</atem:function_calls>",
        0,
    )
    .unwrap();
    assert!(safe_end > naive_end);

    let batch_calls = parse_atem_block_tool_calls(atem_block, &tools, true, None);
    assert_eq!(batch_calls.len(), 1);
    assert!(
        batch_calls[0].contains("save_note")
            && batch_calls[0].contains("</atem:invoke>")
            && batch_calls[0].contains("</atem:function_calls>")
            && batch_calls[0].contains("literally!")
            && batch_calls[0].contains("\"tag\":\"docs\""),
        "batch ATEM args truncated: {}",
        batch_calls[0]
    );

    // Streaming MgChannelDecoder chunked 3 bytes at a time must NOT close early or leak payload!
    let mut dec = MgChannelDecoder::with_tools(&tools, Some(&ToolChoice::Auto));
    dec.push_token_bytes(0, b"final", |_| {});
    dec.push_token_bytes(MG_TOK_MESSAGE, b"", |_| {});
    let mut visible_out = String::new();
    let mut streamed_args = String::new();
    let mut streamed_name = String::new();
    let stream_text = format!("Saving now.\n{atem_block}");
    let mut i = 0;
    while i < stream_text.len() {
        let mut end = (i + 3).min(stream_text.len());
        while end < stream_text.len() && !stream_text.is_char_boundary(end) {
            end += 1;
        }
        dec.push_body_text(&stream_text[i..end], &mut |ev| match ev {
            StreamDelta::Visible(s) => visible_out.push_str(s),
            StreamDelta::ToolCallStart { name, .. } => streamed_name = name.to_string(),
            StreamDelta::ToolCallArgs {
                arguments_delta, ..
            } => streamed_args.push_str(arguments_delta),
            _ => {}
        });
        i = end;
    }
    dec.finish(|ev| match ev {
        StreamDelta::Visible(s) => visible_out.push_str(s),
        StreamDelta::ToolCallStart { name, .. } => streamed_name = name.to_string(),
        StreamDelta::ToolCallArgs {
            arguments_delta, ..
        } => streamed_args.push_str(arguments_delta),
        _ => {}
    });
    assert_eq!(visible_out.trim(), "Saving now.");
    assert_eq!(streamed_name, "save_note");
    assert!(
        streamed_args.contains("</atem:invoke>")
            && streamed_args.contains("</atem:function_calls>")
            && streamed_args.contains("literally!")
            && streamed_args.contains("\"tag\":\"docs\""),
        "streamed ATEM args truncated or corrupted: {streamed_args:?}"
    );

    // Case 2: `#1467` regression — omitted `</atem:parameter>` before `</atem:invoke>` STILL recovers!
    let unclosed = "<atem:function_calls><atem:invoke name=\"save_note\"><atem:parameter name=\"content\">hello</atem:invoke></atem:function_calls>";
    let rec_calls = parse_atem_block_tool_calls(unclosed, &tools, true, None);
    assert_eq!(rec_calls.len(), 1);
    assert!(
        rec_calls[0].contains("\"content\":\"hello\""),
        "unclosed #1467 recovery broken: {}",
        rec_calls[0]
    );
}

#[test]
fn wave8_1756_json_schema_ref_sibling_keywords_conjunction() {
    assert!(json_schema_has_ref_siblings_1756_ir(3, 1, 1));
    assert!(!json_schema_has_ref_siblings_1756_ir(2, 1, 1));
    assert!(!json_schema_has_ref_siblings_1756_ir(1, 1, 0));
    assert!(!grammar_schema_merge_addl_props_1755_ir(true, false));
    assert!(grammar_schema_merge_addl_props_1755_ir(true, true));

    let ref_with_siblings = r##"{
        "$defs": {
            "Base": {
                "type": "object",
                "properties": { "a": { "type": "integer" } },
                "required": ["a"],
                "additionalProperties": true
            }
        },
        "$ref": "#/$defs/Base",
        "properties": { "b": { "type": "string" } },
        "required": ["b"],
        "additionalProperties": false
    }"##;
    let explicit_merged_oracle = r#"{
        "type": "object",
        "properties": {
            "a": { "type": "integer" },
            "b": { "type": "string" }
        },
        "required": ["a", "b"],
        "additionalProperties": false
    }"#;

    let schema = JsonSchema::from_json_str(ref_with_siblings).expect("parse $ref + siblings");
    let oracle = JsonSchema::from_json_str(explicit_merged_oracle).expect("parse merged oracle");

    let cases = [
        (r#"{"a": 1, "b": "ok"}"#, true),
        // Missing sibling required `"b"` MUST be rejected (pre-fix bug accepted this!).
        (r#"{"a": 1}"#, false),
        // Missing `$ref` required `"a"` MUST be rejected.
        (r#"{"b": "ok"}"#, false),
        // Extra field `"c"` rejected because sibling tightened `additionalProperties: false`.
        (r#"{"a": 1, "b": "ok", "c": 9}"#, false),
        // Wrong type on sibling `"b"`.
        (r#"{"a": 1, "b": 123}"#, false),
    ];
    for (sample, expected) in cases {
        let got = accept_full_bytes(&schema, sample);
        let ref_got = accept_full_bytes(&oracle, sample);
        assert_eq!(
            got, expected,
            "$ref+sibling mismatch on {sample}: got={got} expected={expected}"
        );
        assert_eq!(
            got, ref_got,
            "$ref+sibling diverged from explicit merged oracle on {sample}"
        );
    }

    // Sibling refinement with ONLY `required` + `additionalProperties: false` (no re-listed `properties`).
    let ref_narrow_only = r##"{
        "$defs": {
            "BaseOpt": {
                "type": "object",
                "properties": { "a": { "type": "integer" }, "b": { "type": "string" } },
                "required": ["a"],
                "additionalProperties": true
            }
        },
        "$ref": "#/$defs/BaseOpt",
        "required": ["b"],
        "additionalProperties": false
    }"##;
    let narrow_schema =
        JsonSchema::from_json_str(ref_narrow_only).expect("parse $ref + required-only sibling");
    assert!(accept_full_bytes(&narrow_schema, r#"{"a": 7, "b": "yes"}"#));
    assert!(!accept_full_bytes(&narrow_schema, r#"{"a": 7}"#));
    assert!(!accept_full_bytes(
        &narrow_schema,
        r#"{"a": 7, "b": "yes", "extra": 1}"#
    ));
}

#[test]
fn wave8_1757_nohugepage_host_buf_and_prompt_park_pool() {
    assert!(host_park_madvise_disjoint_1757_ir(
        POSIX_MADV_HUGEPAGE_1615_SSOT as u64,
        POSIX_MADV_NOHUGEPAGE_1757_SSOT as u64,
    ));
    assert!(!host_park_use_nohugepage_1757_ir(
        (HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT - 1) as u64
    ));
    assert!(host_park_use_nohugepage_1757_ir(
        HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT as u64
    ));
    assert_eq!(
        host_park_page_align_up_1757_ir(HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT as u64 + 13),
        (HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT + HOST_PARK_PAGE_SIZE_1757_SSOT) as u64
    );

    // Small buffer (< 1 MiB) stays heap-backed.
    let small = NoHugepageHostBuf::from_slice(&[0x5Au8; 4096]);
    assert!(!small.is_mmap_backed());
    assert_eq!(small.len(), 4096);
    assert!(small.as_slice().iter().all(|&b| b == 0x5A));

    // Large non-page-multiple buffer (>= 1 MiB) uses page-aligned anonymous mmap + MADV_NOHUGEPAGE.
    let big_len = HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT + 12_345;
    let payload: Vec<u8> = (0..big_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    for _ in 0..16 {
        let buf = NoHugepageHostBuf::from_slice(&payload);
        #[cfg(unix)]
        assert!(buf.is_mmap_backed());
        #[cfg(target_os = "linux")]
        assert!(buf.madvise_applied());
        assert_eq!(buf.len(), big_len);
        assert_eq!(buf.as_slice(), payload.as_slice());
    }

    // Direct slice helper returns false for < 1 MiB and runs cleanly on >= 1 MiB.
    assert!(!advise_nohugepage_slice_1757(&[0u8; 4096]));
    let large_vec = vec![1u8; HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT + 8192];
    let _ = advise_nohugepage_slice_1757(&large_vec);

    // PromptParkPool integration: parking a large snapshot applies the nohugepage hint with 0 drift.
    let gdn_fp32 = vec![0.25f32; 512];
    let snap = ParkedPromptSnapshot::from_gdn_fp32(
        vec![0xAB; HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT + 4096],
        &gdn_fp32,
        128,
        GdnRestQuantMode::ExactFp32,
    );
    snap.apply_nohugepage_hint_1757();
    let tokens = vec![10u32, 20, 30, 40];
    let key = PromptParkKey::from_tokens("qwen4", "nvfp4", &tokens);
    let mut pool = PromptParkPool::new(8 * 1024 * 1024);
    assert!(pool.park(key, tokens, snap));
    let (restored, _) = pool
        .take_longest_prefix_respelled_matching("qwen4", "nvfp4", None, &[10, 20, 30, 40, 50], None)
        .expect("restore parked snapshot");
    assert_eq!(
        restored.snapshot.kv_bytes.len(),
        HOST_PARK_NOHUGEPAGE_MIN_BYTES_1757_SSOT + 4096
    );
    assert!(restored.snapshot.kv_bytes.iter().all(|&b| b == 0xAB));
}

#[test]
fn wave8_1757_parallel_cold_bpe_bit_exact_and_abba_speedup() {
    assert!(!bpe_parallel_eligible_1757_ir(
        (BPE_PARALLEL_MIN_BYTES_1757_SSOT - 1) as u64,
        BPE_PARALLEL_MIN_PIECES_1757_SSOT as u64,
        8,
    ));
    assert!(bpe_parallel_eligible_1757_ir(
        BPE_PARALLEL_MIN_BYTES_1757_SSOT as u64,
        BPE_PARALLEL_MIN_PIECES_1757_SSOT as u64,
        8,
    ));
    assert!(
        bpe_parallel_chunk_count_1757_ir(4096, 32) <= BPE_PARALLEL_MAX_WORKERS_1757_SSOT as u64
    );

    let seed = "fn internationalization(x: i32) -> i32 { let str_val = \"日本語テスト 12300\"; \
        return x + 123; } // the internationalized JSON: {\"a\": 123, \"b\": \"日本語\"} 🚀\n";

    // Red control: splitting mid-piece breaks BPE merge invariance ("inter" + "nation" != "internation").
    let qwen_tok = make_test_bpe_tokenizer(false);
    let whole_word = qwen_tok.encode_ordinary_sequential_1757("internation");
    let mut bad_split = qwen_tok.encode_ordinary_sequential_1757("inter");
    bad_split.extend_from_slice(&qwen_tok.encode_ordinary_sequential_1757("nation"));
    assert_ne!(
        whole_word, bad_split,
        "red control: mid-piece split must diverge from unsplit BPE merge"
    );

    // Bit-exact differential parity across both Qwen and Llama3 pretokenizers from 0 B .. 128 KiB.
    for llama3 in [false, true] {
        let tok = make_test_bpe_tokenizer(llama3);
        for target_bytes in [0usize, 128, 8191, 8192, 32_768, 131_072] {
            let mut text = String::with_capacity(target_bytes + seed.len());
            let mut idx = 0usize;
            while text.len() < target_bytes {
                text.push_str(seed);
                text.push_str(&format!("id_{idx} "));
                idx += 1;
            }
            while text.len() > target_bytes && !text.is_empty() {
                text.pop();
            }
            let seq = tok.encode_ordinary_sequential_1757(&text);
            let par = tok.encode(&text);
            assert_eq!(
                par,
                seq,
                "parallel vs sequential BPE mismatch (llama3={llama3}, len={})",
                text.len()
            );
        }
    }

    // Interleaved N=5 ABBA timing on ~340 KiB high-entropy cold prompt text (unique pieces).
    let mut bench_text = String::with_capacity(360_000);
    for i in 0..8000usize {
        let h = i.wrapping_mul(2654435761) ^ (i >> 3);
        bench_text.push_str(&format!(
            "internation_{i:04x}_日本語_{:08x} return_{:06x} ",
            h,
            h.rotate_left(7) & 0xFF_FFFF
        ));
    }
    let oracle_ids = qwen_tok.encode_ordinary_sequential_1757(&bench_text);
    let par_check = qwen_tok.encode(&bench_text);
    assert_eq!(par_check, oracle_ids);

    let mut seq_ms = Vec::new();
    let mut par_ms = Vec::new();
    for round in 0..5 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let a = qwen_tok.encode_ordinary_sequential_1757(&bench_text);
            seq_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            let b = qwen_tok.encode(&bench_text);
            par_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(a, b);
        } else {
            let t1 = Instant::now();
            let b = qwen_tok.encode(&bench_text);
            par_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            let a = qwen_tok.encode_ordinary_sequential_1757(&bench_text);
            seq_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(a, b);
        }
    }
    seq_ms.sort_by(|a, b| a.total_cmp(b));
    par_ms.sort_by(|a, b| a.total_cmp(b));
    let med_seq = seq_ms[seq_ms.len() / 2];
    let med_par = par_ms[par_ms.len() / 2];
    println!(
        "[#1757 ABBA N=5 cold BPE ({} bytes, {} toks)] seq_med={:.3} ms, par_med={:.3} ms, speedup={:.2}x",
        bench_text.len(),
        oracle_ids.len(),
        med_seq,
        med_par,
        med_seq / med_par.max(1e-6)
    );
}

#[test]
fn wave8_1755_live_reasoning_watch_wired_in_serving_turn_pipeline() {
    assert!(serving_live_reasoning_watch_active_1755_ir(
        true, false, false
    ));
    assert!(!serving_live_reasoning_watch_active_1755_ir(
        false, false, false
    ));
    assert!(!serving_live_reasoning_watch_active_1755_ir(
        true, true, false
    ));
    assert!(!serving_live_reasoning_watch_active_1755_ir(
        true, false, true
    ));

    let cancel = Arc::new(AtomicBool::new(false));
    let mut pipe_on = ServingTurnPipeline::with_optional_controls(
        QwenDialect::new(true, 248_068, 248_069),
        None,
        None,
        false,
        512,
        Some(Arc::clone(&cancel)),
    )
    .with_reasoning_loop_watch(true);

    // Repeating a 5-token shingle in live thinking must trip `accept_thinking_step_with_watch_1755`.
    let pattern = [101u32, 102, 103, 104, 105];
    let mut tripped_at = None;
    for step in 0..200 {
        let tok = pattern[step % pattern.len()];
        let (_take, close_now) = pipe_on.accept_thinking_step_with_watch_1755(tok, b" word");
        if close_now {
            tripped_at = Some(step);
            break;
        }
    }
    assert!(
        tripped_at.is_some(),
        "enabled ReasoningNgramWatch1739 must trip on repeated 5-shingle loop"
    );
    assert!(pipe_on.forbid_thinking);

    // Disabled by default: identical repeated loop must NOT prematurely trip.
    let mut pipe_off = ServingTurnPipeline::with_optional_controls(
        QwenDialect::new(true, 248_068, 248_069),
        None,
        None,
        false,
        512,
        Some(Arc::clone(&cancel)),
    )
    .with_reasoning_loop_watch(false);
    for step in 0..200 {
        let tok = pattern[step % pattern.len()];
        let (_take, close_now) = pipe_off.accept_thinking_step_with_watch_1755(tok, b" word");
        assert!(!close_now, "disabled watch must not trip at step {step}");
    }

    // Inside fenced code block, watch remains exempt and does NOT falsely trip.
    let mut pipe_code = ServingTurnPipeline::with_optional_controls(
        QwenDialect::new(true, 248_068, 248_069),
        None,
        None,
        false,
        512,
        Some(cancel),
    )
    .with_reasoning_loop_watch(true);
    let _ = pipe_code.accept_thinking_step_with_watch_1755(999, b"```rust\n");
    for step in 0..200 {
        let tok = pattern[step % pattern.len()];
        let (_take, close_now) = pipe_code.accept_thinking_step_with_watch_1755(tok, b" x=1;");
        assert!(
            !close_now,
            "code fence must exempt reasoning watch at step {step}"
        );
    }
}
