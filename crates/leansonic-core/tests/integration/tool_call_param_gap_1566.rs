//! Issue `#1566` (basalt#4956 / #4958 clean-room audit): Real Red->Green tests for
//! fail-closed ATEM & Qwen4 XML parameter-gap validation against literal closing tags
//! (`</atem:parameter>` / `</parameter>`) and stray post-parameter text.

use leansonic_core::serving::channel_dialects::{
    parse_atem_block_tool_calls, MgChannelDecoder, MG_TOK_EOM, MG_TOK_EOT, MG_TOK_MESSAGE,
    MG_TOK_START,
};
use leansonic_core::serving::{parse_qwen4_xml_tool_calls, OpenAiToolDef, StreamDelta};

fn sample_tools() -> Vec<OpenAiToolDef> {
    vec![
        OpenAiToolDef {
            name: "write_file".to_string(),
            description: "Write text content to a file".to_string(),
            parameters_json:
                r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}"#
                    .to_string(),
        },
        OpenAiToolDef {
            name: "get_weather".to_string(),
            description: "Get city weather".to_string(),
            parameters_json:
                r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#
                    .to_string(),
        },
    ]
}

#[test]
fn red_green_1566_atem_literal_close_tag_and_stray_text_rejected_while_valid_prefix_preserved() {
    let tools = sample_tools();

    // 1. Clean multi-parameter ATEM call with arbitrary ASCII whitespace gaps MUST still pass.
    let clean = "<atem:call>\n  <atem:invoke name=\"write_file\">\n\t<atem:parameter name=\"path\">a.txt</atem:parameter>\r\n  <atem:parameter name=\"content\">hello world</atem:parameter>\n  </atem:invoke>\n</atem:call>";
    let ok_calls = parse_atem_block_tool_calls(clean, &tools, true, None);
    assert_eq!(ok_calls.len(), 1);
    assert!(ok_calls[0].contains("\"path\":\"a.txt\""));
    assert!(ok_calls[0].contains("\"content\":\"hello world\""));

    // 2. Literal `</atem:parameter>` inside string value leaves trailing non-WS text before `</atem:invoke>`.
    //    Before `#1566`, this silently truncated `content` and emitted `tool_calls`!
    let literal_close = "<atem:call><atem:invoke name=\"write_file\"><atem:parameter name=\"path\">doc.md</atem:parameter><atem:parameter name=\"content\">Use </atem:parameter> in this format.\nSecond line.\n</atem:parameter></atem:invoke></atem:call>";
    assert!(
        parse_atem_block_tool_calls(literal_close, &tools, true, None).is_empty(),
        "#1566: literal </atem:parameter> with trailing text must fail closed"
    );

    // 3. Stray non-WS text before first parameter or between consecutive parameters MUST fail closed.
    let pre_stray = "<atem:call><atem:invoke name=\"write_file\">oops<atem:parameter name=\"path\">a.txt</atem:parameter></atem:invoke></atem:call>";
    assert!(parse_atem_block_tool_calls(pre_stray, &tools, true, None).is_empty());

    let inter_stray = "<atem:call><atem:invoke name=\"write_file\"><atem:parameter name=\"path\">a.txt</atem:parameter>STRAY<atem:parameter name=\"content\">hi</atem:parameter></atem:invoke></atem:call>";
    assert!(parse_atem_block_tool_calls(inter_stray, &tools, true, None).is_empty());

    // 4. First valid invoke MUST be preserved when a second invoke in the same block is malformed.
    let prefix_plus_bad = concat!(
        "<atem:call>",
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke>",
        "<atem:invoke name=\"write_file\"><atem:parameter name=\"path\">doc.md</atem:parameter>",
        "<atem:parameter name=\"content\">Use </atem:parameter> trailing.</atem:parameter></atem:invoke>",
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke>",
        "</atem:call>"
    );
    let kept = parse_atem_block_tool_calls(prefix_plus_bad, &tools, true, None);
    assert_eq!(
        kept.len(),
        1,
        "valid prefix call must be kept and parsing must stop at first malformed invoke"
    );
    assert!(kept[0].contains("\"city\":\"Tokyo\""));
}

#[test]
fn red_green_1566_qwen4_xml_literal_close_tag_and_stray_text_rejected() {
    // 1. Clean Qwen4 XML tool call + parameterless call MUST still pass.
    let clean = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>";
    let ok = parse_qwen4_xml_tool_calls(clean);
    assert_eq!(ok.len(), 1);
    assert_eq!(ok[0].name, "write_file");
    assert_eq!(ok[0].raw_params.len(), 2);

    let no_params = "<tool_call><function=ping></function></tool_call>";
    let ok_empty = parse_qwen4_xml_tool_calls(no_params);
    assert_eq!(ok_empty.len(), 1);
    assert_eq!(ok_empty[0].canonical_args, "{}");

    // 2. Literal `</parameter>` inside content leaves trailing text -> MUST fail closed!
    let literal_close = "<tool_call><function=write_file><parameter=path>doc.md</parameter><parameter=content>Use </parameter> in this format.\nLine 2\n</parameter></function></tool_call>";
    assert!(
        parse_qwen4_xml_tool_calls(literal_close).is_empty(),
        "#1566: Qwen4 XML literal </parameter> with trailing text must fail closed"
    );

    // 3. Inter-parameter stray text MUST fail closed, while a prior clean `<tool_call>` survives.
    let two_calls = concat!(
        "<tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></tool_call>",
        "<tool_call><function=write_file><parameter=path>a</parameter>STRAY<parameter=content>b</parameter></function></tool_call>"
    );
    let parsed = parse_qwen4_xml_tool_calls(two_calls);
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].name, "get_weather");
}

#[test]
fn red_green_1566_mg_channel_decoder_streaming_chunk_invariance_on_malformed_atem() {
    let tools = sample_tools();
    let payload = "<atem:function_calls><atem:invoke name=\"write_file\"><atem:parameter name=\"path\">x.rs</atem:parameter><atem:parameter name=\"content\">close </atem:parameter> stray tail</atem:parameter></atem:invoke></atem:function_calls>";

    let run_chunks = |step: usize| {
        let mut dec = MgChannelDecoder::with_tools(&tools, None);
        let mut streamed_vis = String::new();
        for &(id, bytes) in &[
            (MG_TOK_START, b"" as &[u8]),
            (42u32, b"assistant to=write_file"),
            (MG_TOK_MESSAGE, b""),
        ] {
            dec.push_token_bytes(id, bytes, |ev| {
                if let StreamDelta::Visible(s) = ev {
                    streamed_vis.push_str(s);
                }
            });
        }
        let bytes = payload.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let end = (i + step).min(bytes.len());
            dec.push_token_bytes(42u32, &bytes[i..end], |ev| {
                if let StreamDelta::Visible(s) = ev {
                    streamed_vis.push_str(s);
                }
            });
            i = end;
        }
        for et in [MG_TOK_EOM, MG_TOK_EOT] {
            dec.push_token_bytes(et, b"", |ev| {
                if let StreamDelta::Visible(s) = ev {
                    streamed_vis.push_str(s);
                }
            });
        }
        dec.finish(|ev| {
            if let StreamDelta::Visible(s) = ev {
                streamed_vis.push_str(s);
            }
        });
        assert_eq!(dec.visible, streamed_vis);
        (dec.tool_calls_json, dec.visible)
    };

    let whole = run_chunks(payload.len());
    assert!(
        whole.0.is_empty(),
        "malformed ATEM payload must not emit truncated tool_calls"
    );
    for step in [1usize, 3, 7] {
        assert_eq!(
            run_chunks(step),
            whole,
            "streaming chunk size {step} must match whole-payload output"
        );
    }
}
