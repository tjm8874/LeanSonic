//! Issue `#1583` — Live Incremental SSE `delta.tool_calls` Streaming Red→Green & Differential Tests.
//!
//! Covers:
//! 1. 8 KiB `write` ATEM tool call (both inline `<atem:function_calls>` and `to=write<|message|>`)
//!    streams `>= 50` incremental `ToolCallArgs` events mid-call with byte-exact parity against
//!    `parse_atem_block_tool_calls` (`stream: true == stream: false`).
//! 2. Mid-call `max_tokens` truncation streams partial argument deltas yet NEVER yields a completed
//!    valid tool call or `finish_reason: "tool_calls"` (`#1389`/`#1566` fail-closed preservation).
//! 3. Undeclared tools (`#1483`) and markdown code fences (`#1310`) emit zero `ToolCallStart` or
//!    `ToolCallArgs` deltas.
//! 4. `JsonLiveToolStreamer` direct mode (`NemoChonk`) & envelope mode (`Inkling-2`) stream live
//!    UTF-8 deltas (including escaped quotes/newlines & multi-byte UTF-8) with byte-exact parity.
//! 5. Real loopback HTTP SSE server test verifying `>= 50` mid-call `data:` frames, zero duplicate
//!    trailing batch frames (`tool_stream_emit_trailing_batch_1583_ir`), byte-exact arguments
//!    parity vs `stream: false`, and fail-closed `"finish_reason":"length"` on mid-call truncation.

use leansonic_core::config::{parse_json, JsonVal};
use leansonic_core::generated_low_ir::{
    tool_stream_args_allowed_1583_ir, tool_stream_emit_trailing_batch_1583_ir,
    tool_stream_finish_is_tool_calls_1583_ir, tool_stream_start_allowed_1583_ir,
};
use leansonic_core::generated_spec::{MG_TOK_EOM_SSOT, MG_TOK_MESSAGE_SSOT, MG_TOK_START_SSOT};
use leansonic_core::serving::channel_dialects::MgChannelDecoder;
use leansonic_core::serving::{
    serve_openai_http_with_listener_backend_and_admission, AdmissionPolicy, FinishReason,
    GenerationOutput, GenerationRequest, JsonLiveToolStreamer, OpenAiToolDef, OpenAiUsage,
    SaltAdmissionController, ServingBackend, StreamDelta,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn write_tool_def() -> OpenAiToolDef {
    OpenAiToolDef {
        name: "write".to_string(),
        description: "Write a file to disk".to_string(),
        parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"}},"required":["path","content"]}"#.to_string(),
    }
}

fn make_8kib_payload() -> String {
    let mut s = String::with_capacity(8400);
    for i in 0..180 {
        s.push_str(&format!(
            "pub fn item_{i:03}() -> &'static str {{ \"hello \\\"world\\\" line {i}\\n\" }}\n"
        ));
    }
    assert!(s.len() >= 8192);
    s
}

fn extract_arguments_from_tool_call_json(tc: &str) -> String {
    let JsonVal::Object(obj) = parse_json(tc).expect("valid tool_call json") else {
        panic!("expected object");
    };
    let (_, args) = obj
        .into_iter()
        .find(|(k, _)| k == "arguments")
        .expect("arguments key");
    match args {
        JsonVal::Object(_) => {
            // Re-extract raw substring from `"arguments":` to closing `}`
            let idx = tc.find("\"arguments\":").expect("arguments field");
            tc[idx + "\"arguments\":".len()..tc.len() - 1].to_string()
        }
        JsonVal::Str(s) => s,
        other => panic!("unexpected arguments value: {other:?}"),
    }
}

#[test]
fn lean_ir_1583_protocol_gates_match_formal_invariants() {
    assert!(tool_stream_start_allowed_1583_ir(0, 0));
    assert!(!tool_stream_start_allowed_1583_ir(0, 1));
    assert!(!tool_stream_start_allowed_1583_ir(1, 0));
    assert!(!tool_stream_args_allowed_1583_ir(0, 0));
    assert!(tool_stream_args_allowed_1583_ir(0, 1));
    assert!(!tool_stream_args_allowed_1583_ir(1, 1));
    assert!(!tool_stream_emit_trailing_batch_1583_ir(1, 1));
    assert!(tool_stream_emit_trailing_batch_1583_ir(0, 1));
    assert!(!tool_stream_emit_trailing_batch_1583_ir(0, 0));
    assert!(!tool_stream_finish_is_tool_calls_1583_ir(0));
    assert!(tool_stream_finish_is_tool_calls_1583_ir(1));
}

#[test]
fn mg_atem_8kib_write_streams_incrementally_and_matches_non_stream_byte_exact() {
    let tools = vec![write_tool_def()];
    let content = make_8kib_payload();
    let inline_atem = format!(
        "<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"path\">src/big.rs</atem:parameter><atem:parameter name=\"line\">42</atem:parameter><atem:parameter name=\"content\">{content}</atem:parameter></atem:invoke></atem:function_calls>"
    );

    let mut dec = MgChannelDecoder::with_tools(&tools, None);
    let mut starts: Vec<(usize, String)> = Vec::new();
    let mut arg_chunks: Vec<(usize, String)> = Vec::new();

    // Header: assistant to=user<|message|>
    dec.push_token_bytes(100, b"assistant to=user", |_| {});
    dec.push_token_bytes(MG_TOK_MESSAGE_SSOT, b"", |_| {});

    // Feed ATEM in 3-byte token-like slices
    let bytes = inline_atem.as_bytes();
    let mut off = 0usize;
    while off < bytes.len() {
        let end = (off + 3).min(bytes.len());
        dec.push_token_bytes(200, &bytes[off..end], |ev| match ev {
            StreamDelta::ToolCallStart { index, name } => {
                assert!(arg_chunks.is_empty(), "ToolCallStart must precede all args");
                starts.push((index, name.to_string()));
            }
            StreamDelta::ToolCallArgs {
                index,
                arguments_delta,
            } => {
                assert!(!starts.is_empty(), "ToolCallArgs must follow ToolCallStart");
                arg_chunks.push((index, arguments_delta.to_string()));
            }
            _ => {}
        });
        off = end;
    }
    dec.finish_with_stop(true, |ev| match ev {
        StreamDelta::ToolCallStart { index, name } => starts.push((index, name.to_string())),
        StreamDelta::ToolCallArgs {
            index,
            arguments_delta,
        } => arg_chunks.push((index, arguments_delta.to_string())),
        _ => {}
    });

    assert_eq!(starts, vec![(0, "write".to_string())]);
    assert!(
        arg_chunks.len() >= 50,
        "expected >= 50 live incremental arg chunks for 8 KiB write, got {}",
        arg_chunks.len()
    );
    assert!(arg_chunks.iter().all(|(idx, _)| *idx == 0));
    let streamed_args: String = arg_chunks.into_iter().map(|(_, s)| s).collect();
    assert_eq!(dec.tool_calls_json.len(), 1);
    let non_stream_args = extract_arguments_from_tool_call_json(&dec.tool_calls_json[0]);
    assert_eq!(
        streamed_args, non_stream_args,
        "stream: true concatenated arguments must match stream: false byte-for-byte"
    );

    // Also test `to=write<|message|>` omitted-invoke channel route (`#1545`)
    let mut dec_ch = MgChannelDecoder::with_tools(&tools, None);
    let mut ch_starts = Vec::new();
    let mut ch_args = Vec::new();
    dec_ch.push_token_bytes(100, b"assistant to=write", |_| {});
    dec_ch.push_token_bytes(MG_TOK_MESSAGE_SSOT, b"", |_| {});
    let ch_body = format!(
        "<atem:parameter name=\"path\">src/ch.rs</atem:parameter><atem:parameter name=\"content\">{content}</atem:parameter></atem:invoke>"
    );
    for chunk in ch_body.as_bytes().chunks(5) {
        dec_ch.push_token_bytes(201, chunk, |ev| match ev {
            StreamDelta::ToolCallStart { index, name } => ch_starts.push((index, name.to_string())),
            StreamDelta::ToolCallArgs {
                index,
                arguments_delta,
            } => ch_args.push((index, arguments_delta.to_string())),
            _ => {}
        });
    }
    dec_ch.push_token_bytes(MG_TOK_EOM_SSOT, b"", |ev| match ev {
        StreamDelta::ToolCallStart { index, name } => ch_starts.push((index, name.to_string())),
        StreamDelta::ToolCallArgs {
            index,
            arguments_delta,
        } => ch_args.push((index, arguments_delta.to_string())),
        _ => {}
    });
    assert_eq!(ch_starts, vec![(0, "write".to_string())]);
    assert!(ch_args.len() >= 50);
    let ch_streamed: String = ch_args.into_iter().map(|(_, s)| s).collect();
    assert_eq!(dec_ch.tool_calls_json.len(), 1);
    assert_eq!(
        ch_streamed,
        extract_arguments_from_tool_call_json(&dec_ch.tool_calls_json[0])
    );
}

#[test]
fn mg_atem_truncated_max_tokens_never_finishes_tool_calls() {
    let tools = vec![write_tool_def()];
    let content = make_8kib_payload();
    let truncated = format!(
        "<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"path\">src/cut.rs</atem:parameter><atem:parameter name=\"content\">{}",
        &content[..4096]
    );
    let mut dec = MgChannelDecoder::with_tools(&tools, None);
    let mut arg_chunks = 0usize;
    dec.push_token_bytes(100, b"assistant to=user", |_| {});
    dec.push_token_bytes(MG_TOK_MESSAGE_SSOT, b"", |_| {});
    for chunk in truncated.as_bytes().chunks(4) {
        dec.push_token_bytes(200, chunk, |ev| {
            if matches!(ev, StreamDelta::ToolCallArgs { .. }) {
                arg_chunks += 1;
            }
        });
    }
    // Simulate `max_tokens` hit mid-call (`hit_stop = false`)
    dec.finish_with_stop(false, |_| {});
    assert!(
        arg_chunks >= 50,
        "partial args should still have streamed live"
    );
    assert!(
        dec.tool_calls_json.is_empty(),
        "truncated unclosed tool call must NOT populate tool_calls_json"
    );
    assert!(!tool_stream_finish_is_tool_calls_1583_ir(
        dec.tool_calls_json.len() as u64
    ));
}

#[test]
fn mg_atem_undeclared_tool_and_code_fence_never_emit_tool_deltas() {
    let tools = vec![write_tool_def()];
    let mut dec = MgChannelDecoder::with_tools(&tools, None);
    let mut tool_events = 0usize;
    dec.push_token_bytes(100, b"assistant to=user", |_| {});
    dec.push_token_bytes(MG_TOK_MESSAGE_SSOT, b"", |_| {});
    let payload = "```xml\n<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"path\">x</atem:parameter></atem:invoke></atem:function_calls>\n```\n<atem:function_calls><atem:invoke name=\"undeclared_rm\"><atem:parameter name=\"path\">/</atem:parameter></atem:invoke></atem:function_calls>";
    for chunk in payload.as_bytes().chunks(3) {
        dec.push_token_bytes(200, chunk, |ev| {
            if matches!(
                ev,
                StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. }
            ) {
                tool_events += 1;
            }
        });
    }
    dec.finish_with_stop(true, |ev| {
        if matches!(
            ev,
            StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. }
        ) {
            tool_events += 1;
        }
    });
    assert_eq!(tool_events, 0);
    assert!(dec.tool_calls_json.is_empty());
}

#[test]
fn json_live_streamer_direct_and_envelope_byte_exact() {
    let tools = vec![write_tool_def()];
    let content = make_8kib_payload();
    let expected_args = format!(
        "{{\"path\":\"日本語.rs\",\"content\":\"{}\"}}",
        leansonic_core::serving::json_escape(&content)
    );

    // Direct mode (NemoChonk `[TOOL_CALLS]write[ARGS]{...}`)
    let mut direct = JsonLiveToolStreamer::new();
    let mut d_starts = Vec::new();
    let mut d_args = Vec::new();
    direct.open_call("write", &mut |ev| {
        if let StreamDelta::ToolCallStart { index, name } = ev {
            d_starts.push((index, name.to_string()));
        }
    });
    for chunk in expected_args.as_bytes().chunks(7) {
        direct.push_args_bytes(chunk, &mut |ev| {
            if let StreamDelta::ToolCallArgs {
                index,
                arguments_delta,
            } = ev
            {
                d_args.push((index, arguments_delta.to_string()));
            }
        });
    }
    direct.close_call(&mut |ev| {
        if let StreamDelta::ToolCallArgs {
            index,
            arguments_delta,
        } = ev
        {
            d_args.push((index, arguments_delta.to_string()));
        }
    });
    assert_eq!(d_starts, vec![(0, "write".to_string())]);
    assert!(d_args.len() >= 50);
    let d_concat: String = d_args.into_iter().map(|(_, s)| s).collect();
    assert_eq!(d_concat, expected_args);

    // Envelope mode (Inkling-2 `{"name":"write","arguments":{...}}`)
    let envelope = format!("{{\"name\":\"write\",\"arguments\":{expected_args}}}");
    let mut env = JsonLiveToolStreamer::new();
    let mut e_starts = Vec::new();
    let mut e_args = Vec::new();
    env.begin_envelope(&mut |_| {});
    for chunk in envelope.as_bytes().chunks(7) {
        env.push_envelope_bytes(chunk, &tools, true, &mut |ev| match ev {
            StreamDelta::ToolCallStart { index, name } => e_starts.push((index, name.to_string())),
            StreamDelta::ToolCallArgs {
                index,
                arguments_delta,
            } => e_args.push((index, arguments_delta.to_string())),
            _ => {}
        });
    }
    env.finish_envelope(&mut |_| {});
    assert_eq!(e_starts, vec![(0, "write".to_string())]);
    assert!(e_args.len() >= 50);
    let e_concat: String = e_args.into_iter().map(|(_, s)| s).collect();
    assert_eq!(e_concat, expected_args);

    // Undeclared tool in envelope mode must be rejected fail-closed
    let mut bad_env = JsonLiveToolStreamer::new();
    let mut bad_events = 0usize;
    bad_env.begin_envelope(&mut |_| {});
    bad_env.push_envelope_bytes(
        br#"{"name":"evil","arguments":{"x":1}}"#,
        &tools,
        true,
        &mut |ev| {
            if matches!(
                ev,
                StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. }
            ) {
                bad_events += 1;
            }
        },
    );
    assert_eq!(bad_events, 0);
}

struct MockAtemStreamingBackend {
    truncate_mid_call: bool,
    payload: String,
}

impl ServingBackend for MockAtemStreamingBackend {
    fn model_ids(&self) -> Vec<String> {
        vec!["muse-glimmer-1.5".to_string()]
    }

    fn backend_label(&self) -> String {
        "mock-atem-1583".to_string()
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(
            req,
            slot_id,
            Arc::new(AtomicBool::new(false)),
            &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    on_token(s);
                }
            },
        )
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        _cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let mut dec = MgChannelDecoder::with_tools(&req.tools, req.tool_choice.as_ref());
        dec.push_token_bytes(MG_TOK_START_SSOT, b"", &mut *on_event);
        dec.push_token_bytes(100, b"assistant to=user", &mut *on_event);
        dec.push_token_bytes(MG_TOK_MESSAGE_SSOT, b"", &mut *on_event);

        let atem = if self.truncate_mid_call {
            format!(
                "<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"path\">cut.rs</atem:parameter><atem:parameter name=\"content\">{}",
                &self.payload[..4096]
            )
        } else {
            format!(
                "<atem:function_calls><atem:invoke name=\"write\"><atem:parameter name=\"path\">ok.rs</atem:parameter><atem:parameter name=\"content\">{}</atem:parameter></atem:invoke></atem:function_calls>",
                self.payload
            )
        };
        for chunk in atem.as_bytes().chunks(8) {
            dec.push_token_bytes(200, chunk, &mut *on_event);
        }
        let hit_stop = !self.truncate_mid_call;
        dec.finish_with_stop(hit_stop, &mut *on_event);
        let finish_reason = if !dec.tool_calls_json.is_empty() {
            FinishReason::ToolCalls
        } else if hit_stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(GenerationOutput {
            model: "muse-glimmer-1.5".to_string(),
            text: dec.visible,
            reasoning_content: dec.reasoning,
            tool_calls_json: dec.tool_calls_json,
            token_ids: vec![1; 64],
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason,
            usage: OpenAiUsage::new(16, 64),
            elapsed_ms: 1.0,
        })
    }
}

fn post_http(addr: std::net::SocketAddr, body: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect loopback");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("timeout");
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).expect("write request");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).expect("read response");
    resp
}

#[test]
fn http_sse_loopback_incremental_tool_calls_zero_double_emit_and_parity() {
    let payload = make_8kib_payload();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let shutdown = Arc::new(AtomicBool::new(false));
    let backend: Arc<dyn ServingBackend> = Arc::new(MockAtemStreamingBackend {
        truncate_mid_call: false,
        payload: payload.clone(),
    });
    let salt = Arc::new(SaltAdmissionController::new(
        AdmissionPolicy::default(),
        4096,
    ));
    let sd = Arc::clone(&shutdown);
    let srv = thread::spawn(move || {
        let _ = serve_openai_http_with_listener_backend_and_admission(
            listener,
            "muse-glimmer-1.5".to_string(),
            backend,
            salt,
            sd,
        );
    });

    let tools_json = r#"[{"type":"function","function":{"name":"write","description":"Write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]"#;
    let body_stream = format!(
        r#"{{"model":"muse-glimmer-1.5","stream":true,"messages":[{{"role":"user","content":"write file"}}],"tools":{tools_json}}}"#
    );
    let body_batch = format!(
        r#"{{"model":"muse-glimmer-1.5","stream":false,"messages":[{{"role":"user","content":"write file"}}],"tools":{tools_json}}}"#
    );

    let sse_resp = post_http(addr, &body_stream);
    let batch_resp = post_http(addr, &body_batch);
    shutdown.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(addr);
    let _ = srv.join();

    // Parse SSE data frames
    let mut start_frames = 0usize;
    let mut arg_frames = 0usize;
    let mut streamed_args = String::new();
    let mut saw_finish_tool_calls = false;
    for line in sse_resp.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let JsonVal::Object(root) = parse_json(data).expect("valid sse json") else {
            continue;
        };
        let Some((_, JsonVal::Array(choices))) = root.into_iter().find(|(k, _)| k == "choices")
        else {
            continue;
        };
        let Some(JsonVal::Object(c0)) = choices.into_iter().next() else {
            continue;
        };
        if let Some((_, JsonVal::Str(fr))) = c0.iter().find(|(k, _)| k == "finish_reason") {
            if fr == "tool_calls" {
                saw_finish_tool_calls = true;
            }
        }
        if let Some((_, JsonVal::Object(delta))) = c0.into_iter().find(|(k, _)| k == "delta") {
            if let Some((_, JsonVal::Array(tcs))) =
                delta.into_iter().find(|(k, _)| k == "tool_calls")
            {
                for tc in tcs {
                    let JsonVal::Object(tco) = tc else { continue };
                    let has_name = tco.iter().any(|(k, _)| k == "id");
                    if let Some((_, JsonVal::Object(func))) =
                        tco.into_iter().find(|(k, _)| k == "function")
                    {
                        if has_name {
                            start_frames += 1;
                            if let Some((_, JsonVal::Str(a))) =
                                func.iter().find(|(k, _)| k == "arguments")
                            {
                                assert!(a.is_empty(), "start frame must have empty arguments");
                            }
                        } else if let Some((_, JsonVal::Str(a))) =
                            func.into_iter().find(|(k, _)| k == "arguments")
                        {
                            arg_frames += 1;
                            streamed_args.push_str(&a);
                        }
                    }
                }
            }
        }
    }

    assert_eq!(
        start_frames, 1,
        "must emit ToolCallStart once with zero duplicate trailing batch"
    );
    assert!(
        arg_frames >= 50,
        "expected >= 50 live SSE data frames mid-call, got {arg_frames}"
    );
    assert!(saw_finish_tool_calls);

    // Extract `stream: false` arguments and verify byte-exact equality
    let batch_body = batch_resp.split("\r\n\r\n").nth(1).expect("http body");
    let JsonVal::Object(broot) = parse_json(batch_body).expect("batch json") else {
        panic!("expected json object");
    };
    let (_, JsonVal::Array(bchoices)) = broot
        .into_iter()
        .find(|(k, _)| k == "choices")
        .expect("choices")
    else {
        panic!("choices array");
    };
    let JsonVal::Object(bc0) = bchoices.into_iter().next().expect("choice 0") else {
        panic!("choice 0 object");
    };
    let (_, JsonVal::Object(bmsg)) = bc0
        .into_iter()
        .find(|(k, _)| k == "message")
        .expect("message")
    else {
        panic!("message object");
    };
    let (_, JsonVal::Array(btcs)) = bmsg
        .into_iter()
        .find(|(k, _)| k == "tool_calls")
        .expect("tool_calls")
    else {
        panic!("tool_calls array");
    };
    let JsonVal::Object(btc0) = btcs.into_iter().next().expect("tc 0") else {
        panic!("tc 0 obj");
    };
    let (_, JsonVal::Object(bfunc)) = btc0
        .into_iter()
        .find(|(k, _)| k == "function")
        .expect("function")
    else {
        panic!("function obj");
    };
    let (_, JsonVal::Str(batch_args)) = bfunc
        .into_iter()
        .find(|(k, _)| k == "arguments")
        .expect("arguments")
    else {
        panic!("arguments str");
    };
    assert_eq!(
        streamed_args, batch_args,
        "loopback HTTP SSE concatenated arguments must equal stream:false byte-for-byte"
    );

    // Now verify truncated `max_tokens` mid-call streams partial deltas yet ends with `finish_reason: "length"`
    let listener2 = TcpListener::bind("127.0.0.1:0").expect("bind loopback 2");
    let addr2 = listener2.local_addr().expect("local addr 2");
    let shutdown2 = Arc::new(AtomicBool::new(false));
    let backend2: Arc<dyn ServingBackend> = Arc::new(MockAtemStreamingBackend {
        truncate_mid_call: true,
        payload,
    });
    let salt2 = Arc::new(SaltAdmissionController::new(
        AdmissionPolicy::default(),
        4096,
    ));
    let sd2 = Arc::clone(&shutdown2);
    let srv2 = thread::spawn(move || {
        let _ = serve_openai_http_with_listener_backend_and_admission(
            listener2,
            "muse-glimmer-1.5".to_string(),
            backend2,
            salt2,
            sd2,
        );
    });
    let trunc_body = format!(
        r#"{{"model":"muse-glimmer-1.5","stream":true,"max_tokens":64,"messages":[{{"role":"user","content":"write file"}}],"tools":{tools_json}}}"#
    );
    let trunc_resp = post_http(addr2, &trunc_body);
    shutdown2.store(true, Ordering::Relaxed);
    let _ = TcpStream::connect(addr2);
    let _ = srv2.join();

    assert!(
        trunc_resp.contains("\"finish_reason\":\"length\""),
        "truncated call must finish with length, got: {trunc_resp}"
    );
    assert!(
        !trunc_resp.contains("\"finish_reason\":\"tool_calls\""),
        "truncated call must NEVER finish with tool_calls"
    );
}

// ============================================================================
// Issue #1604 — Gate 3/5 Real Red->Green Parity Tests (Inkling JSON Envelope
//               Nested `name`, Array Multi-Call, `parameters` Alias & Chunking)
// ============================================================================

struct MockInklingEnvelopeBackend {
    blocks: Vec<String>,
    chunk_size: usize,
}

impl ServingBackend for MockInklingEnvelopeBackend {
    fn model_ids(&self) -> Vec<String> {
        vec!["inkling-2-mini".to_string()]
    }

    fn backend_label(&self) -> String {
        "mock-inkling-envelope-1604".to_string()
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        slot_id: usize,
        on_token: &mut dyn FnMut(&str),
    ) -> Result<GenerationOutput, String> {
        self.generate_stream_cancellable(
            req,
            slot_id,
            Arc::new(AtomicBool::new(false)),
            &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    on_token(s);
                }
            },
        )
    }

    fn generate_stream_cancellable(
        &self,
        req: &GenerationRequest,
        _slot_id: usize,
        _cancel: Arc<AtomicBool>,
        on_event: &mut dyn FnMut(StreamDelta<'_>),
    ) -> Result<GenerationOutput, String> {
        let tools_active = !req.tools.is_empty();
        let mut streamer = JsonLiveToolStreamer::new();
        for blk in &self.blocks {
            streamer.begin_envelope(&mut *on_event);
            for chunk in blk.as_bytes().chunks(self.chunk_size.max(1)) {
                streamer.push_envelope_bytes(chunk, &req.tools, tools_active, &mut *on_event);
            }
        }
        streamer.finish_envelope(&mut *on_event);
        let tool_calls_json: Vec<String> = if tools_active {
            leansonic_core::serving::parse_inkling_json_tool_calls_filtered(
                &self.blocks,
                &req.tools,
            )
            .into_iter()
            .map(|c| {
                format!(
                    r#"{{"name":"{}","arguments":{}}}"#,
                    c.name, c.arguments_json
                )
            })
            .collect()
        } else {
            Vec::new()
        };
        let finish_reason = if !tool_calls_json.is_empty() {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        };
        Ok(GenerationOutput {
            model: "inkling-2-mini".to_string(),
            text: String::new(),
            reasoning_content: String::new(),
            tool_calls_json,
            token_ids: vec![1; 24],
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason,
            usage: OpenAiUsage::new(12, 24),
            elapsed_ms: 1.0,
        })
    }
}

fn parse_sse_tool_calls(sse_resp: &str) -> (Vec<(String, String)>, bool, usize) {
    let mut by_idx: std::collections::BTreeMap<usize, (String, String)> =
        std::collections::BTreeMap::new();
    let mut saw_tool_calls_finish = false;
    let mut args_frame_count = 0usize;
    let mut seen_start_indices = std::collections::BTreeSet::new();

    for line in sse_resp.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let JsonVal::Object(root) = parse_json(data).expect("valid SSE json") else {
            continue;
        };
        let Some((_, JsonVal::Array(choices))) = root.into_iter().find(|(k, _)| k == "choices")
        else {
            continue;
        };
        let Some(JsonVal::Object(c0)) = choices.into_iter().next() else {
            continue;
        };
        if let Some((_, JsonVal::Str(fr))) = c0.iter().find(|(k, _)| k == "finish_reason") {
            if fr == "tool_calls" {
                saw_tool_calls_finish = true;
            }
        }
        if let Some((_, JsonVal::Object(delta))) = c0.into_iter().find(|(k, _)| k == "delta") {
            if let Some((_, JsonVal::Array(tcs))) =
                delta.into_iter().find(|(k, _)| k == "tool_calls")
            {
                for tc in tcs {
                    let JsonVal::Object(tco) = tc else { continue };
                    let idx = tco
                        .iter()
                        .find_map(|(k, v)| match (k.as_str(), v) {
                            ("index", JsonVal::Int(n)) => Some(*n as usize),
                            _ => None,
                        })
                        .expect("tool_call index");
                    let has_id = tco.iter().any(|(k, _)| k == "id");
                    let Some((_, JsonVal::Object(func))) =
                        tco.into_iter().find(|(k, _)| k == "function")
                    else {
                        continue;
                    };
                    let entry = by_idx.entry(idx).or_default();
                    if has_id {
                        assert!(
                            seen_start_indices.insert(idx),
                            "duplicate start frame for tool_call index {idx}"
                        );
                        if let Some((_, JsonVal::Str(n))) = func.iter().find(|(k, _)| k == "name") {
                            entry.0 = n.clone();
                        }
                    }
                    if let Some((_, JsonVal::Str(a))) = func.iter().find(|(k, _)| k == "arguments")
                    {
                        if !a.is_empty() {
                            args_frame_count += 1;
                            entry.1.push_str(a);
                        }
                    }
                }
            }
        }
    }
    let out = by_idx.into_values().collect();
    (out, saw_tool_calls_finish, args_frame_count)
}

fn parse_batch_tool_calls(batch_resp: &str) -> (Vec<(String, String)>, bool) {
    let body = batch_resp
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or(batch_resp);
    let JsonVal::Object(root) = parse_json(body).expect("valid batch json") else {
        panic!("batch root");
    };
    let Some((_, JsonVal::Array(choices))) = root.into_iter().find(|(k, _)| k == "choices") else {
        panic!("batch choices");
    };
    let Some(JsonVal::Object(c0)) = choices.into_iter().next() else {
        panic!("batch c0");
    };
    let finish_tc = c0
        .iter()
        .find_map(|(k, v)| match (k.as_str(), v) {
            ("finish_reason", JsonVal::Str(s)) => Some(s == "tool_calls"),
            _ => None,
        })
        .unwrap_or(false);
    let Some((_, JsonVal::Object(msg))) = c0.into_iter().find(|(k, _)| k == "message") else {
        panic!("batch message");
    };
    let mut out = Vec::new();
    if let Some((_, JsonVal::Array(tcs))) = msg.into_iter().find(|(k, _)| k == "tool_calls") {
        for tc in tcs {
            let JsonVal::Object(tco) = tc else { continue };
            let Some((_, JsonVal::Object(func))) = tco.into_iter().find(|(k, _)| k == "function")
            else {
                continue;
            };
            let name = func
                .iter()
                .find_map(|(k, v)| match (k.as_str(), v) {
                    ("name", JsonVal::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            let args = func
                .iter()
                .find_map(|(k, v)| match (k.as_str(), v) {
                    ("arguments", JsonVal::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            out.push((name, args));
        }
    }
    (out, finish_tc)
}

#[test]
fn http_sse_inkling_envelope_1604_nested_name_array_parameters_and_live_stream_parity() {
    let tools_json = r#"[{"type":"function","function":{"name":"write","description":"Write","parameters":{"type":"object"}}},{"type":"function","function":{"name":"describe","description":"Describe","parameters":{"type":"object"}}}]"#;
    let long_val = "x".repeat(2048);
    let long_case = format!(r#"{{"name":"write","arguments":{{"body":"{long_val}"}}}}"#);

    // All 4 #1604 audit inputs + long live-streaming case + mixed 2-block turn (live then array)!
    let cases: Vec<(&str, Vec<String>, bool)> = vec![
        (
            "nested_name_inside_arguments_first",
            vec![r#"{"arguments":{"name":"describe"},"name":"write"}"#.to_string()],
            false,
        ),
        (
            "array_two_calls",
            vec![
                r#"[{"name":"write","arguments":{"id":1}},{"name":"describe","arguments":{"id":2}}]"#
                    .to_string(),
            ],
            false,
        ),
        (
            "parameters_alias",
            vec![r#"{"name":"write","parameters":{"id":1}}"#.to_string()],
            true,
        ),
        (
            "standard_name_then_arguments",
            vec![r#"{"name":"write","arguments":{"id":1}}"#.to_string()],
            true,
        ),
        ("long_live_arguments", vec![long_case], true),
        (
            "mixed_live_then_array_two_blocks",
            vec![
                r#"{"name":"write","arguments":{"id":1}}"#.to_string(),
                r#"[{"name":"describe","arguments":{"id":2}},{"name":"write","arguments":{"id":3}}]"#
                    .to_string(),
            ],
            true,
        ),
    ];

    for chunk_size in [1usize, 7, 256] {
        for (label, blocks, expect_multi_chunk_if_long) in &cases {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().expect("local addr");
            let shutdown = Arc::new(AtomicBool::new(false));
            let backend: Arc<dyn ServingBackend> = Arc::new(MockInklingEnvelopeBackend {
                blocks: blocks.clone(),
                chunk_size,
            });
            let salt = Arc::new(SaltAdmissionController::new(
                AdmissionPolicy::default(),
                4096,
            ));
            let sd = Arc::clone(&shutdown);
            let srv = thread::spawn(move || {
                let _ = serve_openai_http_with_listener_backend_and_admission(
                    listener,
                    "inkling-2-mini".to_string(),
                    backend,
                    salt,
                    sd,
                );
            });

            let body_stream = format!(
                r#"{{"model":"inkling-2-mini","stream":true,"messages":[{{"role":"user","content":"go"}}],"tools":{tools_json}}}"#
            );
            let body_batch = format!(
                r#"{{"model":"inkling-2-mini","stream":false,"messages":[{{"role":"user","content":"go"}}],"tools":{tools_json}}}"#
            );
            let sse_resp = post_http(addr, &body_stream);
            let batch_resp = post_http(addr, &body_batch);
            shutdown.store(true, Ordering::Relaxed);
            let _ = TcpStream::connect(addr);
            let _ = srv.join();

            let (sse_calls, sse_ftc, args_frames) = parse_sse_tool_calls(&sse_resp);
            let (batch_calls, batch_ftc) = parse_batch_tool_calls(&batch_resp);
            assert_eq!(
                sse_ftc, batch_ftc,
                "{label} (chunk={chunk_size}): finish_reason mismatch"
            );
            assert!(
                sse_ftc,
                "{label} (chunk={chunk_size}): expected finish_reason=tool_calls"
            );
            assert_eq!(
                sse_calls, batch_calls,
                "{label} (chunk={chunk_size}): stream:true calls diverged from stream:false"
            );
            if *expect_multi_chunk_if_long && *label == "long_live_arguments" && chunk_size == 7 {
                assert!(
                    args_frames >= 20,
                    "long arguments must continue streaming incrementally (got {args_frames} frames)"
                );
            }
        }
    }
}
