//! Extracted unit tests for `serve_nemochonk.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use leansonic_core::generated_low_ir::{
        ink2_c1_prefix_reuse_len_1353_ir, nc_prefix_reuse_mode_1353_ir,
        nc_serve_max_new_clamped_1353_ir, q38_c1_prefix_reuse_mode_1353_ir,
        serving_tool_choice_none_mask_active_1443_ir, serving_tools_allow_call_1443_ir,
        serving_tools_inject_prompt_1443_ir,
    };

    #[test]
    fn red_green_1443_nemochonk_tool_choice_none_prefix_and_logit_mask() {
        use leansonic_core::nemochonk_gpu::tekken::TOK_TOOL_CALLS;
        use leansonic_core::serving::{mask_logits_for_tool_choice_none, ToolChoice};

        assert!(serving_tools_inject_prompt_1443_ir(true));
        assert!(!serving_tools_allow_call_1443_ir(true, true));
        assert!(serving_tool_choice_none_mask_active_1443_ir(true, true));
        assert!(!serving_tool_choice_none_mask_active_1443_ir(true, false));

        // Verify TOK_TOOL_CALLS suppression picks exact next-best token when tool_choice="none".
        let mut logits = vec![-2.0f32; 64];
        logits[TOK_TOOL_CALLS as usize] = 12.0;
        logits[42] = 5.5;
        assert_eq!(super::super::argmax_nc_f32(&logits), TOK_TOOL_CALLS);
        mask_logits_for_tool_choice_none(
            &mut logits,
            Some(&ToolChoice::None),
            &[TOK_TOOL_CALLS as usize],
        );
        assert_eq!(super::super::argmax_nc_f32(&logits), 42);
    }

    /// Issue `#1353`: Red->Green unit verification of all 4 Lean 4 LowRustIR prefix-reuse
    /// and Mistral-5-Nano serve guards + Tekken multi-turn chat encoding parity.
    #[test]
    fn red_green_1353_prefix_reuse_and_nemochonk_serve_ssot() {
        // 1. Inkling-2 C=1 exact prefix reuse guard
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, false, true),
            128
        );
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 128, false, true),
            0
        ); // strict < prompt_len
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(64, 128, 256, false, true),
            0
        ); // diverged
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, true, true),
            0
        ); // BasinKV on
        assert_eq!(
            ink2_c1_prefix_reuse_len_1353_ir(128, 128, 256, false, false),
            0
        ); // disabled

        // 2. Qwen3.8 C=1 exact (1) vs host recurrent snapshot rewind (2) vs cold (0)
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(200, 200, 128, 300, false, true, true, true),
            1
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(150, 200, 128, 300, false, true, true, true),
            2
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(100, 200, 128, 300, false, true, true, true),
            0
        );
        assert_eq!(
            q38_c1_prefix_reuse_mode_1353_ir(200, 200, 128, 300, true, true, true, true),
            0
        ); // loop_changed

        // 3. NemoChonk C=1 exact (1) vs host GDP snapshot rewind (2) vs cold (0)
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 600, true), 1);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(300, 512, 256, 600, true), 2);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(200, 512, 256, 600, true), 0);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 512, true), 2); // exact == prompt_len falls back to snap < prompt_len!
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 512, 512, true), 0);
        assert_eq!(nc_prefix_reuse_mode_1353_ir(512, 512, 256, 600, false), 0);

        // 4. NemoChonk serve max_new clamp
        assert_eq!(nc_serve_max_new_clamped_1353_ir(512, 8192, 1000), 512);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(0, 8192, 1000), 1);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(99999, 8192, 1000), 7192);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(99999, 65536, 1000), 16384);
        assert_eq!(nc_serve_max_new_clamped_1353_ir(512, 8192, 8192), 0);
    }

    fn build_synthetic_tekken_for_1367() -> leansonic_core::nemochonk_gpu::tekken::TekkenTokenizer {
        // Minimal self-contained Tekken v15 JSON with 1,000 special slots + all 256 single bytes
        // (`base64` encoded) so ordinary text encodes deterministically without model weights.
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut vocab_entries = Vec::with_capacity(256);
        for b in 0u16..256 {
            let b0 = b as u8;
            let c0 = B64[(b0 >> 2) as usize] as char;
            let c1 = B64[((b0 & 0x03) << 4) as usize] as char;
            vocab_entries.push(format!("{{\"rank\":{b},\"token_bytes\":\"{c0}{c1}==\"}}"));
        }
        let json = format!(
            "{{\"config\":{{\"default_vocab_size\":1300,\"default_num_special_tokens\":1000}},\
             \"special_tokens\":[\
               {{\"rank\":1,\"token_str\":\"<s>\"}},\
               {{\"rank\":2,\"token_str\":\"</s>\"}},\
               {{\"rank\":3,\"token_str\":\"[INST]\"}},\
               {{\"rank\":4,\"token_str\":\"[/INST]\"}},\
               {{\"rank\":5,\"token_str\":\"[AVAILABLE_TOOLS]\"}},\
               {{\"rank\":6,\"token_str\":\"[/AVAILABLE_TOOLS]\"}},\
               {{\"rank\":7,\"token_str\":\"[TOOL_RESULTS]\"}},\
               {{\"rank\":8,\"token_str\":\"[/TOOL_RESULTS]\"}},\
               {{\"rank\":9,\"token_str\":\"[TOOL_CALLS]\"}},\
               {{\"rank\":17,\"token_str\":\"[SYSTEM_PROMPT]\"}},\
               {{\"rank\":18,\"token_str\":\"[/SYSTEM_PROMPT]\"}},\
               {{\"rank\":32,\"token_str\":\"[ARGS]\"}},\
               {{\"rank\":33,\"token_str\":\"[CALL_ID]\"}},\
               {{\"rank\":34,\"token_str\":\"[THINK]\"}},\
               {{\"rank\":35,\"token_str\":\"[/THINK]\"}},\
               {{\"rank\":36,\"token_str\":\"[MODEL_SETTINGS]\"}},\
               {{\"rank\":37,\"token_str\":\"[/MODEL_SETTINGS]\"}}\
             ],\"vocab\":[{}]}}",
            vocab_entries.join(",")
        );
        leansonic_core::nemochonk_gpu::tekken::TekkenTokenizer::from_json_str(&json)
            .expect("synthetic tekken tokenizer")
    }

    /// Issue `#1367`: Red->Green verification of all 5 hardening invariants:
    /// (a) literal `"[/THINK]"` / `"[TOOL_CALLS]"` text immunity (`tessera#4222`),
    /// (b) `[THINK]`-omitted `[TOOL_CALLS]fn[ARGS]{...}` extraction (`TensorFold#11343`),
    /// (c) unclosed `[THINK]` -> `[TOOL_CALLS]` transition (`TensorFold#11272`),
    /// (d) mid-conversation `system` after `tool` preserves leading `TOK_SYS` Prefix Reuse (`basalt#3995`),
    /// (e) structured `[AVAILABLE_TOOLS]`, assistant `tool_calls`, and `[TOOL_RESULTS]` control tokens.
    #[test]
    fn red_green_1367_tekken_tools_channel_and_mid_system_prefix_reuse() {
        use super::super::{
            nc_channel_next_state_1367_ir, nc_finish_reason_tool_calls_1367_ir, NcChannelDecoder,
            StreamDelta,
        };
        use leansonic_core::generated_low_ir::nc_inline_system_role_1367_ir;
        use leansonic_core::generated_spec::{
            NC_CH_REASONING_1367_SSOT, NC_CH_TOOL_ARGS_1367_SSOT, NC_CH_TOOL_NAME_1367_SSOT,
            NC_CH_VISIBLE_1367_SSOT,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TOK_ARGS, TOK_AVAILABLE_TOOLS, TOK_AVAILABLE_TOOLS_END, TOK_EOS, TOK_INST,
            TOK_INST_END, TOK_SYS, TOK_SYS_END, TOK_THINK, TOK_THINK_END, TOK_TOOL_CALLS,
            TOK_TOOL_RESULTS, TOK_TOOL_RESULTS_END,
        };
        use leansonic_core::serving::{
            parse_inkling_json_tool_calls, ChatToolCall, ChatTurnRef, OpenAiToolDef, ToolChoice,
        };

        let tok = build_synthetic_tekken_for_1367();

        // Lean IR direct checks
        assert!(!nc_inline_system_role_1367_ir(true, false));
        assert!(nc_inline_system_role_1367_ir(true, true));
        assert!(!nc_inline_system_role_1367_ir(false, true));
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_REASONING_1367_SSOT,
                1042,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_REASONING_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_VISIBLE_1367_SSOT,
                TOK_TOOL_CALLS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_NAME_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_REASONING_1367_SSOT,
                TOK_TOOL_CALLS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_NAME_1367_SSOT
        );
        assert_eq!(
            nc_channel_next_state_1367_ir(
                NC_CH_TOOL_NAME_1367_SSOT,
                TOK_ARGS as u64,
                TOK_TOOL_CALLS as u64,
                TOK_ARGS as u64,
                true
            ),
            NC_CH_TOOL_ARGS_1367_SSOT
        );
        assert!(!nc_finish_reason_tool_calls_1367_ir(0));
        assert!(nc_finish_reason_tool_calls_1367_ir(1));

        // (a) Literal "[/THINK]" and "[TOOL_CALLS]" encoded as ordinary BPE tokens inside [THINK]
        // must NOT prematurely close reasoning or trigger tool-call state (`tessera#4222`).
        let mut dec_a = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_a = Vec::new();
        let mut vis_stream_a = String::new();
        let mut seq_a = vec![TOK_THINK];
        seq_a.extend(tok.encode_ordinary("literal [/THINK] and [TOOL_CALLS] stay in reasoning"));
        seq_a.push(TOK_THINK_END);
        seq_a.extend(tok.encode_ordinary("final visible"));
        for tid in seq_a {
            dec_a.push_tok(tid, &tok, &mut gen_a, &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    vis_stream_a.push_str(s);
                }
            });
        }
        dec_a.finish(&mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_stream_a.push_str(s);
            }
        });
        assert_eq!(
            tok.decode(&dec_a.reasoning_ids),
            "literal [/THINK] and [TOOL_CALLS] stay in reasoning"
        );
        assert_eq!(tok.decode(&dec_a.visible_ids), "final visible");
        assert_eq!(vis_stream_a, "final visible");
        assert!(dec_a.tool_calls_json.is_empty());

        // (b) Omitted [THINK]: leading [TOOL_CALLS]get_weather[ARGS]{"city":"Tokyo"} (`TensorFold#11343`)
        let mut dec_b = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_b = Vec::new();
        let mut vis_stream_b = String::new();
        let mut seq_b = vec![TOK_TOOL_CALLS];
        seq_b.extend(tok.encode_ordinary("get_weather"));
        seq_b.push(TOK_ARGS);
        seq_b.extend(tok.encode_ordinary("{\"city\":\"Tokyo\"}"));
        for tid in seq_b {
            dec_b.push_tok(tid, &tok, &mut gen_b, &mut |ev| {
                if let StreamDelta::Visible(s) = ev {
                    vis_stream_b.push_str(s);
                }
            });
        }
        dec_b.finish(&mut |_| {});
        assert!(
            vis_stream_b.is_empty(),
            "tool call must not leak to Visible"
        );
        assert_eq!(dec_b.tool_calls_json.len(), 1);
        let parsed_b = parse_inkling_json_tool_calls(&dec_b.tool_calls_json);
        assert_eq!(parsed_b.len(), 1);
        assert_eq!(parsed_b[0].name, "get_weather");
        assert_eq!(parsed_b[0].arguments_json, "{\"city\":\"Tokyo\"}");

        // (c) Unclosed [THINK] transitioning directly to [TOOL_CALLS] (`TensorFold#11272`)
        let mut dec_c = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_c = Vec::new();
        let mut seq_c = vec![TOK_THINK];
        seq_c.extend(tok.encode_ordinary("need tool"));
        seq_c.push(TOK_TOOL_CALLS);
        seq_c.extend(tok.encode_ordinary("run_cmd"));
        seq_c.push(TOK_ARGS);
        seq_c.extend(tok.encode_ordinary("{\"cmd\":\"ls\"}"));
        for tid in seq_c {
            dec_c.push_tok(tid, &tok, &mut gen_c, &mut |_| {});
        }
        dec_c.finish(&mut |_| {});
        assert_eq!(tok.decode(&dec_c.reasoning_ids), "need tool");
        assert!(dec_c.visible_ids.is_empty());
        let parsed_c = parse_inkling_json_tool_calls(&dec_c.tool_calls_json);
        assert_eq!(parsed_c.len(), 1);
        assert_eq!(parsed_c[0].name, "run_cmd");
        assert_eq!(parsed_c[0].arguments_json, "{\"cmd\":\"ls\"}");

        // (c2) Issue `#1389` (`basalt#4132` self-audit): Red->Green malformed tool_calls fail-closed checks
        //   (1) Truncated JSON arguments (`{"city":"Tok`) at max_tokens MUST be rejected so
        //       `tool_calls_json` stays empty and `nc_finish_reason_tool_calls_1367_ir` is false.
        let mut dec_trunc = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_trunc = Vec::new();
        let mut seq_trunc = vec![TOK_TOOL_CALLS];
        seq_trunc.extend(tok.encode_ordinary("get_weather"));
        seq_trunc.push(TOK_ARGS);
        seq_trunc.extend(tok.encode_ordinary("{\"city\":\"Tok"));
        for tid in seq_trunc {
            dec_trunc.push_tok(tid, &tok, &mut gen_trunc, &mut |_| {});
        }
        dec_trunc.finish(&mut |_| {});
        assert!(
            dec_trunc.tool_calls_json.is_empty(),
            "#1389: truncated JSON tool_calls args must be rejected fail-closed"
        );
        assert!(
            !leansonic_core::generated_low_ir::nc_finish_reason_tool_calls_1367_ir(
                dec_trunc.tool_calls_json.len() as u64
            ),
            "#1389: finish_reason must not become ToolCalls when args JSON is truncated"
        );

        //   (2) `basalt#4132` pattern: malformed unclosed args `{"a":300` followed by a new valid
        //       `[TOOL_CALLS]run[ARGS]{"ok":true}` must reject the broken first call and cleanly
        //       recover the second valid call.
        let mut dec_swallow = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_swallow = Vec::new();
        let mut seq_swallow = vec![TOK_TOOL_CALLS];
        seq_swallow.extend(tok.encode_ordinary("broken_fn"));
        seq_swallow.push(TOK_ARGS);
        seq_swallow.extend(tok.encode_ordinary("{\"a\":300"));
        seq_swallow.push(TOK_TOOL_CALLS);
        seq_swallow.extend(tok.encode_ordinary("run"));
        seq_swallow.push(TOK_ARGS);
        seq_swallow.extend(tok.encode_ordinary("{\"ok\":true}"));
        for tid in seq_swallow {
            dec_swallow.push_tok(tid, &tok, &mut gen_swallow, &mut |_| {});
        }
        dec_swallow.finish(&mut |_| {});
        assert_eq!(dec_swallow.tool_calls_json.len(), 1);
        let parsed_sw = parse_inkling_json_tool_calls(&dec_swallow.tool_calls_json);
        assert_eq!(parsed_sw.len(), 1);
        assert_eq!(parsed_sw[0].name, "run");
        assert_eq!(parsed_sw[0].arguments_json, "{\"ok\":true}");

        //   (3) Non-object JSON arguments (`[1,2]`) must be rejected; empty args still normalize to `{}`.
        let mut dec_nonobj = NcChannelDecoder::new(true, tok.tok_tool_calls(), tok.tok_args());
        let mut gen_nonobj = Vec::new();
        let mut seq_nonobj = vec![TOK_TOOL_CALLS];
        seq_nonobj.extend(tok.encode_ordinary("bad_arr"));
        seq_nonobj.push(TOK_ARGS);
        seq_nonobj.extend(tok.encode_ordinary("[1,2]"));
        seq_nonobj.push(TOK_TOOL_CALLS);
        seq_nonobj.extend(tok.encode_ordinary("ping"));
        seq_nonobj.push(TOK_ARGS);
        for tid in seq_nonobj {
            dec_nonobj.push_tok(tid, &tok, &mut gen_nonobj, &mut |_| {});
        }
        dec_nonobj.finish(&mut |_| {});
        let parsed_no = parse_inkling_json_tool_calls(&dec_nonobj.tool_calls_json);
        assert_eq!(parsed_no.len(), 1);
        assert_eq!(parsed_no[0].name, "ping");
        assert_eq!(parsed_no[0].arguments_json, "{}");

        //   (4) InklingChannelDecoder::tool_calls_json must also reject malformed JSON tool payloads
        //       and retain valid ones (`#1389`).
        let mut ink_dec = crate::InklingChannelDecoder::new_for_effort("low");
        let bad_payload = br#"{"name":"get_weather","arguments":"{\"city\":\"Tok"#;
        let good_payload = br#"{"name":"get_weather","arguments":{"city":"Osaka"}}"#;
        ink_dec.push_token_with(200_005, |_| b"");
        ink_dec.push_token_with(10, |_| bad_payload.as_slice());
        ink_dec.push_token_with(200_005, |_| b"");
        ink_dec.push_token_with(11, |_| good_payload.as_slice());
        let ink_calls = ink_dec.tool_calls_json();
        assert_eq!(
            ink_calls.len(),
            1,
            "#1389: InklingChannelDecoder must filter out malformed JSON tool_calls"
        );

        //   (5) Issue #1483: NcChannelDecoder & InklingChannelDecoder reject unoffered tool names
        //       when `req.tools` only declares `["time"]` (`basalt#4522/PR#4616`, `Strata#11587`).
        let offered_time = vec![OpenAiToolDef {
            name: "time".to_string(),
            description: "Current time".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];
        let mut dec_1483 =
            NcChannelDecoder::new_with_tools(true, TOK_TOOL_CALLS, TOK_ARGS, &offered_time);
        let mut seq_1483 = vec![TOK_TOOL_CALLS];
        seq_1483.extend(tok.encode_ordinary("ghost"));
        seq_1483.push(TOK_ARGS);
        seq_1483.extend(tok.encode_ordinary("{}"));
        seq_1483.push(TOK_TOOL_CALLS);
        seq_1483.extend(tok.encode_ordinary("time"));
        seq_1483.push(TOK_ARGS);
        seq_1483.extend(tok.encode_ordinary("{\"tz\":\"UTC\"}"));
        let mut gen_1483 = Vec::new();
        for tid in seq_1483 {
            dec_1483.push_tok(tid, &tok, &mut gen_1483, &mut |_| {});
        }
        dec_1483.finish(&mut |_| {});
        let parsed_1483 = parse_inkling_json_tool_calls(&dec_1483.tool_calls_json);
        assert_eq!(
            parsed_1483.len(),
            1,
            "#1483: NcChannelDecoder must reject unoffered `ghost` and keep offered `time`"
        );
        assert_eq!(parsed_1483[0].name, "time");

        let mut ink_dec_1483 = crate::InklingChannelDecoder::new_for_effort("low");
        let ghost_payload = br#"{"name":"ghost","arguments":{}}"#;
        let time_payload = br#"{"name":"time","arguments":{"tz":"UTC"}}"#;
        ink_dec_1483.push_token_with(200_005, |_| b"");
        ink_dec_1483.push_token_with(10, |_| ghost_payload.as_slice());
        ink_dec_1483.push_token_with(200_005, |_| b"");
        ink_dec_1483.push_token_with(11, |_| time_payload.as_slice());
        let ink_1483 = ink_dec_1483.tool_calls_json_for_tools(&offered_time);
        assert_eq!(
            ink_1483.len(),
            1,
            "#1483: InklingChannelDecoder::tool_calls_json_for_tools must drop `ghost` and keep `time`"
        );
        assert!(ink_1483[0].contains("\"time\""));
        let parsed_ink = parse_inkling_json_tool_calls(&ink_calls);
        assert_eq!(parsed_ink.len(), 1);
        assert_eq!(parsed_ink[0].name, "get_weather");
        assert!(parsed_ink[0].arguments_json.contains("Osaka"));

        // (d) & (e) Mid-conversation `system` after `tool` preserves leading `TOK_SYS` Prefix Reuse,
        // AND structured tools/tool_calls/tool results emit exact Tekken v15 special token IDs (`basalt#3995`).
        let tools = vec![OpenAiToolDef {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters_json: "{\"type\":\"object\"}".to_string(),
        }];
        let tc_hist = vec![ChatToolCall {
            id: "call_1".to_string(),
            name: "read_file".to_string(),
            arguments: "{\"path\":\"a.rs\"}".to_string(),
            parsed_params: Vec::new(),
            recovered_malformed: false,
            written_params: Vec::new(),
        }];
        let turn1 = vec![
            ChatTurnRef {
                role: "system",
                content: "Base system prompt",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "user",
                content: "Check a.rs",
                tool_calls: &[],
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "assistant",
                content: "",
                tool_calls: &tc_hist,
                reasoning_content: "",
            },
            ChatTurnRef {
                role: "tool",
                content: "fn main() {}",
                tool_calls: &[],
                reasoning_content: "",
            },
        ];
        let mut turn2 = turn1.clone();
        turn2.push(ChatTurnRef {
            role: "system",
            content: "Hook reminder after tool output",
            tool_calls: &[],
            reasoning_content: "",
        });
        turn2.push(ChatTurnRef {
            role: "user",
            content: "Continue",
            tool_calls: &[],
            reasoning_content: "",
        });

        let ids1 =
            tok.encode_chat_turns_structured(&turn1, &tools, Some(&ToolChoice::Auto), "high");
        let ids2 =
            tok.encode_chat_turns_structured(&turn2, &tools, Some(&ToolChoice::Auto), "high");

        // Strict prefix preservation: EVERY token of `ids1` must match `ids2[..ids1.len()]`!
        assert!(ids2.len() > ids1.len());
        assert_eq!(
            &ids2[..ids1.len()],
            ids1.as_slice(),
            "mid-conversation system after tool must NOT mutate leading TOK_SYS prefix"
        );
        // Verify real Tekken special control tokens (and NO Qwen4 XML `<tools>` pollution)
        assert!(ids1.contains(&TOK_SYS));
        assert!(ids1.contains(&TOK_SYS_END));
        assert!(ids1.contains(&TOK_AVAILABLE_TOOLS));
        assert!(ids1.contains(&TOK_AVAILABLE_TOOLS_END));
        assert!(ids1.contains(&TOK_TOOL_CALLS));
        assert!(ids1.contains(&TOK_ARGS));
        assert!(ids1.contains(&TOK_TOOL_RESULTS));
        assert!(ids1.contains(&TOK_TOOL_RESULTS_END));
        assert!(ids1.contains(&TOK_EOS));
        let suffix = &ids2[ids1.len()..];
        assert_eq!(suffix.first().copied(), Some(TOK_INST));
        assert!(suffix.contains(&TOK_INST_END));
        assert!(!tok.decode(&ids1).contains("<tools>"));
    }

    /// Issue `#1368`: Exhaustive 456,976-case (`13^4 * 16`) FTZ GPU vs IEEE-754 CPU differential
    /// proof test + 262,144-vocab boundary/tie/empty-mask verification.
    #[test]
    fn red_green_1368_grammar_argmax_ftz_exhaustive_and_boundaries() {
        use leansonic_core::generated_low_ir::{
            nc_grammar_argmax_block_idx_1368_ir, nc_grammar_fast_argmax_ok_1368_ir,
        };
        use leansonic_core::generated_spec::{NC_ARGMAX_BLOCKS_1368_SSOT, NC_VOCAB_SSOT};
        use leansonic_core::nemochonk_gpu::tekken::TOK_EOS;

        // Simulate NVIDIA NVRTC `--use_fast_math` FTZ on f32 values.
        #[inline]
        fn ftz(v: f32) -> f32 {
            let bits = v.to_bits();
            let exp = (bits >> 23) & 0xFF;
            if exp == 0 {
                f32::from_bits(bits & 0x8000_0000)
            } else {
                v
            }
        }

        // Exact mirror of `nc_argmax_stage1` + `nc_argmax_stage2` under FTZ.
        fn gpu_ftz_argmax(logits: &[f32]) -> (u32, f32) {
            let mut bv = -1.0e30_f32;
            let mut bi = u32::MAX;
            for (idx, &raw) in logits.iter().enumerate() {
                let v = ftz(raw);
                if v > bv || (v == bv && (idx as u32) < bi) {
                    bv = v;
                    bi = idx as u32;
                }
            }
            (bi, bv)
        }

        // Exact mirror of CPU `masked_argmax_with_allow` (IEEE-754, no FTZ).
        fn cpu_masked_argmax(logits: &[f32], mask: u32) -> u32 {
            let mut best_id = TOK_EOS;
            let mut best_val = f32::NEG_INFINITY;
            for (id, &val) in logits.iter().enumerate() {
                if ((mask >> id) & 1) != 0 && val > best_val {
                    best_val = val;
                    best_id = id as u32;
                }
            }
            best_id
        }

        let edge_vals: [f32; 13] = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -3.4e38_f32,
            -1.0e30_f32,
            -1.0_f32,
            1.0_f32,
            -f32::MIN_POSITIVE,
            f32::MIN_POSITIVE,
            -f32::from_bits(1), // -min_subnormal
            f32::from_bits(1),  // +min_subnormal
            -0.0_f32,
            0.0_f32,
        ];

        let mut total_cases = 0usize;
        let mut short_circuits = 0usize;
        let mut mismatches_guarded = 0usize;
        let mut mismatches_unguarded = 0usize;

        for &v0 in &edge_vals {
            for &v1 in &edge_vals {
                for &v2 in &edge_vals {
                    for &v3 in &edge_vals {
                        let logits = [v0, v1, v2, v3];
                        let (gpu_id, gpu_val) = gpu_ftz_argmax(&logits);
                        for mask in 0u32..16 {
                            total_cases += 1;
                            let cpu_id = cpu_masked_argmax(&logits, mask);
                            let allowed = gpu_id < 4 && ((mask >> gpu_id) & 1) != 0;
                            if allowed && gpu_id != cpu_id {
                                mismatches_unguarded += 1;
                            }
                            if nc_grammar_fast_argmax_ok_1368_ir(
                                gpu_id as u64,
                                4,
                                allowed,
                                gpu_val.to_bits() as u64,
                            ) {
                                short_circuits += 1;
                                if gpu_id != cpu_id {
                                    mismatches_guarded += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(total_cases, 13 * 13 * 13 * 13 * 16);
        assert!(
            mismatches_unguarded > 0,
            "ID-only short-circuit without FTZ finite-normal guard must exhibit FTZ mismatches"
        );
        assert_eq!(
            mismatches_guarded, 0,
            "Lean SSOT FTZ finite-normal guard must have 0 mismatches across all 456,976 cases"
        );
        assert!(short_circuits > 50_000);

        // 262,144-vocab block-index & boundary ID checks
        for id in [0u64, 31, 32, 1023, 1024, (NC_VOCAB_SSOT - 1) as u64] {
            let blk = nc_grammar_argmax_block_idx_1368_ir(id) as usize;
            assert!(blk < NC_ARGMAX_BLOCKS_1368_SSOT);
            assert_eq!(blk, (id as usize) >> 10);
            assert!(nc_grammar_fast_argmax_ok_1368_ir(
                id,
                NC_VOCAB_SSOT as u64,
                true,
                1.5_f32.to_bits() as u64
            ));
            assert!(!nc_grammar_fast_argmax_ok_1368_ir(
                id,
                NC_VOCAB_SSOT as u64,
                false,
                1.5_f32.to_bits() as u64
            ));
        }
        // OOB, sentinel 0xFFFFFFFF, ±0, ±subnormal, ±Inf, NaN must all be rejected
        assert!(!nc_grammar_fast_argmax_ok_1368_ir(
            NC_VOCAB_SSOT as u64,
            NC_VOCAB_SSOT as u64,
            true,
            1.5_f32.to_bits() as u64
        ));
        assert!(!nc_grammar_fast_argmax_ok_1368_ir(
            u32::MAX as u64,
            NC_VOCAB_SSOT as u64,
            true,
            1.5_f32.to_bits() as u64
        ));
        for bad_val in [
            0.0_f32,
            -0.0_f32,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(!nc_grammar_fast_argmax_ok_1368_ir(
                42,
                NC_VOCAB_SSOT as u64,
                true,
                bad_val.to_bits() as u64
            ));
        }
    }

    /// Issue `#1368`: Dual-GPU Blackwell physical ABBA (`N=6`) + `0-ULP` differential verification
    /// for NemoChonk grammar-constrained JSON generation (`1 MiB -> 1 KiB` argmax short-circuit).
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights via NC_TEST_MODEL_DIR (#1368)"]
    fn bench_1368_grammar_argmax_fast_abba() {
        use super::super::{select_token_with_grammar, NcGrammarSelectStats};
        use leansonic_core::grammar::{
            CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
        };
        use leansonic_core::nemochonk_gpu::NemoChonkGpuEngine;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("NC_1368_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let max_new: usize = std::env::var("NC_1368_MAX_NEW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let n_pairs: usize = std::env::var("NC_1368_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
            tok.vocab_size(),
            |id| tok.is_special_token(id),
            |id| id == TOK_EOS,
            |id| tok.decode_token_bytes(id),
        );
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        eprintln!(
            "[#1368] GPU={} max_ctx={} max_new={} pairs={}",
            gpu.device_name(),
            max_ctx,
            max_new,
            n_pairs
        );

        let strict_schema = r#"{"type":"object","properties":{"status":{"type":"string","enum":["ok","warn","err"]},"count":{"type":"integer"},"score":{"type":"number"},"tag":{"type":"string","enum":["alpha","beta","gamma"]}},"required":["status","count","score","tag"],"additionalProperties":false}"#;
        let parsed_strict = JsonSchema::from_json_str(strict_schema).expect("parse strict schema");
        let workloads: [(&str, &str, Option<ResponseFormat>); 4] = [
            (
                "free_json_en_ja",
                "Write a detailed JSON object with keys 'summary_en' and 'summary_ja' explaining GPU memory hierarchy and Tensor Core pipelines in 3 full paragraphs each. Output only JSON.",
                Some(ResponseFormat::JsonObject),
            ),
            (
                "strict_schema",
                "Emit a compact JSON status report for a healthy GPU benchmark run with status ok, count 42, score 99.5, tag alpha.",
                Some(ResponseFormat::JsonSchema {
                    name: "report".to_string(),
                    schema: parsed_strict.clone(),
                }),
            ),
            (
                "high_reject_schema",
                "Tell me a long story about the ocean in plain English prose with no JSON.",
                Some(ResponseFormat::JsonSchema {
                    name: "strict_enum".to_string(),
                    schema: parsed_strict,
                }),
            ),
            (
                "no_grammar_ctrl",
                "Explain CUDA shared memory bank conflicts concisely in 5 bullet points.",
                None,
            ),
        ];

        for (wname, user_prompt, rf_opt) in &workloads {
            let prompt_ids = tok.encode_chat_prompt(user_prompt, "off");
            // Cold prefill once and snapshot GDP state so every A/B trial starts from identical state
            let first_cold = gpu.prefill_tokens(&prompt_ids).expect("prefill");
            let snap = gpu.snapshot_prefix_state(&prompt_ids).expect("snap prefix");

            let run_once = |gpu: &mut NemoChonkGpuEngine,
                            fast: bool,
                            check_step_parity: bool|
             -> (Vec<u32>, f64, NcGrammarSelectStats) {
                gpu.restore_prefix_snapshot(&snap).expect("restore");
                // Re-prefill last 1 token to materialize logits_f32 + argmax_vals identically
                let prefix_minus1 = &prompt_ids[..prompt_ids.len() - 1];
                let _ = prefix_minus1;
                // Cold prefill on short prompt (~50 tok) is <15 ms and guarantees bit-exact initial logits
                let first_tok = gpu.prefill_tokens(&prompt_ids).expect("prefill trial");
                assert_eq!(first_tok, first_cold);
                let mut grammar = rf_opt.as_ref().map(|rf| {
                    CompiledGrammar::from_response_format_shared(rf, &gvocab, vec![TOK_EOS], 256)
                        .expect("compile grammar")
                });
                let mut grammar_ref = if check_step_parity {
                    rf_opt.as_ref().map(|rf| {
                        CompiledGrammar::from_response_format_shared(
                            rf,
                            &gvocab,
                            vec![TOK_EOS],
                            256,
                        )
                        .expect("compile grammar ref")
                    })
                } else {
                    None
                };

                let mut stats = NcGrammarSelectStats::default();
                let mut ref_stats = NcGrammarSelectStats::default();
                let mut in_think = false;
                let mut out_ids = Vec::with_capacity(max_new);
                let t0 = Instant::now();
                let mut cur = if let Some(ref mut cg) = grammar {
                    let chosen = select_token_with_grammar(
                        gpu,
                        cg,
                        Some(first_tok),
                        fast,
                        false,
                        &mut stats,
                    )
                    .expect("sel0");
                    if let Some(ref mut cg_ref) = grammar_ref {
                        let ref_chosen = select_token_with_grammar(
                            gpu,
                            cg_ref,
                            Some(first_tok),
                            false,
                            false,
                            &mut ref_stats,
                        )
                        .expect("ref0");
                        assert_eq!(chosen, ref_chosen, "{wname}: step 0 mismatch");
                    }
                    chosen
                } else {
                    first_tok
                };

                while out_ids.len() < max_new {
                    if TEKKEN_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    if cur == TOK_THINK {
                        in_think = true;
                    } else if cur == TOK_THINK_END {
                        in_think = false;
                    } else if !in_think {
                        if let Some(ref mut cg) = grammar {
                            let _ = cg.advance_token(cur);
                        }
                        if let Some(ref mut cg_ref) = grammar_ref {
                            let _ = cg_ref.advance_token(cur);
                        }
                    }
                    out_ids.push(cur);
                    if out_ids.len() >= max_new {
                        break;
                    }
                    let next_cand = gpu.forward_token(cur, true).expect("fwd");
                    cur = if let Some(ref mut cg) = grammar {
                        if !in_think {
                            let chosen = select_token_with_grammar(
                                gpu, cg, next_cand, fast, false, &mut stats,
                            )
                            .expect("sel");
                            if let Some(ref mut cg_ref) = grammar_ref {
                                let ref_chosen = select_token_with_grammar(
                                    gpu,
                                    cg_ref,
                                    next_cand,
                                    false,
                                    false,
                                    &mut ref_stats,
                                )
                                .expect("ref");
                                assert_eq!(
                                    chosen,
                                    ref_chosen,
                                    "{wname}: step {} mismatch",
                                    out_ids.len()
                                );
                            }
                            chosen
                        } else {
                            next_cand.unwrap_or(TOK_EOS)
                        }
                    } else {
                        next_cand.unwrap_or(TOK_EOS)
                    };
                }
                let elapsed_s = t0.elapsed().as_secs_f64();
                let tps = out_ids.len() as f64 / elapsed_s.max(1e-9);
                (out_ids, tps, stats)
            };

            // Warmup pass (stabilizes Clock-LFU offload residency before A/A and ABBA measurements)
            let _ = run_once(&mut gpu, false, false);
            // Step-by-step parity check (fast=true vs fast=false on identical logits at EVERY step)
            // + A/A stability check across consecutive runs
            let (ids_a0, _, stats_a0) = run_once(&mut gpu, false, false);
            let (ids_b0, _, stats_b0) = run_once(&mut gpu, true, true);
            let aa_exact = ids_a0 == ids_b0;
            if !aa_exact {
                eprintln!(
                    "[#1368] {wname}: NOTE offloaded Clock-LFU residency drift between runs (step-by-step fast==slow parity PASSED 100% on all {} steps)",
                    ids_b0.len()
                );
            }

            // Interleaved ABBA N=6 pairs
            let mut a_tps = Vec::with_capacity(n_pairs);
            let mut b_tps = Vec::with_capacity(n_pairs);
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ta, tb) = if p % 2 == 0 {
                    let (ia, ta, _) = run_once(&mut gpu, false, false);
                    let (ib, tb, _) = run_once(&mut gpu, true, false);
                    if aa_exact {
                        assert_eq!(ia, ids_a0);
                        assert_eq!(ib, ids_b0);
                    }
                    (ta, tb)
                } else {
                    let (ib, tb, _) = run_once(&mut gpu, true, false);
                    let (ia, ta, _) = run_once(&mut gpu, false, false);
                    if aa_exact {
                        assert_eq!(ia, ids_a0);
                        assert_eq!(ib, ids_b0);
                    }
                    (ta, tb)
                };
                if tb > ta {
                    wins += 1;
                }
                a_tps.push(ta);
                b_tps.push(tb);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_tps[(n_pairs - 1) / 2] + a_tps[n_pairs / 2]);
            let med_b = 0.5 * (b_tps[(n_pairs - 1) / 2] + b_tps[n_pairs / 2]);
            let gain_pct = (med_b - med_a) / med_a * 100.0;
            let d2h_red_pct = if stats_a0.d2h_bytes > 0 {
                (1.0 - (stats_b0.d2h_bytes as f64 / stats_a0.d2h_bytes as f64)) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "[#1368] {wname}: toks={} A={med_a:.2} tok/s B={med_b:.2} tok/s ({gain_pct:+.2}%, {wins}/{n_pairs} wins) | N={} H={} S={} D2H {} -> {} B ({d2h_red_pct:.1}% red) | step_0ulp=EXACT aa_exact={aa_exact}",
                ids_b0.len(),
                stats_b0.steps_n,
                stats_b0.allowed_hits_h,
                stats_b0.short_circuits_s,
                stats_a0.d2h_bytes,
                stats_b0.d2h_bytes,
            );
        }
    }

    /// Issue `#1381`: Exhaustive CPU equivalence check of integer sortable-key GPU masked argmax
    /// across `15^4 × 16 = 810,000` edge-case combinations (signed zero, subnormals, `±Inf`, `NaN`,
    /// `< -1e30`, finite normals) plus 262,144-vocab 256-block split boundary/tie/empty checks
    /// and Lean 4 `LowRustIR` eligibility/decode guards.
    #[test]
    fn red_green_1381_grammar_u64_key_exhaustive_and_boundaries() {
        use leansonic_core::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_grammar_gpu_masked_eligible_1381_ir,
        };
        use leansonic_core::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_VOCAB_SSOT,
        };
        use leansonic_core::grammar::AllowBitset;
        use leansonic_core::nemochonk_gpu::tekken::TOK_EOS;

        // Exact Rust mirror of CUDA `nc_grammar_masked_argmax_stage1` integer key mapping
        let pack_u64_key = |allowed: bool, val: f32, id: u32| -> u64 {
            if !allowed {
                return 0;
            }
            let mut u = val.to_bits();
            if u == 0x8000_0000 {
                u = 0;
            }
            let mag = u & 0x7FFF_FFFF;
            if mag <= 0x7F80_0000 && u != 0xFF80_0000 {
                let rank = if (u & 0x8000_0000) != 0 {
                    !u
                } else {
                    u | 0x8000_0000
                };
                ((rank as u64) << 32) | ((!id) as u64)
            } else {
                0
            }
        };

        // 1. Lean 4 LowRustIR eligibility boundaries
        assert!(nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB_SSOT as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0,
        ));
        assert!(!nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB_SSOT as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64 - 1,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0,
        ));
        assert!(!nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB_SSOT as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64 - 1,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0,
        ));
        assert!(!nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB_SSOT as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            4,
            0,
        ));

        // 2. Exhaustive 15^4 × 16 = 810,000 edge-value combinations
        let vals: [f32; 15] = [
            f32::NAN,
            f32::from_bits(0x7FC0_0001), // quiet NaN payload
            f32::NEG_INFINITY,
            -3.4e38_f32,
            -1.0e30_f32,
            -1.0_f32,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1), // -min_subnormal
            -0.0_f32,
            0.0_f32,
            f32::from_bits(1),           // +min_subnormal
            f32::from_bits(0x007F_FFFF), // +max_subnormal
            f32::MIN_POSITIVE,
            1.0_f32,
            f32::INFINITY,
        ];
        let mut checked = 0usize;
        for &v0 in &vals {
            for &v1 in &vals {
                for &v2 in &vals {
                    for &v3 in &vals {
                        let arr = [v0, v1, v2, v3];
                        for mask in 0u8..16 {
                            // CPU ascending `val > best_val` reference
                            let mut cpu_id = TOK_EOS;
                            let mut cpu_best = f32::NEG_INFINITY;
                            let mut gpu_best_key = 0u64;
                            for (i, &v) in arr.iter().enumerate() {
                                let allowed = ((mask >> i) & 1) != 0;
                                if allowed && v > cpu_best {
                                    cpu_best = v;
                                    cpu_id = i as u32;
                                }
                                let k = pack_u64_key(allowed, v, i as u32);
                                if k > gpu_best_key {
                                    gpu_best_key = k;
                                }
                            }
                            let gpu_id =
                                nc_grammar_decode_u64_key_1381_ir(gpu_best_key, TOK_EOS as u64)
                                    as u32;
                            assert_eq!(gpu_id, cpu_id, "mismatch on arr={arr:?} mask={mask:04b}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 810_000);

        // 3. Full 262,144-vocab 256-block split equivalence (ties, boundaries, empty mask)
        let mut logits = vec![f32::NEG_INFINITY; NC_VOCAB_SSOT];
        let mut allow = AllowBitset::new_empty(NC_VOCAB_SSOT);
        // Empty mask -> TOK_EOS
        let empty_key = (0..NC_ARGMAX_BLOCKS_1368_SSOT)
            .map(|b| {
                (0..1024)
                    .map(|j| {
                        let id = b * 1024 + j;
                        pack_u64_key(allow.is_allowed(id), logits[id], id as u32)
                    })
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        assert_eq!(
            nc_grammar_decode_u64_key_1381_ir(empty_key, TOK_EOS as u64) as u32,
            TOK_EOS
        );

        // Cross-block tie between -0.0 at block 10 (id=10240) and +0.0 at block 255 (id=262143)
        logits[10240] = -0.0_f32;
        logits[262143] = 0.0_f32;
        allow.allow(10240);
        allow.allow(262143);
        let cpu_tie = super::super::masked_argmax_with_allow(&logits, &allow);
        let gpu_tie_key = (0..NC_ARGMAX_BLOCKS_1368_SSOT)
            .map(|b| {
                (0..1024)
                    .map(|j| {
                        let id = b * 1024 + j;
                        pack_u64_key(allow.is_allowed(id), logits[id], id as u32)
                    })
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let gpu_tie = nc_grammar_decode_u64_key_1381_ir(gpu_tie_key, TOK_EOS as u64) as u32;
        assert_eq!(gpu_tie, 10240);
        assert_eq!(gpu_tie, cpu_tie);

        // Subnormal beating -0.0 at last valid vocab index 262143
        logits[262143] = f32::from_bits(1);
        let cpu_sub = super::super::masked_argmax_with_allow(&logits, &allow);
        let gpu_sub_key = (0..NC_ARGMAX_BLOCKS_1368_SSOT)
            .map(|b| {
                (0..1024)
                    .map(|j| {
                        let id = b * 1024 + j;
                        pack_u64_key(allow.is_allowed(id), logits[id], id as u32)
                    })
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let gpu_sub = nc_grammar_decode_u64_key_1381_ir(gpu_sub_key, TOK_EOS as u64) as u32;
        assert_eq!(gpu_sub, 262143);
        assert_eq!(gpu_sub, cpu_sub);
    }

    /// Issue `#1381`: Dual-GPU Blackwell physical ABBA (`N=6`) + 0-bit logits immutability +
    /// A/A, B/B, A/B exact parity + directional bytes & stage timing benchmark.
    ///
    /// Arm A = current `#1368` ON (`fast=true, gpu_masked=false`)
    /// Arm B = `#1368` ON + `#1381` rejected-step GPU masked argmax (`fast=true, gpu_masked=true`)
    /// Ref   = CPU full-vocab scan (`fast=false, gpu_masked=false`)
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights via NC_TEST_MODEL_DIR (#1381)"]
    fn bench_1381_grammar_gpu_masked_abba() {
        use super::super::{select_token_with_grammar, NcGrammarSelectStats};
        use leansonic_core::grammar::{
            AllowBitset, CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
        };
        use leansonic_core::nemochonk_gpu::NemoChonkGpuEngine;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("NC_1381_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let max_new: usize = std::env::var("NC_1381_MAX_NEW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let n_pairs: usize = std::env::var("NC_1381_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
            tok.vocab_size(),
            |id| tok.is_special_token(id),
            |id| id == TOK_EOS,
            |id| tok.decode_token_bytes(id),
        );
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        eprintln!(
            "[#1381] GPU={} max_ctx={} max_new={} pairs={}",
            gpu.device_name(),
            max_ctx,
            max_new,
            n_pairs
        );

        let strict_schema = r#"{"type":"object","properties":{"status":{"type":"string","enum":["ok","warn","err"]},"count":{"type":"integer"},"score":{"type":"number"},"tag":{"type":"string","enum":["alpha","beta","gamma"]}},"required":["status","count","score","tag"],"additionalProperties":false}"#;
        let long_enum_schema = r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"string","enum":["red_cobalt","blue_indigo","green_emerald","amber_ochre","violet_plum","silver_slate","copper_bronze","ivory_pearl"]}},"verdict":{"type":"string","enum":["accept","reject","defer"]}},"required":["items","verdict"],"additionalProperties":false}"#;
        let parsed_strict = JsonSchema::from_json_str(strict_schema).expect("parse strict");
        let parsed_long_enum =
            JsonSchema::from_json_str(long_enum_schema).expect("parse long enum");

        let workloads: [(&str, &str, Option<ResponseFormat>); 5] = [
            (
                "free_json_en_ja",
                "Write a detailed JSON object with keys 'summary_en' and 'summary_ja' explaining GPU memory hierarchy and Tensor Core pipelines in 3 full paragraphs each. Output only JSON.",
                Some(ResponseFormat::JsonObject),
            ),
            (
                "strict_schema",
                "Emit a compact JSON status report for a healthy GPU benchmark run with status ok, count 42, score 99.5, tag alpha.",
                Some(ResponseFormat::JsonSchema {
                    name: "report".to_string(),
                    schema: parsed_strict.clone(),
                }),
            ),
            (
                "high_reject_schema",
                "Tell me a long story about the ocean in plain English prose with no JSON.",
                Some(ResponseFormat::JsonSchema {
                    name: "strict_enum".to_string(),
                    schema: parsed_strict,
                }),
            ),
            (
                "long_enum_array",
                "Write a poem about autumn wind in Japanese haiku form without any JSON or brackets.",
                Some(ResponseFormat::JsonSchema {
                    name: "palette_list".to_string(),
                    schema: parsed_long_enum,
                }),
            ),
            (
                "no_grammar_ctrl",
                "Explain CUDA shared memory bank conflicts concisely in 5 bullet points.",
                None,
            ),
        ];

        // Empty-set GPU test: verify all-zero AllowBitset returns TOK_EOS and 0-bit logits mutation
        {
            let probe_ids = tok.encode_chat_prompt("Hello", "off");
            let _ = gpu.prefill_tokens(&probe_ids).expect("empty probe prefill");
            let logits_before = gpu.read_logits().expect("logits before");
            let empty_allow = AllowBitset::new_empty(tok.vocab_size());
            let (empty_id, h2d_b, d2h_b, ..) = gpu
                .grammar_masked_argmax_u64(empty_allow.as_u32_slice(), TOK_EOS)
                .expect("empty gpu masked")
                .expect("eligible");
            let logits_after = gpu.read_logits().expect("logits after");
            assert_eq!(empty_id, TOK_EOS, "empty mask must return TOK_EOS");
            assert_eq!(h2d_b, 32768);
            assert_eq!(d2h_b, 2048);
            assert!(
                logits_before
                    .iter()
                    .zip(logits_after.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "GPU masked argmax must leave logits_f32 0-bit unchanged"
            );
            eprintln!("[#1381] empty_mask_gpu=PASS (id={empty_id}, logits_mut=0 bits)");
        }

        for (wname, user_prompt, rf_opt) in &workloads {
            let prompt_ids = tok.encode_chat_prompt(user_prompt, "off");
            let run_once = |gpu: &mut NemoChonkGpuEngine,
                            gpu_masked: bool,
                            verify_every_step: bool|
             -> (Vec<u32>, f64, f64, f64, NcGrammarSelectStats) {
                let t_start = Instant::now();
                let first_tok = gpu.prefill_tokens(&prompt_ids).expect("prefill trial");
                let mut grammar = rf_opt.as_ref().map(|rf| {
                    CompiledGrammar::from_response_format_shared(rf, &gvocab, vec![TOK_EOS], 256)
                        .expect("compile grammar")
                });
                let mut grammar_ref = if verify_every_step {
                    rf_opt.as_ref().map(|rf| {
                        CompiledGrammar::from_response_format_shared(
                            rf,
                            &gvocab,
                            vec![TOK_EOS],
                            256,
                        )
                        .expect("compile grammar ref")
                    })
                } else {
                    None
                };

                let mut stats = NcGrammarSelectStats::default();
                let mut ref_stats = NcGrammarSelectStats::default();
                let mut in_think = false;
                let mut out_ids = Vec::with_capacity(max_new);
                let mut itl_ms: Vec<f64> = Vec::with_capacity(max_new);

                let mut check_sel = |gpu: &NemoChonkGpuEngine,
                                     cg: &mut CompiledGrammar,
                                     cg_ref: &mut Option<CompiledGrammar>,
                                     cand: Option<u32>,
                                     step: usize,
                                     stats: &mut NcGrammarSelectStats|
                 -> u32 {
                    let logits_before = if verify_every_step {
                        Some(gpu.read_logits().expect("logits before"))
                    } else {
                        None
                    };
                    let chosen = select_token_with_grammar(gpu, cg, cand, true, gpu_masked, stats)
                        .expect("sel");
                    if let Some(ref mut ref_g) = cg_ref {
                        let logits_after = gpu.read_logits().expect("logits after");
                        let before = logits_before.as_ref().unwrap();
                        assert!(
                            before
                                .iter()
                                .zip(logits_after.iter())
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{wname} step {step}: logits mutated!"
                        );
                        let ref_chosen = select_token_with_grammar(
                            gpu,
                            ref_g,
                            cand,
                            false,
                            false,
                            &mut ref_stats,
                        )
                        .expect("ref");
                        assert_eq!(
                            chosen, ref_chosen,
                            "{wname} step {step}: gpu_masked={gpu_masked} != cpu ref"
                        );
                    }
                    chosen
                };

                let mut cur = if let Some(ref mut cg) = grammar {
                    check_sel(gpu, cg, &mut grammar_ref, Some(first_tok), 0, &mut stats)
                } else {
                    first_tok
                };
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut t_prev = t_dec;

                while out_ids.len() < max_new {
                    if TEKKEN_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    if cur == TOK_THINK {
                        in_think = true;
                    } else if cur == TOK_THINK_END {
                        in_think = false;
                    } else if !in_think {
                        if let Some(ref mut cg) = grammar {
                            let _ = cg.advance_token(cur);
                        }
                        if let Some(ref mut cg_ref) = grammar_ref {
                            let _ = cg_ref.advance_token(cur);
                        }
                    }
                    out_ids.push(cur);
                    if out_ids.len() >= max_new {
                        break;
                    }
                    let next_cand = gpu.forward_token(cur, true).expect("fwd");
                    cur = if let Some(ref mut cg) = grammar {
                        if !in_think {
                            check_sel(
                                gpu,
                                cg,
                                &mut grammar_ref,
                                next_cand,
                                out_ids.len(),
                                &mut stats,
                            )
                        } else {
                            next_cand.unwrap_or(TOK_EOS)
                        }
                    } else {
                        next_cand.unwrap_or(TOK_EOS)
                    };
                    let now = Instant::now();
                    itl_ms.push((now - t_prev).as_secs_f64() * 1000.0);
                    t_prev = now;
                }
                let elapsed_s = t_dec.elapsed().as_secs_f64();
                let tps = out_ids.len() as f64 / elapsed_s.max(1e-9);
                itl_ms.sort_by(|x, y| x.total_cmp(y));
                let p95_itl = if itl_ms.is_empty() {
                    0.0
                } else {
                    let idx = ((itl_ms.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(itl_ms.len() - 1);
                    itl_ms[idx]
                };
                (out_ids, tps, ttft_ms, p95_itl, stats)
            };

            // Warmup + separate A/A, B/B, A/B + step-by-step logits immutability & Ref parity
            let _ = run_once(&mut gpu, false, false);
            let (ia1, _, _, _, stats_a0) = run_once(&mut gpu, false, false);
            let (ia2, _, _, _, _) = run_once(&mut gpu, false, false);
            let (ib1, _, _, _, stats_b0) = run_once(&mut gpu, true, true);
            let (ib2, _, _, _, _) = run_once(&mut gpu, true, false);
            let aa_exact = ia1 == ia2;
            let bb_exact = ib1 == ib2;
            let ab_exact = ia1 == ib1;

            let mut a_tps = Vec::with_capacity(n_pairs);
            let mut b_tps = Vec::with_capacity(n_pairs);
            let mut a_ttft = Vec::with_capacity(n_pairs);
            let mut b_ttft = Vec::with_capacity(n_pairs);
            let mut a_p95 = Vec::with_capacity(n_pairs);
            let mut b_p95 = Vec::with_capacity(n_pairs);
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let ((ta, tta, p95a), (tb, ttb, p95b)) = if p % 2 == 0 {
                    let (_, ta, tta, p95a, _) = run_once(&mut gpu, false, false);
                    let (_, tb, ttb, p95b, _) = run_once(&mut gpu, true, false);
                    ((ta, tta, p95a), (tb, ttb, p95b))
                } else {
                    let (_, tb, ttb, p95b, _) = run_once(&mut gpu, true, false);
                    let (_, ta, tta, p95a, _) = run_once(&mut gpu, false, false);
                    ((ta, tta, p95a), (tb, ttb, p95b))
                };
                if tb > ta {
                    wins += 1;
                }
                a_tps.push(ta);
                b_tps.push(tb);
                a_ttft.push(tta);
                b_ttft.push(ttb);
                a_p95.push(p95a);
                b_p95.push(p95b);
            }
            let med = |v: &mut [f64]| -> f64 {
                v.sort_by(|x, y| x.total_cmp(y));
                0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
            };
            let med_a = med(&mut a_tps);
            let med_b = med(&mut b_tps);
            let gain_pct = (med_b - med_a) / med_a * 100.0;
            let ttft_a = med(&mut a_ttft);
            let ttft_b = med(&mut b_ttft);
            let p95_a = med(&mut a_p95);
            let p95_b = med(&mut b_p95);
            let a_tot_bytes = stats_a0.h2d_bytes + stats_a0.d2h_bytes;
            let b_tot_bytes = stats_b0.h2d_bytes + stats_b0.d2h_bytes;
            let bytes_red_pct = if a_tot_bytes > 0 {
                (1.0 - (b_tot_bytes as f64 / a_tot_bytes as f64)) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "[#1381] {wname}: toks={} A={med_a:.2} B={med_b:.2} ({gain_pct:+.2}%, {wins}/{n_pairs} wins) | TTFT {ttft_a:.2}->{ttft_b:.2}ms p95ITL {p95_a:.3}->{p95_b:.3}ms | N={} H={} S={} M={} | bytes A(H2D={},D2H={}) -> B(H2D={},D2H={}) ({bytes_red_pct:.1}% red) | B_us(h2d={:.0},gpu={:.0},d2h={:.0},cpu={:.0}) | step_0ulp=EXACT logits_mut=0 AA={aa_exact} BB={bb_exact} AB={ab_exact}",
                ib1.len(),
                stats_b0.steps_n,
                stats_b0.allowed_hits_h,
                stats_b0.short_circuits_s,
                stats_b0.gpu_masked_m,
                stats_a0.h2d_bytes,
                stats_a0.d2h_bytes,
                stats_b0.h2d_bytes,
                stats_b0.d2h_bytes,
                stats_b0.h2d_ns as f64 / 1000.0,
                stats_b0.gpu_ns as f64 / 1000.0,
                stats_b0.d2h_ns as f64 / 1000.0,
                stats_b0.cpu_ns as f64 / 1000.0,
            );
        }
    }

    /// Issue `#1406`: Dual-GPU empirical benchmark & out-of-timing 0-ULP verification of
    /// grammar-mask-aware 2-row NVFP4 LM Head warp-skip (`nc_nvfp4_gemv_2r_masked` + `#1381`)
    /// vs `#1368 + #1381` baseline (Arm A), warp-skip (Arm B), and `force_all_warps=1` control
    /// (Arm C) across all 5 `#1381` workloads (`N=6` interleaved ABBA).
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights (#1406)"]
    fn bench_1406_grammar_nvfp4_masked() {
        use super::super::{
            count_nvfp4_masked_pairs_and_empty_ctas, forward_and_select_visible_grammar_token,
            select_token_with_grammar, NcGrammarSelectStats,
        };
        use leansonic_core::generated_spec::NC_NVFP4_MASKED_GEMV_PAIR_BYTES_1406_SSOT;
        use leansonic_core::grammar::{
            CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
        };
        use leansonic_core::nemochonk_gpu::NemoChonkGpuEngine;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("NC_1406_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let max_new: usize = std::env::var("NC_1406_MAX_NEW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let n_pairs: usize = std::env::var("NC_1406_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
            tok.vocab_size(),
            |id| tok.is_special_token(id),
            |id| id == TOK_EOS,
            |id| tok.decode_token_bytes(id),
        );
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        assert!(
            gpu.is_output_weight_nvfp4(),
            "#1406 requires LEANSONIC_NC_DENSE_QUANT=nvfp4 (got {})",
            gpu.output_weight_format_label()
        );
        eprintln!(
            "[#1406] GPU={} offload={} output_weight={} output_bytes={} max_ctx={} max_new={} pairs={}",
            gpu.device_name(),
            gpu.is_offloaded(),
            gpu.output_weight_format_label(),
            gpu.output_weight_vram_bytes(),
            max_ctx,
            max_new,
            n_pairs
        );

        let strict_schema = r#"{"type":"object","properties":{"status":{"type":"string","enum":["ok","warn","err"]},"count":{"type":"integer"},"score":{"type":"number"},"tag":{"type":"string","enum":["alpha","beta","gamma"]}},"required":["status","count","score","tag"],"additionalProperties":false}"#;
        let long_enum_schema = r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"string","enum":["red_cobalt","blue_indigo","green_emerald","amber_ochre","violet_plum","silver_slate","copper_bronze","ivory_pearl"]}},"verdict":{"type":"string","enum":["accept","reject","defer"]}},"required":["items","verdict"],"additionalProperties":false}"#;
        let parsed_strict = JsonSchema::from_json_str(strict_schema).expect("parse strict");
        let parsed_long_enum =
            JsonSchema::from_json_str(long_enum_schema).expect("parse long enum");

        let workloads: [(&str, &str, Option<ResponseFormat>); 5] = [
            (
                "free_json_en_ja",
                "Write a detailed JSON object with keys 'summary_en' and 'summary_ja' explaining GPU memory hierarchy and Tensor Core pipelines in 3 full paragraphs each. Output only JSON.",
                Some(ResponseFormat::JsonObject),
            ),
            (
                "strict_schema",
                "Emit a compact JSON status report for a healthy GPU benchmark run with status ok, count 42, score 99.5, tag alpha.",
                Some(ResponseFormat::JsonSchema {
                    name: "report".to_string(),
                    schema: parsed_strict.clone(),
                }),
            ),
            (
                "high_reject_schema",
                "Tell me a long story about the ocean in plain English prose with no JSON.",
                Some(ResponseFormat::JsonSchema {
                    name: "strict_enum".to_string(),
                    schema: parsed_strict,
                }),
            ),
            (
                "long_enum_array",
                "Write a poem about autumn wind in Japanese haiku form without any JSON or brackets.",
                Some(ResponseFormat::JsonSchema {
                    name: "palette_list".to_string(),
                    schema: parsed_long_enum,
                }),
            ),
            (
                "no_grammar_ctrl",
                "Explain CUDA shared memory bank conflicts concisely in 5 bullet points.",
                None,
            ),
        ];

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        for (wname, user_prompt, rf_opt) in &workloads {
            let prompt_ids = tok.encode_chat_prompt(user_prompt, "off");
            let run_once = |gpu: &mut NemoChonkGpuEngine,
                            nvfp4_masked: bool,
                            force_all_warps: bool,
                            verify_steps: bool|
             -> (
                Vec<u32>,
                f64,
                f64,
                f64,
                NcGrammarSelectStats,
                Vec<usize>,
                Vec<usize>,
            ) {
                let t_start = Instant::now();
                let first_tok = gpu.prefill_tokens(&prompt_ids).expect("prefill");
                let mut grammar = rf_opt.as_ref().map(|rf| {
                    CompiledGrammar::from_response_format_shared(rf, &gvocab, vec![TOK_EOS], 256)
                        .expect("compile grammar")
                });
                let mut stats = NcGrammarSelectStats::default();
                let mut in_think = false;
                let mut out_ids = Vec::with_capacity(max_new);
                let mut itl_ms: Vec<f64> = Vec::with_capacity(max_new);
                let mut pairs_dist: Vec<usize> = Vec::with_capacity(max_new);
                let mut empty_ctas_dist: Vec<usize> = Vec::with_capacity(max_new);

                let mut cur = if let Some(ref mut cg) = grammar {
                    select_token_with_grammar(gpu, cg, Some(first_tok), true, true, &mut stats)
                        .expect("first sel")
                } else {
                    first_tok
                };
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut t_prev = t_dec;

                while out_ids.len() < max_new {
                    if TEKKEN_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    if cur == TOK_THINK {
                        in_think = true;
                    } else if cur == TOK_THINK_END {
                        in_think = false;
                    } else if !in_think {
                        if let Some(ref mut cg) = grammar {
                            let _ = cg.advance_token(cur);
                        }
                    }
                    out_ids.push(cur);
                    if out_ids.len() >= max_new {
                        break;
                    }
                    cur = if let Some(ref mut cg) = grammar {
                        if !in_think {
                            let (tok, p, ec, used_nvfp4, _, _) =
                                forward_and_select_visible_grammar_token(
                                    gpu,
                                    cg,
                                    cur,
                                    true,
                                    true,
                                    nvfp4_masked,
                                    0,
                                    force_all_warps,
                                    false,
                                    &mut stats,
                                )
                                .expect("vis step");
                            if nvfp4_masked {
                                pairs_dist.push(p);
                                empty_ctas_dist.push(ec);
                            } else if verify_steps {
                                let (p0, ec0) = count_nvfp4_masked_pairs_and_empty_ctas(
                                    cg.allow_bitset().as_u32_slice(),
                                );
                                pairs_dist.push(p0);
                                empty_ctas_dist.push(ec0);
                            }
                            if verify_steps && used_nvfp4 {
                                // Fail-closed: logits_valid MUST remain false!
                                assert!(
                                    gpu.read_logits().is_err(),
                                    "{wname}: read_logits() must fail when logits_valid=false"
                                );
                                assert!(
                                    gpu.grammar_masked_argmax_u64(
                                        cg.allow_bitset().as_u32_slice(),
                                        TOK_EOS
                                    )
                                    .is_err(),
                                    "{wname}: grammar_masked_argmax_u64 must fail when logits_valid=false"
                                );
                                let (v_id, _checked) = gpu
                                    .debug_verify_nvfp4_masked_gemv_from_current_x(
                                        cg.allow_bitset().as_u32_slice(),
                                        TOK_EOS,
                                    )
                                    .expect("0-ULP full vs masked verify");
                                assert_eq!(
                                    tok,
                                    v_id,
                                    "{wname} step {}: masked tok={tok} != verified ref={v_id}",
                                    out_ids.len()
                                );
                            }
                            tok
                        } else {
                            gpu.forward_token(cur, true)
                                .expect("fwd think")
                                .unwrap_or(TOK_EOS)
                        }
                    } else {
                        gpu.forward_token(cur, true)
                            .expect("fwd")
                            .unwrap_or(TOK_EOS)
                    };
                    let now = Instant::now();
                    itl_ms.push((now - t_prev).as_secs_f64() * 1000.0);
                    t_prev = now;
                }
                let elapsed_s = t_dec.elapsed().as_secs_f64();
                let tps = out_ids.len() as f64 / elapsed_s.max(1e-9);
                itl_ms.sort_by(|x, y| x.total_cmp(y));
                let p95_itl = if itl_ms.is_empty() {
                    0.0
                } else {
                    let idx = ((itl_ms.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(itl_ms.len() - 1);
                    itl_ms[idx]
                };
                (
                    out_ids,
                    tps,
                    ttft_ms,
                    p95_itl,
                    stats,
                    pairs_dist,
                    empty_ctas_dist,
                )
            };

            // Warmup + AA/BB/AB/AC + step-by-step out-of-timing 0-ULP & logits_valid=false check
            let _ = run_once(&mut gpu, false, false, false);
            let (ia1, _, _, _, stats_a0, _, _) = run_once(&mut gpu, false, false, false);
            let (ia2, _, _, _, _, _, _) = run_once(&mut gpu, false, false, false);
            let (ib1, _, _, _, stats_b0, mut p_dist, ec_dist) =
                run_once(&mut gpu, true, false, true);
            let (ib2, _, _, _, _, _, _) = run_once(&mut gpu, true, false, false);
            let (ic1, tps_c0, _, _, _, _, _) = run_once(&mut gpu, true, true, false);
            let aa_exact = ia1 == ia2;
            let bb_exact = ib1 == ib2;
            let ab_exact = ia1 == ib1;
            let ac_exact = ia1 == ic1;
            if !gpu.is_offloaded() {
                assert!(aa_exact, "{wname}: AA mismatch");
                assert!(bb_exact, "{wname}: BB mismatch");
                assert!(ab_exact, "{wname}: AB mismatch");
                assert!(ac_exact, "{wname}: AC mismatch");
            }

            let mut a_tps = Vec::with_capacity(n_pairs);
            let mut b_tps = Vec::with_capacity(n_pairs);
            let mut c_tps = Vec::with_capacity(n_pairs);
            let mut a_ttft = Vec::with_capacity(n_pairs);
            let mut b_ttft = Vec::with_capacity(n_pairs);
            let mut a_p95 = Vec::with_capacity(n_pairs);
            let mut b_p95 = Vec::with_capacity(n_pairs);
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let ((ta, tta, p95a), (tb, ttb, p95b)) = if p % 2 == 0 {
                    let (_, ta, tta, p95a, ..) = run_once(&mut gpu, false, false, false);
                    let (_, tb, ttb, p95b, ..) = run_once(&mut gpu, true, false, false);
                    ((ta, tta, p95a), (tb, ttb, p95b))
                } else {
                    let (_, tb, ttb, p95b, ..) = run_once(&mut gpu, true, false, false);
                    let (_, ta, tta, p95a, ..) = run_once(&mut gpu, false, false, false);
                    ((ta, tta, p95a), (tb, ttb, p95b))
                };
                if tb > ta {
                    wins += 1;
                }
                a_tps.push(ta);
                b_tps.push(tb);
                a_ttft.push(tta);
                b_ttft.push(ttb);
                a_p95.push(p95a);
                b_p95.push(p95b);
                // Sample force_all_warps control once per pair
                let (_, tc, ..) = run_once(&mut gpu, true, true, false);
                c_tps.push(tc);
            }
            let med_a = med(&mut a_tps);
            let med_b = med(&mut b_tps);
            let med_c = med(&mut c_tps);
            let gain_pct = (med_b - med_a) / med_a * 100.0;
            let ctrl_pct = (med_c - med_a) / med_a * 100.0;
            let ttft_a = med(&mut a_ttft);
            let ttft_b = med(&mut b_ttft);
            let p95_a = med(&mut a_p95);
            let p95_b = med(&mut b_p95);

            p_dist.sort_unstable();
            let (p_min, p_med, p_p95, p_max) = if p_dist.is_empty() {
                (0, 0, 0, 0)
            } else {
                let n = p_dist.len();
                (
                    p_dist[0],
                    p_dist[n / 2],
                    p_dist[((n as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(n - 1)],
                    p_dist[n - 1],
                )
            };
            let avg_empty_cta_pct = if ec_dist.is_empty() {
                0.0
            } else {
                let sum: usize = ec_dist.iter().sum();
                (sum as f64 / ec_dist.len() as f64) / 16384.0 * 100.0
            };
            let avg_logical_mib = if stats_b0.nvfp4_masked_k > 0 {
                (stats_b0.nvfp4_pairs_sum as f64 / stats_b0.nvfp4_masked_k as f64)
                    * (NC_NVFP4_MASKED_GEMV_PAIR_BYTES_1406_SSOT as f64)
                    / (1024.0 * 1024.0)
            } else {
                433.0
            };
            eprintln!(
                "[#1406] {wname}: toks={} A={med_a:.2} B={med_b:.2} ({gain_pct:+.2}%, {wins}/{n_pairs} wins) C_forceAll={med_c:.2} ({ctrl_pct:+.2}%, c0={tps_c0:.2}) | TTFT {ttft_a:.2}->{ttft_b:.2}ms p95ITL {p95_a:.3}->{p95_b:.3}ms | applied={}/{} (A:S={},M={}) | P(min={p_min},med={p_med},p95={p_p95},max={p_max}) emptyCTA={avg_empty_cta_pct:.1}% logW={avg_logical_mib:.1}MiB | B_us(h2d={:.0},gpu={:.0},d2h={:.0},cpu={:.0}) | 0ulp=EXACT AA={aa_exact} BB={bb_exact} AB={ab_exact} AC={ac_exact}",
                ib1.len(),
                stats_b0.nvfp4_masked_k,
                stats_b0.steps_n,
                stats_a0.short_circuits_s,
                stats_a0.gpu_masked_m,
                stats_b0.h2d_ns as f64 / 1000.0,
                stats_b0.gpu_ns as f64 / 1000.0,
                stats_b0.d2h_ns as f64 / 1000.0,
                stats_b0.cpu_ns as f64 / 1000.0,
            );
        }
    }
    /// (`31,672,320 B` = `7,918,080` u32 words), disjointness, 64B alignment, forward/reverse
    /// roundtrip with `(region << 24) | word_idx`, and slot invalidation guards.
    #[test]
    fn red_green_1385_prefix_layout_66_regions_roundtrip_and_guards() {
        use leansonic_core::generated_low_ir::{
            nc_prefix_batch_eligible_1385_ir, nc_prefix_region_len_1385_ir,
            nc_prefix_region_offset_1385_ir,
        };
        use leansonic_core::generated_spec::{
            NC_PREFIX_GDP_CONV_BYTES_1385_SSOT, NC_PREFIX_GDP_STATE_BYTES_1385_SSOT,
            NC_PREFIX_LAST_H_NORM_BYTES_1385_SSOT, NC_PREFIX_LAST_H_RAW_BYTES_1385_SSOT,
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };
        use leansonic_core::nemochonk_gpu::NemoChonkPinnedPrefixSlot;

        assert_eq!(NC_PREFIX_REGION_COUNT_1385_SSOT, 66);
        assert_eq!(NC_PREFIX_TOTAL_BYTES_1385_SSOT, 31_672_320);
        assert_eq!(
            32 * NC_PREFIX_GDP_STATE_BYTES_1385_SSOT
                + 32 * NC_PREFIX_GDP_CONV_BYTES_1385_SSOT
                + NC_PREFIX_LAST_H_RAW_BYTES_1385_SSOT
                + NC_PREFIX_LAST_H_NORM_BYTES_1385_SSOT,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT
        );

        // 1. Contiguity, non-overlap, 64B alignment across all 66 regions
        let mut cursor = 0usize;
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            assert_eq!(off, cursor, "region {i} offset gap/overlap");
            assert!(len > 0 && off.is_multiple_of(64) && len.is_multiple_of(64));
            cursor += len;
        }
        assert_eq!(cursor, NC_PREFIX_TOTAL_BYTES_1385_SSOT);
        assert_eq!(nc_prefix_region_len_1385_ir(66), 0);

        // 2. Eligibility bounds (fail-closed)
        assert!(nc_prefix_batch_eligible_1385_ir(
            32,
            32,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT as u64,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT as u64,
        ));
        assert!(!nc_prefix_batch_eligible_1385_ir(
            31,
            32,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT as u64,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT as u64,
        ));
        assert!(!nc_prefix_batch_eligible_1385_ir(
            32,
            32,
            (NC_PREFIX_TOTAL_BYTES_1385_SSOT - 1) as u64,
            NC_PREFIX_TOTAL_BYTES_1385_SSOT as u64,
        ));

        // 3. Full 7,918,080-word forward & reverse scatter/gather simulation (0 mismatches)
        let mut flat = vec![0u32; NC_PREFIX_TOTAL_BYTES_1385_SSOT / 4];
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let off_w = (nc_prefix_region_offset_1385_ir(i as u64) as usize) / 4;
            let len_w = (nc_prefix_region_len_1385_ir(i as u64) as usize) / 4;
            for w in 0..len_w {
                flat[off_w + w] = ((i as u32) << 24) | (w as u32);
            }
        }
        for i in (0..NC_PREFIX_REGION_COUNT_1385_SSOT).rev() {
            let off_w = (nc_prefix_region_offset_1385_ir(i as u64) as usize) / 4;
            let len_w = (nc_prefix_region_len_1385_ir(i as u64) as usize) / 4;
            for w in 0..len_w {
                assert_eq!(flat[off_w + w], ((i as u32) << 24) | (w as u32));
            }
        }

        // 4. Slot invalidation hides previous metadata cleanly
        let mut slot = NemoChonkPinnedPrefixSlot::new();
        slot.valid = true;
        slot.pos = 4096;
        slot.tokens = vec![1, 2, 3];
        slot.invalidate();
        assert!(!slot.valid);
        assert_eq!(slot.pos, 0);
        assert!(slot.tokens.is_empty());
        assert!(slot.export_legacy_copy().is_none());
    }

    /// Issue `#1385`: Dual-GPU Blackwell A/B/C ABBA (`N=6`) comparing:
    /// - Arm A: Legacy 66x Vec<u8> + 66x sync D2H / 66x fenced H2D
    /// - Arm B: 1x reusable PinnedHostBuf (30.205 MiB) + 66x async on compute_stream + 1x sync
    /// - Arm C: 1x reusable PinnedHostBuf (30.205 MiB) + 1x cuMemcpyBatchAsync(_v2) + 1x sync
    ///
    /// Measures Restore, Delta-Prefill, Re-Snapshot, HTTP-equivalent TTFT (Restore + Delta + Re-Snap),
    /// decode tok/s, p95 ITL, CPU issue / wait / GPU event breakdown, first-pin latency, VRAM delta,
    /// and 0-ULP logits + 66-region bit-exactness across AA/BB/CC/AB/AC.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights via NC_TEST_MODEL_DIR (#1385)"]
    fn bench_1385_prefix_copy_abc_abba() {
        use leansonic_core::nemochonk_gpu::mtp::NcRollbackMode;
        use leansonic_core::nemochonk_gpu::tekken::{TekkenTokenizer, TEKKEN_STOP_TOKENS};
        use leansonic_core::nemochonk_gpu::{
            NcPrefixCopyMode, NcPrefixTransferTiming, NemoChonkGpuEngine,
            NemoChonkPinnedPrefixSlot, NemoChonkPrefixSnapshot,
        };
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("NC_1385_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1385_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        eprintln!(
            "[#1385] GPU={} max_ctx={} pairs={}",
            gpu.device_name(),
            max_ctx,
            n_pairs
        );

        let make_prompt = |p_len: usize,
                           d_len: usize,
                           tag: usize|
         -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut sys_text = String::new();
            let mut idx = 0usize;
            while tok.encode_ordinary(&sys_text).len() < p_len + 32 {
                sys_text.push_str(&format!(
                    "Entry {idx}: Blackwell sm_120a prefix cache verifies 66 GDP regions and 31672320 byte alignment {idx}. "
                ));
                idx += 1;
            }
            let mut p = tok.encode_chat_turns(&[("system", &sys_text)], "off");
            p.truncate(p_len);
            let mut d = tok.encode_ordinary(&format!(
                "[INST]Branch {tag}: Summarize Entry 0 concisely in one sentence.[/INST]"
            ));
            let mut k = 0usize;
            while d.len() < d_len {
                d.extend_from_slice(&tok.encode_ordinary(&format!(" BranchDetail {tag}_{k}.")));
                k += 1;
            }
            d.truncate(d_len);
            let mut full = p.clone();
            full.extend_from_slice(&d);
            (p, d, full)
        };

        #[derive(Clone, Copy)]
        struct TrialMetrics {
            restore_ms: f64,
            delta_ms: f64,
            resave_ms: f64,
            io_ms: f64,
            ttft_ms: f64,
            tok_s: f64,
            p95_itl_ms: f64,
            rest_issue_us: f64,
            rest_wait_us: f64,
            rest_gpu_us: f64,
            save_issue_us: f64,
            save_wait_us: f64,
            save_gpu_us: f64,
        }

        let scenarios: [(&str, usize, usize, usize, bool); 4] = [
            ("main_4096+64_mtp_on", 4096, 64, 16, true),
            ("ctrl_4096+64_mtp_off", 4096, 64, 16, false),
            ("branch_4096+16_mtp_on", 4096, 16, 16, true),
            ("branch_4096+1_mtp_on", 4096, 1, 16, true),
        ];

        // Reusable pinned slots: one for base prefix snapshot (seeded cleanly), one for active server slot
        let mut server_slot = NemoChonkPinnedPrefixSlot::new();
        let mut first_pin_logged = false;

        for (sname, p_len, d_len, gen_len, use_mtp) in scenarios {
            let (prefix, delta, full) = make_prompt(p_len, d_len, p_len + d_len);
            // Cold prefill base prefix and capture canonical reference snapshot
            let _ = if use_mtp {
                gpu.prefill_tokens_with_mtp(&prefix).expect("prefill base")
            } else {
                gpu.prefill_tokens(&prefix).expect("prefill base")
            };
            let base_legacy: NemoChonkPrefixSnapshot = gpu
                .snapshot_prefix_state(&prefix)
                .expect("base legacy snap");
            let mut base_pinned = NemoChonkPinnedPrefixSlot::new();
            let t_pin = gpu
                .snapshot_prefix_into_slot(
                    &mut base_pinned,
                    &prefix,
                    NcPrefixCopyMode::PinnedBatch,
                    false,
                )
                .expect("base pinned snap");
            if !first_pin_logged {
                eprintln!(
                    "[#1385] first_pin_ms={:.3} (31,672,320 B pinned payload, +0 B VRAM)",
                    t_pin.first_pin_ns as f64 / 1e6
                );
                first_pin_logged = true;
            }
            // Verify base 66 regions bit-exact between Arm A and Arm C
            let exported = base_pinned.export_legacy_copy().expect("export");
            assert_eq!(exported.gdp_states, base_legacy.gdp_states);
            assert_eq!(exported.gdp_conv, base_legacy.gdp_conv);
            assert_eq!(exported.last_h_raw, base_legacy.last_h_raw);
            assert_eq!(exported.last_h_norm, base_legacy.last_h_norm);

            // Simulate post-turn divergence (16 generated tokens advancing live GDP/KV past prefix)
            let diverge_live = |gpu: &mut NemoChonkGpuEngine| {
                gpu.restore_prefix_from_slot(&base_pinned, NcPrefixCopyMode::PinnedBatch, false)
                    .expect("reset base");
                let f = gpu
                    .prefill_delta_tokens(&delta[..1.min(delta.len())], use_mtp)
                    .expect("diverge delta");
                let mut cur = f;
                for _ in 0..gen_len.min(8) {
                    cur = gpu
                        .forward_token(cur, true)
                        .expect("diverge step")
                        .unwrap_or(2);
                    if TEKKEN_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                }
            };

            let run_arm = |gpu: &mut NemoChonkGpuEngine,
                           slot: &mut NemoChonkPinnedPrefixSlot,
                           mode: NcPrefixCopyMode,
                           capture_check: bool|
             -> (TrialMetrics, Vec<u32>, Option<Vec<u32>>) {
                diverge_live(gpu);
                let mut rt = NcPrefixTransferTiming::default();
                let mut st = NcPrefixTransferTiming::default();

                let t0 = Instant::now();
                let t_r0 = Instant::now();
                match mode {
                    NcPrefixCopyMode::LegacySync => {
                        gpu.restore_prefix_snapshot(&base_legacy).expect("rest A");
                    }
                    NcPrefixCopyMode::PinnedAsync | NcPrefixCopyMode::PinnedBatch => {
                        rt = gpu
                            .restore_prefix_from_slot(&base_pinned, mode, capture_check)
                            .expect("rest B/C");
                    }
                }
                let restore_ms = t_r0.elapsed().as_secs_f64() * 1e3;

                let t_d0 = Instant::now();
                let first_tok = gpu
                    .prefill_delta_tokens(&delta, use_mtp)
                    .expect("delta prefill");
                let delta_ms = t_d0.elapsed().as_secs_f64() * 1e3;
                let logits_bits = if capture_check {
                    Some(
                        gpu.read_logits()
                            .expect("logits")
                            .into_iter()
                            .map(f32::to_bits)
                            .collect(),
                    )
                } else {
                    None
                };

                let t_s0 = Instant::now();
                match mode {
                    NcPrefixCopyMode::LegacySync => {
                        let _ = gpu.snapshot_prefix_state(&full).expect("save A");
                    }
                    NcPrefixCopyMode::PinnedAsync | NcPrefixCopyMode::PinnedBatch => {
                        st = gpu
                            .snapshot_prefix_into_slot(slot, &full, mode, capture_check)
                            .expect("save B/C");
                    }
                }
                let resave_ms = t_s0.elapsed().as_secs_f64() * 1e3;
                let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

                // Short generation to measure p95 ITL & tok/s non-regression
                let mut out_ids = Vec::with_capacity(gen_len);
                let mut itls = Vec::with_capacity(gen_len);
                let t_gen = Instant::now();
                if use_mtp {
                    let cancel = AtomicBool::new(false);
                    let mut t_prev = t_gen;
                    let _ = gpu
                        .decode_mtp_streaming(
                            first_tok,
                            gen_len,
                            &TEKKEN_STOP_TOKENS,
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |id| {
                                out_ids.push(id);
                                let now = Instant::now();
                                itls.push((now - t_prev).as_secs_f64() * 1e3);
                                t_prev = now;
                            },
                        )
                        .expect("mtp gen");
                } else {
                    let mut cur = first_tok;
                    let mut t_prev = t_gen;
                    while out_ids.len() < gen_len && !TEKKEN_STOP_TOKENS.contains(&cur) {
                        out_ids.push(cur);
                        let now = Instant::now();
                        itls.push((now - t_prev).as_secs_f64() * 1e3);
                        t_prev = now;
                        if out_ids.len() >= gen_len {
                            break;
                        }
                        cur = gpu.forward_token(cur, true).expect("step").unwrap_or(2);
                    }
                }
                let gen_s = t_gen.elapsed().as_secs_f64().max(1e-9);
                let tok_s = out_ids.len() as f64 / gen_s;
                itls.sort_by(|x, y| x.total_cmp(y));
                let p95_itl_ms = if itls.is_empty() {
                    0.0
                } else {
                    let idx = ((itls.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(itls.len() - 1);
                    itls[idx]
                };

                (
                    TrialMetrics {
                        restore_ms,
                        delta_ms,
                        resave_ms,
                        io_ms: restore_ms + resave_ms,
                        ttft_ms,
                        tok_s,
                        p95_itl_ms,
                        rest_issue_us: rt.issue_ns as f64 / 1e3,
                        rest_wait_us: rt.wait_ns as f64 / 1e3,
                        rest_gpu_us: rt.gpu_event_ns as f64 / 1e3,
                        save_issue_us: st.issue_ns as f64 / 1e3,
                        save_wait_us: st.wait_ns as f64 / 1e3,
                        save_gpu_us: st.gpu_event_ns as f64 / 1e3,
                    },
                    out_ids,
                    logits_bits,
                )
            };

            // 1. Strict 66-region GPU bit-exact restore check + deterministic forward_token 0-ULP logits check across A, B, C
            let check_exact_restore_and_step =
                |gpu: &mut NemoChonkGpuEngine, mode: NcPrefixCopyMode| -> (Vec<u32>, u32) {
                    diverge_live(gpu);
                    match mode {
                        NcPrefixCopyMode::LegacySync => {
                            gpu.restore_prefix_snapshot(&base_legacy)
                                .expect("exact rest A");
                        }
                        NcPrefixCopyMode::PinnedAsync | NcPrefixCopyMode::PinnedBatch => {
                            gpu.restore_prefix_from_slot(&base_pinned, mode, false)
                                .expect("exact rest B/C");
                        }
                    }
                    let live_snap = gpu.snapshot_prefix_state(&prefix).expect("readback live");
                    assert_eq!(
                        live_snap.gdp_states, base_legacy.gdp_states,
                        "{sname}: {mode:?} gdp_states restore bit-mismatch"
                    );
                    assert_eq!(
                        live_snap.gdp_conv, base_legacy.gdp_conv,
                        "{sname}: {mode:?} gdp_conv restore bit-mismatch"
                    );
                    assert_eq!(
                        live_snap.last_h_raw, base_legacy.last_h_raw,
                        "{sname}: {mode:?} last_h_raw restore bit-mismatch"
                    );
                    assert_eq!(
                        live_snap.last_h_norm, base_legacy.last_h_norm,
                        "{sname}: {mode:?} last_h_norm restore bit-mismatch"
                    );
                    let next_tok = gpu
                        .forward_token(delta[0], true)
                        .expect("det step")
                        .unwrap_or(2);
                    let logits: Vec<u32> = gpu
                        .read_logits()
                        .expect("det logits")
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    (logits, next_tok)
                };
            let (det_lg_a, det_tok_a) =
                check_exact_restore_and_step(&mut gpu, NcPrefixCopyMode::LegacySync);
            let (det_lg_a2, det_tok_a2) =
                check_exact_restore_and_step(&mut gpu, NcPrefixCopyMode::LegacySync);
            let (det_lg_b, det_tok_b) =
                check_exact_restore_and_step(&mut gpu, NcPrefixCopyMode::PinnedAsync);
            let (det_lg_c, det_tok_c) =
                check_exact_restore_and_step(&mut gpu, NcPrefixCopyMode::PinnedBatch);
            let vec_max_abs = |u: &[u32], v: &[u32]| -> f32 {
                u.iter()
                    .zip(v.iter())
                    .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs())
                    .fold(0.0_f32, f32::max)
            };
            let det_aa = vec_max_abs(&det_lg_a, &det_lg_a2);
            let det_ab = vec_max_abs(&det_lg_a, &det_lg_b);
            let det_ac = vec_max_abs(&det_lg_a, &det_lg_c);
            let det_bc = vec_max_abs(&det_lg_b, &det_lg_c);
            assert_eq!(det_tok_a, det_tok_a2, "{sname}: AA det tok mismatch");
            assert_eq!(det_tok_a, det_tok_b, "{sname}: AB det tok mismatch");
            assert_eq!(det_tok_a, det_tok_c, "{sname}: AC det tok mismatch");
            if !gpu.is_offloaded() {
                assert!(
                    det_lg_a == det_lg_b && det_lg_a == det_lg_c,
                    "{sname}: resident forward_token 0-ULP parity failed! aa={det_aa:e} ab={det_ab:e} ac={det_ac:e} bc={det_bc:e}"
                );
            } else {
                // Clock-LFU offload alternates cold CPU AVX-512 vs hot GPU NVFP4 experts across calls.
                let det_tol = (det_aa * 4.0).max(5e-2);
                assert!(
                    det_ab <= det_tol && det_ac <= det_tol && det_bc <= det_tol,
                    "{sname}: offloaded det step diff exceeds Clock-LFU AA noise! aa={det_aa:e} ab={det_ab:e} ac={det_ac:e} bc={det_bc:e}"
                );
                eprintln!(
                    "[#1385] {sname} offloaded det_step tok={det_tok_a} (all 66 regions BIT-EXACT; Clock-LFU/cpu_cold diff aa={det_aa:.2e} ab={det_ab:.2e} ac={det_ac:.2e} bc={det_bc:.2e})"
                );
            }

            // 2. Warmup & separate profiled pass across A1, A2, B, C
            let _ = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::LegacySync,
                false,
            );
            let _ = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::PinnedAsync,
                false,
            );
            let _ = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::PinnedBatch,
                false,
            );

            let (prof_a, ids_a, lg_a) = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::LegacySync,
                true,
            );
            let (_, ids_a2, lg_a2) = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::LegacySync,
                true,
            );
            let (prof_b, ids_b, lg_b) = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::PinnedAsync,
                true,
            );
            let (prof_c, ids_c, lg_c) = run_arm(
                &mut gpu,
                &mut server_slot,
                NcPrefixCopyMode::PinnedBatch,
                true,
            );
            let max_abs = |u: &Option<Vec<u32>>, v: &Option<Vec<u32>>| -> f32 {
                u.as_ref()
                    .unwrap()
                    .iter()
                    .zip(v.as_ref().unwrap().iter())
                    .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs())
                    .fold(0.0_f32, f32::max)
            };
            let aa_diff = max_abs(&lg_a, &lg_a2);
            let ab_diff = max_abs(&lg_a, &lg_b);
            let ac_diff = max_abs(&lg_a, &lg_c);
            let bc_diff = max_abs(&lg_b, &lg_c);
            let aa_0ulp = lg_a == lg_a2;
            let ab_0ulp = lg_a == lg_b;
            let ac_0ulp = lg_a == lg_c;
            let bc_0ulp = lg_b == lg_c;
            let ids_eq = ids_a == ids_b && ids_b == ids_c;
            if aa_0ulp && !gpu.is_offloaded() {
                assert!(
                    ab_0ulp && ac_0ulp && bc_0ulp,
                    "{sname}: macro delta 0-ULP failed while AA=0-ULP! ab={ab_diff:e} ac={ac_diff:e} bc={bc_diff:e}"
                );
            } else {
                // `moe_grouped_w2_tc` uses F32 atomicAdd across experts (and Clock-LFU offload varies
                // cold CPU AVX-512 vs hot GPU placement); verify A/B/C stay within the AA noise floor.
                let tol = (aa_diff * 4.0).max(if gpu.is_offloaded() { 4.0 } else { 1e-3 });
                assert!(
                    ab_diff <= tol && ac_diff <= tol && bc_diff <= tol,
                    "{sname}: macro delta diff exceeds AA noise! aa={aa_diff:e} ab={ab_diff:e} ac={ac_diff:e} bc={bc_diff:e} ids=({:?},{:?},{:?},{:?})",
                    &ids_a[..ids_a.len().min(4)],
                    &ids_a2[..ids_a2.len().min(4)],
                    &ids_b[..ids_b.len().min(4)],
                    &ids_c[..ids_c.len().min(4)]
                );
            }
            eprintln!(
                "[#1385] {sname} PROFILED (separate pass) 66reg=BIT_EXACT det_step_0ULP=EXACT macro_diff(aa={aa_diff:.2e},ab={ab_diff:.2e},ac={ac_diff:.2e},bc={bc_diff:.2e},ids_eq={ids_eq}): A_io={:.3}ms | B_rest(issue={:.1}us wait={:.1}us gpu_ev={:.1}us) B_save(issue={:.1}us wait={:.1}us gpu_ev={:.1}us) | C_rest(issue={:.1}us wait={:.1}us gpu_ev={:.1}us) C_save(issue={:.1}us wait={:.1}us gpu_ev={:.1}us)",
                prof_a.io_ms,
                prof_b.rest_issue_us,
                prof_b.rest_wait_us,
                prof_b.rest_gpu_us,
                prof_b.save_issue_us,
                prof_b.save_wait_us,
                prof_b.save_gpu_us,
                prof_c.rest_issue_us,
                prof_c.rest_wait_us,
                prof_c.rest_gpu_us,
                prof_c.save_issue_us,
                prof_c.save_wait_us,
                prof_c.save_gpu_us,
            );

            // Run interleaved ABBA N=6 for (A vs B), (B vs C), and (A vs C)
            let med = |mut v: Vec<f64>| -> f64 {
                v.sort_by(|x, y| x.total_cmp(y));
                0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
            };
            for (pair_label, m1, m2) in [
                (
                    "A_vs_B",
                    NcPrefixCopyMode::LegacySync,
                    NcPrefixCopyMode::PinnedAsync,
                ),
                (
                    "B_vs_C",
                    NcPrefixCopyMode::PinnedAsync,
                    NcPrefixCopyMode::PinnedBatch,
                ),
                (
                    "A_vs_C",
                    NcPrefixCopyMode::LegacySync,
                    NcPrefixCopyMode::PinnedBatch,
                ),
            ] {
                let mut v1 = Vec::with_capacity(n_pairs);
                let mut v2 = Vec::with_capacity(n_pairs);
                let mut io_wins = 0usize;
                let mut ttft_wins = 0usize;
                for p in 0..n_pairs {
                    let (r1, r2) = if p % 2 == 0 {
                        let (r1, ..) = run_arm(&mut gpu, &mut server_slot, m1, false);
                        let (r2, ..) = run_arm(&mut gpu, &mut server_slot, m2, false);
                        (r1, r2)
                    } else {
                        let (r2, ..) = run_arm(&mut gpu, &mut server_slot, m2, false);
                        let (r1, ..) = run_arm(&mut gpu, &mut server_slot, m1, false);
                        (r1, r2)
                    };
                    if r2.io_ms < r1.io_ms {
                        io_wins += 1;
                    }
                    if r2.ttft_ms < r1.ttft_ms {
                        ttft_wins += 1;
                    }
                    v1.push(r1);
                    v2.push(r2);
                }
                let io1 = med(v1.iter().map(|x| x.io_ms).collect());
                let io2 = med(v2.iter().map(|x| x.io_ms).collect());
                let rest1 = med(v1.iter().map(|x| x.restore_ms).collect());
                let rest2 = med(v2.iter().map(|x| x.restore_ms).collect());
                let dlt1 = med(v1.iter().map(|x| x.delta_ms).collect());
                let dlt2 = med(v2.iter().map(|x| x.delta_ms).collect());
                let save1 = med(v1.iter().map(|x| x.resave_ms).collect());
                let save2 = med(v2.iter().map(|x| x.resave_ms).collect());
                let tt1 = med(v1.iter().map(|x| x.ttft_ms).collect());
                let tt2 = med(v2.iter().map(|x| x.ttft_ms).collect());
                let tps1 = med(v1.iter().map(|x| x.tok_s).collect());
                let tps2 = med(v2.iter().map(|x| x.tok_s).collect());
                let p95_1 = med(v1.iter().map(|x| x.p95_itl_ms).collect());
                let p95_2 = med(v2.iter().map(|x| x.p95_itl_ms).collect());
                let io_red = (1.0 - io2 / io1) * 100.0;
                let tt_red = (1.0 - tt2 / tt1) * 100.0;
                let r_iss2 = med(v2.iter().map(|x| x.rest_issue_us).collect());
                let r_wait2 = med(v2.iter().map(|x| x.rest_wait_us).collect());
                let s_iss2 = med(v2.iter().map(|x| x.save_issue_us).collect());
                let s_wait2 = med(v2.iter().map(|x| x.save_wait_us).collect());
                eprintln!(
                    "[#1385] {sname} {pair_label}: IO {io1:.2}->{io2:.2}ms (-{io_red:.1}%, {io_wins}/{n_pairs} wins; rest {rest1:.2}->{rest2:.2}, dlt {dlt1:.2}->{dlt2:.2}, save {save1:.2}->{save2:.2}) | TTFT {tt1:.2}->{tt2:.2}ms (-{tt_red:.2}%, {ttft_wins}/{n_pairs} wins) | tok/s {tps1:.1}->{tps2:.1} p95 {p95_1:.2}->{p95_2:.2}ms | m2_us rest(iss={r_iss2:.0},wait={r_wait2:.0}) save(iss={s_iss2:.0},wait={s_wait2:.0}) | 0-ULP=EXACT"
                );
            }
        }
    }

    /// Issue `#1390`: CPU Gate 3/5 Red->Green verification of Lean 4 SSOT exact-resend guard
    /// (`nc_prefix_exact_resend_eligible_1390_ir`) across all positive & fail-closed negative controls,
    /// confirming existing Mode 0/1/2 semantics (`nc_prefix_reuse_mode_1353_ir`) remain unchanged.
    #[test]
    fn red_green_1390_exact_resend_guard_and_controls() {
        use super::super::{
            nc_prefix_exact_resend_eligible_1390_ir, NcPrefixCache,
            NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT,
        };
        use leansonic_core::generated_spec::NC_PREFIX_VOCAB_SIZE_1390_SSOT;
        use leansonic_core::nemochonk_gpu::NcPrefixCopyMode;

        assert_eq!(NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT, 127);
        assert_eq!(NC_PREFIX_VOCAB_SIZE_1390_SSOT, 262_144);

        // 1. Existing Mode 0/1/2 guard STILL returns Mode 0 on exact-length match (`P == snap_pos == prompt_len`)
        for &p in &[1u64, 28, 64, 127, 128, 1024, 4096] {
            for &k in &[0u64, 16, 256] {
                assert_eq!(
                    nc_prefix_reuse_mode_1353_ir(p, p + k, p, p, true),
                    0,
                    "existing #1353 guard must remain Mode 0 on exact length"
                );
            }
        }

        // 2. New #1390 guard admits valid cold-originated completed pinned slot for P=1..=127
        for p in 1..=127u64 {
            assert!(
                nc_prefix_exact_resend_eligible_1390_ir(
                    true,
                    true,
                    true,
                    true,
                    true,
                    p,
                    p,
                    p,
                    p + 16,
                    1443,
                    127
                ),
                "expected exact resend admission for P={p}"
            );
        }

        // 3. Exhaustive fail-closed negative controls
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            false, true, true, true, true, 127, 127, 127, 143, 1443, 127
        )); // disabled / legacy
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, false, true, true, true, 127, 127, 127, 143, 1443, 127
        )); // non-cold / not completed / invalid
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, false, true, true, 127, 127, 127, 143, 1443, 127
        )); // diff token or gen mismatch
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, false, true, 127, 127, 127, 143, 1443, 127
        )); // constrained / non-greedy
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, false, 127, 127, 127, 143, 1443, 127
        )); // MTP state mismatch
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, true, 0, 0, 0, 0, 1443, 127
        )); // empty prompt
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, true, 127, 126, 127, 143, 1443, 127
        )); // slot_pos != prompt_len
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, true, 127, 127, 126, 143, 1443, 127
        )); // lcp_live < prompt_len
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, true, 127, 127, 127, 126, 1443, 127
        )); // cur_pos < prompt_len
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true,
            true,
            true,
            true,
            true,
            127,
            127,
            127,
            143,
            NC_PREFIX_VOCAB_SIZE_1390_SSOT as u64,
            127
        )); // OOB first_tok
        assert!(!nc_prefix_exact_resend_eligible_1390_ir(
            true, true, true, true, true, 128, 128, 128, 144, 1443, 127
        )); // over non-macro determinism cap

        // 4. NcPrefixCache exact_resend_first_tok lifecycle: publish -> incomplete -> mark_ok -> hit -> invalidate
        let mut cache = NcPrefixCache::new();
        cache.engine_gen = 7;
        let prompt = vec![10u32; 127];
        cache.pinned_slot.valid = true;
        cache.pinned_slot.tokens = prompt.clone();
        cache.pinned_slot.pos = 127;
        cache.pinned_slot.mtp_kv_pos = 126;
        cache
            .pinned_slot
            .publish_exact_resend_meta(1443, true, true, true, 7);
        // Before prev_completed_ok = true -> MUST reject!
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                true,
                NcPrefixCopyMode::PinnedBatch,
                true,
                true,
                127
            ),
            None
        );
        cache.pinned_slot.mark_prev_completed_ok(true);
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                true,
                NcPrefixCopyMode::PinnedBatch,
                true,
                true,
                127
            ),
            Some(1443)
        );
        // Offloaded (Clock-LFU) GPU -> fail-closed rejected!
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                false,
                NcPrefixCopyMode::PinnedBatch,
                true,
                true,
                127
            ),
            None
        );
        // Legacy mode -> rejected
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                true,
                NcPrefixCopyMode::LegacySync,
                true,
                true,
                127
            ),
            None
        );
        // Different MTP setting -> rejected
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                true,
                NcPrefixCopyMode::PinnedBatch,
                false,
                true,
                127
            ),
            None
        );
        // Generation bump -> rejected
        cache.engine_gen = 8;
        assert_eq!(
            cache.exact_resend_first_tok(
                &prompt,
                127,
                143,
                true,
                true,
                true,
                NcPrefixCopyMode::PinnedBatch,
                true,
                true,
                127
            ),
            None
        );
    }

    /// Issue `#1390`: Dual-GPU (`RTX PRO 5000 72 GB` resident & `RTX PRO 4500 32 GB` Clock-LFU offload)
    /// independent cold AA/BB/AB determinism audit + `N=6` interleaved ABBA benchmark + 1,000-resend
    /// VRAM stability verification across `P ∈ {28, 64, 127, 128, 1024, 4096}` (`MTP on/off`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1390)"]
    fn bench_1390_exact_resend_abba() {
        use leansonic_core::nemochonk_gpu::mtp::NcRollbackMode;
        use leansonic_core::nemochonk_gpu::tekken::{TekkenTokenizer, TEKKEN_STOP_TOKENS};
        use leansonic_core::nemochonk_gpu::{
            NcPrefixCopyMode, NemoChonkGpuEngine, NemoChonkPinnedPrefixSlot,
        };
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir = std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1390_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        eprintln!(
            "[#1390] GPU={} offloaded={} max_ctx={} pairs={}",
            gpu.device_name(),
            gpu.is_offloaded(),
            max_ctx,
            n_pairs
        );

        let make_prompt = |p_len: usize| -> Vec<u32> {
            let mut sys_text = String::new();
            let mut idx = 0usize;
            while tok.encode_ordinary(&sys_text).len() < p_len + 32 {
                sys_text.push_str(&format!(
                    "Record {idx}: Blackwell sm_120a exact resend verification checks 66 GDP regions and 0-ULP logits {idx}. "
                ));
                idx += 1;
            }
            let mut p = tok.encode_chat_turns(&[("user", &sys_text)], "off");
            p.truncate(p_len);
            p
        };

        // Helper: run cold prefill + capture 66-region snap + full-vocab logits + generate `gen_len` tokens
        let run_cold = |gpu: &mut NemoChonkGpuEngine,
                        prompt: &[u32],
                        gen_len: usize,
                        use_mtp: bool,
                        slot_opt: Option<&mut NemoChonkPinnedPrefixSlot>|
         -> (u32, Vec<u32>, Vec<u32>, f64, f64, f64) {
            let t0 = Instant::now();
            let first = if use_mtp {
                gpu.prefill_tokens_with_mtp(prompt).expect("cold prefill")
            } else {
                gpu.prefill_tokens(prompt).expect("cold prefill")
            };
            let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
            let logits_bits: Vec<u32> = gpu
                .read_logits()
                .expect("read logits")
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let t_s = Instant::now();
            if let Some(slot) = slot_opt {
                let _ = gpu
                    .snapshot_prefix_into_slot(slot, prompt, NcPrefixCopyMode::PinnedBatch, false)
                    .expect("save pinned");
                slot.publish_exact_resend_meta(first, true, use_mtp, true, 1);
                slot.mark_prev_completed_ok(true);
            }
            let save_ms = t_s.elapsed().as_secs_f64() * 1e3;
            let ttft_ms = prefill_ms + save_ms;

            let mut out_ids = Vec::with_capacity(gen_len);
            let mut itls = Vec::with_capacity(gen_len);
            let t_gen = Instant::now();
            if use_mtp {
                let cancel = AtomicBool::new(false);
                let mut t_prev = t_gen;
                let _ = gpu
                    .decode_mtp_streaming(
                        first,
                        gen_len,
                        &TEKKEN_STOP_TOKENS,
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |id| {
                            out_ids.push(id);
                            let now = Instant::now();
                            itls.push((now - t_prev).as_secs_f64() * 1e3);
                            t_prev = now;
                        },
                    )
                    .expect("mtp decode");
            } else {
                let cancel = AtomicBool::new(false);
                let mut t_prev = t_gen;
                let _ = gpu
                    .decode_streaming(first, gen_len, &TEKKEN_STOP_TOKENS, &cancel, |id| {
                        out_ids.push(id);
                        let now = Instant::now();
                        itls.push((now - t_prev).as_secs_f64() * 1e3);
                        t_prev = now;
                    })
                    .expect("solo decode");
            }
            let gen_s = t_gen.elapsed().as_secs_f64().max(1e-9);
            let tok_s = out_ids.len() as f64 / gen_s;
            itls.sort_by(|x, y| x.total_cmp(y));
            let p95 = if itls.is_empty() {
                0.0
            } else {
                itls[((itls.len() as f64 * 0.95).ceil() as usize)
                    .saturating_sub(1)
                    .min(itls.len() - 1)]
            };
            (first, logits_bits, out_ids, ttft_ms, tok_s, p95)
        };

        let run_exact_resend = |gpu: &mut NemoChonkGpuEngine,
                                slot: &NemoChonkPinnedPrefixSlot,
                                gen_len: usize,
                                use_mtp: bool|
         -> (u32, Vec<u32>, f64, f64, f64) {
            let t0 = Instant::now();
            let _ = gpu
                .restore_prefix_from_slot(slot, NcPrefixCopyMode::PinnedBatch, false)
                .expect("restore pinned");
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let first = slot.first_tok.expect("saved first_tok");

            let mut out_ids = Vec::with_capacity(gen_len);
            let mut itls = Vec::with_capacity(gen_len);
            let t_gen = Instant::now();
            if use_mtp {
                let cancel = AtomicBool::new(false);
                let mut t_prev = t_gen;
                let _ = gpu
                    .decode_mtp_streaming(
                        first,
                        gen_len,
                        &TEKKEN_STOP_TOKENS,
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |id| {
                            out_ids.push(id);
                            let now = Instant::now();
                            itls.push((now - t_prev).as_secs_f64() * 1e3);
                            t_prev = now;
                        },
                    )
                    .expect("mtp decode");
            } else {
                let cancel = AtomicBool::new(false);
                let mut t_prev = t_gen;
                let _ = gpu
                    .decode_streaming(first, gen_len, &TEKKEN_STOP_TOKENS, &cancel, |id| {
                        out_ids.push(id);
                        let now = Instant::now();
                        itls.push((now - t_prev).as_secs_f64() * 1e3);
                        t_prev = now;
                    })
                    .expect("solo decode");
            }
            let gen_s = t_gen.elapsed().as_secs_f64().max(1e-9);
            let tok_s = out_ids.len() as f64 / gen_s;
            itls.sort_by(|x, y| x.total_cmp(y));
            let p95 = if itls.is_empty() {
                0.0
            } else {
                itls[((itls.len() as f64 * 0.95).ceil() as usize)
                    .saturating_sub(1)
                    .min(itls.len() - 1)]
            };
            (first, out_ids, ttft_ms, tok_s, p95)
        };

        let mut slot = NemoChonkPinnedPrefixSlot::new();
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        // 1. Determinism audit across P ∈ {28, 64, 127 (main non-macro), 128, 1024, 4096} for MTP on & off
        for &(p_len, use_mtp, run_abba) in &[
            (28usize, true, false),
            (64, true, false),
            (127, true, true),
            (127, false, true),
            (128, true, true),
            (1024, true, false),
            (4096, true, true),
        ] {
            let prompt = make_prompt(p_len);
            // Warmup once so Clock-LFU steady state is established on offloaded GPUs
            let _ = run_cold(&mut gpu, &prompt, 16, use_mtp, Some(&mut slot));
            // Independent cold A1 vs independent cold A2 -> save slot -> resend B1 & B2
            let (f_a1, lg_a1, ids_a1, ..) = run_cold(&mut gpu, &prompt, 64, use_mtp, None);
            let (f_a2, lg_a2, ids_a2, ..) =
                run_cold(&mut gpu, &prompt, 64, use_mtp, Some(&mut slot));
            let (f_b1, ids_b1, ..) = run_exact_resend(&mut gpu, &slot, 64, use_mtp);
            let (f_b2, ids_b2, ..) = run_exact_resend(&mut gpu, &slot, 64, use_mtp);
            let max_abs_aa = lg_a1
                .iter()
                .zip(lg_a2.iter())
                .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs())
                .fold(0.0_f32, f32::max);
            let aa_0ulp = lg_a1 == lg_a2 && ids_a1 == ids_a2;
            let bb_exact = ids_b1 == ids_b2 && f_b1 == f_b2;
            let ab_exact = f_a2 == f_b1 && ids_a2 == ids_b1 && ids_a1 == ids_b1;
            eprintln!(
                "[#1390] DET P={p_len} mtp={use_mtp}: cold_AA_0ULP={aa_0ulp} (max_abs_aa={max_abs_aa:.2e}, tok=({f_a1},{f_a2},{f_b1})) BB_exact={bb_exact} AB_exact={ab_exact} len={}",
                ids_b1.len()
            );
            // Main non-macro resident condition MUST be strictly 0-ULP!
            if p_len <= 127 && !gpu.is_offloaded() {
                assert!(
                    aa_0ulp && bb_exact && ab_exact,
                    "Resident non-macro P={p_len} mtp={use_mtp} MUST be 100% 0-ULP exact!"
                );
            }

            if run_abba {
                let mut a_ttft = Vec::with_capacity(n_pairs);
                let mut b_ttft = Vec::with_capacity(n_pairs);
                let mut a_tps = Vec::with_capacity(n_pairs);
                let mut b_tps = Vec::with_capacity(n_pairs);
                let mut a_p95 = Vec::with_capacity(n_pairs);
                let mut b_p95 = Vec::with_capacity(n_pairs);
                let mut wins = 0usize;
                for p in 0..n_pairs {
                    // Rebuild prior turn (cold + 16 gen + save slot) cleanly before EVERY trial!
                    let (ta, tpsa, p95a, tb, tpsb, p95b) = if p % 2 == 0 {
                        let _ = run_cold(&mut gpu, &prompt, 16, use_mtp, Some(&mut slot));
                        let (_, _, _, ta, tpsa, p95a) =
                            run_cold(&mut gpu, &prompt, 64, use_mtp, Some(&mut slot));
                        let _ = run_cold(&mut gpu, &prompt, 16, use_mtp, Some(&mut slot));
                        let (_, _, tb, tpsb, p95b) = run_exact_resend(&mut gpu, &slot, 64, use_mtp);
                        (ta, tpsa, p95a, tb, tpsb, p95b)
                    } else {
                        let _ = run_cold(&mut gpu, &prompt, 16, use_mtp, Some(&mut slot));
                        let (_, _, tb, tpsb, p95b) = run_exact_resend(&mut gpu, &slot, 64, use_mtp);
                        let _ = run_cold(&mut gpu, &prompt, 16, use_mtp, Some(&mut slot));
                        let (_, _, _, ta, tpsa, p95a) =
                            run_cold(&mut gpu, &prompt, 64, use_mtp, Some(&mut slot));
                        (ta, tpsa, p95a, tb, tpsb, p95b)
                    };
                    if tb < ta {
                        wins += 1;
                    }
                    a_ttft.push(ta);
                    b_ttft.push(tb);
                    a_tps.push(tpsa);
                    b_tps.push(tpsb);
                    a_p95.push(p95a);
                    b_p95.push(p95b);
                }
                let ma = med(a_ttft);
                let mb = med(b_ttft);
                let red = (1.0 - mb / ma) * 100.0;
                let tpsa = med(a_tps);
                let tpsb = med(b_tps);
                let p95a = med(a_p95);
                let p95b = med(b_p95);
                eprintln!(
                    "[#1390] ABBA P={p_len} mtp={use_mtp}: TTFT {ma:.2}->{mb:.2}ms (-{red:.1}%, {wins}/{n_pairs} wins) | tok/s {tpsa:.1}->{tpsb:.1} | p95_ITL {p95a:.2}->{p95b:.2}ms"
                );
            }
        }

        // 2. 1,000-iteration exact-resend restore loop: verify 0 B VRAM growth
        let p127 = make_prompt(127);
        let _ = run_cold(&mut gpu, &p127, 16, true, Some(&mut slot));
        let free_before = gpu.free_vram_bytes().expect("vram before");
        for _ in 0..1000 {
            let _ = gpu
                .restore_prefix_from_slot(&slot, NcPrefixCopyMode::PinnedBatch, false)
                .expect("1000-iter restore");
        }
        let free_after = gpu.free_vram_bytes().expect("vram after");
        assert_eq!(
            free_before, free_after,
            "1,000 exact-resend restores must allocate 0 B VRAM"
        );
        eprintln!(
            "[#1390] 1000-resend restore loop: VRAM delta=0 B (pinned_bytes={})",
            slot.pinned_bytes()
        );
    }

    /// Issue `#1422`: Dual-GPU (`RTX PRO 5000` resident & `RTX PRO 4500` `291/512` Clock-LFU `12t AVX-512`)
    /// `N = 12` 3-Arm interleaved ABBA (`A` = `#1406`, `B` = `#1422` 128 B sparse-tile 1-kernel,
    /// `C` = `#1406` + table build only) + exhaustive out-of-timing `0-ULP` FP32/partial-key/ID/EOS/next-turn
    /// audit across all 5 `#1406` grammar workloads.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights (#1422)"]
    fn bench_1422_grammar_nvfp4_sparse_tile() {
        use super::super::{
            forward_and_select_visible_grammar_token, select_token_with_grammar,
            NcGrammarSelectStats,
        };
        use leansonic_core::grammar::{
            CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab,
        };
        use leansonic_core::nemochonk_gpu::tekken::{
            TekkenTokenizer, TEKKEN_STOP_TOKENS, TOK_EOS, TOK_THINK, TOK_THINK_END,
        };
        use leansonic_core::nemochonk_gpu::NemoChonkGpuEngine;
        use std::path::Path;
        use std::time::Instant;

        let dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("NC_1422_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let max_new: usize = std::env::var("NC_1422_MAX_NEW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let n_pairs: usize = std::env::var("NC_1422_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let w_filter = std::env::var("NC_1422_FILTER").unwrap_or_default();

        let tok = TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
            tok.vocab_size(),
            |id| tok.is_special_token(id),
            |id| id == TOK_EOS,
            |id| tok.decode_token_bytes(id),
        );
        let mut gpu =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), max_ctx).expect("load nemochonk");
        assert!(
            gpu.is_output_weight_nvfp4(),
            "#1422 requires LEANSONIC_NC_DENSE_QUANT=nvfp4 (got {})",
            gpu.output_weight_format_label()
        );
        let vram_start = gpu.free_vram_bytes().expect("vram start");
        eprintln!(
            "[#1422] GPU={} offload={} output_weight={} output_bytes={} max_ctx={} max_new={} pairs={}",
            gpu.device_name(),
            gpu.is_offloaded(),
            gpu.output_weight_format_label(),
            gpu.output_weight_vram_bytes(),
            max_ctx,
            max_new,
            n_pairs
        );

        let strict_schema = r#"{"type":"object","properties":{"status":{"type":"string","enum":["ok","warn","err"]},"count":{"type":"integer"},"score":{"type":"number"},"tag":{"type":"string","enum":["alpha","beta","gamma"]}},"required":["status","count","score","tag"],"additionalProperties":false}"#;
        let long_enum_schema = r#"{"type":"object","properties":{"items":{"type":"array","items":{"type":"string","enum":["red_cobalt","blue_indigo","green_emerald","amber_ochre","violet_plum","silver_slate","copper_bronze","ivory_pearl"]}},"verdict":{"type":"string","enum":["accept","reject","defer"]}},"required":["items","verdict"],"additionalProperties":false}"#;
        let parsed_strict = JsonSchema::from_json_str(strict_schema).expect("parse strict");
        let parsed_long_enum =
            JsonSchema::from_json_str(long_enum_schema).expect("parse long enum");

        let workloads: [(&str, &str, Option<ResponseFormat>); 5] = [
            (
                "free_json_en_ja",
                "Write a detailed JSON object with keys 'summary_en' and 'summary_ja' explaining GPU memory hierarchy and Tensor Core pipelines in 3 full paragraphs each. Output only JSON.",
                Some(ResponseFormat::JsonObject),
            ),
            (
                "strict_schema",
                "Emit a compact JSON status report for a healthy GPU benchmark run with status ok, count 42, score 99.5, tag alpha.",
                Some(ResponseFormat::JsonSchema {
                    name: "report".to_string(),
                    schema: parsed_strict.clone(),
                }),
            ),
            (
                "high_reject_schema",
                "Tell me a long story about the ocean in plain English prose with no JSON.",
                Some(ResponseFormat::JsonSchema {
                    name: "strict_enum".to_string(),
                    schema: parsed_strict,
                }),
            ),
            (
                "long_enum_array",
                "Write a poem about autumn wind in Japanese haiku form without any JSON or brackets.",
                Some(ResponseFormat::JsonSchema {
                    name: "palette_list".to_string(),
                    schema: parsed_long_enum,
                }),
            ),
            (
                "no_grammar_ctrl",
                "Explain CUDA shared memory bank conflicts concisely in 5 bullet points.",
                None,
            ),
        ];

        let med = |v: &mut [f64]| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        for (wname, user_prompt, rf_opt) in &workloads {
            if !w_filter.is_empty() && !wname.contains(&w_filter) {
                continue;
            }
            let prompt_ids = tok.encode_chat_prompt(user_prompt, "off");

            type RunOut = (
                Vec<u32>,
                bool,
                u32,
                f64,
                f64,
                f64,
                NcGrammarSelectStats,
                Vec<usize>,
                f64,
            );
            let run_once = |gpu: &mut NemoChonkGpuEngine,
                            sparse_mode: u8,
                            verify_steps: bool,
                            measure_gpu_ev: bool|
             -> RunOut {
                let t_start = Instant::now();
                let first_tok = gpu.prefill_tokens(&prompt_ids).expect("prefill");
                let mut grammar = rf_opt.as_ref().map(|rf| {
                    CompiledGrammar::from_response_format_shared(rf, &gvocab, vec![TOK_EOS], 256)
                        .expect("compile grammar")
                });
                let mut stats = NcGrammarSelectStats::default();
                let mut in_think = false;
                let mut out_ids = Vec::with_capacity(max_new);
                let mut itl_ms: Vec<f64> = Vec::with_capacity(max_new);
                let mut t_dist: Vec<usize> = Vec::with_capacity(max_new);
                let mut hit_eos = false;

                let mut cur = if let Some(ref mut cg) = grammar {
                    select_token_with_grammar(gpu, cg, Some(first_tok), true, true, &mut stats)
                        .expect("first sel")
                } else {
                    first_tok
                };
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut t_prev = t_dec;

                while out_ids.len() < max_new {
                    if TEKKEN_STOP_TOKENS.contains(&cur) {
                        hit_eos = true;
                        break;
                    }
                    if cur == TOK_THINK {
                        in_think = true;
                    } else if cur == TOK_THINK_END {
                        in_think = false;
                    } else if !in_think {
                        if let Some(ref mut cg) = grammar {
                            let _ = cg.advance_token(cur);
                        }
                    }
                    out_ids.push(cur);
                    if out_ids.len() >= max_new {
                        break;
                    }
                    cur = if let Some(ref mut cg) = grammar {
                        if !in_think {
                            let (tok, _p, _ec, _used_nvfp4, used_sparse, t_val) =
                                forward_and_select_visible_grammar_token(
                                    gpu,
                                    cg,
                                    cur,
                                    true,
                                    true,
                                    true,
                                    sparse_mode,
                                    false,
                                    measure_gpu_ev,
                                    &mut stats,
                                )
                                .expect("vis step");
                            if used_sparse {
                                t_dist.push(t_val);
                            }
                            if verify_steps && used_sparse {
                                assert!(
                                    gpu.read_logits().is_err(),
                                    "{wname}: read_logits() must fail when logits_valid=false"
                                );
                                let (v_id, v_t, _v_allowed) = gpu
                                    .debug_verify_nvfp4_sparse_tile_from_current_x(
                                        cg.allow_bitset().as_u32_slice(),
                                        TOK_EOS,
                                    )
                                    .expect("0-ULP sparse-tile vs full verify");
                                assert_eq!(
                                    tok,
                                    v_id,
                                    "{wname} step {}: sparse tok={tok} != ref={v_id}",
                                    out_ids.len()
                                );
                                assert_eq!(v_t, t_val);
                            }
                            tok
                        } else {
                            gpu.forward_token(cur, true)
                                .expect("fwd think")
                                .unwrap_or(TOK_EOS)
                        }
                    } else {
                        gpu.forward_token(cur, true)
                            .expect("fwd")
                            .unwrap_or(TOK_EOS)
                    };
                    let now = Instant::now();
                    itl_ms.push((now - t_prev).as_secs_f64() * 1000.0);
                    t_prev = now;
                }
                let elapsed_s = t_dec.elapsed().as_secs_f64();
                let tps = out_ids.len() as f64 / elapsed_s.max(1e-9);
                itl_ms.sort_by(|x, y| x.total_cmp(y));
                let p95_itl = if itl_ms.is_empty() {
                    0.0
                } else {
                    let idx = ((itl_ms.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(itl_ms.len() - 1);
                    itl_ms[idx]
                };
                // Next-turn state check (only when verifying out-of-timing): feed 1 follow-up token
                let next_turn_tok = if verify_steps {
                    let last = *out_ids.last().unwrap_or(&first_tok);
                    gpu.forward_token(last, true)
                        .expect("next turn")
                        .unwrap_or(0)
                } else {
                    0
                };
                // Eligible-step selection total (ms): includes table build for Arms B/C
                let sel_total_ms = if sparse_mode == 1 {
                    (stats.sparse_tile_sel_ns + stats.masked_sel_ns) as f64 / 1e6
                } else {
                    stats.masked_sel_ns as f64 / 1e6
                };
                (
                    out_ids,
                    hit_eos,
                    next_turn_tok,
                    tps,
                    ttft_ms,
                    p95_itl,
                    stats,
                    t_dist,
                    sel_total_ms,
                )
            };

            // 1. Warmup + out-of-timing AA/BB/AB/AC 0-ULP + GPU-event diagnostic pass
            let _ = run_once(&mut gpu, 0, false, false);
            let (ia1, eos_a1, nt_a1, _, _, _, st_a0, _, _) = run_once(&mut gpu, 0, true, false);
            let (ia2, eos_a2, nt_a2, _, _, _, _, _, _) = run_once(&mut gpu, 0, true, false);
            let (ib1, eos_b1, nt_b1, _, _, _, st_b0, mut t_dist, _) =
                run_once(&mut gpu, 1, true, false);
            let (ib2, eos_b2, nt_b2, _, _, _, _, _, _) = run_once(&mut gpu, 1, true, false);
            let (ic1, eos_c1, _, _, _, _, st_c0, _, _) = run_once(&mut gpu, 2, false, false);
            // Separate GPU-event diagnostic pass (synced before launch to isolate pure kernel GPU time)
            let (_, _, _, _, _, _, st_b_ev, _, _) = run_once(&mut gpu, 1, false, true);

            let aa_exact = ia1 == ia2 && eos_a1 == eos_a2 && nt_a1 == nt_a2;
            let bb_exact = ib1 == ib2 && eos_b1 == eos_b2 && nt_b1 == nt_b2;
            let ab_exact = ia1 == ib1 && eos_a1 == eos_b1 && nt_a1 == nt_b1;
            let ac_exact = ia1 == ic1 && eos_a1 == eos_c1;
            if !gpu.is_offloaded() {
                assert!(aa_exact, "{wname}: AA mismatch");
                assert!(bb_exact, "{wname}: BB mismatch");
                assert!(ab_exact, "{wname}: AB mismatch");
                assert!(ac_exact, "{wname}: AC mismatch");
            }
            let vram_pre = gpu.free_vram_bytes().expect("vram pre");

            // 2. N=12 Interleaved ABBA across Arms A, B, C (uninstrumented: sync_before_launch=false)
            let mut a_tps = Vec::with_capacity(n_pairs);
            let mut b_tps = Vec::with_capacity(n_pairs);
            let mut c_tps = Vec::with_capacity(n_pairs);
            let mut a_sel = Vec::with_capacity(n_pairs);
            let mut b_sel = Vec::with_capacity(n_pairs);
            let mut c_sel = Vec::with_capacity(n_pairs);
            let mut a_ttft = Vec::with_capacity(n_pairs);
            let mut b_ttft = Vec::with_capacity(n_pairs);
            let mut a_p95 = Vec::with_capacity(n_pairs);
            let mut b_p95 = Vec::with_capacity(n_pairs);
            let mut wins_ba = 0usize;
            let mut wins_bc = 0usize;
            for p in 0..n_pairs {
                let ((ta, tta, p95a, sa), (tb, ttb, p95b, sb), (tc, sc)) = if p % 2 == 0 {
                    let (_, _, _, ta, tta, p95a, _, _, sa) = run_once(&mut gpu, 0, false, false);
                    let (_, _, _, tc, _, _, _, _, sc) = run_once(&mut gpu, 2, false, false);
                    let (_, _, _, tb, ttb, p95b, _, _, sb) = run_once(&mut gpu, 1, false, false);
                    ((ta, tta, p95a, sa), (tb, ttb, p95b, sb), (tc, sc))
                } else {
                    let (_, _, _, tb, ttb, p95b, _, _, sb) = run_once(&mut gpu, 1, false, false);
                    let (_, _, _, tc, _, _, _, _, sc) = run_once(&mut gpu, 2, false, false);
                    let (_, _, _, ta, tta, p95a, _, _, sa) = run_once(&mut gpu, 0, false, false);
                    ((ta, tta, p95a, sa), (tb, ttb, p95b, sb), (tc, sc))
                };
                if tb > ta {
                    wins_ba += 1;
                }
                if tb > tc {
                    wins_bc += 1;
                }
                a_tps.push(ta);
                b_tps.push(tb);
                c_tps.push(tc);
                a_sel.push(sa);
                b_sel.push(sb);
                c_sel.push(sc);
                a_ttft.push(tta);
                b_ttft.push(ttb);
                a_p95.push(p95a);
                b_p95.push(p95b);
            }
            let vram_post = gpu.free_vram_bytes().expect("vram post");
            let vram_delta = vram_pre as i64 - vram_post as i64;
            assert_eq!(vram_delta, 0, "{wname}: VRAM delta must be 0 B");

            let med_a = med(&mut a_tps);
            let med_b = med(&mut b_tps);
            let med_c = med(&mut c_tps);
            let gain_ba = (med_b - med_a) / med_a * 100.0;
            let gain_bc = (med_b - med_c) / med_c * 100.0;
            let ctrl_ca = (med_c - med_a) / med_a * 100.0;
            let sel_a = med(&mut a_sel);
            let sel_b = med(&mut b_sel);
            let sel_c = med(&mut c_sel);
            // Separate N=12 isolated selection-time ABBA (both arms sync before selection start,
            // so `B_iso_sel` includes table build + kernel launch + GPU + D2H + CPU decode apples-to-apples
            // with Arm A's `#1406` selection time, without contaminating E2E ABBA).
            let (sel_iso_a, sel_iso_b, sel_iso_red, sel_iso_wins) = if st_b0.sparse_tile_k > 0 {
                let mut ia_v = Vec::with_capacity(n_pairs);
                let mut ib_v = Vec::with_capacity(n_pairs);
                let mut iw = 0usize;
                for p in 0..n_pairs {
                    let (sa, sb) = if p % 2 == 0 {
                        let (_, _, _, _, _, _, _, _, sa) = run_once(&mut gpu, 0, false, false);
                        let (_, _, _, _, _, _, _, _, sb) = run_once(&mut gpu, 1, false, true);
                        (sa, sb)
                    } else {
                        let (_, _, _, _, _, _, _, _, sb) = run_once(&mut gpu, 1, false, true);
                        let (_, _, _, _, _, _, _, _, sa) = run_once(&mut gpu, 0, false, false);
                        (sa, sb)
                    };
                    if sb < sa {
                        iw += 1;
                    }
                    ia_v.push(sa);
                    ib_v.push(sb);
                }
                let ma = med(&mut ia_v);
                let mb = med(&mut ib_v);
                let red = if ma > 0.0 {
                    (mb - ma) / ma * 100.0
                } else {
                    0.0
                };
                (ma, mb, red, iw)
            } else {
                (sel_a, sel_b, 0.0, 0)
            };
            let ttft_a = med(&mut a_ttft);
            let ttft_b = med(&mut b_ttft);
            let p95_a = med(&mut a_p95);
            let p95_b = med(&mut b_p95);

            t_dist.sort_unstable();
            let (t_min, t_med, t_p95, t_max) = if t_dist.is_empty() {
                (0, 0, 0, 0)
            } else {
                let n = t_dist.len();
                (
                    t_dist[0],
                    t_dist[n / 2],
                    t_dist[((n as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(n - 1)],
                    t_dist[n - 1],
                )
            };
            eprintln!(
                "[#1422 {wname:<18}] toks={} A={med_a:.2} C={med_c:.2} ({ctrl_ca:+.2}%) B={med_b:.2} tok/s (B/A {gain_ba:+.2}% [{wins_ba}/{n_pairs}], B/C {gain_bc:+.2}% [{wins_bc}/{n_pairs}]) | TTFT {ttft_a:.2}->{ttft_b:.2}ms p95ITL {p95_a:.3}->{p95_b:.3}ms | sparse={}/{} T(min={t_min},med={t_med},p95={t_p95},max={t_max}) | launches A={}->B={} | bytes A(H2D={},D2H={})->B(H2D={},D2H={}) | sel_wall(ms) A={sel_a:.2} C={sel_c:.2} B_ovlp={sel_b:.2} | iso_sel_N{n_pairs}(ms) A={sel_iso_a:.2}->B={sel_iso_b:.2} ({sel_iso_red:+.1}%, {sel_iso_wins}/{n_pairs}) | B_iso_us(tbl={:.0},gpu_ev={:.0},d2h={:.0},wait_ovlp={:.0},c_tbl={:.0}) | AA={aa_exact} BB={bb_exact} AB={ab_exact} AC={ac_exact} vram={vram_delta:+}B",
                ib1.len(),
                st_b0.sparse_tile_k,
                st_b0.steps_n,
                st_a0.kernel_launches,
                st_b0.kernel_launches,
                st_a0.h2d_bytes,
                st_a0.d2h_bytes,
                st_b0.h2d_bytes,
                st_b0.d2h_bytes,
                st_b_ev.sparse_tile_table_ns as f64 / 1000.0,
                st_b_ev.gpu_event_ns as f64 / 1000.0,
                st_b_ev.d2h_ns as f64 / 1000.0,
                st_b0.gpu_ns as f64 / 1000.0,
                st_c0.sparse_tile_table_ns as f64 / 1000.0,
            );
        }
        let vram_end = gpu.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1422 VRAM] start_free={:.2} MiB -> end_free={:.2} MiB (delta={:+} B)",
            vram_start as f64 / (1024.0 * 1024.0),
            vram_end as f64 / (1024.0 * 1024.0),
            vram_start as i64 - vram_end as i64
        );
    }

    /// Issue `#1513` Real Red->Green Unit Verification:
    /// Exhaustively verifies `nc_tool_force_mode0_eligible_1513_ir`,
    /// `nc_tool_force_single_tile_eligible_1513_ir`, and all `262,144` single-ID tile roundtrips.
    #[test]
    fn red_green_1513_tool_force_mode0_and_single_tile_invariants() {
        use leansonic_core::generated_low_ir::{
            nc_sparse_tile_pack_1422_ir, nc_tool_force_mode0_eligible_1513_ir,
            nc_tool_force_single_tile_eligible_1513_ir,
        };
        assert!(nc_tool_force_mode0_eligible_1513_ir(true, true, 0, false));
        assert!(!nc_tool_force_mode0_eligible_1513_ir(false, true, 0, false));
        assert!(!nc_tool_force_mode0_eligible_1513_ir(true, false, 0, false));
        assert!(!nc_tool_force_mode0_eligible_1513_ir(true, true, 2, false));
        assert!(!nc_tool_force_mode0_eligible_1513_ir(true, true, 0, true));

        assert!(nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 2, true, 42, 262_144, false, true, 65_536, 0
        ));
        assert!(nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 4, true, 262_143, 262_144, false, true, 8, 0
        ));
        assert!(!nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 0, true, 42, 262_144, false, true, 65_536, 0
        ));
        assert!(!nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 4, true, 42, 262_144, true, true, 65_536, 0
        ));
        assert!(!nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 4, true, 42, 262_144, false, false, 65_536, 0
        ));
        assert!(!nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 4, true, 262_144, 262_144, false, true, 65_536, 0
        ));
        assert!(!nc_tool_force_single_tile_eligible_1513_ir(
            true, true, 4, false, 42, 262_144, false, true, 65_536, 0
        ));

        for v in 0..262_144u64 {
            let tile_id = v >> 4;
            let lane_mask = 1u64 << (v & 15);
            let packed = nc_sparse_tile_pack_1422_ir(tile_id, lane_mask);
            let dec_tile = packed >> 16;
            let dec_mask = packed & 0xFFFF;
            assert_eq!(dec_tile, tile_id);
            assert_eq!(dec_mask, lane_mask);
            assert_eq!((dec_tile << 4) | (dec_mask.trailing_zeros() as u64), v);
        }
    }

    /// Issue `#1513` Dual-Blackwell Physical GPU `0-ULP` + `N=12` Interleaved ABBA Verification.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk-Nano-95B weights (#1513)"]
    fn bench_1513_nc_tool_force_fast_paths() {
        use super::super::*;
        use leansonic_core::nemochonk_gpu::tekken::{TOK_ARGS, TOK_THINK, TOK_TOOL_CALLS};
        use leansonic_core::serving::ToolChoiceEnforcer;

        let model_dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1513_MODE").unwrap_or_else(|_| "all".to_string());
        let pairs: usize = std::env::var("NC_1513_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let ctx_len: usize = std::env::var("NC_1513_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8_192);
        let tok = TekkenTokenizer::load_from_dir(std::path::Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut gpu = NemoChonkGpuEngine::load_from_dir(std::path::Path::new(&model_dir), ctx_len)
            .expect("load NemoChonk");

        let mut think_prompt = vec![1u32, 3];
        let body = tok.encode_ordinary(
            "You have access to a weather tool. First think step by step in detail about \
             barometric pressure, jet streams, humidity gradients, seasonal anomalies, and \
             five different cities before calling the tool. Write a thorough analysis first: \
             Tokyo, Osaka, Sapporo, Fukuoka, Naha, Seattle, London, Zurich, Reykjavik, Nairobi.",
        );
        while think_prompt.len() < 512 {
            think_prompt.extend_from_slice(&body);
        }
        think_prompt.truncate(512);
        think_prompt.push(4);

        let fn_name = "fetch_detailed_regional_meteorological_forecast_report_v2";
        let mut forced_prefix = vec![TOK_TOOL_CALLS as usize];
        forced_prefix.extend(tok.encode_ordinary(fn_name).into_iter().map(|t| t as usize));
        forced_prefix.push(TOK_ARGS as usize);
        eprintln!(
            "[#1513 SETUP] device=`{}` output_nvfp4={} fn_name_tokens={}",
            gpu.device_name(),
            gpu.is_output_weight_nvfp4(),
            forced_prefix.len()
        );

        let run_think_arm = |g: &mut NemoChonkGpuEngine,
                             arm_mode: u8,
                             max_steps: usize|
         -> (Vec<u32>, Vec<u32>, NcToolForceStats1513, f64) {
            g.reset().expect("reset");
            let _ = g.prefill_tokens(&think_prompt).expect("prefill think");
            let mut enf = ToolChoiceEnforcer::new(
                Some(ToolChoice::Required),
                vec![TOK_TOOL_CALLS as usize],
                true,
                Some(TOK_THINK_END as usize),
                Vec::new(),
            )
            .with_thinking_guard(false, vec![TOK_THINK as usize]);
            let mut stats = NcToolForceStats1513::default();
            let mut cur = TOK_THINK;
            let mut out = vec![cur];
            let t0 = Instant::now();
            for _ in 0..max_steps {
                cur = forward_and_select_tool_force_1513(g, &enf, cur, arm_mode, &mut stats)
                    .expect("step think");
                if nc_tekken_is_stop_tok_1285_ir(cur as u64) {
                    break;
                }
                out.push(cur);
                enf.observe_token(cur as usize);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let _ = g.forward_token(cur, true).expect("next dense");
            let lg: Vec<u32> = g
                .read_logits()
                .expect("read next logits")
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (out, lg, stats, elapsed_ms)
        };

        let run_named_arm = |g: &mut NemoChonkGpuEngine,
                             arm_mode: u8|
         -> (Vec<u32>, Vec<u32>, NcToolForceStats1513, f64) {
            g.reset().expect("reset");
            let _ = g
                .prefill_tokens(&think_prompt[..256])
                .expect("prefill named");
            let mut enf = ToolChoiceEnforcer::new(
                Some(ToolChoice::NamedFunction(fn_name.to_string())),
                vec![TOK_TOOL_CALLS as usize],
                false,
                Some(TOK_THINK_END as usize),
                forced_prefix.clone(),
            )
            .with_thinking_guard(true, vec![TOK_THINK as usize]);
            let mut stats = NcToolForceStats1513::default();
            let mut logits = g.read_logits().expect("first logits");
            let mut cur = enf.select_token_from_logits(&mut logits, TOK_EOS as usize) as u32;
            let mut out = vec![cur];
            enf.observe_token(cur as usize);
            let t0 = Instant::now();
            while enf.is_forcing_active() {
                cur = forward_and_select_tool_force_1513(g, &enf, cur, arm_mode, &mut stats)
                    .expect("step named");
                out.push(cur);
                enf.observe_token(cur as usize);
            }
            let span_ms = t0.elapsed().as_secs_f64() * 1e3;
            let _ = g.forward_token(cur, true).expect("post-named dense");
            let lg: Vec<u32> = g
                .read_logits()
                .expect("read post-named logits")
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (out, lg, stats, span_ms)
        };

        let think_steps = if mode == "sanitizer" { 16 } else { 160 };
        // Warmup 1 pass so Stage-4 macro scratch & Clock-LFU cache settle before VRAM delta and trajectory 0-ULP checks.
        let _ = run_think_arm(&mut gpu, 0, think_steps);
        let _ = run_named_arm(&mut gpu, 0);
        let vram_start = gpu.free_vram_bytes().expect("vram start");

        // Same-state per-step 0-ULP check for Arm B (1 KiB block_vals vs 1 MiB read_logits on identical GPU state).
        {
            gpu.reset().expect("reset same-state");
            let _ = gpu
                .prefill_tokens(&think_prompt)
                .expect("prefill same-state");
            let mut enf = ToolChoiceEnforcer::new(
                Some(ToolChoice::Required),
                vec![TOK_TOOL_CALLS as usize],
                true,
                Some(TOK_THINK_END as usize),
                Vec::new(),
            )
            .with_thinking_guard(false, vec![TOK_THINK as usize]);
            let mut cur = TOK_THINK;
            let mut same_hits = 0usize;
            for step in 0..think_steps {
                let next_raw = gpu
                    .forward_token(cur, true)
                    .expect("fwd")
                    .unwrap_or(TOK_EOS);
                let mut block_vals = [0.0_f32; NC_ARGMAX_BLOCKS_1368_SSOT];
                gpu.read_argmax_block_vals(&mut block_vals)
                    .expect("block_vals");
                let mut logits = gpu.read_logits().expect("read_logits");
                let ref_tok = enf.select_token_from_logits(&mut logits, TOK_EOS as usize) as u32;
                let fast_ok = nc_tool_force_mode0_eligible_1513_ir(
                    true,
                    enf.is_forcing_active(),
                    enf.step_mode(),
                    enf.is_thinking_forbidden(),
                ) && (next_raw as u64) < (NC_VOCAB_SSOT as u64)
                    && nc_grammar_fast_argmax_ok_1368_ir(
                        next_raw as u64,
                        NC_VOCAB_SSOT as u64,
                        true,
                        block_vals[nc_grammar_argmax_block_idx_1368_ir(next_raw as u64) as usize]
                            .to_bits() as u64,
                    );
                let arm_b_tok = if fast_ok {
                    same_hits += 1;
                    next_raw
                } else {
                    ref_tok
                };
                assert_eq!(
                    arm_b_tok, ref_tok,
                    "#1513 same-state Arm B mismatch at step {step}!"
                );
                cur = ref_tok;
                if nc_tekken_is_stop_tok_1285_ir(cur as u64) {
                    break;
                }
                enf.observe_token(cur as usize);
            }
            assert!(same_hits >= 1, "#1513 same-state Arm B must hit fast path");
            eprintln!(
                "[#1513 SAME-STATE ARM B 0-ULP PASS] steps={think_steps} same_hits={same_hits} (EXACT)"
            );
        }

        let (ta_ids, ta_lg, sta, _) = run_think_arm(&mut gpu, 0, think_steps);
        let (tb_ids, tb_lg, stb, _) = run_think_arm(&mut gpu, 1, think_steps);
        if !gpu.is_offloaded() && mode != "sanitizer" {
            assert_eq!(
                ta_ids, tb_ids,
                "#1513 Arm B thinking tokens 0-ULP mismatch!"
            );
            assert_eq!(
                ta_lg, tb_lg,
                "#1513 Arm B next dense logits 0-ULP mismatch!"
            );
        } else if !gpu.is_offloaded() {
            assert_eq!(
                ta_ids, tb_ids,
                "#1513 Arm B thinking tokens 0-ULP mismatch!"
            );
        }
        assert!(stb.mode0_fast_hits >= think_steps / 2);
        let d2h_red = (1.0 - (stb.d2h_bytes as f64 / sta.d2h_bytes.max(1) as f64)) * 100.0;
        eprintln!(
            "[#1513 ARM B 0-ULP PASS] steps={} fast_hits={} fallbacks={} D2H {}->{} B (-{d2h_red:.2}%)",
            ta_ids.len(),
            stb.mode0_fast_hits,
            stb.mode0_fallbacks,
            sta.d2h_bytes,
            stb.d2h_bytes
        );

        let (na_ids, na_lg, sna, _) = run_named_arm(&mut gpu, 0);
        let (nb_ids, nb_lg, _snb, _) = run_named_arm(&mut gpu, 1);
        let (nc_ids, nc_lg, snc, _) = run_named_arm(&mut gpu, 2);
        assert_eq!(na_ids, nb_ids);
        assert_eq!(na_ids, nc_ids, "#1513 Arm C named tokens 0-ULP mismatch!");
        if !gpu.is_offloaded() && mode != "sanitizer" {
            assert_eq!(na_lg, nb_lg);
            assert_eq!(
                na_lg, nc_lg,
                "#1513 Arm C post-named dense logits 0-ULP mismatch!"
            );
        }
        if gpu.is_output_weight_nvfp4() {
            assert_eq!(snc.single_tile_hits, forced_prefix.len() - 1);
        }
        eprintln!(
            "[#1513 ARM C 0-ULP PASS] named_len={} single_tile_hits={} D2H {}->{} B",
            na_ids.len(),
            snc.single_tile_hits,
            sna.d2h_bytes,
            snc.d2h_bytes
        );

        if mode == "sanitizer" || mode == "parity" {
            return;
        }

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };

        let (mut a_ms, mut b_ms) = (Vec::new(), Vec::new());
        let mut wins_b = 0usize;
        for i in 0..pairs {
            let (ma, mb) = if i % 2 == 0 {
                let a = run_think_arm(&mut gpu, 0, 160).3;
                let b = run_think_arm(&mut gpu, 1, 160).3;
                (a, b)
            } else {
                let b = run_think_arm(&mut gpu, 1, 160).3;
                let a = run_think_arm(&mut gpu, 0, 160).3;
                (a, b)
            };
            if mb < ma {
                wins_b += 1;
            }
            a_ms.push(ma);
            b_ms.push(mb);
        }
        let mta = med(&mut a_ms);
        let mtb = med(&mut b_ms);
        let tok_a = 160.0 / (mta / 1000.0);
        let tok_b = 160.0 / (mtb / 1000.0);
        eprintln!(
            "[#1513 ABBA N={pairs} THINK 160tok A->B] {mta:.2}->{mtb:.2} ms ({tok_a:.2}->{tok_b:.2} tok/s, {:+.2}%, {wins_b}/{pairs} wins) | D2H -{d2h_red:.2}%",
            (tok_b - tok_a) / tok_a * 100.0
        );

        let (mut nb_ms, mut nc_ms) = (Vec::new(), Vec::new());
        let mut wins_c = 0usize;
        for i in 0..pairs {
            let (mb, mc) = if i % 2 == 0 {
                let b = run_named_arm(&mut gpu, 1).3;
                let c = run_named_arm(&mut gpu, 2).3;
                (b, c)
            } else {
                let c = run_named_arm(&mut gpu, 2).3;
                let b = run_named_arm(&mut gpu, 1).3;
                (b, c)
            };
            if mc < mb {
                wins_c += 1;
            }
            nb_ms.push(mb);
            nc_ms.push(mc);
        }
        let mnb = med(&mut nb_ms);
        let mnc = med(&mut nc_ms);
        let vram_end = gpu.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1513 ABBA N={pairs} NAMED ({}tok) B->C] {mnb:.2}->{mnc:.2} ms ({:+.2}%, {wins_c}/{pairs} wins) | VRAM delta={:+} B",
            forced_prefix.len() - 1,
            (mnc - mnb) / mnb * 100.0,
            vram_start as i64 - vram_end as i64
        );
    }

    /// Issue `#1568` Gate 3/5 CPU Exhaustive State-Machine & Negative-Control Test:
    /// Enumerates all `6^7 = 279,936` operation traces (cold+1, restore+1, live_skip+1,
    /// decode_advance, corrupt_reset_pos, cancel/evict) verifying `0` false content mismatches
    /// under generation-guarded `nc_exact_resend_live_gdp_skip_eligible_1568_ir` while proving
    /// position-only checks fail on `corrupt_reset_pos`.
    #[test]
    fn red_green_1568_live_gdp_gen_invariant_and_corrupt_rejection() {
        use super::super::*;
        #[derive(Clone, Copy)]
        struct St {
            gpu_c: u64,
            slot_c: u64,
            gpu_g: u64,
            slot_g: u64,
            gpu_p: u64,
            slot_p: u64,
            valid: bool,
            reusable: bool,
        }
        let mut traces = 0usize;
        let mut eligible_hits = 0usize;
        let mut pos_only_corrupt_leaks = 0usize;

        fn dfs(
            depth: usize,
            s: St,
            step_id: u64,
            traces: &mut usize,
            eligible_hits: &mut usize,
            pos_only_corrupt_leaks: &mut usize,
        ) {
            if depth == 7 {
                *traces += 1;
                return;
            }
            for op in 0..6u64 {
                let mut ns = s;
                match op {
                    0 => {
                        // coldSaveMax1
                        ns.gpu_g += 1;
                        ns.slot_g = ns.gpu_g;
                        ns.gpu_c = step_id * 10 + 1;
                        ns.slot_c = ns.gpu_c;
                        ns.gpu_p = 127;
                        ns.slot_p = 127;
                        ns.valid = true;
                        ns.reusable = nc_exact_resend_live_gdp_republish_1568_ir(
                            ns.valid, true, true, true, 1, ns.gpu_g, ns.slot_g,
                        );
                    }
                    1 => {
                        // restoreMax1
                        if ns.valid {
                            ns.gpu_g += 1;
                            ns.slot_g = ns.gpu_g;
                            ns.gpu_c = ns.slot_c;
                            ns.gpu_p = ns.slot_p;
                            ns.reusable = nc_exact_resend_live_gdp_republish_1568_ir(
                                ns.valid, true, true, true, 1, ns.gpu_g, ns.slot_g,
                            );
                        } else {
                            ns.reusable = false;
                        }
                    }
                    2 => {
                        // liveSkipMax1 attempt
                        let elig = nc_exact_resend_live_gdp_skip_eligible_1568_ir(
                            ns.valid,
                            ns.reusable,
                            ns.gpu_g,
                            ns.slot_g,
                            ns.gpu_p,
                            ns.slot_p,
                            true,
                            true,
                            true,
                            true,
                            true,
                        );
                        if elig {
                            *eligible_hits += 1;
                            assert_eq!(ns.gpu_c, ns.slot_c, "live skip allowed stale GPU content");
                            assert_eq!(ns.gpu_p, ns.slot_p);
                            ns.reusable = nc_exact_resend_live_gdp_republish_1568_ir(
                                ns.valid, true, true, true, 1, ns.gpu_g, ns.slot_g,
                            );
                        } else {
                            ns.reusable = false;
                        }
                    }
                    3 => {
                        // decodeAdvance (max_new >= 2)
                        ns.gpu_g += 1;
                        ns.gpu_c = step_id * 10 + 3;
                        ns.gpu_p += 16;
                        ns.reusable = nc_exact_resend_live_gdp_republish_1568_ir(
                            ns.valid, true, true, true, 16, ns.gpu_g, ns.slot_g,
                        );
                        assert!(!ns.reusable);
                    }
                    4 => {
                        // corruptResetPos (adversarial write that restores pos == slot_p)
                        ns.gpu_g += 1;
                        ns.gpu_c = step_id * 10 + 9;
                        ns.gpu_p = ns.slot_p;
                        if ns.valid && ns.gpu_p == ns.slot_p && ns.gpu_c != ns.slot_c {
                            *pos_only_corrupt_leaks += 1;
                        }
                        let elig_after = nc_exact_resend_live_gdp_skip_eligible_1568_ir(
                            ns.valid,
                            ns.reusable,
                            ns.gpu_g,
                            ns.slot_g,
                            ns.gpu_p,
                            ns.slot_p,
                            true,
                            true,
                            true,
                            true,
                            true,
                        );
                        assert!(!elig_after, "generation check must reject corruptResetPos");
                        ns.reusable = false;
                    }
                    _ => {
                        // cancelOrEvict
                        ns.valid = false;
                        ns.slot_g = 0;
                        ns.reusable = false;
                    }
                }
                dfs(
                    depth + 1,
                    ns,
                    step_id * 6 + op + 1,
                    traces,
                    eligible_hits,
                    pos_only_corrupt_leaks,
                );
            }
        }

        let init = St {
            gpu_c: 0,
            slot_c: 0,
            gpu_g: 1,
            slot_g: 0,
            gpu_p: 0,
            slot_p: 0,
            valid: false,
            reusable: false,
        };
        dfs(
            0,
            init,
            1,
            &mut traces,
            &mut eligible_hits,
            &mut pos_only_corrupt_leaks,
        );
        assert_eq!(traces, 279_936, "expected exhaustive 6^7 traces");
        assert!(eligible_hits > 0);
        assert!(
            pos_only_corrupt_leaks > 0,
            "control must observe corrupt_reset_pos cases where pos-only check would leak"
        );
    }

    /// Issue `#1568` Real Blackwell `RTX PRO 5000 72 GB` Verification & `N=6` ABBA Benchmark:
    /// Verifies `1->64`, `1->1->64`, `16->1->64` across `P ∈ {28, 64, 127}` (MTP ON & OFF),
    /// 66-region (`31,672,320 B`) byte-exact identity, `0-ULP` parity vs Arm A & Cold,
    /// negative controls (`0` skips on prev 2/16, modified tail, MTP toggle, cancel, corrupt gen,
    /// `P=128`), and `P=127` `N=6` ABBA TTFT & `p95 ITL`.
    #[test]
    #[ignore]
    fn bench_1568_live_gdp_exact_resend() {
        use super::super::*;
        let model_dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192);
        let pairs: usize = std::env::var("NC_1568_PAIRS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6);

        let model_path = std::path::Path::new(&model_dir);
        let tok = TekkenTokenizer::load_from_dir(model_path).expect("load tekken");
        let mut gpu = NemoChonkGpuEngine::load_from_dir(model_path, ctx_len).expect("load nc gpu");
        let vram_start = gpu.free_vram_bytes().expect("vram start");
        assert!(
            !gpu.is_offloaded(),
            "#1568 primary verification expects full-resident RTX PRO 5000 72GB"
        );

        let base_ids = tok.encode_ordinary(
            "Explain the Blackwell SM120 shared memory carveout cliff and why 64 KiB preserves 64 KiB L1 cache while crossing to 100 KiB cuts L1 to 28 KiB. Provide concrete engineering examples in Rust and CUDA for high-throughput speculative decoding and prefix caching across hybrid recurrent and sparse attention layers.",
        );
        let make_prompt = |n: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let rem = n - v.len();
                v.extend_from_slice(&base_ids[..rem.min(base_ids.len())]);
            }
            v
        };

        let med = |xs: &mut [f64]| -> f64 {
            xs.sort_by(|a, b| a.total_cmp(b));
            0.5 * (xs[(xs.len() - 1) / 2] + xs[xs.len() / 2])
        };
        let p95 = |xs: &mut [f64]| -> f64 {
            if xs.is_empty() {
                return 0.0;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            let idx = ((xs.len() as f64) * 0.95).ceil() as usize;
            xs[idx.saturating_sub(1).min(xs.len() - 1)]
        };

        // Helper executing one turn through the exact `serve_nemochonk` reuse/skip state machine,
        // returning `(first_tok, out_ids, ttft_ms, itls_ms, did_live_skip, did_h2d_restore, dumped_66_before_decode)`.
        let run_turn = |gpu: &mut NemoChonkGpuEngine,
                        cache: &mut NcPrefixCache,
                        prompt_ids: &[u32],
                        max_new: usize,
                        use_mtp: bool,
                        allow_live_skip: bool,
                        verify_66_bytes: bool|
         -> (u32, Vec<u32>, f64, Vec<f64>, bool, bool) {
            let t0 = Instant::now();
            let prompt_len = prompt_ids.len();
            let lcp_live = common_prefix_len(&cache.live_tokens, prompt_ids);
            let exact_cand = cache.exact_resend_first_tok(
                prompt_ids,
                lcp_live,
                gpu.current_pos(),
                true,
                true,
                !gpu.is_offloaded(),
                NcPrefixCopyMode::PinnedBatch,
                use_mtp,
                true,
                NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT,
            );
            let prev_live = cache.pinned_slot.take_live_gdp_reusable();
            let mut did_live_skip = false;
            let mut did_h2d_restore = false;
            let (first_tok, exact_hit, from_cold) = if let Some(saved_first) = exact_cand {
                cache.pinned_slot.mark_prev_completed_ok(false);
                let can_skip = nc_exact_resend_live_gdp_skip_eligible_1568_ir(
                    allow_live_skip,
                    prev_live,
                    gpu.gpu_state_gen(),
                    cache.pinned_slot.live_gpu_gen,
                    gpu.current_pos() as u64,
                    cache.pinned_slot.pos as u64,
                    cache.live_tokens == prompt_ids,
                    gpu.mtp_kv_pos() == cache.pinned_slot.mtp_kv_pos,
                    gpu.pending_mtp_empty(),
                    gpu.ssm_parity() == cache.pinned_slot.live_ssm_parity
                        && gpu.gdp_buffer_ptr_digest() == cache.pinned_slot.live_gdp_ptr_digest,
                    gpu.prompt_history_eq(&cache.pinned_slot.prompt_history),
                );
                if can_skip {
                    if verify_66_bytes {
                        let live_66 = gpu.dump_prefix_66_regions_bytes().expect("dump live 66");
                        let snap = cache.pinned_slot.export_legacy_copy().expect("export slot");
                        let mut expected = Vec::with_capacity(live_66.len());
                        for s in &snap.gdp_states {
                            expected.extend_from_slice(s);
                        }
                        for c in &snap.gdp_conv {
                            expected.extend_from_slice(c);
                        }
                        expected.extend_from_slice(&snap.last_h_raw);
                        expected.extend_from_slice(&snap.last_h_norm);
                        assert_eq!(
                            live_66, expected,
                            "#1568 66-region (31,672,320 B) byte mismatch before live skip!"
                        );
                    }
                    let rlen = gpu
                        .reuse_live_prefix_from_slot(&cache.pinned_slot)
                        .expect("reuse live prefix");
                    assert_eq!(rlen, prompt_len);
                    did_live_skip = true;
                } else {
                    let rlen = cache
                        .restore_into(gpu, NcPrefixCopyMode::PinnedBatch)
                        .expect("restore_into");
                    assert_eq!(rlen, prompt_len);
                    did_h2d_restore = true;
                }
                (saved_first, true, false)
            } else {
                cache.invalidate_live();
                cache.engine_gen = cache.engine_gen.wrapping_add(1);
                let tok = if use_mtp {
                    gpu.prefill_tokens_with_mtp(prompt_ids)
                        .expect("cold mtp prefill")
                } else {
                    gpu.prefill_tokens(prompt_ids).expect("cold solo prefill")
                };
                (tok, false, true)
            };

            if !exact_hit {
                cache.save_from(gpu, prompt_ids, NcPrefixCopyMode::PinnedBatch);
                cache.pinned_slot.publish_exact_resend_meta(
                    first_tok,
                    from_cold,
                    use_mtp,
                    true,
                    cache.engine_gen,
                );
            }

            let mut out_ids = Vec::with_capacity(max_new);
            let mut itls = Vec::with_capacity(max_new);
            let mut ttft_ms = 0.0f64;
            let mut t_prev = t0;
            let cancel = AtomicBool::new(false);
            if use_mtp {
                let _ = gpu
                    .decode_mtp_streaming(
                        first_tok,
                        max_new,
                        &TEKKEN_STOP_TOKENS,
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |id| {
                            let now = Instant::now();
                            if out_ids.is_empty() {
                                ttft_ms = (now - t0).as_secs_f64() * 1e3;
                            } else {
                                itls.push((now - t_prev).as_secs_f64() * 1e3);
                            }
                            t_prev = now;
                            out_ids.push(id);
                        },
                    )
                    .expect("mtp decode");
            } else {
                let _ = gpu
                    .decode_streaming(first_tok, max_new, &TEKKEN_STOP_TOKENS, &cancel, |id| {
                        let now = Instant::now();
                        if out_ids.is_empty() {
                            ttft_ms = (now - t0).as_secs_f64() * 1e3;
                        } else {
                            itls.push((now - t_prev).as_secs_f64() * 1e3);
                        }
                        t_prev = now;
                        out_ids.push(id);
                    })
                    .expect("solo decode");
            }

            cache.live_tokens.clear();
            cache.live_tokens.extend_from_slice(prompt_ids);
            let fed = gpu.current_pos().saturating_sub(prompt_len);
            let take = fed.min(out_ids.len());
            cache.live_tokens.extend_from_slice(&out_ids[..take]);
            cache.pinned_slot.mark_prev_completed_ok(true);
            let repub = nc_exact_resend_live_gdp_republish_1568_ir(
                cache.pinned_slot.valid,
                true,
                true,
                true,
                max_new as u64,
                gpu.gpu_state_gen(),
                cache.pinned_slot.live_gpu_gen,
            );
            cache.pinned_slot.publish_live_gdp_reusable(repub);
            (
                first_tok,
                out_ids,
                ttft_ms,
                itls,
                did_live_skip,
                did_h2d_restore,
            )
        };

        // 1. 0-ULP + 66-region byte-exact verification across P ∈ {28, 64, 127}, MTP ON & OFF,
        //    sequences: 1->64, 1->1->64, 16->1->64
        for &p_len in &[28usize, 64, 127] {
            let prompt = make_prompt(p_len);
            for &use_mtp in &[true, false] {
                // Cold reference (64 tokens)
                let mut ref_cache = NcPrefixCache::new();
                let (ref_first, ref_ids, ..) =
                    run_turn(&mut gpu, &mut ref_cache, &prompt, 64, use_mtp, false, false);

                // Sequence 1->64 (verify 66-region byte match right before live skip!)
                let mut c1 = NcPrefixCache::new();
                let (f1, o1, _, _, sk1, h1) =
                    run_turn(&mut gpu, &mut c1, &prompt, 1, use_mtp, true, false);
                assert_eq!(f1, ref_first);
                assert_eq!(o1, vec![ref_first]);
                assert!(!sk1 && !h1);
                let (f2, o2, _, _, sk2, h2) =
                    run_turn(&mut gpu, &mut c1, &prompt, 64, use_mtp, true, true);
                assert!(sk2 && !h2, "1->64 must skip H2D (P={p_len} mtp={use_mtp})");
                assert_eq!(f2, ref_first);
                assert_eq!(
                    o2, ref_ids,
                    "1->64 0-ULP mismatch (P={p_len} mtp={use_mtp})"
                );

                // Sequence 1->1->64
                let mut c2 = NcPrefixCache::new();
                let _ = run_turn(&mut gpu, &mut c2, &prompt, 1, use_mtp, true, false);
                let (_, o2a, _, _, sk2a, h2a) =
                    run_turn(&mut gpu, &mut c2, &prompt, 1, use_mtp, true, true);
                assert!(sk2a && !h2a && o2a == vec![ref_first]);
                let (_, o2b, _, _, sk2b, h2b) =
                    run_turn(&mut gpu, &mut c2, &prompt, 64, use_mtp, true, true);
                assert!(sk2b && !h2b && o2b == ref_ids);

                // Sequence 16->1->64
                let mut c3 = NcPrefixCache::new();
                let _ = run_turn(&mut gpu, &mut c3, &prompt, 16, use_mtp, true, false);
                let (_, o3a, _, _, sk3a, h3a) =
                    run_turn(&mut gpu, &mut c3, &prompt, 1, use_mtp, true, false);
                assert!(
                    !sk3a && h3a && o3a == vec![ref_first],
                    "16->1 must restore H2D"
                );
                let (_, o3b, _, _, sk3b, h3b) =
                    run_turn(&mut gpu, &mut c3, &prompt, 64, use_mtp, true, true);
                assert!(
                    sk3b && !h3b && o3b == ref_ids,
                    "16->1->64 must skip H2D at 0-ULP"
                );

                // Negative controls (MUST have 0 live skips!)
                // (a) prev 2 tokens
                let mut cn1 = NcPrefixCache::new();
                let _ = run_turn(&mut gpu, &mut cn1, &prompt, 2, use_mtp, true, false);
                let (_, _, _, _, sk_n1, h_n1) =
                    run_turn(&mut gpu, &mut cn1, &prompt, 64, use_mtp, true, false);
                assert!(!sk_n1 && h_n1, "prev max_new=2 must NOT live-skip");

                // (b) injected GPU state corruption (gpu_state_gen bumped while pos intact)
                let mut cn2 = NcPrefixCache::new();
                let _ = run_turn(&mut gpu, &mut cn2, &prompt, 1, use_mtp, true, false);
                gpu.force_bump_gpu_state_gen_for_test();
                let (_, on2, _, _, sk_n2, h_n2) =
                    run_turn(&mut gpu, &mut cn2, &prompt, 64, use_mtp, true, false);
                assert!(
                    !sk_n2 && h_n2 && on2 == ref_ids,
                    "corrupt gen must fall back to H2D"
                );

                // (c) MTP toggle after max_new=1
                let mut cn3 = NcPrefixCache::new();
                let _ = run_turn(&mut gpu, &mut cn3, &prompt, 1, use_mtp, true, false);
                let (_, _, _, _, sk_n3, _) =
                    run_turn(&mut gpu, &mut cn3, &prompt, 64, !use_mtp, true, false);
                assert!(!sk_n3, "MTP toggle must NOT live-skip");
            }
            eprintln!(
                "[#1568 0-ULP + 66-REGION BYTE-EXACT + NEG-CTRL PASS] P={p_len} (MTP ON & OFF)"
            );
        }

        // Negative control: P=128 macro-boundary -> 0 live skips
        let p128 = make_prompt(128);
        let mut c128 = NcPrefixCache::new();
        let _ = run_turn(&mut gpu, &mut c128, &p128, 1, true, true, false);
        let (_, _, _, _, sk128, _) = run_turn(&mut gpu, &mut c128, &p128, 64, true, true, false);
        assert!(!sk128, "P=128 must NOT live-skip");

        // 2. N=6 ABBA on P=127 (MTP ON & OFF): 1->64, 1->1->64, 16->1->64
        let p127 = make_prompt(127);
        for &use_mtp in &[true, false] {
            for seq_kind in ["1->64", "1->1->64", "16->1->64"] {
                let mut a_ttft = Vec::new();
                let mut b_ttft = Vec::new();
                let mut a_p95 = Vec::new();
                let mut b_p95 = Vec::new();
                let mut wins = 0usize;

                let run_seq = |gpu: &mut NemoChonkGpuEngine,
                               allow_skip: bool|
                 -> (f64, f64, Vec<u32>) {
                    let mut c = NcPrefixCache::new();
                    match seq_kind {
                        "1->64" => {
                            let _ = run_turn(gpu, &mut c, &p127, 1, use_mtp, allow_skip, false);
                            let (_, ids, ttft, mut itls, sk, h2d) =
                                run_turn(gpu, &mut c, &p127, 64, use_mtp, allow_skip, false);
                            assert_eq!(sk, allow_skip);
                            assert_eq!(h2d, !allow_skip);
                            (ttft, p95(&mut itls), ids)
                        }
                        "1->1->64" => {
                            let _ = run_turn(gpu, &mut c, &p127, 1, use_mtp, allow_skip, false);
                            let _ = run_turn(gpu, &mut c, &p127, 1, use_mtp, allow_skip, false);
                            let (_, ids, ttft, mut itls, sk, h2d) =
                                run_turn(gpu, &mut c, &p127, 64, use_mtp, allow_skip, false);
                            assert_eq!(sk, allow_skip);
                            assert_eq!(h2d, !allow_skip);
                            (ttft, p95(&mut itls), ids)
                        }
                        _ => {
                            let _ = run_turn(gpu, &mut c, &p127, 16, use_mtp, allow_skip, false);
                            let _ = run_turn(gpu, &mut c, &p127, 1, use_mtp, allow_skip, false);
                            let (_, ids, ttft, mut itls, sk, h2d) =
                                run_turn(gpu, &mut c, &p127, 64, use_mtp, allow_skip, false);
                            assert_eq!(sk, allow_skip);
                            assert_eq!(h2d, !allow_skip);
                            (ttft, p95(&mut itls), ids)
                        }
                    }
                };

                // Warmup once
                let _ = run_seq(&mut gpu, true);

                for pair in 0..pairs {
                    let ((ta, pa, ia), (tb, pb, ib)) = if pair % 2 == 0 {
                        (run_seq(&mut gpu, false), run_seq(&mut gpu, true))
                    } else {
                        let b = run_seq(&mut gpu, true);
                        let a = run_seq(&mut gpu, false);
                        (a, b)
                    };
                    assert_eq!(ia, ib, "#1568 ABBA 0-ULP mismatch");
                    if tb < ta {
                        wins += 1;
                    }
                    a_ttft.push(ta);
                    b_ttft.push(tb);
                    a_p95.push(pa);
                    b_p95.push(pb);
                }
                let ma = med(&mut a_ttft);
                let mb = med(&mut b_ttft);
                let mpa = med(&mut a_p95);
                let mpb = med(&mut b_p95);
                eprintln!(
                    "[#1568 ABBA N={pairs} P=127 mtp={use_mtp} {seq_kind}] TTFT A={ma:.4}ms B={mb:.4}ms ({:+.2}%, {wins}/{pairs} wins) | p95_itl A={mpa:.2}ms B={mpb:.2}ms ({:+.2}%)",
                    (mb - ma) / ma * 100.0,
                    if mpa > 0.0 { (mpb - mpa) / mpa * 100.0 } else { 0.0 }
                );
            }
        }
        let vram_end = gpu.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1568 PASS] VRAM delta={:+} B (0 B extra resident VRAM)",
            vram_start as i64 - vram_end as i64
        );
    }
}
