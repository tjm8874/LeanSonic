//! Extracted unit tests for `serve_dory2.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use super::super::*;
    use leansonic_core::generated_low_ir::{
        serving_tool_choice_none_mask_active_1443_ir, serving_tools_allow_call_1443_ir,
        serving_tools_inject_prompt_1443_ir,
    };
    use leansonic_core::serving::{mask_logits_for_tool_choice_none, OpenAiToolDef};

    #[test]
    fn red_green_1443_dory2_tool_choice_none_mask_and_ssot() {
        assert!(serving_tools_inject_prompt_1443_ir(true));
        assert!(!serving_tools_inject_prompt_1443_ir(false));
        assert!(serving_tools_allow_call_1443_ir(true, false));
        assert!(!serving_tools_allow_call_1443_ir(true, true));
        assert!(serving_tool_choice_none_mask_active_1443_ir(true, true));
        assert!(!serving_tool_choice_none_mask_active_1443_ir(true, false));
        assert!(!serving_tool_choice_none_mask_active_1443_ir(false, true));

        let mut logits = vec![-1.0f32; 32];
        logits[DORY2_TOK_TOOL_CALL as usize] = 9.5;
        logits[7] = 4.2;
        assert_eq!(argmax_dory2_f32(&logits), DORY2_TOK_TOOL_CALL);
        mask_logits_for_tool_choice_none(
            &mut logits,
            Some(&ToolChoice::None),
            &[DORY2_TOK_TOOL_CALL as usize],
        );
        assert_eq!(argmax_dory2_f32(&logits), 7);

        let tools = vec![OpenAiToolDef {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];
        let req_auto = leansonic_core::serving::format_openai_tools_system_block(
            &tools,
            Some(&ToolChoice::Auto),
        );
        let req_none = leansonic_core::serving::format_openai_tools_system_block(
            &tools,
            Some(&ToolChoice::None),
        );
        assert_eq!(req_auto, req_none);
    }

    #[test]
    fn red_green_1473_tool_none_spec_eligibility_and_solo_mask_parity() {
        // 1. Spec eligibility under tool_choice="none" (K=4, d=1, spec ON, no grammar)
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, false, true
        ));
        assert!(dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, false, false
        ));
        // Respects --spec 0, grammar, and K<=d fail-closed!
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, false, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 1, true, true, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            1, 1, true, false, true
        ));
        assert!(!dory2_tool_none_spec_eligible_1473_ir(
            4, 0, true, false, true
        ));
        assert!(!dory2_tool_none_spec_worth_draft_1473_ir(true, 4096, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 512, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 32, 32));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(true, 4096, 512));
        assert!(dory2_tool_none_spec_worth_draft_1473_ir(false, 4096, 32));

        // 2. argmax_excluding_tok_1473 matches Solo `mask_logits_for_tool_choice_none` + argmax_dory2_f32
        let specials = [
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::NAN,
        ];
        for (idx, &v14) in specials.iter().enumerate() {
            for &v7 in &specials {
                let mut logits = vec![f32::NEG_INFINITY; 32];
                logits[DORY2_TOK_TOOL_CALL as usize] = v14;
                logits[7] = v7;
                logits[20] = if idx % 2 == 0 { 0.0 } else { f32::NEG_INFINITY };
                let got =
                    argmax_excluding_tok_1473(&logits, Some(DORY2_TOK_TOOL_CALL), DORY2_TOK_IM_END);
                let mut masked = logits.clone();
                mask_logits_for_tool_choice_none(
                    &mut masked,
                    Some(&ToolChoice::None),
                    &[DORY2_TOK_TOOL_CALL as usize],
                );
                let solo = argmax_dory2_f32(&masked);
                assert_eq!(got, solo, "mismatch for v14={v14}, v7={v7}");
                assert_ne!(got, DORY2_TOK_TOOL_CALL);
            }
        }
    }

    #[test]
    fn red_green_1491_serve_dory2_cold_long_short_out_skip_policy() {
        // Primary target: P=19,600 (>16,384), max_new in {1, 2}, K=4, d=1, no tools/grammar/think, cold
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 2, 4, 1, true, false, false, false, true, false, false, true
        ));
        // Clamped max_new=2 at ctx=32,768, P=32,766 -> max_new = 2 -> eligible
        let clamped = dory2_serve_max_new_clamp_1465_ir(128, 32_766, 32_768);
        assert_eq!(clamped, 2);
        assert!(dory2_cold_long_short_out_skip_draft_1491_ir(
            32_766, clamped, 4, 1, true, false, false, false, true, false, false, true
        ));
        // Secondary boundaries: P=16,384 (cacheable), max_new=3, reusable parent, keep_for_resend -> false
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            16_384, 1, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            16_385, 3, 4, 1, true, false, false, false, true, false, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, true, false, true
        ));
        assert!(!dory2_cold_long_short_out_skip_draft_1491_ir(
            19_600, 1, 4, 1, true, false, false, false, true, false, true, true
        ));
    }

    #[test]
    fn red_green_1605_dory2_reasoning_budget_normal_and_grammar_paths() {
        use leansonic_core::grammar::{GrammarState, JsonSchema};

        // Synthetic 1-byte ASCII vocab + Dory2 special tokens so CompiledGrammar advances on visible tokens.
        let mut vocab = vec![Vec::new(); 128];
        for b in 0u8..128 {
            vocab[b as usize] = vec![b];
        }
        let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab);

        for (budget, expected_reasoning_len, expected_close_at) in [
            (Some(0usize), 0usize, Some(0usize)),
            (Some(1usize), 1usize, Some(1usize)),
            (Some(8usize), 8usize, Some(8usize)),
            (None, 9usize, None),
        ] {
            // 1. Normal decode path simulation calling production `dory2_observe_committed_token_1605`
            let mut pipe = ServingTurnPipeline::with_optional_controls(
                Dory2Dialect::new(true, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
                budget,
                None,
                false,
                16,
                None,
            );
            let mut in_think = true;
            let mut reasoning_ids = Vec::new();
            let mut visible_ids = Vec::new();
            let mut gen = Vec::new();
            let mut close_step = None;

            for step in 0..9usize {
                let tok = if in_think { 100u32 } else { b'a' as u32 };
                let (dec, keep) = dory2_observe_committed_token_1605(
                    &mut pipe,
                    tok,
                    &mut in_think,
                    &mut reasoning_ids,
                    &mut visible_ids,
                    None,
                );
                if keep {
                    gen.push(tok);
                }
                if dec == TurnStepDecision::ForceCloseThinking {
                    close_step = Some(if keep { step + 1 } else { step });
                    let _ = dory2_observe_committed_token_1605(
                        &mut pipe,
                        DORY2_TOK_THINK_END,
                        &mut in_think,
                        &mut reasoning_ids,
                        &mut visible_ids,
                        None,
                    );
                    gen.push(DORY2_TOK_THINK_END);
                }
            }
            assert_eq!(
                reasoning_ids.len(),
                expected_reasoning_len,
                "normal path budget={budget:?}"
            );
            assert_eq!(
                close_step, expected_close_at,
                "normal path close_step budget={budget:?}"
            );
            if budget.is_some() {
                assert!(
                    !in_think,
                    "normal path must leave thinking after budget={budget:?}"
                );
                assert!(
                    !visible_ids.is_empty(),
                    "normal path must transition to visible answer tokens after budget={budget:?}"
                );
                assert!(
                    gen.contains(&DORY2_TOK_THINK_END),
                    "normal path must inject DORY2_TOK_THINK_END on budget={budget:?}"
                );
                // Re-opening `<think>` must be ignored once budget is exhausted.
                let _ = dory2_observe_committed_token_1605(
                    &mut pipe,
                    DORY2_TOK_THINK,
                    &mut in_think,
                    &mut reasoning_ids,
                    &mut visible_ids,
                    None,
                );
                assert!(
                    !in_think,
                    "re-opening <think> after budget close must be blocked"
                );
            }

            // 2. Grammar-constrained decode path simulation (`JsonSchema::Integer`)
            let mut g_pipe = ServingTurnPipeline::with_optional_controls(
                Dory2Dialect::new(true, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
                budget,
                None,
                false,
                16,
                None,
            );
            let mut cg_opt = Some(CompiledGrammar::with_shared_vocab(
                GrammarState::from_json_schema(JsonSchema::Integer),
                &shared_vocab,
                vec![DORY2_TOK_IM_END],
                32,
            ));
            let mut g_arb = leansonic_core::serving::ResponseFormatToolArbiter1730::strict_json();
            let mut g_in_think = true;
            let mut g_reasoning = Vec::new();
            let mut g_visible = Vec::new();
            let mut g_close_step = None;

            for step in 0..9usize {
                let tok = if g_in_think { 100u32 } else { b'7' as u32 };
                let (dec, keep) = dory2_observe_committed_token_1605(
                    &mut g_pipe,
                    tok,
                    &mut g_in_think,
                    &mut g_reasoning,
                    &mut g_visible,
                    Some((&mut cg_opt, &mut g_arb)),
                );
                if dec == TurnStepDecision::ForceCloseThinking {
                    g_close_step = Some(if keep { step + 1 } else { step });
                    let _ = dory2_observe_committed_token_1605(
                        &mut g_pipe,
                        DORY2_TOK_THINK_END,
                        &mut g_in_think,
                        &mut g_reasoning,
                        &mut g_visible,
                        None,
                    );
                }
            }
            assert_eq!(
                g_reasoning.len(),
                expected_reasoning_len,
                "grammar path budget={budget:?}"
            );
            assert_eq!(
                g_close_step, expected_close_at,
                "grammar path close_step budget={budget:?}"
            );
            if budget.is_some() {
                assert!(!g_in_think);
                assert!(!g_visible.is_empty());
                assert!(
                    cg_opt.as_ref().unwrap().is_accepting(),
                    "grammar must advance on visible digits after forced </think> for budget={budget:?}"
                );
            }
        }
    }

    /// Issue `#1681` Real Red→Green regression test:
    /// 1. Proves token-by-token incremental `StreamDelta::Reasoning` and `StreamDelta::Visible`
    ///    emission BEFORE turn completion (`!tools_active` -> `0` end-of-turn buffering, including
    ///    split multi-byte UTF-8 codepoints and leading-whitespace trim parity).
    /// 2. Proves fail-closed `<tool_call>` XML holdback when `tools_active == true`:
    ///    - Prose preamble streams live prior to `<tool_call>`.
    ///    - Both special-token `DORY2_TOK_TOOL_CALL` and split character prefixes (`"<tool"`,
    ///      `"_call>"`) hold back `0` raw XML bytes from `StreamDelta::Visible` while extracting
    ///      `tool_calls_json` identically to non-streaming.
    ///    - Undeclared tool names (`#1483`) fail closed into `visible_text` and flush cleanly at
    ///      `finalize` so streaming and non-streaming visible outputs match 100%.
    #[test]
    fn red_green_1681_dory2_incremental_stream_and_tool_holdback() {
        let mut vocab = vec![Vec::new(); 256];
        vocab[DORY2_TOK_TOOL_CALL as usize] = b"<tool_call>".to_vec();
        vocab[100] = b"\n".to_vec();
        vocab[101] = b"Plan".to_vec();
        vocab[102] = b" step".to_vec();
        vocab[103] = b"\n\n".to_vec();
        vocab[104] = b"Hello".to_vec();
        vocab[105] = b", ".to_vec();
        // Split 3-byte UTF-8 '語' (`E8 AA 9E`) across two tokens to test UTF-8 boundary holdback
        vocab[106] = vec![0xE8, 0xAA];
        vocab[107] = vec![0x9E, b'!'];
        vocab[108] = b"<tool".to_vec();
        vocab[109] =
            b"_call><function=get_time><parameter=tz>UTC</parameter></function></tool_call>"
                .to_vec();
        vocab[110] =
            b"<function=ghost_fn><parameter=x>1</parameter></function></tool_call>".to_vec();
        vocab[111] = b"x < 5".to_vec();

        // Case A: `!tools_active` -> immediate token-by-token streaming BEFORE finalize!
        let mut st = Dory2ChannelStreamer1681::new(&vocab, false);
        let mut events: Vec<(bool, String)> = Vec::new();
        st.on_reasoning_token(100, &mut |ev| {
            if let StreamDelta::Reasoning(s) = ev {
                events.push((false, s.to_string()));
            }
        });
        assert!(
            events.is_empty(),
            "leading whitespace must not emit empty/ws first reasoning chunk"
        );
        st.on_reasoning_token(101, &mut |ev| {
            if let StreamDelta::Reasoning(s) = ev {
                events.push((false, s.to_string()));
            }
        });
        assert_eq!(
            events.len(),
            1,
            "#1681 Red->Green: first reasoning token MUST emit live before finalize"
        );
        assert_eq!(events[0], (false, "Plan".to_string()));
        st.on_reasoning_token(102, &mut |ev| {
            if let StreamDelta::Reasoning(s) = ev {
                events.push((false, s.to_string()));
            }
        });
        assert_eq!(events.len(), 2);

        st.on_visible_token(103, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                events.push((true, s.to_string()));
            }
        });
        st.on_visible_token(104, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                events.push((true, s.to_string()));
            }
        });
        // Critical Red->Green assertion: visible delta emitted mid-turn (before 105..107 & finalize)!
        assert_eq!(
            events.last(),
            Some(&(true, "Hello".to_string())),
            "#1681 Red->Green: visible delta MUST stream live on token 104 before turn end"
        );
        st.on_visible_token(105, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                events.push((true, s.to_string()));
            }
        });
        let before_partial_utf8 = events.len();
        st.on_visible_token(106, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                events.push((true, s.to_string()));
            }
        });
        assert_eq!(
            events.len(),
            before_partial_utf8,
            "incomplete 2/3-byte UTF-8 sequence must wait cleanly for continuation byte"
        );
        st.on_visible_token(107, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                events.push((true, s.to_string()));
            }
        });
        let (r_out, v_out, tc_out) = st.finalize(&[], false, &mut |ev| match ev {
            StreamDelta::Reasoning(s) => events.push((false, s.to_string())),
            StreamDelta::Visible(s) => events.push((true, s.to_string())),
            _ => {}
        });
        assert!(tc_out.is_empty());
        assert_eq!(r_out, "Plan step");
        assert_eq!(v_out, "Hello, 語!");
        let streamed_r: String = events
            .iter()
            .filter(|(is_v, _)| !*is_v)
            .map(|(_, s)| s.as_str())
            .collect();
        let streamed_v: String = events
            .iter()
            .filter(|(is_v, _)| *is_v)
            .map(|(_, s)| s.as_str())
            .collect();
        assert_eq!(streamed_r, r_out);
        assert_eq!(streamed_v, v_out);

        // Case B: `tools_active == true` with prose preamble + split `<tool` + `_call>...`
        let tools = vec![OpenAiToolDef {
            name: "get_time".to_string(),
            description: "get current time".to_string(),
            parameters_json: "{\"type\":\"object\",\"properties\":{\"tz\":{\"type\":\"string\"}}}"
                .to_string(),
        }];
        let mut st_tool = Dory2ChannelStreamer1681::new(&vocab, true);
        let mut vis_chunks: Vec<String> = Vec::new();
        st_tool.on_visible_token(104, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        assert_eq!(
            vis_chunks,
            vec!["Hello".to_string()],
            "non-tag preamble must stream live even when tools_active == true"
        );
        // Non-tag `<` comparison (`x < 5`) must NOT stay stuck because `< 5` is not a prefix of `<tool_call>`
        st_tool.on_visible_token(105, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        st_tool.on_visible_token(111, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        assert_eq!(vis_chunks.concat(), "Hello, x < 5");
        // Split `<tool` prefix must hold back `5 <= 10` bytes, then latch on `_call>...` with 0 XML leaked!
        let pre_xml_len = vis_chunks.len();
        st_tool.on_visible_token(108, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        st_tool.on_visible_token(109, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        assert_eq!(
            vis_chunks.len(),
            pre_xml_len,
            "zero raw `<tool_call>` XML bytes may leak into StreamDelta::Visible"
        );
        let (_, v_tool, tc_tool) = st_tool.finalize(&tools, false, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                vis_chunks.push(s.to_string());
            }
        });
        assert_eq!(v_tool, "Hello, x < 5");
        assert_eq!(vis_chunks.concat(), v_tool);
        assert_eq!(tc_tool.len(), 1);
        assert!(tc_tool[0].contains("\"get_time\""));

        // Case C: `tools_active == true` with undeclared tool (`ghost_fn`) -> fail-closed visible flush at finalize!
        let mut st_reject = Dory2ChannelStreamer1681::new(&vocab, true);
        let mut rej_chunks: Vec<String> = Vec::new();
        st_reject.on_visible_token(DORY2_TOK_TOOL_CALL, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                rej_chunks.push(s.to_string());
            }
        });
        st_reject.on_visible_token(110, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                rej_chunks.push(s.to_string());
            }
        });
        assert!(
            rej_chunks.is_empty(),
            "held back until closing tag & allowlist check"
        );
        let (_, v_rej, tc_rej) = st_reject.finalize(&tools, false, &mut |ev| {
            if let StreamDelta::Visible(s) = ev {
                rej_chunks.push(s.to_string());
            }
        });
        assert!(
            tc_rej.is_empty(),
            "#1483 undeclared tool must not emit tool_calls"
        );
        assert_eq!(rej_chunks.concat(), v_rej);
    }

    #[test]
    fn test_dory2_multislot_commit_token_budget_and_streaming_1682() {
        let cancel = Arc::new(AtomicBool::new(false));

        // 1. `reasoning_budget_tokens == Some(0)` forces immediate `</think>` with 0 reasoning tokens.
        let (tx0, rx0) = mpsc::channel();
        let mut slot0 = Dory2ActiveSlot1682 {
            slot: 0,
            cur_tok: 100,
            pending_forced_tok: None,
            generated: Vec::new(),
            max_new: 8,
            num_loops: 4,
            in_think: true,
            suppress_tool_call_tok: false,
            grammar: None,
            rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
            script_filter: leansonic_core::serving::TurnScriptFilter::disabled(),
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                Dory2Dialect::new(true, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
                Some(0),
                None,
                false,
                8,
                Some(Arc::clone(&cancel)),
            ),
            events: tx0,
            cancel: Arc::clone(&cancel),
        };
        let (done0, stop0) = commit_dory2_active_slot_token_1682(&mut slot0, 100);
        assert!(!done0 && !stop0);
        assert!(!slot0.in_think);
        assert_eq!(slot0.generated, vec![DORY2_TOK_THINK_END]);
        assert_eq!(slot0.cur_tok, DORY2_TOK_THINK_END);
        assert!(
            rx0.try_recv().is_err(),
            "0 reasoning tokens must be emitted"
        );

        // 2. `reasoning_budget_tokens == Some(2)` emits 2 reasoning tokens and schedules
        // `pending_forced_tok = Some(DORY2_TOK_THINK_END)` without any out-of-band forward pass.
        let (tx2, rx2) = mpsc::channel();
        let mut slot2 = Dory2ActiveSlot1682 {
            slot: 2,
            cur_tok: 201,
            pending_forced_tok: None,
            generated: Vec::new(),
            max_new: 8,
            num_loops: 4,
            in_think: true,
            suppress_tool_call_tok: false,
            grammar: None,
            rf_arbiter: leansonic_core::serving::ResponseFormatToolArbiter1730::disabled(),
            script_filter: leansonic_core::serving::TurnScriptFilter::disabled(),
            turn_pipe: ServingTurnPipeline::with_optional_controls(
                Dory2Dialect::new(true, DORY2_TOK_THINK, DORY2_TOK_THINK_END),
                Some(2),
                None,
                false,
                8,
                Some(Arc::clone(&cancel)),
            ),
            events: tx2,
            cancel: Arc::clone(&cancel),
        };
        let (d1, _) = commit_dory2_active_slot_token_1682(&mut slot2, 201);
        assert!(!d1 && slot2.pending_forced_tok.is_none());
        let (d2, _) = commit_dory2_active_slot_token_1682(&mut slot2, 202);
        assert!(!d2);
        assert_eq!(slot2.pending_forced_tok, Some(DORY2_TOK_THINK_END));
        assert!(!slot2.in_think);
        let forced = slot2.pending_forced_tok.take().unwrap();
        let (d3, _) = commit_dory2_active_slot_token_1682(&mut slot2, forced);
        assert!(!d3);
        let (d4, _) = commit_dory2_active_slot_token_1682(&mut slot2, 303);
        assert!(!d4);
        let (d5, hs5) = commit_dory2_active_slot_token_1682(&mut slot2, DORY2_TOK_IM_END);
        assert!(d5 && hs5);

        let mut r_toks = Vec::new();
        let mut v_toks = Vec::new();
        while let Ok(ev) = rx2.try_recv() {
            match ev {
                Dory2BatchEvent1682::ReasoningToken(t) => r_toks.push(t),
                Dory2BatchEvent1682::VisibleToken(t) => v_toks.push(t),
                _ => {}
            }
        }
        assert_eq!(r_toks, vec![201, 202]);
        assert_eq!(v_toks, vec![303]);
    }

    #[test]
    fn test_dory2_wave3_salt_fingerprint_1720_and_mask_order_1706() {
        use super::super::{compute_verified_cache_salt_fingerprint_1720, DORY2_TOK_TOOL_CALL};
        use leansonic_core::grammar::AllowBitset;

        // 1. `#1720` + `#1616`: Unsalted, empty, and control-char salts return `(0, 0, None)`.
        assert_eq!(
            compute_verified_cache_salt_fingerprint_1720(None),
            (0, 0, None)
        );
        assert_eq!(
            compute_verified_cache_salt_fingerprint_1720(Some("")),
            (0, 0, None)
        );
        assert_eq!(
            compute_verified_cache_salt_fingerprint_1720(Some("bad\0salt")),
            (0, 0, None)
        );
        assert_eq!(
            compute_verified_cache_salt_fingerprint_1720(Some("bad\x1fsalt")),
            (0, 0, None)
        );

        let (hi_a1, lo_a1, hex_a1) =
            compute_verified_cache_salt_fingerprint_1720(Some("tenant-alpha-v1"));
        let (hi_a2, lo_a2, hex_a2) =
            compute_verified_cache_salt_fingerprint_1720(Some("tenant-alpha-v1"));
        let (hi_b, lo_b, hex_b) =
            compute_verified_cache_salt_fingerprint_1720(Some("tenant-beta-v1"));
        assert!(hi_a1 >= 1 && hex_a1.is_some());
        assert_eq!(
            hi_a1,
            leansonic_core::serving::compute_cache_salt_tag(Some("tenant-alpha-v1"))
        );
        assert_eq!((hi_a1, lo_a1, hex_a1), (hi_a2, lo_a2, hex_a2));
        assert_ne!((hi_a1, lo_a1, hex_a1), (hi_b, lo_b, hex_b));

        // 2. `#1706`: Prove `intersect_if_nonempty` BEFORE clearing `DORY2_TOK_TOOL_CALL`
        // matches CPU `mask_logits_for_tool_choice_none` + `intersect_if_nonempty` semantics!
        // When `grammar = {10, DORY2_TOK_TOOL_CALL}` and `script_filter = {DORY2_TOK_TOOL_CALL}`:
        // - `grammar & script_filter` is NON-EMPTY (`{DORY2_TOK_TOOL_CALL}`), so `intersect_if_nonempty`
        //   keeps `{DORY2_TOK_TOOL_CALL}` instead of reverting to `{10, DORY2_TOK_TOOL_CALL}`;
        // - Clearing `DORY2_TOK_TOOL_CALL` afterward yields empty (`fallback = IM_END`), matching CPU!
        let tc = DORY2_TOK_TOOL_CALL as usize;
        let mut g_bs = AllowBitset::new_empty(DORY2_VOCAB_1423_SSOT);
        g_bs.allow(10);
        g_bs.allow(tc);
        let mut sf_bs = AllowBitset::new_empty(DORY2_VOCAB_1423_SSOT);
        sf_bs.allow(tc);

        let mut eff_after = g_bs.intersect_if_nonempty(&sf_bs);
        eff_after.disallow(tc);
        assert!(!eff_after.has_any_allowed());

        // Contrast with wrong order (clearing `tc` first would falsely revert to `{10}`!).
        let mut g_wrong = g_bs.clone();
        g_wrong.disallow(tc);
        let wrong_eff = g_wrong.intersect_if_nonempty(&sf_bs);
        assert!(wrong_eff.is_allowed(10));
    }

    #[test]
    fn test_dory2_gpu_serve_wave3_1706_json_and_1720_fork_0ulp() {
        use leansonic_core::grammar::{JsonSchema, ResponseFormat};
        use leansonic_core::serving::{
            GenerationRequest, OpenAiToolDef, ScriptFilterMode, ServingBackend, ToolChoice,
        };
        use std::path::Path;

        let Ok(gguf_path) = std::env::var("DORY2_GGUF_PATH") else {
            return;
        };
        if !Path::new(&gguf_path).exists() {
            return;
        }

        let mk_req = |prompt: String, max_tokens: usize| -> GenerationRequest {
            GenerationRequest {
                model: "dory2.0-4b".to_string(),
                prompt,
                messages: Vec::new(),
                message_tool_calls: Vec::new(),
                message_tool_call_ids: Vec::new(),
                message_reasoning: Vec::new(),
                tools: Vec::new(),
                max_tokens,
                stream: true,
                reasoning_effort: Some("none".to_string()),
                include_usage: true,
                continuous_usage_stats: false,
                reasoning_budget_tokens: None,
                tool_choice: None,
                response_format: None,
                temperature: 0.0,
                top_p: 1.0,
                seed: 42,
                script_filter: None,
                num_loops: None,
                cache_salt: None,
            }
        };

        // 1. `#1706`: Compare `Dory2ServingBackend` (`C = 16`) with `use_ms_json_gpu_1706 = false` (A)
        // vs `true` (B) across `M = 0, 1, 4, 8, 15, 16`, mixed `num_loops`, thinking, `ja-strict`,
        // `tool_choice=none`, forced tool, and mid-flight cancellation + slot reuse (`100% 0-ULP`!).
        {
            let schema_json = r#"{"type":"object","properties":{"city":{"type":"string"},"status":{"type":"string","enum":["ok","busy","idle"]},"code":{"type":"integer"}},"required":["city","status","code"],"additionalProperties":false}"#;
            let schema = JsonSchema::from_json_str(schema_json).expect("parse schema");
            let rf_strict = ResponseFormat::JsonSchema {
                name: "city_status".to_string(),
                schema,
            };
            let tool_def = OpenAiToolDef {
                name: "lookup_node".to_string(),
                description: "Look up cluster node".to_string(),
                parameters_json: r#"{"type":"object","properties":{"host":{"type":"string"}},"required":["host"]}"#.to_string(),
            };

            let run_suite = |gpu_json: bool| -> Vec<(String, String, Vec<usize>, String, usize)> {
                let mut eng =
                    Dory2GpuEngine::load_from_path(Path::new(&gguf_path), 4096).expect("load");
                eng.set_use_ms_json_gpu_1706(gpu_json);
                eng.init_slots(16).expect("init_slots(16)");
                let backend = Arc::new(
                    Dory2ServingBackend::new(eng, 4, Dory2KvMode::PerLoop, 1, false).expect("be"),
                );

                // Wave with mixed JSON (`M = 8` + `ja-strict` + `tool_choice=none`), free-text,
                // thinking (`reasoning_budget_tokens = Some(4)` -> transitions to JSON!),
                // `num_loops = 2`, forced tool, and 1 cancelled request followed by reuse!
                let mut reqs: Vec<(GenerationRequest, bool)> = Vec::with_capacity(16);
                for i in 0..16usize {
                    let mut req = mk_req(
                        format!("Provide node #{i} status record for Tokyo cluster."),
                        24,
                    );
                    req.reasoning_effort = Some("none".to_string());
                    match i {
                        0..=5 => {
                            req.response_format = Some(rf_strict.clone());
                        }
                        6 => {
                            req.response_format = Some(rf_strict.clone());
                            req.script_filter = Some(ScriptFilterMode::JaStrict);
                            req.prompt = "東京クラスタの状態をJSONで出力してください。".to_string();
                        }
                        7 => {
                            req.response_format = Some(rf_strict.clone());
                            req.tools = vec![tool_def.clone()];
                            req.tool_choice = Some(ToolChoice::None);
                        }
                        8 => {
                            // Thinking budget = 4 -> transitions out of `<think>` into JSON mid-decode!
                            req.reasoning_effort = Some("low".to_string());
                            req.reasoning_budget_tokens = Some(4);
                            req.response_format = Some(rf_strict.clone());
                        }
                        9 => {
                            // Different loop count (`K = 2`) + JSON
                            req.num_loops = Some(2);
                            req.response_format = Some(rf_strict.clone());
                        }
                        10 => {
                            // Forced named tool (must stay on enforcer path, not R!)
                            req.tools = vec![tool_def.clone()];
                            req.tool_choice =
                                Some(ToolChoice::NamedFunction("lookup_node".to_string()));
                        }
                        11 => {
                            // Pre-cancelled request to exercise cancel + immediate slot reuse!
                        }
                        _ => {
                            // Unconstrained free text (`M` unselected rows)
                        }
                    }
                    reqs.push((req, i == 11));
                }

                let bar = Arc::new(std::sync::Barrier::new(16));
                let mut handles = Vec::with_capacity(16);
                for (idx, (req, pre_cancel)) in reqs.into_iter().enumerate() {
                    let be = Arc::clone(&backend);
                    let b = Arc::clone(&bar);
                    handles.push(std::thread::spawn(move || {
                        let cancel = Arc::new(AtomicBool::new(pre_cancel));
                        let mut sse_buf = String::new();
                        b.wait();
                        let out = be
                            .generate_stream_cancellable(&req, idx, cancel, &mut |ev| match ev {
                                StreamDelta::Reasoning(s) => {
                                    sse_buf.push_str("[R]");
                                    sse_buf.push_str(s);
                                }
                                StreamDelta::Visible(s) => {
                                    sse_buf.push_str("[V]");
                                    sse_buf.push_str(s);
                                }
                                StreamDelta::ToolCallStart { index, name } => {
                                    sse_buf.push_str(&format!("[TS:{index}:{name}]"));
                                }
                                StreamDelta::ToolCallArgs {
                                    index,
                                    arguments_delta,
                                } => {
                                    sse_buf.push_str(&format!("[TA:{index}:{arguments_delta}]"));
                                }
                                StreamDelta::Keepalive => {}
                            })
                            .expect("generate_stream");
                        (
                            out.text,
                            sse_buf,
                            out.token_ids,
                            format!("{:?}", out.finish_reason),
                            out.usage.completion_tokens,
                        )
                    }));
                }
                let mut out_vec: Vec<_> = handles
                    .into_iter()
                    .map(|h| h.join().expect("join"))
                    .collect();

                // Reuse after cancellation with `M = 15` (`15` strict JSON + `1` free-text)!
                let bar2 = Arc::new(std::sync::Barrier::new(16));
                let mut handles2 = Vec::with_capacity(16);
                for idx in 0..16usize {
                    let be = Arc::clone(&backend);
                    let b = Arc::clone(&bar2);
                    let rf_opt = if idx < 15 {
                        Some(rf_strict.clone())
                    } else {
                        None
                    };
                    handles2.push(std::thread::spawn(move || {
                        let mut req = mk_req(format!("Second wave record #{idx} for Osaka."), 20);
                        req.reasoning_effort = Some("none".to_string());
                        req.response_format = rf_opt;
                        let mut sse_buf = String::new();
                        b.wait();
                        let out = be
                            .generate_stream_cancellable(
                                &req,
                                idx,
                                Arc::new(AtomicBool::new(false)),
                                &mut |ev| {
                                    if let StreamDelta::Visible(s) = ev {
                                        sse_buf.push_str(s);
                                    }
                                },
                            )
                            .expect("wave 2");
                        (
                            out.text,
                            sse_buf,
                            out.token_ids,
                            format!("{:?}", out.finish_reason),
                            out.usage.completion_tokens,
                        )
                    }));
                }
                for h in handles2 {
                    out_vec.push(h.join().expect("join2"));
                }
                out_vec
            };

            let ref_a = run_suite(false);
            let cand_b = run_suite(true);
            assert_eq!(
                cand_b, ref_a,
                "#1706 GPU masked JSON subset re-selection diverged from CPU reference!"
            );
        }

        // 2. `#1720`: Test `Dory2ServingBackend` (`C = 2, max_ctx = 8192`) across:
        //    - Common lengths `4095` (no fork), `4096` (if total == 4096 -> no fork; if total == 4352 -> FORK!),
        //      and `4097` (`4352` total with `4097` common -> FORK at `4096`!),
        //    - Missing `cache_salt` (`0` fork), mismatched `cache_salt` (`0` fork), mismatched `num_loops` (`0` fork),
        //    - Leader `max_tokens = 1` early finish while follower is reserved (`100% 0-ULP` & no hang!).
        {
            let mut eng =
                Dory2GpuEngine::load_from_path(Path::new(&gguf_path), 8192).expect("load 8k");
            eng.init_slots(2).expect("init_slots(2)");
            let tok = eng.tokenizer().clone();
            let backend = Arc::new(
                Dory2ServingBackend::new(eng, 4, Dory2KvMode::PerLoop, 1, false).expect("be 8k"),
            );

            // Build a deterministic shared document whose formatted prompt is in `4,352..4,550` tokens
            // (`< 8,192` `max_ctx`), plus two distinct trailing questions normalized to the exact same token count!
            let fmt = |s: &str| -> Vec<u32> {
                let fp = tok.format_chat_turns(
                    &[leansonic_core::serving::ChatTurnRef {
                        role: "user",
                        content: s,
                        reasoning_content: "",
                        tool_calls: &[],
                    }],
                    &[],
                    None,
                    false,
                );
                tok.encode(&fp)
            };
            let mut shared_doc = String::with_capacity(16_000);
            let mut idx = 0usize;
            while fmt(&format!(
                "{shared_doc}\nQuestion Alpha: Summarize Section 001 in one short sentence."
            ))
            .len()
                < 4352
            {
                shared_doc.push_str(&format!(
                    "Section {idx:03}: Blackwell sm_120 Tensor Core L1/SMEM carveout invariant record {idx}. "
                ));
                idx += 1;
            }
            let q1 = format!(
                "{shared_doc}\nQuestion Alpha: Summarize Section 001 in one short sentence."
            );
            let mut q2 = format!(
                "{shared_doc}\nQuestion Bravo: Summarize Section 002 in one short sentence."
            );
            // Pad q2 with spaces/words until encoded chat prompt length matches q1!
            let ids1 = fmt(&q1);
            assert!(
                ids1.len() >= 4352 && ids1.len() < 4600,
                "shared prompt len={}",
                ids1.len()
            );
            while fmt(&q2).len() < ids1.len() {
                q2.push_str(" now");
            }
            while fmt(&q2).len() > ids1.len() {
                q2.pop();
            }
            let ids2 = fmt(&q2);
            assert_eq!(ids1.len(), ids2.len());
            assert_eq!(&ids1[..4096], &ids2[..4096]);

            type PairOut1720 = (
                (String, Vec<usize>),
                (String, Vec<usize>),
                Dory2ForkStats1720,
            );
            let run_pair = |opt_in: bool,
                            salt1: Option<&str>,
                            salt2: Option<&str>,
                            loops2: Option<usize>,
                            max1: usize,
                            max2: usize,
                            p1: String,
                            p2: String|
             -> PairOut1720 {
                backend.set_c2_chunk_fork_1720(opt_in);
                let before = backend.fork_stats_1720();
                let bar = Arc::new(std::sync::Barrier::new(2));
                let be1 = Arc::clone(&backend);
                let b1 = Arc::clone(&bar);
                let s1 = salt1.map(str::to_string);
                let h1 = std::thread::spawn(move || {
                    let mut r = mk_req(p1, max1);
                    r.reasoning_effort = Some("none".to_string());
                    r.cache_salt = s1;
                    let mut sse = String::new();
                    b1.wait();
                    let out = be1
                        .generate(&r, 0, &mut |d| sse.push_str(d))
                        .expect("pair req1");
                    assert_eq!(sse, out.text);
                    (out.text, out.token_ids)
                });
                let be2 = Arc::clone(&backend);
                let b2 = Arc::clone(&bar);
                let s2 = salt2.map(str::to_string);
                let h2 = std::thread::spawn(move || {
                    let mut r = mk_req(p2, max2);
                    r.reasoning_effort = Some("none".to_string());
                    r.cache_salt = s2;
                    r.num_loops = loops2;
                    let mut sse = String::new();
                    b2.wait();
                    let out = be2
                        .generate(&r, 1, &mut |d| sse.push_str(d))
                        .expect("pair req2");
                    assert_eq!(sse, out.text);
                    (out.text, out.token_ids)
                });
                let o1 = h1.join().expect("h1");
                let o2 = h2.join().expect("h2");
                let after = backend.fork_stats_1720();
                let delta = Dory2ForkStats1720 {
                    forks_completed: after.forks_completed - before.forks_completed,
                    forks_resumed: after.forks_resumed - before.forks_resumed,
                    forks_invalidated: after.forks_invalidated - before.forks_invalidated,
                    actual_chunks_executed: after.actual_chunks_executed
                        - before.actual_chunks_executed,
                    actual_tokens_prefilled: after.actual_tokens_prefilled
                        - before.actual_tokens_prefilled,
                    last_dtod_bytes: after.last_dtod_bytes,
                    total_dtod_bytes: after.total_dtod_bytes - before.total_dtod_bytes,
                    last_dtod_us: after.last_dtod_us,
                };
                (o1, o2, delta)
            };

            // (a) Baseline `opt_in = false` vs `opt_in = true` with matching `cache_salt` -> `100% 0-ULP`!
            let (ref1, ref2, st_off) = run_pair(
                false,
                Some("tenant-shared-1720"),
                Some("tenant-shared-1720"),
                None,
                16,
                16,
                q1.clone(),
                q2.clone(),
            );
            assert_eq!(st_off.forks_completed, 0);
            assert_eq!(st_off.total_dtod_bytes, 0);

            let (fk1, fk2, st_on) = run_pair(
                true,
                Some("tenant-shared-1720"),
                Some("tenant-shared-1720"),
                None,
                16,
                16,
                q1.clone(),
                q2.clone(),
            );
            assert_eq!(fk1, ref1, "#1720 leader output diverged from baseline!");
            assert_eq!(fk2, ref2, "#1720 follower output diverged from baseline!");
            if st_on.forks_completed == 1 {
                assert_eq!(st_on.forks_resumed, 1);
                assert_eq!(st_on.actual_chunks_executed, 3);
                assert_eq!(
                    st_on.total_dtod_bytes,
                    leansonic_core::generated_spec::DORY2_FORK_TOTAL_DTOD_BYTES_4K_1720_SSOT as u64
                );
            }

            // (b) Missing `cache_salt`, mismatched `cache_salt`, and mismatched `num_loops` -> `0` D2D copies!
            let (_, _, st_nosalt) = run_pair(true, None, None, None, 8, 8, q1.clone(), q2.clone());
            assert_eq!(st_nosalt.forks_completed, 0);
            assert_eq!(st_nosalt.total_dtod_bytes, 0);

            let (_, _, st_badsalt) = run_pair(
                true,
                Some("tenant-A"),
                Some("tenant-B"),
                None,
                8,
                8,
                q1.clone(),
                q2.clone(),
            );
            assert_eq!(st_badsalt.forks_completed, 0);
            assert_eq!(st_badsalt.total_dtod_bytes, 0);

            let (_, _, st_badloops) = run_pair(
                true,
                Some("tenant-A"),
                Some("tenant-A"),
                Some(2),
                8,
                8,
                q1.clone(),
                q2.clone(),
            );
            assert_eq!(st_badloops.forks_completed, 0);
            assert_eq!(st_badloops.total_dtod_bytes, 0);

            // (c) Leader early finish (`max1 = 1`) while follower (`max2 = 16`) is reserved -> no hang & `0-ULP`!
            let (e1, e2, _) = run_pair(
                true,
                Some("tenant-shared-1720"),
                Some("tenant-shared-1720"),
                None,
                1,
                16,
                q1,
                q2,
            );
            assert_eq!(e1.1.len(), 1);
            assert_eq!(e1.1[0], ref1.1[0]);
            assert_eq!(e2, ref2);
        }
    }
}
