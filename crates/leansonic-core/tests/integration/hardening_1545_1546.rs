//! Gate 3 & Gate 5 Red→Green Verification for Issues `#1545` (Muse-Glimmer ATEM Recovery)
//! and `#1546` (Qwen3.8 Sampled Speculative Decoding `0-TV` Width Independence).

use leansonic_core::generated_low_ir::{
    mg_atem_bare_invoke_open_ok_1545_ir, mg_atem_bare_invoke_self_close_1545_ir,
    mg_atem_tool_channel_fallback_param_ok_1545_ir, spec_sampled_should_draw_draft_1546_ir,
    spec_width_proposal_only_ok_1546_ir,
};
use leansonic_core::serving::channel_dialects::{
    parse_atem_block_tool_calls, MgChannelDecoder, MG_TOK_EOM, MG_TOK_EOT, MG_TOK_MESSAGE,
    MG_TOK_START,
};
use leansonic_core::serving::{OpenAiToolDef, StreamDelta, ToolChoice};
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step, proposal_only_max_prob, sample_from_sparse,
};

const NORMAL_TOK: u32 = 42;

fn sample_tools() -> Vec<OpenAiToolDef> {
    vec![
        OpenAiToolDef {
            name: "lookup".to_string(),
            description: "Look up weather".to_string(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}"#.to_string(),
        },
        OpenAiToolDef {
            name: "ping".to_string(),
            description: "Ping".to_string(),
            parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
        },
    ]
}

fn feed_chunked(
    tools: &[OpenAiToolDef],
    tool_choice: Option<&ToolChoice>,
    header_events: &[(u32, &[u8])],
    body: &str,
    chunk_size: usize,
    end_tok: Option<u32>,
) -> (String, Vec<String>) {
    let mut dec = MgChannelDecoder::with_tools(tools, tool_choice);
    let mut streamed_vis = String::new();
    for &(id, bytes) in header_events {
        dec.push_token_bytes(id, bytes, |ev| {
            if let StreamDelta::Visible(s) = ev {
                streamed_vis.push_str(s);
            }
        });
    }
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let end = (i + chunk_size).min(bytes.len());
        dec.push_token_bytes(NORMAL_TOK, &bytes[i..end], |ev| {
            if let StreamDelta::Visible(s) = ev {
                streamed_vis.push_str(s);
            }
        });
        i = end;
    }
    if let Some(et) = end_tok {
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
    assert_eq!(
        dec.visible, streamed_vis,
        "chunk_size={chunk_size}: streamed visible delta must match final visible buffer"
    );
    (dec.visible, dec.tool_calls_json)
}

#[test]
fn red_green_1545_bug_a_to_tool_omitted_invoke_opener_recovers_structured_json() {
    let tools = sample_tools();
    let header: &[(u32, &[u8])] = &[
        (MG_TOK_START, b""),
        (NORMAL_TOK, b"assistant to=lookup"),
        (MG_TOK_MESSAGE, b""),
    ];
    let body = r#"<atem:parameter name="city">Tokyo</atem:parameter><atem:parameter name="days">3</atem:parameter><atem:parameter name="metric">true</atem:parameter></atem:invoke></atem:function_calls>"#;

    for chunk_size in [1, 2, 5, 17, body.len()] {
        let (vis, calls) = feed_chunked(&tools, None, header, body, chunk_size, Some(MG_TOK_EOM));
        assert!(
            vis.is_empty(),
            "chunk={chunk_size}: unexpected visible={vis:?}"
        );
        assert_eq!(
            calls,
            vec![r#"{"name":"lookup","arguments":{"city":"Tokyo","days":3,"metric":true}}"#],
            "chunk={chunk_size}: must recover structured params instead of _raw"
        );
    }

    // Direct parser negative controls: tools_active=false or fallback_tool=None must NOT extract.
    assert!(parse_atem_block_tool_calls(body, &tools, false, Some(&tools[0])).is_empty());
    assert!(parse_atem_block_tool_calls(body, &tools, true, None).is_empty());
    assert!(mg_atem_tool_channel_fallback_param_ok_1545_ir(
        true, false, true, true
    ));
    assert!(!mg_atem_tool_channel_fallback_param_ok_1545_ir(
        false, false, true, true
    ));
    assert!(!mg_atem_tool_channel_fallback_param_ok_1545_ir(
        true, true, true, true
    ));
    assert!(!mg_atem_tool_channel_fallback_param_ok_1545_ir(
        true, false, true, false
    ));
}

#[test]
fn red_green_1545_bug_b_bare_atem_invoke_extracted_across_all_chunk_boundaries() {
    let tools = sample_tools();
    let header: &[(u32, &[u8])] = &[
        (MG_TOK_START, b""),
        (NORMAL_TOK, b"assistant to=user"),
        (MG_TOK_MESSAGE, b""),
    ];
    let body = r#"<atem:invoke name="lookup"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke>"#;
    let expected = vec![r#"{"name":"lookup","arguments":{"city":"Tokyo"}}"#.to_string()];

    for chunk_size in [1, 2, 3, 4, 7, 12, 13, 29, body.len()] {
        let (vis, calls) = feed_chunked(&tools, None, header, body, chunk_size, Some(MG_TOK_EOT));
        assert!(
            vis.is_empty(),
            "chunk={chunk_size}: bare <atem:invoke> must not leak into visible text (got {vis:?})"
        );
        assert_eq!(calls, expected, "chunk={chunk_size}: bare invoke mismatch");
    }

    // Self-closing bare invoke `<atem:invoke name="ping"/>` followed by visible text
    let self_close_body = r#"<atem:invoke name="ping"/>Done."#;
    for chunk_size in [1, 3, 11, self_close_body.len()] {
        let (vis, calls) = feed_chunked(
            &tools,
            None,
            header,
            self_close_body,
            chunk_size,
            Some(MG_TOK_EOT),
        );
        assert_eq!(vis, "Done.", "chunk={chunk_size}");
        assert_eq!(
            calls,
            vec![r#"{"name":"ping","arguments":{}}"#],
            "chunk={chunk_size}"
        );
    }

    // Unclosed bare invoke hitting <|eot|> recovers cleanly via flush_atem_hold
    let unclosed =
        r#"<atem:invoke name="lookup"><atem:parameter name="city">Osaka</atem:parameter>"#;
    let (vis_u, calls_u) = feed_chunked(&tools, None, header, unclosed, 3, Some(MG_TOK_EOT));
    assert!(vis_u.is_empty(), "unclosed bare invoke visible={vis_u:?}");
    assert_eq!(
        calls_u,
        vec![r#"{"name":"lookup","arguments":{"city":"Osaka"}}"#]
    );

    // Negative controls: `tool_choice="none"` suppresses declared ATEM tool markup with 0 tool
    // calls (`#1765` Vuln 4), while markdown code fence, inline code, undeclared tool, and
    // non-boundary prefix `<atem:invoker>` MUST stay visible verbatim with 0 tool calls.
    let (vis_none, calls_none) = feed_chunked(
        &tools,
        Some(&ToolChoice::None),
        header,
        body,
        5,
        Some(MG_TOK_EOT),
    );
    assert!(
        vis_none.is_empty(),
        "#1765 Vuln 4: tool_choice=none must suppress declared bare ATEM invoke, got {vis_none:?}"
    );
    assert!(calls_none.is_empty());

    let fenced = format!("```xml\n{body}\n```");
    let (vis_fenced, calls_fenced) =
        feed_chunked(&tools, None, header, &fenced, 4, Some(MG_TOK_EOT));
    assert_eq!(vis_fenced, fenced);
    assert!(calls_fenced.is_empty());

    let inline_code = format!("Use `{body}` to invoke.");
    let (vis_ic, calls_ic) = feed_chunked(&tools, None, header, &inline_code, 3, Some(MG_TOK_EOT));
    assert_eq!(vis_ic, inline_code);
    assert!(calls_ic.is_empty());

    let undeclared = r#"<atem:invoke name="secret_tool"><atem:parameter name="x">1</atem:parameter></atem:invoke>"#;
    let (vis_un, calls_un) = feed_chunked(&tools, None, header, undeclared, 4, Some(MG_TOK_EOT));
    assert_eq!(vis_un, undeclared);
    assert!(calls_un.is_empty());

    let prefix_mismatch = "<atem:invoker>plain</atem:invoker>";
    let (vis_pm, calls_pm) =
        feed_chunked(&tools, None, header, prefix_mismatch, 2, Some(MG_TOK_EOT));
    assert_eq!(vis_pm, prefix_mismatch);
    assert!(calls_pm.is_empty());

    assert!(mg_atem_bare_invoke_open_ok_1545_ir(true, false, true, true));
    assert!(!mg_atem_bare_invoke_open_ok_1545_ir(
        false, false, true, true
    ));
    assert!(!mg_atem_bare_invoke_open_ok_1545_ir(true, true, true, true));
    assert!(!mg_atem_bare_invoke_open_ok_1545_ir(
        true, false, true, false
    ));
    assert!(mg_atem_bare_invoke_self_close_1545_ir(25, 26, true));
    assert!(!mg_atem_bare_invoke_self_close_1545_ir(25, 26, false));
}

#[test]
fn red_green_1546_proposal_only_width_restores_exact_0tv_chi_squared_and_kills_realized_bias() {
    // Concrete distribution from Issue `#1546` / `HardeningAudit1545_1546.lean`:
    //   target p = (0.5, 0.5), draft q = (0.9, 0.1), width threshold tau = 0.5
    let target_p: Vec<(u32, f64)> = vec![(0, 0.5), (1, 0.5)];
    let draft_q: Vec<(u32, f64)> = vec![(0, 0.9), (1, 0.1)];
    let tau = 0.5f32;
    let n_trials: u64 = 200_000;
    let seed: u64 = 0x1546_B45A_1700_0001;

    // 1. RED control: old realized-token-dependent truncation (`c = q_prob(d)`) produces 0.55/0.45 bias.
    let mut biased_zero = 0u64;
    for step in 0..n_trials {
        let u_d = counter_uniform_f64(seed, step, 0);
        let (d, q_d) = sample_from_sparse(&draft_q, u_d);
        let emit = if (q_d as f32) >= tau {
            let u_acc = counter_uniform_f64(seed, step, 1);
            let u_res = counter_uniform_f64(seed, step, 2);
            leviathan_verify_step(&target_p, &draft_q, d, u_acc, u_res).1
        } else {
            let u_b = counter_uniform_f64(seed, step, 3);
            sample_from_sparse(&target_p, u_b).0
        };
        if emit == 0 {
            biased_zero += 1;
        }
    }
    let exp = (n_trials as f64) * 0.5;
    let biased_chi2 = 2.0 * ((biased_zero as f64) - exp).powi(2) / exp;
    assert!(
        biased_chi2 > 1000.0,
        "RED control must detect strong 0.55/0.45 bias (got zero_rate={:.4}, chi2={:.1})",
        biased_zero as f64 / n_trials as f64,
        biased_chi2
    );

    // 2. GREEN fix: proposal-only summary `proposal_only_max_prob(&draft_q)` before sampling `d`.
    let q_conf = proposal_only_max_prob(&draft_q);
    assert!((q_conf - 0.9f32).abs() < 1e-6);
    assert!(spec_width_proposal_only_ok_1546_ir(true, false));
    assert!(!spec_width_proposal_only_ok_1546_ir(true, true));

    // Test both gate outcomes: tau = 0.5 (keep=true, S=V) AND tau = 0.95 (keep=false, S=empty).
    for test_tau in [0.5f32, 0.95f32] {
        let mut fixed_zero = 0u64;
        for step in 0..n_trials {
            let keep = spec_sampled_should_draw_draft_1546_ir(true, q_conf >= test_tau);
            let emit = if keep {
                let u_d = counter_uniform_f64(seed, step, 0);
                let (d, _) = sample_from_sparse(&draft_q, u_d);
                let u_acc = counter_uniform_f64(seed, step, 1);
                let u_res = counter_uniform_f64(seed, step, 2);
                leviathan_verify_step(&target_p, &draft_q, d, u_acc, u_res).1
            } else {
                let u_b = counter_uniform_f64(seed, step, 3);
                sample_from_sparse(&target_p, u_b).0
            };
            if emit == 0 {
                fixed_zero += 1;
            }
        }
        let chi2 = 2.0 * ((fixed_zero as f64) - exp).powi(2) / exp;
        assert!(
            chi2 < 6.635,
            "GREEN proposal-only gate (tau={test_tau}) must pass chi2 p>0.01 (got zero_rate={:.5}, chi2={:.3})",
            fixed_zero as f64 / n_trials as f64,
            chi2
        );
    }

    // 3. Source-level invariant: `qwen38_mtp.rs` sampled path must gate width with
    //    `proposal_only_max_prob` + `spec_sampled_should_draw_draft_1546_ir` and never read
    //    realized `cur_q_prob` into `policy.mtp_p`.
    let q38_src = include_str!("../../src/qwen38_mtp.rs");
    assert!(q38_src.contains("proposal_only_max_prob(&q_dist)"));
    assert!(q38_src.contains("spec_sampled_should_draw_draft_1546_ir("));
    assert!(!q38_src.contains("cur_q_prob"));
}
