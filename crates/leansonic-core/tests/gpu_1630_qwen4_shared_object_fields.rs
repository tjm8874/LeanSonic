//! Issue `#1630`: Physical `RTX PRO 5000 72 GB` (`Qwen4-35B-A3B` Official NVFP4, `PresetB-Q6Q8`,
//! `FP16 KV`, `ctx=4096`, `C=1`, `greedy`, `thinking off`, `spec=0` & `DFlash-2 cap=7`, `mask=2`, `uniq=2`)
//! benchmark & `0-ULP` parity harness for Shared `Arc` `Frame::ObjectFields.properties`.

use leansonic_core::grammar::{CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab};
use leansonic_core::qwen4_gpu::{Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use leansonic_core::sha256::sha256_hex;
use std::path::Path;
use std::time::Instant;

fn p95(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let idx = (((xs.len() as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(xs.len() - 1);
    xs[idx]
}

fn make_single_enum_schema(m: usize) -> JsonSchema {
    let alts: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    JsonSchema::Object {
        properties: vec![("mode".into(), JsonSchema::Enum(alts), true)],
        additional_properties: false,
    }
}

fn make_8field_enum_schema(m: usize) -> JsonSchema {
    let alts: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
    let props = (0..8)
        .map(|f| (format!("m{f}"), JsonSchema::Enum(alts.clone()), true))
        .collect();
    JsonSchema::Object {
        properties: props,
        additional_properties: false,
    }
}

fn make_ctrl_2choice_schema() -> JsonSchema {
    JsonSchema::Object {
        properties: vec![
            (
                "mode".into(),
                JsonSchema::Enum(vec!["\"air cargo 001\"".into(), "\"air cargo 002\"".into()]),
                true,
            ),
            ("ok".into(), JsonSchema::Boolean, true),
            ("n".into(), JsonSchema::Integer, true),
            ("note".into(), JsonSchema::String, true),
        ],
        additional_properties: false,
    }
}

fn make_ctrl_anyof_schema() -> JsonSchema {
    let sea = JsonSchema::Object {
        properties: vec![
            ("mode".into(), JsonSchema::Const("\"SEA\"".into()), true),
            ("port".into(), JsonSchema::String, true),
        ],
        additional_properties: false,
    };
    let air = JsonSchema::Object {
        properties: vec![
            ("mode".into(), JsonSchema::Const("\"AIR\"".into()), true),
            ("airport".into(), JsonSchema::String, true),
        ],
        additional_properties: false,
    };
    JsonSchema::Union(vec![sea, air])
}

fn make_ctrl_optional_8f_schema() -> JsonSchema {
    let alts: Vec<String> = (0..64).map(|i| format!("\"air cargo {i:03}\"")).collect();
    let props = (0..8)
        .map(|f| (format!("m{f}"), JsonSchema::Enum(alts.clone()), f == 7))
        .collect();
    JsonSchema::Object {
        properties: props,
        additional_properties: false,
    }
}

fn make_ctrl_nested_obj_schema() -> JsonSchema {
    let inner = JsonSchema::Object {
        properties: vec![
            (
                "a".into(),
                JsonSchema::Enum((0..32).map(|i| format!("\"air cargo {i:03}\"")).collect()),
                true,
            ),
            ("b".into(), JsonSchema::Integer, true),
        ],
        additional_properties: false,
    };
    JsonSchema::Object {
        properties: vec![
            ("item".into(), inner, true),
            ("ok".into(), JsonSchema::Boolean, true),
        ],
        additional_properties: false,
    }
}

fn logits_sha256_hex(logits: &[f32]) -> String {
    let mut raw = Vec::with_capacity(logits.len() * 4);
    for &x in logits {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    sha256_hex(&raw)
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen4-35b-a3b-nvfp4 + dflash2"]
fn gpu_1630_qwen4_shared_object_fields_single_session() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1630_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let df2_dir = std::env::var("BENCH_1630_DF2")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-dflash2".to_string());
    let tag = std::env::var("BENCH_1630_TAG").unwrap_or_else(|_| "arm".to_string());

    let tok_path = {
        let p1 = format!("{model_dir}/tokenizer.json");
        if Path::new(&p1).exists() {
            p1
        } else {
            format!("{model_dir}/tokenizer-compat/tokenizer.json")
        }
    };
    let tok = QwenBpeTokenizer::load_from_file(Path::new(&tok_path))
        .map_err(|e| format!("tokenizer load ({tok_path}): {e}"))?;
    let mut vocab_bytes = Vec::with_capacity(Q4_VOCAB);
    for id in 0..Q4_VOCAB as u32 {
        if tok.is_special_token(id) {
            vocab_bytes.push(Vec::new());
        } else {
            vocab_bytes.push(tok.decode_token_bytes(id).to_vec());
        }
    }
    let shared_vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes);
    let eos_ids = vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    let mut gpu = Qwen4GpuEngine::load_from_dir(Path::new(&model_dir), 4096)?;
    gpu.init_slots(1)?;
    let has_df2 = gpu.load_dflash2(Some(Path::new(&df2_dir)))?;
    assert!(has_df2, "DFlash2 must load on RTX PRO 5000");

    let p_single = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON setting mode to \"air cargo 037\". Output JSON only.",
        )],
        "off",
    );
    let p_8field = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON setting m0 through m7 to \"air cargo 037\", \"air cargo 012\", \"air cargo 005\", \"air cargo 042\", \"air cargo 019\", \"air cargo 008\", \"air cargo 055\", \"air cargo 001\". Output JSON only.",
        )],
        "off",
    );
    let p_ctrl = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with mode \"air cargo 001\", ok true, n 10, note \"express\". Output JSON only.",
        )],
        "off",
    );
    let p_anyof = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON for sea freight mode \"SEA\" and port \"Yokohama\". Output JSON only.",
        )],
        "off",
    );
    let p_nested = tok.encode_qwen4_chat_turns(
        &[(
            "user",
            "Return JSON with item {\"a\": \"air cargo 005\", \"b\": 42} and ok true. Output JSON only.",
        )],
        "off",
    );

    let workloads: Vec<(&str, Option<JsonSchema>, &[u32])> = vec![
        ("8field_M256", Some(make_8field_enum_schema(256)), &p_8field),
        ("8field_M64", Some(make_8field_enum_schema(64)), &p_8field),
        ("1field_M64", Some(make_single_enum_schema(64)), &p_single),
        (
            "ctrl_2ch_bool_num",
            Some(make_ctrl_2choice_schema()),
            &p_ctrl,
        ),
        ("ctrl_anyOf", Some(make_ctrl_anyof_schema()), &p_anyof),
        (
            "ctrl_optional_8f",
            Some(make_ctrl_optional_8f_schema()),
            &p_8field,
        ),
        (
            "ctrl_nested_obj",
            Some(make_ctrl_nested_obj_schema()),
            &p_nested,
        ),
        ("ctrl_unconstrained", None, &p_8field),
    ];

    let max_new = 128usize;

    // Warmup
    {
        gpu.reset_slot(0)?;
        gpu.set_forbid_thinking(true);
        gpu.clear_allow_bitset();
        let cur = gpu.prefill_slot(0, &p_single)?;
        let _ = gpu.forward_token(cur, true)?;
    }

    for &spec_cap in &[0usize, 7] {
        for (label, opt_schema, pids) in &workloads {
            gpu.reset_slot(0)?;
            gpu.set_forbid_thinking(true);
            let t_e2e = Instant::now();
            let mut g_opt = if let Some(schema) = opt_schema {
                let rf = ResponseFormat::JsonSchema {
                    name: (*label).to_string(),
                    schema: schema.clone(),
                };
                let mut g = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &shared_vocab,
                    eos_ids.clone(),
                    512,
                )
                .ok_or_else(|| "compile grammar failed".to_string())?;
                g.set_literal_union_bsearch_mode_1574(2);
                g.set_literal_union_unique_mode_1574(2);
                let bs0 = g.allow_bitset().clone();
                gpu.set_allow_bitset(&bs0)?;
                Some(g)
            } else {
                gpu.clear_allow_bitset();
                None
            };
            let first = gpu.prefill_slot(0, pids)?;
            let ttft_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
            if let Some(ref mut g) = g_opt {
                g.advance_token(first);
            }

            let mut hist = pids.to_vec();
            let mut out = vec![first];
            let mut cur = first;
            let mut itls = Vec::new();
            while out.len() < max_new && cur != QWEN_TOK_IM_END && cur != QWEN_TOK_ENDOFTEXT {
                let ts = Instant::now();
                let emitted = if let Some(ref mut g) = g_opt {
                    if spec_cap == 0 {
                        let bs = g.allow_bitset().clone();
                        gpu.set_allow_bitset(&bs)?;
                        let nt = gpu.forward_token(cur, true)?;
                        g.advance_token(nt);
                        vec![nt]
                    } else {
                        let rem = (max_new - out.len()).min(spec_cap);
                        let (em, _, _, _) = gpu.spec_decode_step_guided(&hist, cur, rem, g)?;
                        em
                    }
                } else if spec_cap == 0 {
                    vec![gpu.forward_token(cur, true)?]
                } else {
                    let rem = (max_new - out.len()).min(spec_cap);
                    let (em, _, _, _) = gpu.spec_decode_step(&hist, cur, rem)?;
                    em
                };
                let dt = ts.elapsed().as_secs_f64() * 1e3 / (emitted.len().max(1) as f64);
                for _ in 0..emitted.len() {
                    itls.push(dt);
                }
                for nt in emitted {
                    hist.push(cur);
                    out.push(nt);
                    cur = nt;
                    if out.len() >= max_new || cur == QWEN_TOK_IM_END || cur == QWEN_TOK_ENDOFTEXT {
                        break;
                    }
                }
            }
            let e2e_s = t_e2e.elapsed().as_secs_f64().max(1e-9);
            let tps = (out.len() as f64) / e2e_s;
            let logits = gpu.read_logits()?;
            let lsha = logits_sha256_hex(&logits);
            let toks_csv: String = out
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "RESULT_1630 tag={tag} spec={spec_cap} workload={label} n_tok={} tps={tps:.3} e2e_ms={:.3} ttft_ms={ttft_ms:.3} p95_ms={:.3} logits_sha={lsha} toks=[{toks_csv}]",
                out.len(),
                e2e_s * 1e3,
                p95(itls),
            );
        }
    }
    Ok(())
}
