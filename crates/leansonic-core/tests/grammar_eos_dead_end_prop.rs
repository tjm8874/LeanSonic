//! Issue `#1609` — Gate 3/5 Differential, Bounded-Exploration & Real Red->Green Tests
//! for Grammar EOS Soundness, Safe Pruning, and Dead-End Freedom (`GreatGramma` / `Aufbau` / `AGDecode`).

use std::collections::{HashMap, VecDeque};

use leansonic_core::generated_low_ir::grammar_token_allowed_eos_priority_1609_ir;
use leansonic_core::grammar::{CompiledGrammar, GrammarState, JsonSchema, SharedGrammarVocab};

fn single_byte_vocab_with_eos(eos_bytes: Vec<u8>) -> Vec<Vec<u8>> {
    let mut vocab = Vec::with_capacity(257);
    for b in 0u8..=255u8 {
        vocab.push(vec![b]);
    }
    vocab.push(eos_bytes);
    vocab
}

fn multi_token_json_vocab(eos_bytes: Vec<u8>) -> (Vec<Vec<u8>>, u32, u32) {
    let mut vocab = Vec::with_capacity(280);
    for b in 0u8..=255u8 {
        vocab.push(vec![b]);
    }
    for tok in [
        &b"\"a\""[..],
        b"\",",
        b"\":",
        b"\"}",
        b"{\"",
        b"0.",
        b"1e+",
        b"1e-",
        b"\\n\"",
        b"true",
        b"false",
        b"null",
    ] {
        vocab.push(tok.to_vec());
    }
    let eos_id = vocab.len() as u32;
    vocab.push(eos_bytes);
    let ctrl_opener_id = vocab.len() as u32;
    vocab.push(Vec::new());
    (vocab, eos_id, ctrl_opener_id)
}

#[test]
fn owner_counterexample_1609_nonempty_eos_blocked_across_all_256_bytes_and_string_modes() {
    // Reproduces the exact #1609 counterexample from @tjm8874:
    // 256 single-byte tokens (IDs 0..=255) + ID 256 as EOS with empty, `"<|im_end|>"`,
    // and every single byte `0u8..=255u8`, tested across `string_body_mode_968` in {0, 1, 2}
    // on both cold and cached masks.
    let mut eos_payloads: Vec<Vec<u8>> = vec![Vec::new(), b"<|im_end|>".to_vec()];
    for b in 0u8..=255u8 {
        eos_payloads.push(vec![b]);
    }

    for eos_bytes in eos_payloads {
        let vocab = single_byte_vocab_with_eos(eos_bytes.clone());
        let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
        for mode in 0u8..=2u8 {
            let mut cg = CompiledGrammar::with_shared_vocab(
                GrammarState::from_json_schema(JsonSchema::String),
                &shared,
                vec![256],
                64,
            );
            cg.set_string_body_mode_968(mode);

            assert!(cg.advance_token(b'"' as u32));
            assert!(!cg.is_accepting());

            assert!(
                !cg.allow_bitset().is_allowed(256),
                "cold mask erroneously allowed EOS (bytes={eos_bytes:?}, mode={mode}) in open string"
            );
            assert!(
                !cg.allow_bitset().is_allowed(256),
                "cached mask erroneously allowed EOS (bytes={eos_bytes:?}, mode={mode}) in open string"
            );
            assert!(
                !cg.advance_token(256),
                "advance_token erroneously accepted EOS (bytes={eos_bytes:?}, mode={mode}) in open string"
            );
            assert!(!cg.is_accepting());

            // Backslash-pending `\` (`Frame::StringBody { escaped: true }`): EOS MUST be rejected!
            assert!(cg.advance_token(b'\\' as u32));
            assert!(!cg.is_accepting());
            assert!(
                !cg.allow_bitset().is_allowed(256),
                "EOS erroneously allowed right after backslash (bytes={eos_bytes:?}, mode={mode})"
            );
            assert!(!cg.advance_token(256));
            // Per existing 8-escape spec (`" \ / b f n r t`), `\u` is rejected at `u`.
            assert!(!cg.allow_bitset().is_allowed(b'u' as usize));
            assert!(!cg.advance_token(b'u' as u32));

            // Finish escape (`n`) + closing quote `"` -> now accepting -> EOS MUST be allowed!
            assert!(cg.advance_token(b'n' as u32));
            assert!(cg.advance_token(b'"' as u32));
            assert!(cg.is_accepting());
            assert!(cg.allow_bitset().is_allowed(256));
            assert!(cg.advance_token(256));
        }
    }
}

#[test]
fn mid_number_mid_escape_and_control_opener_eos_soundness_1609() {
    let (vocab, eos_id, ctrl_id) = multi_token_json_vocab(b"<|im_end|>".to_vec());
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab);

    for incomplete in [&b"-"[..], b"0.", b"1e", b"1e+", b"1e-"] {
        let mut cg = CompiledGrammar::with_shared_vocab(
            GrammarState::from_json_schema(JsonSchema::Number),
            &shared,
            vec![eos_id],
            64,
        );
        for &b in incomplete {
            assert!(cg.advance_token(b as u32), "failed advancing byte {b}");
        }
        assert!(!cg.is_accepting(), "prefix {incomplete:?} must not accept");
        assert!(
            !cg.allow_bitset().is_allowed(eos_id as usize),
            "EOS erroneously allowed on incomplete number {incomplete:?}"
        );
        assert!(!cg.advance_token(eos_id));
        assert!(cg.allow_bitset().is_allowed(b'0' as usize));
        assert!(cg.advance_token(b'0' as u32));
        assert!(cg.is_accepting());
        assert!(cg.allow_bitset().is_allowed(eos_id as usize));
    }

    let mut cg_ctrl = CompiledGrammar::with_shared_vocab(
        GrammarState::from_json_schema(JsonSchema::Integer),
        &shared,
        vec![eos_id],
        64,
    )
    .with_control_opener(ctrl_id, GrammarState::from_json_schema(JsonSchema::Integer));
    assert!(!cg_ctrl.allow_bitset().is_allowed(eos_id as usize));
    assert!(cg_ctrl.allow_bitset().is_allowed(ctrl_id as usize));
    assert!(!cg_ctrl.advance_token(eos_id));
    assert!(cg_ctrl.advance_token(ctrl_id));
    assert!(!cg_ctrl.allow_bitset().is_allowed(eos_id as usize));
    assert!(cg_ctrl.advance_token(b'4' as u32));
    assert!(cg_ctrl.is_accepting());
    assert!(cg_ctrl.allow_bitset().is_allowed(eos_id as usize));
}

#[test]
fn bounded_bfs_safe_pruning_and_dead_end_freedom_1609() {
    let (vocab, eos_id, _) = multi_token_json_vocab(b"<|im_end|>".to_vec());
    let n_vocab = vocab.len();
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab);

    let schemas: Vec<(&str, JsonSchema)> = vec![
        ("string", JsonSchema::String),
        ("number", JsonSchema::Number),
        ("integer", JsonSchema::Integer),
        (
            "optional_fields_object",
            JsonSchema::Object {
                properties: vec![
                    ("id".to_string(), JsonSchema::Integer, true),
                    ("tag".to_string(), JsonSchema::String, false),
                ],
                additional_properties: false,
            },
        ),
        (
            "tool_call_schema",
            JsonSchema::Object {
                properties: vec![
                    (
                        "name".to_string(),
                        JsonSchema::Enum(vec!["write".into(), "read".into()]),
                        true,
                    ),
                    (
                        "arguments".to_string(),
                        JsonSchema::Object {
                            properties: vec![
                                ("path".to_string(), JsonSchema::String, true),
                                ("line".to_string(), JsonSchema::Integer, false),
                            ],
                            additional_properties: false,
                        },
                        true,
                    ),
                ],
                additional_properties: false,
            },
        ),
    ];

    let probe_tids: Vec<u32> = [
        b'{', b'}', b'"', b':', b',', b'\\', b'n', b'-', b'0', b'1', b'.', b'e', b'+', b'a', b'i',
        b'd', b't', b'g', b'm', b'w', b'r', b'p', b'h', b'l', b'u', b's',
    ]
    .into_iter()
    .map(u32::from)
    .chain(256u32..(n_vocab as u32 - 1))
    .collect();

    for (label, schema) in schemas {
        let init_state = GrammarState::from_json_schema(schema);
        let mut visited: HashMap<String, GrammarState> = HashMap::new();
        let mut queue: VecDeque<GrammarState> = VecDeque::new();
        visited.insert(format!("{init_state:?}"), init_state.clone());
        queue.push_back(init_state);

        let mut explored = 0usize;
        while let Some(st) = queue.pop_front() {
            explored += 1;
            let mut cg = CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![eos_id], 64);
            let mask = cg.allow_bitset().clone();

            assert_eq!(
                mask.is_allowed(eos_id as usize),
                st.is_accepting(),
                "{label}: EOS mask mismatch at state={st:?}"
            );

            if !st.is_accepting() {
                assert!(
                    mask.count_allowed() > 0,
                    "{label}: DEAD-END reached (count_allowed == 0 && !is_accepting)"
                );
            }

            for tid in 0..(n_vocab as u32) {
                let mut probe =
                    CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![eos_id], 8);
                let adv_ok = probe.advance_token(tid);
                assert_eq!(
                    mask.is_allowed(tid as usize),
                    adv_ok,
                    "{label}: mask/advance_token divergence at tid={tid} (eos={eos_id})"
                );
            }

            assert!(
                has_completion_witness(&st, 64),
                "{label}: reachable state has NO finite completion witness to is_accepting()"
            );

            if explored < 80 {
                for &tid in &probe_tids {
                    if tid == eos_id || !mask.is_allowed(tid as usize) {
                        continue;
                    }
                    let mut next_cg =
                        CompiledGrammar::with_shared_vocab(st.clone(), &shared, vec![eos_id], 8);
                    if next_cg.advance_token(tid) {
                        let ns = next_cg.state().clone();
                        let h = format!("{ns:?}");
                        if !visited.contains_key(&h) && visited.len() < 80 {
                            visited.insert(h, ns.clone());
                            queue.push_back(ns);
                        }
                    }
                }
            }
        }
        assert!(explored >= 4, "{label}: expected multi-state exploration");
    }
}

fn has_completion_witness(start: &GrammarState, max_depth: usize) -> bool {
    if start.is_accepting() {
        return true;
    }
    let mut seen: HashMap<String, ()> = HashMap::new();
    let mut q: VecDeque<(GrammarState, usize)> = VecDeque::new();
    seen.insert(format!("{start:?}"), ());
    q.push_back((start.clone(), 0));
    while let Some((st, depth)) = q.pop_front() {
        if depth >= max_depth {
            continue;
        }
        for b in 32u8..127u8 {
            if let Some(ns) = st.advance_byte(b) {
                if ns.is_accepting() {
                    return true;
                }
                let h = format!("{ns:?}");
                if seen.len() < 512 && seen.insert(h, ()).is_none() {
                    q.push_back((ns, depth + 1));
                }
            }
        }
    }
    false
}

#[test]
fn red_green_1609_mutations_caught_by_eos_priority_contract() {
    assert!(!grammar_token_allowed_eos_priority_1609_ir(
        false, false, true, false, true
    ));
    assert!(!grammar_token_allowed_eos_priority_1609_ir(
        true, true, true, true, true
    ));
    assert!(grammar_token_allowed_eos_priority_1609_ir(
        true, false, true, false, false
    ));

    let (vocab, eos_id, _) = multi_token_json_vocab(b"<|im_end|>".to_vec());
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
    let mut cg = CompiledGrammar::with_shared_vocab(
        GrammarState::from_json_schema(JsonSchema::Number),
        &shared,
        vec![eos_id],
        32,
    );
    for &b in b"1e+" {
        assert!(cg.advance_token(b as u32));
    }
    let clean_mask = cg.allow_bitset().clone();
    assert!(!clean_mask.is_allowed(eos_id as usize));
    assert!(clean_mask.is_allowed(b'0' as usize));

    let mut mutant_a = clean_mask.clone();
    mutant_a.allow(eos_id as usize);
    assert_ne!(mutant_a.is_allowed(eos_id as usize), cg.is_accepting());

    let mut mutant_b = clean_mask;
    for b in b'0'..=b'9' {
        mutant_b.disallow(b as usize);
    }
    assert!(!mutant_b.is_allowed(b'0' as usize));
}
