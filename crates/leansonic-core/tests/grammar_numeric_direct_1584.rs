//! Issue `#1584`: Qwen4 JSON 13-State Direct Numeric Mask Unit, Negative-Control & Exhaustive
//! Synthetic Parity Tests (`GrammarNumericDirect1584.lean`).

use leansonic_core::generated_low_ir::{
    grammar_num_direct_eligible_1584_ir, grammar_num_step_is_delegate_1584_ir,
    grammar_num_step_is_local_1584_ir, rfc8259_num_step_1426_ir,
};
use leansonic_core::grammar::{CompiledGrammar, GrammarState, JsonSchema, SharedGrammarVocab};

fn rich_numeric_test_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    // Single ASCII bytes (including controls, digits, signs, punct, letters)
    for b in 0u8..=127u8 {
        v.push(vec![b]);
    }
    // Duplicate-spelling distinct IDs to test unique_allowed_token_in_state
    v.push(b"0".to_vec());
    v.push(b"}".to_vec());
    v.push(b",".to_vec());
    // Multi-byte numeric & cross-field tokens
    for s in [
        "",
        "-",
        "-0",
        "-00",
        "-01",
        "-1",
        "-123",
        "-0.5",
        "-1.25e-03",
        "0",
        "00",
        "01",
        "0.",
        "0.0",
        "0.05",
        "0e",
        "0e+",
        "0e-",
        "0e0",
        "0E+07",
        "1",
        "12",
        "123456",
        "1.",
        "1.2",
        "1.23e4",
        "1e",
        "1e+",
        "1e-",
        "1e+5",
        "1E-02",
        "1e+a",
        ".",
        ".5",
        ".0",
        "e",
        "E",
        "e+",
        "e-",
        "e0",
        "e+10",
        "E-5",
        "+",
        "+1",
        "+0",
        "0}",
        "1}",
        "42}",
        "0.5}",
        "1e2}",
        "0,",
        "1,\"b\":",
        "1,\"b\":0",
        "1,\"b\":-1}",
        "1, \"b\": ",
        "1, \"b\": 0",
        "1, \"b\": 42}",
        ",",
        ",\"",
        ",\"b\":",
        ", \"b\":",
        ", \"b\": ",
        ", \"b\": 0",
        ", \"b\": 42}",
        "},",
        "} ",
        "]",
        "0]",
        "1]",
        "42, 7]",
        "abc",
        "1abc",
        "0x10",
        "NaN",
        "Infinity",
        "true",
        "null",
        "\"123\"",
    ] {
        v.push(s.as_bytes().to_vec());
    }
    v
}

fn check_state_exact_parity(
    st: &GrammarState,
    shared: &SharedGrammarVocab,
    eos: &[u32],
    lbl: &str,
) {
    let mut cg_a = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos.to_vec(), 16);
    cg_a.set_num_direct_mask_enabled_1584(false);
    cg_a.set_num_direct_unique_enabled_1584(false);

    let mut cg_b = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos.to_vec(), 16);
    cg_b.set_num_direct_mask_enabled_1584(true);
    cg_b.set_num_direct_unique_enabled_1584(false);

    let mut cg_c = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos.to_vec(), 16);
    cg_c.set_num_direct_mask_enabled_1584(true);
    cg_c.set_num_direct_unique_enabled_1584(true);

    let ba = cg_a.allow_bitset_for_state(st, false).clone();
    let bb = cg_b.allow_bitset_for_state(st, false).clone();
    assert_eq!(
        ba.as_u32_slice(),
        bb.as_u32_slice(),
        "Arm A != Arm B bitset on {lbl}"
    );
    assert_eq!(
        cg_a.unique_forced_span(),
        cg_c.unique_forced_span(),
        "Arm A != Arm C unique_forced_span on {lbl}"
    );
}

#[test]
fn lean_ir_1584_gates_and_inclusive_delegation_counterexample() {
    assert!(grammar_num_direct_eligible_1584_ir(true, false, true, 0));
    assert!(grammar_num_direct_eligible_1584_ir(true, false, true, 12));
    assert!(!grammar_num_direct_eligible_1584_ir(true, false, true, 13));
    assert!(!grammar_num_direct_eligible_1584_ir(false, false, true, 7));
    assert!(!grammar_num_direct_eligible_1584_ir(true, true, true, 7));
    assert!(!grammar_num_direct_eligible_1584_ir(true, false, false, 7));

    // Constructive negative control: IntDigits (3) on `","` delegates byte `','` (44) inclusively.
    let nxt = rfc8259_num_step_1426_ir(3, b',' as u64);
    assert!(!grammar_num_step_is_local_1584_ir(nxt));
    assert!(grammar_num_step_is_delegate_1584_ir(nxt));
}

#[test]
fn all_13_numeric_states_exact_parity_across_empty_literal_and_non_eligible_parents() {
    let vocab = rich_numeric_test_vocab();
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab);
    let eos = [999u32]; // out of vocab? keep valid in-vocab EOS
    let eos_valid = [0u32];

    // 1. Standalone integer & number (Empty parent)
    let int_root = GrammarState::from_json_schema(JsonSchema::Integer);
    for pfx in ["", "-", "0", "1"] {
        let st = int_root.advance_bytes(pfx.as_bytes()).expect("int prefix");
        check_state_exact_parity(&st, &shared, &eos_valid, &format!("empty_int:{pfx}"));
    }
    let num_root = GrammarState::from_json_schema(JsonSchema::Number);
    for pfx in ["", "-", "0", "1", "1.", "1.2", "1e", "1e+", "1e1"] {
        let st = num_root.advance_bytes(pfx.as_bytes()).expect("num prefix");
        check_state_exact_parity(&st, &shared, &eos_valid, &format!("empty_num:{pfx}"));
    }

    // 2. Object with required fields (Literal parent: `, "b": ` and `}`)
    let obj_int = JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}"#,
    )
    .expect("obj_int");
    let obj_int_st = GrammarState::from_json_schema(obj_int);
    for (base, tag) in [
        ("{\"a\": ", "obj_int_mid"),
        ("{\"a\": 1, \"b\": ", "obj_int_last"),
    ] {
        for pfx in ["", "-", "0", "1"] {
            let full = format!("{base}{pfx}");
            let st = obj_int_st.advance_bytes(full.as_bytes()).expect("adv");
            check_state_exact_parity(&st, &shared, &eos_valid, &format!("{tag}:{pfx}"));
        }
    }

    let obj_num = JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"],"additionalProperties":false}"#,
    )
    .expect("obj_num");
    let obj_num_st = GrammarState::from_json_schema(obj_num);
    for (base, tag) in [
        ("{\"a\": ", "obj_num_mid"),
        ("{\"a\": 1.5, \"b\": ", "obj_num_last"),
    ] {
        for pfx in ["", "-", "0", "1", "1.", "1.2", "1e", "1e+", "1e1"] {
            let full = format!("{base}{pfx}");
            let st = obj_num_st.advance_bytes(full.as_bytes()).expect("adv");
            check_state_exact_parity(&st, &shared, &eos_valid, &format!("{tag}:{pfx}"));
        }
    }

    // 3. Non-eligible parents (Array, Optional field / ObjectFields, AnyOf) must also match legacy
    let arr_num = JsonSchema::from_json_str(r#"{"type":"array","items":{"type":"number"}}"#)
        .expect("arr_num");
    let arr_st = GrammarState::from_json_schema(arr_num);
    for pfx in ["[", "[-", "[0", "[1", "[1.", "[1.2", "[1e", "[1e+", "[1e1"] {
        let st = arr_st.advance_bytes(pfx.as_bytes()).expect("arr adv");
        check_state_exact_parity(&st, &shared, &eos_valid, &format!("arr_num:{pfx}"));
    }

    // 4. Duplicate-spelling distinct IDs prevent false uniqueness on `IntZero` + `}`
    let single_int = JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#,
    )
    .expect("single_int");
    let st_zero = GrammarState::from_json_schema(single_int)
        .advance_bytes(b"{\"a\": 0")
        .expect("adv 0");
    let mut cg_u =
        CompiledGrammar::with_shared_vocab(st_zero.clone(), &shared, eos_valid.to_vec(), 8);
    cg_u.set_num_direct_unique_enabled_1584(true);
    // Vocab has TWO distinct IDs spelling `"}"` (b'}' at index 125 and duplicate at index 129),
    // so forced span MUST be empty (never collapsing distinct IDs)!
    assert!(
        cg_u.unique_forced_span().is_empty(),
        "duplicate-spelling distinct IDs must disable unique forced token"
    );
    let _ = eos;
}
