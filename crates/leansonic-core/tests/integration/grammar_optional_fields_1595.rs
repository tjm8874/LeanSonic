//! Gate 3 & Gate 5 unit, edge-case oracle, and negative-control tests for Issue `#1595`
//! (Qwen4 JSON Optional `ObjectFields` Direct First-Byte Arm B & Single-Step Bucket Scan Arm C).

use leansonic_core::generated_low_ir::{
    grammar_opt_fields_close_allowed_1595_ir, grammar_opt_fields_direct_eligible_1595_ir,
    grammar_opt_fields_key_first_byte_1595_ir,
};
use leansonic_core::grammar::{CompiledGrammar, GrammarState, JsonSchema};

fn synthetic_adversarial_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![
        Vec::new(), // empty token (0)
        b"{".to_vec(),
        b"}".to_vec(),
        b"}}".to_vec(),
        b"},".to_vec(),
        b"}, ".to_vec(),
        b"}\n".to_vec(),
        b"\"".to_vec(),
        b",".to_vec(),
        b", ".to_vec(),
        b", \"".to_vec(),
        b"\"\"".to_vec(),
        b"\"\": ".to_vec(),
        b"\"\": \"ok\"".to_vec(),
        b"\"a\": ".to_vec(),
        b"\"a\": \"x\"".to_vec(),
        b"\"a\": \"x\"}".to_vec(),
        b", \"b\": ".to_vec(),
        b", \"b\": \"y\"}".to_vec(),
        b", \"b\": \"y\"}}".to_vec(),
        b"\"q\\\"u\\\\o\": ".to_vec(),
        b", \"q\\\"u\\\\o\": ".to_vec(),
        "\"日本語キー\": ".as_bytes().to_vec(),
        ", \"日本語キー\": ".as_bytes().to_vec(),
        b"\"nested\": {".to_vec(),
        b", \"nested\": {".to_vec(),
        b"\"a\": \"x\", \"b\": ".to_vec(),
        // Duplicate spelling under distinct token IDs
        b"}".to_vec(),
        b",".to_vec(),
        b"\"".to_vec(),
        b", \"b\": ".to_vec(),
    ];
    // Include all 256 single bytes so every ASCII/UTF-8 transition is exercised.
    for b in 0u8..=255u8 {
        v.push(vec![b]);
    }
    v
}

fn assert_arm_parity(schema_json: &str, prefix_bytes: &[u8], label: &str) {
    let schema = JsonSchema::from_json_str(schema_json).expect("valid schema");
    let vocab = synthetic_adversarial_vocab();
    let eos = vec![0u32];

    let init = GrammarState::from_json_schema(schema.clone());
    let mut ga = CompiledGrammar::new(init.clone(), vocab.clone(), eos.clone(), 64);
    ga.set_opt_fields_arm_b_enabled_1595(false);
    ga.set_opt_fields_arm_c_enabled_1595(false);

    let mut gb = CompiledGrammar::new(init.clone(), vocab.clone(), eos.clone(), 64);
    gb.set_opt_fields_arm_b_enabled_1595(true);
    gb.set_opt_fields_arm_c_enabled_1595(false);

    let mut gc = CompiledGrammar::new(init, vocab.clone(), eos, 64);
    gc.set_opt_fields_arm_b_enabled_1595(true);
    gc.set_opt_fields_arm_c_enabled_1595(true);

    let mut st = GrammarState::from_json_schema(schema);
    for &b in prefix_bytes {
        st = st
            .advance_byte(b)
            .unwrap_or_else(|| panic!("{label}: prefix byte {b:?} rejected"));
    }

    assert_eq!(
        st.allowed_bytes_with_opt_fields_1595(false),
        st.allowed_bytes_with_opt_fields_1595(true),
        "{label}: allowed_bytes A vs B mismatch"
    );

    let bsa = ga.allow_bitset_for_state(&st, false).clone();
    let bsb = gb.allow_bitset_for_state(&st, false).clone();
    let bsc = gc.allow_bitset_for_state(&st, false).clone();
    assert_eq!(bsa, bsb, "{label}: allow_bitset A vs B mismatch");
    assert_eq!(bsa, bsc, "{label}: allow_bitset A vs C mismatch");

    let ua = ga.unique_allowed_token_in_state(&st, false);
    let ub = gb.unique_allowed_token_in_state(&st, false);
    let uc = gc.unique_allowed_token_in_state(&st, false);
    assert_eq!(ua, ub, "{label}: unique_allowed_token A vs B mismatch");
    assert_eq!(ua, uc, "{label}: unique_allowed_token A vs C mismatch");
}

#[test]
fn optional_object_fields_parity_edge_cases_1595() {
    // 1. All-optional with empty key, quote/backslash key, and UTF-8 Japanese key
    let all_opt = r#"{
        "type": "object",
        "properties": {
            "": {"type": "string"},
            "q\"u\\o": {"type": "string"},
            "日本語キー": {"type": "string"},
            "b": {"type": "string"}
        },
        "additionalProperties": false
    }"#;
    assert_arm_parity(all_opt, b"{", "all_opt_start");
    assert_arm_parity(all_opt, b"{\"\": \"v\"", "all_opt_after_empty_key");
    assert_arm_parity(
        all_opt,
        b"{\"\": \"v\", \"q\\\"u\\\\o\": \"x\"",
        "all_opt_after_escaped_key",
    );
    assert_arm_parity(
        all_opt,
        "{\"\": \"v\", \"q\\\"u\\\\o\": \"x\", \"日本語キー\": \"y\"".as_bytes(),
        "all_opt_after_utf8_key",
    );

    // 2. Optional field followed by a required field -> '}' MUST be forbidden!
    let later_req = r#"{
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        },
        "required": ["b"],
        "additionalProperties": false
    }"#;
    assert_arm_parity(later_req, b"{", "later_req_before_opt_a");
    let st_later_req =
        GrammarState::from_json_schema(JsonSchema::from_json_str(later_req).unwrap())
            .advance_byte(b'{')
            .unwrap();
    let allowed = st_later_req.allowed_bytes();
    assert_eq!(
        (allowed[(b'}' >> 6) as usize] >> (b'}' & 63)) & 1,
        0,
        "early close '}}' must be forbidden when a later field is required"
    );
    assert_ne!(
        (allowed[(b'"' >> 6) as usize] >> (b'"' & 63)) & 1,
        0,
        "opening quote '\"' must be allowed"
    );

    // 3. Nested optional objects where `}}` IS allowed vs root where `}}` is FORBIDDEN
    let nested = r#"{
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"}
                },
                "additionalProperties": false
            }
        },
        "additionalProperties": false
    }"#;
    assert_arm_parity(nested, b"{", "nested_root_start");
    assert_arm_parity(nested, b"{\"outer\": {", "nested_inner_start");
    assert_arm_parity(nested, b"{\"outer\": {\"a\": \"x\"", "nested_inner_after_a");

    // 4. additionalProperties: true (must stay ineligible and match legacy exactly)
    let addl = r#"{
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"}
        },
        "additionalProperties": true
    }"#;
    let st_addl = GrammarState::from_json_schema(JsonSchema::from_json_str(addl).unwrap())
        .advance_byte(b'{')
        .unwrap();
    assert!(
        !st_addl.is_opt_fields_direct_eligible_1595(),
        "additionalProperties=true must remain ineligible for direct opt_fields scan"
    );
    assert_arm_parity(addl, b"{", "addl_props_start");
    assert_arm_parity(addl, b"{\"a\": \"x\"", "addl_props_after_a");

    // 5. anyOf / Union containing optional ObjectFields branches
    let union = r#"{
        "anyOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": false},
            {"type": "object", "properties": {"b": {"type": "string"}}, "additionalProperties": false}
        ]
    }"#;
    assert_arm_parity(union, b"{", "union_opt_start");
}

#[test]
fn optional_object_fields_lean_ir_and_negative_controls_1595() {
    assert!(grammar_opt_fields_direct_eligible_1595_ir(
        0, 4, false, false
    ));
    assert!(!grammar_opt_fields_direct_eligible_1595_ir(
        4, 4, false, false
    )); // idx == len
    assert!(!grammar_opt_fields_direct_eligible_1595_ir(
        0, 4, true, false
    )); // required
    assert!(!grammar_opt_fields_direct_eligible_1595_ir(
        0, 4, false, true
    )); // additionalProperties

    assert_eq!(
        grammar_opt_fields_key_first_byte_1595_ir(false),
        b'"' as u64
    );
    assert_eq!(grammar_opt_fields_key_first_byte_1595_ir(true), b',' as u64);

    // Negative control: later required property MUST forbid '}'
    assert!(grammar_opt_fields_close_allowed_1595_ir(false));
    assert!(!grammar_opt_fields_close_allowed_1595_ir(true));
}
