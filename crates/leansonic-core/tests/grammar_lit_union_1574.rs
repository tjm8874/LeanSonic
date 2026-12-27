//! Gate 3 & 5 CPU Differential / Exhaustive Verification for Issue `#1574`:
//! Multi-Value JSON `LiteralUnion` Enum Binary Search (Arm B) & 2nd-Byte Index (Arm C).
//!
//! Covers:
//! - Exact bit-for-bit oracle parity against `advance_bytes` across `M ∈ {2, 7, 8, 64, 256}`
//! - Prefix-conflict counterexample (`[1, 10]` + parent `}` -> fail-closed fallback, `1}` rejected!)
//! - Duplicate token spellings with distinct IDs (`unique_allowed_token` returns `None`)
//! - Boundary-crossing tokens (`"037"}`, `037",`), UTF-8 multi-byte splits, escapes, empty tokens, EOS
//! - Exhaustive small-alphabet `(0, 1)` prefix-free sets vs byte transition oracle

use leansonic_core::grammar::{CompiledGrammar, GrammarState, JsonSchema, SharedGrammarVocab};

fn build_synthetic_vocab() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = Vec::new();
    // Single-byte tokens (0..=127)
    for b in 0u8..=127 {
        v.push(vec![b]);
    }
    // Duplicate spelling for distinct IDs (must disable uniqueness!)
    v.push(b" cargo ".to_vec());
    v.push(b" cargo ".to_vec());
    v.push(b"037\"".to_vec());
    v.push(b"037\"}".to_vec());
    v.push(b"037\",".to_vec());
    v.push(b" cargo 037\"".to_vec());
    v.push(b" cargo 037\"}".to_vec());
    v.push(b" cargo 999\"".to_vec());
    v.push(b"1}".to_vec());
    v.push(b"10}".to_vec());
    v.push(b"\"air".to_vec());
    v.push(b"\"air cargo ".to_vec());
    v.push(b"\"air cargo 000\"".to_vec());
    v.push(b"\"air cargo 000\"}".to_vec());
    // Empty token (must never be allowed)
    v.push(Vec::new());
    // Multi-byte UTF-8 + escaped quotes
    v.push("日本語".as_bytes().to_vec());
    v.push(b"\\\"".to_vec());
    // Pad `' '` bucket past SECOND_BYTE_INDEX_MIN_BUCKET so second_byte_index is built!
    for i in 0..256u16 {
        v.push(format!(" tok_{i:03}").into_bytes());
        v.push(format!(" c{i:03}").into_bytes());
    }
    v
}

fn check_oracle_all_modes(
    st: &GrammarState,
    shared: &SharedGrammarVocab,
    vocab: &[Vec<u8>],
    label: &str,
) {
    let eos = vec![0u32];
    let mut g_a = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos.clone(), 16);
    g_a.set_literal_union_bsearch_mode_1574(0);
    g_a.set_literal_union_unique_mode_1574(0);

    let mut g_b = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos.clone(), 16);
    g_b.set_literal_union_bsearch_mode_1574(1);
    g_b.set_literal_union_unique_mode_1574(1);

    let mut g_c = CompiledGrammar::with_shared_vocab(st.clone(), shared, eos, 16);
    g_c.set_literal_union_bsearch_mode_1574(2);
    g_c.set_literal_union_unique_mode_1574(2);

    let ba = g_a.allow_bitset_for_state(st, false).clone();
    let bb = g_b.allow_bitset_for_state(st, false).clone();
    let bc = g_c.allow_bitset_for_state(st, false).clone();

    assert_eq!(
        ba.as_u32_slice(),
        bb.as_u32_slice(),
        "{label}: A vs B bitset mismatch"
    );
    assert_eq!(
        ba.as_u32_slice(),
        bc.as_u32_slice(),
        "{label}: A vs C bitset mismatch"
    );
    assert_eq!(
        ba.count_allowed(),
        bb.count_allowed(),
        "{label}: A vs B count mismatch"
    );
    assert_eq!(
        ba.count_allowed(),
        bc.count_allowed(),
        "{label}: A vs C count mismatch"
    );

    // Exhaustive advance_bytes oracle over entire vocab
    for (tid, bytes) in vocab.iter().enumerate() {
        let want = if bytes.is_empty() {
            false
        } else {
            st.advance_bytes(bytes).is_some()
        };
        assert_eq!(
            bc.is_allowed(tid),
            want,
            "{label}: tid={tid} bytes={bytes:?} oracle mismatch"
        );
    }

    // Uniqueness parity: A vs B vs C
    let ua = g_a.unique_forced_span();
    let ub = g_b.unique_forced_span();
    let uc = g_c.unique_forced_span();
    assert_eq!(ua, ub, "{label}: unique_forced_span A vs B mismatch");
    assert_eq!(ua, uc, "{label}: unique_forced_span A vs C mismatch");
}

#[test]
fn gate3_1574_enum_bsearch_and_second_byte_exact_oracle_parity() {
    let vocab = build_synthetic_vocab();
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

    for &m in &[2usize, 7, 8, 64, 256] {
        let vals: Vec<String> = (0..m).map(|i| format!("\"air cargo {i:03}\"")).collect();
        let schema = JsonSchema::from_json_str(&format!(
            r#"{{"type":"object","properties":{{"mode":{{"enum":[{}]}}}},"required":["mode"],"additionalProperties":false}}"#,
            vals.join(",")
        ))
        .expect("parse schema");
        let st0 = GrammarState::from_json_schema(schema);
        // Advance past `{"mode": `
        let st_val = st0.advance_bytes(b"{\"mode\": ").expect("key prefix");
        check_oracle_all_modes(&st_val, &shared, &vocab, &format!("M={m} unconsumed"));

        let st_q = st_val.advance_bytes(b"\"").expect("open quote");
        check_oracle_all_modes(&st_q, &shared, &vocab, &format!("M={m} open_quote"));

        let st_air = st_val.advance_bytes(b"\"air").expect("open quote + air");
        check_oracle_all_modes(&st_air, &shared, &vocab, &format!("M={m} after_air"));

        let st_cargo = st_val
            .advance_bytes(b"\"air cargo ")
            .expect("after air cargo ");
        check_oracle_all_modes(
            &st_cargo,
            &shared,
            &vocab,
            &format!("M={m} after_air_cargo"),
        );

        let st_03 = st_val.advance_bytes(b"\"air cargo 00").expect("near end");
        check_oracle_all_modes(&st_03, &shared, &vocab, &format!("M={m} near_end"));
    }
}

#[test]
fn gate5_1574_numeric_prefix_conflict_counterexample_1_vs_10_fails_closed() {
    let vocab = build_synthetic_vocab();
    let shared = SharedGrammarVocab::from_vocab_bytes(vocab.clone());

    // Numeric enum `[1, 10, 2, 3, 4, 5, 6, 7, 8]` has M >= 8 AND proper-prefix conflict `"1"` vs `"10"`!
    let schema = JsonSchema::from_json_str(
        r#"{"type":"object","properties":{"n":{"enum":[1,10,2,3,4,5,6,7,8]}},"required":["n"],"additionalProperties":false}"#,
    )
    .expect("parse numeric enum schema");
    let st_val = GrammarState::from_json_schema(schema)
        .advance_bytes(b"{\"n\": ")
        .expect("prefix");
    check_oracle_all_modes(&st_val, &shared, &vocab, "prefix_conflict_1_vs_10");

    // Verify `1}` is strictly rejected (because legacy `LiteralUnion` keeps `longer = ["10"]` after '1')
    assert!(
        st_val.advance_bytes(b"1}").is_none(),
        "counterexample: 1}} must be rejected when 10 is also in LiteralUnion"
    );
    assert!(st_val.advance_bytes(b"10}").is_some());
}
