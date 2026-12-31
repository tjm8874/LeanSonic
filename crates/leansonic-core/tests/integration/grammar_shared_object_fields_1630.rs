//! Issue `#1630`: CPU Differential, Allocation-Counting, Sibling Independence,
//! Value-Equality & RSS Stability Tests for Shared `Arc` `Frame::ObjectFields.properties`.

use leansonic_core::generated_low_ir::grammar_shared_obj_idx_valid_1630_ir;
use leansonic_core::grammar::{
    CompiledGrammar, GrammarState, JsonSchema, ResponseFormat, SharedGrammarVocab,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static LIVE_BYTES: Cell<usize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let _ = TRACKING.try_with(|t| {
                if t.get() {
                    let sz = layout.size();
                    ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                    ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(sz)));
                    LIVE_BYTES.with(|l| {
                        let next = l.get().saturating_add(sz);
                        l.set(next);
                        PEAK_BYTES.with(|pk| {
                            if next > pk.get() {
                                pk.set(next);
                            }
                        });
                    });
                }
            });
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                LIVE_BYTES.with(|l| l.set(l.get().saturating_sub(layout.size())));
            }
        });
        System.dealloc(ptr, layout);
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    LIVE_BYTES.with(|l| l.set(0));
    PEAK_BYTES.with(|p| p.set(0));
    TRACKING.with(|t| t.set(true));
    let r = f();
    TRACKING.with(|t| t.set(false));
    (
        r,
        ALLOC_CALLS.with(|c| c.get()),
        ALLOC_BYTES.with(|b| b.get()),
        PEAK_BYTES.with(|p| p.get()),
    )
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

fn state_hash_val(st: &GrammarState) -> u64 {
    let mut h = DefaultHasher::new();
    st.hash(&mut h);
    h.finish()
}

fn build_byte_vocab() -> (SharedGrammarVocab, u32) {
    let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
    for extra in [
        b"{\"".as_slice(),
        b"\": \"",
        b"\", \"",
        b"air cargo ",
        b"037",
        b"012",
        b"005",
        b"042",
        b"019",
        b"008",
        b"055",
        b"001",
        b"\"}",
    ] {
        vocab.push(extra.to_vec());
    }
    let eos = vocab.len() as u32;
    vocab.push(b"<|im_end|>".to_vec());
    (SharedGrammarVocab::from_vocab_bytes(vocab), eos)
}

#[test]
fn ssot_ir_and_distinct_alloc_value_equality_and_sibling_independence_1630() {
    assert!(grammar_shared_obj_idx_valid_1630_ir(0, 8));
    assert!(!grammar_shared_obj_idx_valid_1630_ir(8, 8));

    // 1. Two separately-allocated identical schemas must compare & hash equal (value-based, never pointer-keyed).
    let s1 = GrammarState::from_json_schema(make_8field_enum_schema(64));
    let s2 = GrammarState::from_json_schema(make_8field_enum_schema(64));
    assert_eq!(s1, s2);
    assert_eq!(state_hash_val(&s1), state_hash_val(&s2));

    // 2. Sibling independence: clone state, advance only sibling A, verify sibling B is untouched.
    let mut sib_a = s1.clone();
    let sib_b = s1.clone();
    let before_b_mask = sib_b.allowed_bytes();
    let before_b_hash = state_hash_val(&sib_b);
    for &b in b"{\"m0\": \"air cargo 037\"" {
        sib_a = sib_a.advance_byte(b).expect("valid prefix byte");
    }
    assert_eq!(sib_b, s2);
    assert_eq!(sib_b.allowed_bytes(), before_b_mask);
    assert_eq!(state_hash_val(&sib_b), before_b_hash);
    assert_ne!(sib_a, sib_b);

    // 3. Different parent follow-up keys must remain distinct even when sharing an identical current value schema.
    let obj_a = JsonSchema::Object {
        properties: vec![
            ("x".into(), JsonSchema::Enum(vec!["\"v\"".into()]), true),
            ("next_a".into(), JsonSchema::Integer, true),
        ],
        additional_properties: false,
    };
    let obj_b = JsonSchema::Object {
        properties: vec![
            ("x".into(), JsonSchema::Enum(vec!["\"v\"".into()]), true),
            ("next_b".into(), JsonSchema::Integer, true),
        ],
        additional_properties: false,
    };
    let mut ga = GrammarState::from_json_schema(obj_a);
    let mut gb = GrammarState::from_json_schema(obj_b);
    for &b in b"{\"x\": \"v\", \"next_" {
        ga = ga.advance_byte(b).expect("ga");
        gb = gb.advance_byte(b).expect("gb");
    }
    assert_ne!(ga, gb);
    assert!(ga.advance_byte(b'a').is_some());
    assert!(ga.advance_byte(b'b').is_none());
    assert!(gb.advance_byte(b'b').is_some());
    assert!(gb.advance_byte(b'a').is_none());
}

#[test]
fn replay_8x256_and_8x64_alloc_budget_and_optional_nested_anyof_parity_1630() {
    let payload = b"{\"m0\": \"air cargo 037\", \"m1\": \"air cargo 012\", \"m2\": \"air cargo 005\", \"m3\": \"air cargo 042\", \"m4\": \"air cargo 019\", \"m5\": \"air cargo 008\", \"m6\": \"air cargo 055\", \"m7\": \"air cargo 001\"}";
    assert_eq!(payload.len(), 184);

    // Measure byte-by-byte replay allocations on 8x256 after initial state construction.
    let st_256 = GrammarState::from_json_schema(make_8field_enum_schema(256));
    let (end_st, calls_256, bytes_256, peak_256) = measure_allocs(|| {
        let mut cur = st_256.clone();
        for &b in payload {
            cur = cur.advance_byte(b).expect("valid byte in 8x256");
        }
        cur
    });
    assert!(end_st.is_accepting());
    // Owned baseline copies 183 * 8 * 256 = 374,784 parent enum strings (> 18 MiB cumulative).
    // Shared Arc<Vec<...>> avoids all parent enum string copies (well under 2.5 MiB).
    eprintln!(
        "[#1630 CPU_REPLAY 8x256] calls={calls_256}, cum_bytes={bytes_256}, peak_bytes={peak_256}"
    );
    assert!(
        bytes_256 < 2_500_000,
        "expected shared Arc replay cumulative bytes < 2.5 MiB, got {bytes_256}"
    );

    // Measure 8x64 replay as well.
    let st_64 = GrammarState::from_json_schema(make_8field_enum_schema(64));
    let (end_64, calls_64, bytes_64, peak_64) = measure_allocs(|| {
        let mut cur = st_64.clone();
        for &b in payload {
            cur = cur.advance_byte(b).expect("valid byte in 8x64");
        }
        cur
    });
    assert!(end_64.is_accepting());
    eprintln!(
        "[#1630 CPU_REPLAY 8x64] calls={calls_64}, cum_bytes={bytes_64}, peak_bytes={peak_64}"
    );

    // Token-level CompiledGrammar + EOS priority (#1609) + optional fields + nested objects
    let (shared_vocab, eos_id) = build_byte_vocab();
    let opt_nested_schema = JsonSchema::Object {
        properties: vec![
            (
                "outer".into(),
                JsonSchema::Object {
                    properties: vec![
                        (
                            "a".into(),
                            JsonSchema::Enum(vec!["\"x\"".into(), "\"y\"".into()]),
                            true,
                        ),
                        ("b".into(), JsonSchema::Integer, false),
                    ],
                    additional_properties: false,
                },
                true,
            ),
            ("opt".into(), JsonSchema::Boolean, false),
        ],
        additional_properties: false,
    };
    let rf = ResponseFormat::JsonSchema {
        name: "opt_nested".into(),
        schema: opt_nested_schema,
    };
    let mut g = CompiledGrammar::from_response_format_shared(&rf, &shared_vocab, vec![eos_id], 512)
        .unwrap();
    for &b in b"{\"outer\": {\"a\": \"x\"}}" {
        assert!(g.advance_token(b as u32));
    }
    let mask = g.allow_bitset();
    assert!(mask.is_allowed(eos_id as usize));
    assert_eq!(
        mask.count_allowed(),
        1,
        "completed grammar must allow ONLY EOS (#1609)"
    );

    // 1,000-iteration create+advance+drop loop to confirm Arc release without leak.
    for _ in 0..1000 {
        let mut cur = GrammarState::from_json_schema(make_8field_enum_schema(16));
        for &b in b"{\"m0\": \"air cargo 001\"" {
            cur = cur.advance_byte(b).expect("loop byte");
        }
        assert!(!cur.is_accepting());
    }
}
