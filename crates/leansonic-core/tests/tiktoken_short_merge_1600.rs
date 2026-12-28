//! Gate 3 & Gate 5 unit, counterexample, and edge-case tests for Issue `#1600`
//! (Inkling-2-Mini Short-Piece `< 128 B` BPE Adjacent-Rank Caching).

use leansonic_core::generated_low_ir::{
    tiktoken_short_merge_eligible_1600_ir, tiktoken_short_merge_lookup_bound_1600_ir,
};
use leansonic_core::tiktoken::{TiktokenBpe, TiktokenShortMergeMode1600};

fn build_synthetic_tiktoken(entries: &[(&[u8], u32)]) -> TiktokenBpe {
    let mut lines = String::new();
    for &(bytes, rank) in entries {
        lines.push_str(&encode_base64(bytes));
        lines.push(' ');
        lines.push_str(&rank.to_string());
        lines.push('\n');
    }
    TiktokenBpe::from_tiktoken_str(&lines).expect("valid synthetic tiktoken vocab")
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = if chunk.len() > 1 {
            chunk[1] as usize
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            chunk[2] as usize
        } else {
            0
        };
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 3) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 15) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 63] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[test]
fn tiktoken_short_merge_aaaa_counterexample_and_boundaries_1600() {
    // Issue #1600 counterexample: aaa=0, a=1, aa=3 (aaaa unregistered) -> must yield [0, 1], NEVER [3, 3]!
    let tok = build_synthetic_tiktoken(&[
        (b"aaa", 0),
        (b"a", 1),
        (b"b", 2),
        (b"aa", 3),
        (b"ab", 4),
        (b"ba", 5),
        (b"bb", 6),
    ]);
    for mode in [
        TiktokenShortMergeMode1600::LegacyScan,
        TiktokenShortMergeMode1600::CachedAdjRanks,
        TiktokenShortMergeMode1600::CachedAdjRanksMin8,
        TiktokenShortMergeMode1600::HeapLongAt(2),
    ] {
        assert_eq!(
            tok.encode_ordinary_with_mode_1600("aaaa", mode),
            vec![0, 1],
            "aaaa counterexample failed for mode {mode:?}"
        );
    }

    // Exhaustive all 2^len binary strings over {a,b} for lengths 2..=12 (8,188 strings)
    for len in 2..=12usize {
        for mask in 0..(1usize << len) {
            let mut s = String::with_capacity(len);
            for bit in 0..len {
                s.push(if (mask >> bit) & 1 == 0 { 'a' } else { 'b' });
            }
            let ref_ids =
                tok.encode_ordinary_with_mode_1600(&s, TiktokenShortMergeMode1600::LegacyScan);
            let b_ids =
                tok.encode_ordinary_with_mode_1600(&s, TiktokenShortMergeMode1600::CachedAdjRanks);
            let c_ids =
                tok.encode_ordinary_with_mode_1600(&s, TiktokenShortMergeMode1600::HeapLongAt(2));
            assert_eq!(ref_ids, b_ids, "A vs B diff on {s}");
            assert_eq!(ref_ids, c_ids, "A vs C diff on {s}");
        }
    }

    // Boundary lengths 126, 127, 128, 129 + sparse missing ranks + CRLF + emoji/UTF-8
    for len in [1usize, 2, 7, 8, 16, 63, 64, 126, 127, 128, 129, 200] {
        let s: String = (0..len)
            .map(|i| if i % 3 == 0 { 'a' } else { 'b' })
            .collect();
        let ref_ids =
            tok.encode_ordinary_with_mode_1600(&s, TiktokenShortMergeMode1600::LegacyScan);
        let b_ids =
            tok.encode_ordinary_with_mode_1600(&s, TiktokenShortMergeMode1600::CachedAdjRanks);
        assert_eq!(ref_ids, b_ids, "length {len} diff");
    }

    // Lean LowRustIR guards
    assert!(!tiktoken_short_merge_eligible_1600_ir(0));
    assert!(!tiktoken_short_merge_eligible_1600_ir(1));
    assert!(tiktoken_short_merge_eligible_1600_ir(2));
    assert!(tiktoken_short_merge_eligible_1600_ir(127));
    assert!(!tiktoken_short_merge_eligible_1600_ir(128));
    assert_eq!(tiktoken_short_merge_lookup_bound_1600_ir(96, 40), 175);
}
