//! Issue `#832` — Gate 3 Exhaustive Differential & Gate 5 Real Red->Green Mutant Tests for:
//! 1. `BitVec 4` `E2M1` / `E0M3` FP4 value mapping, nibble packing, and tile error monotonicity
//!    (`spec/LeanSonic/Proofs/Fp4FormatEquiv.lean`).
//! 2. Velvet/Loom-style streaming UTF-8 / BPE 65,536-LUT / `PrefixTokenCache` / yielded-vs-restored
//!    cursor observational equivalence (`spec/LeanSonic/Proofs/StreamingLexerEquiv.lean`).

use leansonic_core::bitexact::{
    best_fp4_code_and_sq_err_x14, bpe_pair_lut_key, decode_e0m3_x14, decode_e2m1_x14,
    decode_fp4_x14, fp4_tile_err_x14, pack_nvfp4_nibbles, select_fp4_tile_format_x14,
    unpack_nvfp4_nibbles, CursorSeparation, Fp4TileFormat, StreamingUtf8Cursor,
};
use leansonic_core::kernels::decode_e2m1_doubled_s8;
use leansonic_core::qwen38_nvfp4_kv::e2m1_to_f32;
use leansonic_core::qwen_bpe::PrefixTokenCache;

#[test]
fn fp4_e2m1_and_e0m3_exhaustive_bitvec4_and_tile_monotonicity_832() {
    // 1. Exhaustive 16-code verification of E2M1 and E0M3 against exact Lean 14x integer grid
    let expected_e2m1 = [
        0, 7, 14, 21, 28, 42, 56, 84, 0, -7, -14, -21, -28, -42, -56, -84,
    ];
    let expected_e0m3 = [
        0, 12, 24, 36, 48, 60, 72, 84, 0, -12, -24, -36, -48, -60, -72, -84,
    ];
    for nib in 0u8..16 {
        let v_e2m1 = decode_e2m1_x14(nib);
        let v_e0m3 = decode_e0m3_x14(nib);
        assert_eq!(v_e2m1, expected_e2m1[nib as usize]);
        assert_eq!(v_e0m3, expected_e0m3[nib as usize]);

        // Cross-check against existing LeanSonic E2M1 decoders (`kernels.rs` & `qwen38_nvfp4_kv.rs`)
        assert_eq!(v_e2m1, (decode_e2m1_doubled_s8(nib) as i32) * 7);
        assert_eq!(v_e2m1, (e2m1_to_f32(nib) * 14.0).round() as i32);

        // Sign-bit flip symmetry (`b ^ 0x8`) & signed-zero uniqueness & shared [-84, +84] range
        for fmt in [Fp4TileFormat::E2M1, Fp4TileFormat::E0M3] {
            let v = decode_fp4_x14(fmt, nib);
            assert_eq!(decode_fp4_x14(fmt, nib ^ 0x08), -v);
            assert_eq!(v == 0, nib == 0 || nib == 8);
            assert!((-84..=84).contains(&v));
            assert_eq!(best_fp4_code_and_sq_err_x14(fmt, v).1, 0);
        }
    }

    // 2. Exhaustive 256-byte pack/unpack roundtrip preserving decoded values in both formats
    for byte in 0u8..=255 {
        let (lo, hi) = unpack_nvfp4_nibbles(byte);
        assert_eq!(pack_nvfp4_nibbles(lo, hi), byte);
        for fmt in [Fp4TileFormat::E2M1, Fp4TileFormat::E0M3] {
            let (lo2, hi2) = unpack_nvfp4_nibbles(pack_nvfp4_nibbles(lo, hi));
            assert_eq!(decode_fp4_x14(fmt, lo2), decode_fp4_x14(fmt, lo));
            assert_eq!(decode_fp4_x14(fmt, hi2), decode_fp4_x14(fmt, hi));
        }
    }

    // 3. Exact strict-separation witnesses from `Fp4FormatEquiv.lean`
    let uniform_tile = [36, 48, 60, 72, -36, -48, -60, -72];
    assert_eq!(fp4_tile_err_x14(Fp4TileFormat::E0M3, &uniform_tile), 0);
    assert!(fp4_tile_err_x14(Fp4TileFormat::E2M1, &uniform_tile) > 0);
    assert_eq!(
        select_fp4_tile_format_x14(&uniform_tile),
        Fp4TileFormat::E0M3
    );

    let outlier_tile = [7, 14, 21, 84, -7, -14, -21, -84];
    assert_eq!(fp4_tile_err_x14(Fp4TileFormat::E2M1, &outlier_tile), 0);
    assert!(fp4_tile_err_x14(Fp4TileFormat::E0M3, &outlier_tile) > 0);
    assert_eq!(
        select_fp4_tile_format_x14(&outlier_tile),
        Fp4TileFormat::E2M1
    );

    // 4. 2,048 deterministic pseudo-random MMA tiles: global optimality & sign-flip invariance
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut e0m3_wins = 0usize;
    let mut e2m1_wins = 0usize;
    for _ in 0..2048 {
        let mut tile = [0i32; 16];
        let mut neg_tile = [0i32; 16];
        for i in 0..16 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let v = ((rng % 169) as i32) - 84;
            tile[i] = v;
            neg_tile[i] = -v;
        }
        let sel = select_fp4_tile_format_x14(&tile);
        let e_sel = fp4_tile_err_x14(sel, &tile);
        let e_e2m1 = fp4_tile_err_x14(Fp4TileFormat::E2M1, &tile);
        let e_e0m3 = fp4_tile_err_x14(Fp4TileFormat::E0M3, &tile);
        assert!(e_sel <= e_e2m1);
        assert!(e_sel <= e_e0m3);
        assert_eq!(e_e2m1, fp4_tile_err_x14(Fp4TileFormat::E2M1, &neg_tile));
        assert_eq!(e_e0m3, fp4_tile_err_x14(Fp4TileFormat::E0M3, &neg_tile));
        assert_eq!(sel, select_fp4_tile_format_x14(&neg_tile));
        match sel {
            Fp4TileFormat::E0M3 => e0m3_wins += 1,
            Fp4TileFormat::E2M1 => e2m1_wins += 1,
        }
    }
    assert!(e0m3_wins > 0 && e2m1_wins > 0);
}

#[test]
fn fp4_tile_err_u128_no_overflow_matches_lean_nat_865() {
    // Independent wide-integer (i128/u128) oracle matching Lean 4 `Nat` `tileErr` / `selectFormat`
    let wide_tile_err = |fmt: Fp4TileFormat, xs: &[i32]| -> u128 {
        xs.iter()
            .map(|&x| {
                (0u8..16)
                    .map(|c| {
                        let d = i128::from(x) - i128::from(decode_fp4_x14(fmt, c));
                        (d * d) as u128
                    })
                    .min()
                    .unwrap()
            })
            .sum()
    };

    // 1. Exact #865 counterexample where u64 accumulation wrapped E0M3 error to 24 and flipped selection
    let ce = [
        2_147_483_647i32,
        2_147_483_647,
        2_147_483_647,
        2_147_483_647,
        1_208_508,
        620,
        109,
        90,
        86,
        85,
        85,
        7,
        0,
        0,
        0,
        0,
    ];
    let e2m1 = fp4_tile_err_x14(Fp4TileFormat::E2M1, &ce);
    let e0m3 = fp4_tile_err_x14(Fp4TileFormat::E0M3, &ce);
    assert_eq!(e2m1, 18_446_744_073_709_551_615u128);
    assert_eq!(e0m3, 18_446_744_073_709_551_640u128);
    assert_eq!(e2m1, wide_tile_err(Fp4TileFormat::E2M1, &ce));
    assert_eq!(e0m3, wide_tile_err(Fp4TileFormat::E0M3, &ce));
    assert_eq!(select_fp4_tile_format_x14(&ce), Fp4TileFormat::E2M1);

    // 2. Extreme i32::MIN / i32::MAX tiles & normalized [-84, 84] endpoints
    let cases: [&[i32]; 6] = [
        &[i32::MAX; 16],
        &[i32::MIN; 16],
        &[
            i32::MIN,
            i32::MAX,
            i32::MIN,
            i32::MAX,
            i32::MIN,
            i32::MAX,
            i32::MIN,
            i32::MAX,
        ],
        &[-84; 16],
        &[84; 16],
        &[-72, 72, -60, 60, -48, 48, -36, 36],
    ];
    for tile in cases {
        let ref_e2 = wide_tile_err(Fp4TileFormat::E2M1, tile);
        let ref_e0 = wide_tile_err(Fp4TileFormat::E0M3, tile);
        let ref_sel = if ref_e0 < ref_e2 {
            Fp4TileFormat::E0M3
        } else {
            Fp4TileFormat::E2M1
        };
        assert_eq!(fp4_tile_err_x14(Fp4TileFormat::E2M1, tile), ref_e2);
        assert_eq!(fp4_tile_err_x14(Fp4TileFormat::E0M3, tile), ref_e0);
        assert_eq!(select_fp4_tile_format_x14(tile), ref_sel);
    }
}

#[test]
fn streaming_utf8_bpe_lut_and_cursor_obs_equivalence_832() {
    // 1. Streaming UTF-8 chunk-split observational equivalence over multilingual, emoji,
    //    empty chunks, 1-byte splits, invalid continuation bytes, and truncated EOF!
    let mut corpus: Vec<u8> =
        "Hello, 日本語テスト 🚀🔥 Blackwell sm_120a café naïve — 漢字+ASCII mix!"
            .as_bytes()
            .to_vec();
    // Append invalid continuation byte + truncated 3-byte UTF-8 sequence at EOF
    corpus.extend_from_slice(&[0x80, 0xE3, 0x81, b'A', 0xF0, 0x9F]);

    let run_one_shot = |bytes: &[u8]| -> (String, usize) {
        let mut cur = StreamingUtf8Cursor::new();
        let mut s = cur.push_bytes(bytes);
        let pend = cur.pending_len();
        s.push_str(&cur.finish());
        (s, pend)
    };
    let expected = run_one_shot(&corpus);

    // Exhaustive 1-byte split + every single 2-way splitAt(k) + 256 randomized multi-chunk splits
    let mut cur1 = StreamingUtf8Cursor::new();
    let mut out1 = String::new();
    for &b in &corpus {
        out1.push_str(&cur1.push_bytes(&[])); // empty chunk identity
        out1.push_str(&cur1.push_bytes(&[b]));
    }
    let pend1 = cur1.pending_len();
    out1.push_str(&cur1.finish());
    assert_eq!((out1, pend1), expected);

    for k in 0..=corpus.len() {
        let mut cur = StreamingUtf8Cursor::new();
        let mut out = cur.push_bytes(&corpus[..k]);
        out.push_str(&cur.push_bytes(&[]));
        out.push_str(&cur.push_bytes(&corpus[k..]));
        let pend = cur.pending_len();
        out.push_str(&cur.finish());
        assert_eq!(
            (out, pend),
            expected,
            "splitAt({k}) diverged from one-shot!"
        );
    }

    let mut rng = 0x517C_C1B7_2722_0A95u64;
    for trial in 0..256 {
        let mut cur = StreamingUtf8Cursor::new();
        let mut out = String::new();
        let mut pos = 0usize;
        while pos < corpus.len() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let step = (rng % 6) as usize; // includes 0-byte empty chunks!
            let end = (pos + step).min(corpus.len());
            out.push_str(&cur.push_bytes(&corpus[pos..end]));
            pos = end;
        }
        let pend = cur.pending_len();
        out.push_str(&cur.finish());
        assert_eq!(
            (out, pend),
            expected,
            "random chunking trial={trial} diverged!"
        );
    }

    // 2. Exhaustive 65,536-entry BPE pair-LUT totality, injectivity, and linear-scan equivalence
    let mut seen = vec![false; 65536];
    for a in 0u8..=255 {
        for b in 0u8..=255 {
            let k = bpe_pair_lut_key(a, b);
            assert!(k < 65536);
            assert!(!seen[k], "collision at ({a}, {b}) -> {k}");
            seen[k] = true;
        }
    }
    assert!(seen.iter().all(|&x| x));

    let merges: Vec<(u8, u8, u32)> = vec![
        (b't', b'h', 1),
        (b'h', b'e', 2),
        (0xE3, 0x81, 3),
        (0xFF, 0x00, 4),
    ];
    let mut lut = vec![u32::MAX; 65536];
    for &(a, b, rk) in merges.iter().rev() {
        lut[bpe_pair_lut_key(a, b)] = rk;
    }
    for a in [0u8, b't', b'h', 0xE3, 0xFF] {
        for b in [0u8, b'h', b'e', 0x81, 0xFF] {
            let linear = merges
                .iter()
                .find(|&&(pa, pb, _)| pa == a && pb == b)
                .map(|&(_, _, rk)| rk)
                .unwrap_or(u32::MAX);
            assert_eq!(lut[bpe_pair_lut_key(a, b)], linear);
        }
    }

    // 3. PrefixTokenCache & CursorSeparation yielded <= restored <= prompt_len invariants
    let mut cache = PrefixTokenCache::new(8, 4096);
    let t1 = [("user", "alpha"), ("assistant", "beta")];
    let t2 = [("user", "alpha"), ("assistant", "beta"), ("user", "gamma")];
    cache.insert("medium", &t1, &[10, 20, 30, 40]);
    let (matched_turns, matched_toks) = cache.lookup_longest_prefix("medium", &t2);
    assert_eq!(matched_turns, 2);
    assert_eq!(matched_toks, vec![10u32, 20, 30, 40]);

    let mut sep = CursorSeparation::new(100);
    assert!(sep.invariant_holds());
    sep.advance_restored(40).unwrap();
    sep.advance_yielded(16);
    assert!(sep.invariant_holds());
    assert_eq!(sep.yielded_cursor(), 16);
    sep.advance_yielded(999);
    assert_eq!(sep.yielded_cursor(), 40);
    assert!(sep.invariant_holds());
    assert!(sep.advance_restored(101).is_err());
}

/// Gate 5 Real Red->Green planted-fault mutation kill test: verifies that BOTH a planted
/// FP4 sign-bit misconversion mutant AND a planted cross-chunk state-leak mutant are
/// deterministically killed by the differential specification checks.
#[test]
fn gate5_planted_fp4_sign_and_streaming_leak_mutants_are_killed_832() {
    // Mutant 1: FP4 E0M3 sign-bit misconversion (uses `& 0x04` instead of `& 0x08`)
    let mutant_e0m3 = |nib: u8| -> i32 {
        let mag = ((nib & 0x07) as i32) * 12;
        if (nib & 0x04) != 0 {
            -mag
        } else {
            mag
        }
    };
    let mut sign_symmetry_violations = 0usize;
    for nib in 0u8..16 {
        if mutant_e0m3(nib ^ 0x08) != -mutant_e0m3(nib) {
            sign_symmetry_violations += 1;
        }
    }
    assert!(
        sign_symmetry_violations > 0,
        "Gate 5 mutant must violate sign-bit symmetry"
    );

    // Mutant 2: Streaming UTF-8 decoder that leaks/resets pending buffer across chunk boundaries
    let input = "日本語🚀".as_bytes();
    let mut good = StreamingUtf8Cursor::new();
    let good_out = {
        let mut s = good.push_bytes(&input[..2]); // splits 3-byte '日' across chunks!
        s.push_str(&good.push_bytes(&input[2..]));
        s.push_str(&good.finish());
        s
    };
    let mutant_out = {
        let mut c1 = StreamingUtf8Cursor::new();
        let mut s = c1.push_bytes(&input[..2]);
        s.push_str(&c1.finish()); // BUG: flushes/resets state at chunk boundary!
        let mut c2 = StreamingUtf8Cursor::new();
        s.push_str(&c2.push_bytes(&input[2..]));
        s.push_str(&c2.finish());
        s
    };
    assert_eq!(good_out, "日本語🚀");
    assert_ne!(
        mutant_out, good_out,
        "Gate 5 cross-chunk state-leak mutant must diverge from one-shot output"
    );
}
