//! Issue `#1662`: Muse-Glimmer-1.5-30B Hybrid Suffix-Lookup + DFlash-2 Wide Verify (`B = 32`)
//! Gate 3 / Gate 5 Red->Green & Differential Contract Tests.

use leansonic_core::generated_low_ir::{
    mg_df2_tap_commit_chunk_1662_ir, mg_hybrid_next_backoff_1662_ir,
    mg_hybrid_next_cooldown_1662_ir, mg_hybrid_suffix_ext_eligible_1662_ir,
    mg_solo_verify_b16_exact_1662_ir,
};
use leansonic_core::generated_spec::{
    MG_HYBRID_BASE_DF2_B_1662_SSOT, MG_HYBRID_EXT_TOKENS_1662_SSOT,
    MG_HYBRID_VERIFY_BUCKET_IDX_1662_SSOT, MG_HYBRID_VERIFY_B_1662_SSOT, MG_MLP_MID_LT_ROWS_SSOT,
    MG_X1_SCRATCH_ROWS_SSOT,
};
use leansonic_core::pattern_extrap::extrapolate_hybrid_suffix_1662;

#[test]
fn red_green_1662_solo_verify_b16_exact_and_tap_chunk_invariants() {
    assert_eq!(
        MG_HYBRID_BASE_DF2_B_1662_SSOT + MG_HYBRID_EXT_TOKENS_1662_SSOT,
        MG_HYBRID_VERIFY_B_1662_SSOT
    );
    assert_eq!(MG_HYBRID_VERIFY_B_1662_SSOT, 32);
    assert_eq!(MG_HYBRID_VERIFY_BUCKET_IDX_1662_SSOT, 4);

    // Solo verify B ∈ 2..=32 fits within MG_X1_SCRATCH_ROWS_SSOT (32), MG_MLP_MID_LT_ROWS_SSOT (64),
    // and 2 * B <= chunk_cap; batched slots, prefill (is_verify = false), B = 1, and B > 32 are rejected.
    for b in 0u64..=64 {
        let ok = mg_solo_verify_b16_exact_1662_ir(false, true, b, 512);
        if (2..=32).contains(&b) {
            assert!(ok, "expected solo verify b={b} to use exact b16");
            assert!(b as usize <= MG_X1_SCRATCH_ROWS_SSOT);
            assert!(b as usize <= MG_MLP_MID_LT_ROWS_SSOT);
        } else {
            assert!(!ok, "expected b={b} outside 2..=32 to be rejected");
        }
        assert!(!mg_solo_verify_b16_exact_1662_ir(true, true, b, 512));
        assert!(!mg_solo_verify_b16_exact_1662_ir(false, false, b, 512));
    }
    assert!(!mg_solo_verify_b16_exact_1662_ir(false, true, 32, 63));
    assert!(mg_solo_verify_b16_exact_1662_ir(false, true, 32, 64));

    // Chunked DFlash-2 tap commit partitions any 1..=64 committed rows into <= 16-row kv5l slices.
    for committed in 1u64..=64 {
        let mut rem = committed;
        let mut steps = 0usize;
        let mut sum = 0u64;
        while rem > 0 {
            let c = mg_df2_tap_commit_chunk_1662_ir(rem);
            assert!((1..=16).contains(&c));
            assert!(c <= rem);
            sum += c;
            rem -= c;
            steps += 1;
        }
        assert_eq!(sum, committed);
        if committed <= 32 {
            assert!(steps <= 2);
        }
    }
}

#[test]
fn red_green_1662_exponential_backoff_and_prose_zero_overhead_gate() {
    // Low-acceptance prose/conv (`prev_accepted < 14`) never probes hybrid suffix extension.
    for prev_acc in 0u64..14 {
        assert!(!mg_hybrid_suffix_ext_eligible_1662_ir(
            true, 3, prev_acc, 0, 256, 4096, 4096
        ));
    }
    assert!(mg_hybrid_suffix_ext_eligible_1662_ir(
        true, 3, 14, 0, 18, 32, 32
    ));
    assert!(!mg_hybrid_suffix_ext_eligible_1662_ir(
        true, 3, 15, 1, 256, 4096, 4096
    ));
    assert!(!mg_hybrid_suffix_ext_eligible_1662_ir(
        true, 2, 15, 0, 256, 4096, 4096
    ));
    assert!(!mg_hybrid_suffix_ext_eligible_1662_ir(
        true, 3, 15, 0, 17, 4096, 4096
    ));
    assert!(!mg_hybrid_suffix_ext_eligible_1662_ir(
        true, 3, 15, 0, 256, 31, 4096
    ));

    // Exponential backoff 1 -> 2 -> 4 -> 8 -> 8 on rejected extensions (`accepted < 16`),
    // strict -1 decay to 0 without starvation, and instant reset to (0, 1) on `accepted >= 16`.
    let mut cd = 0u64;
    let mut bo = 1u64;
    for expected_cd in [1u64, 2, 4, 8, 8] {
        assert_eq!(cd, 0);
        cd = mg_hybrid_next_cooldown_1662_ir(true, 15, cd, bo);
        bo = mg_hybrid_next_backoff_1662_ir(true, 15, bo);
        assert_eq!(cd, expected_cd);
        for rem in (0..expected_cd).rev() {
            cd = mg_hybrid_next_cooldown_1662_ir(false, 15, cd, bo);
            bo = mg_hybrid_next_backoff_1662_ir(false, 15, bo);
            assert_eq!(cd, rem);
        }
    }
    assert_eq!(bo, 8);
    cd = mg_hybrid_next_cooldown_1662_ir(true, 16, cd, bo);
    bo = mg_hybrid_next_backoff_1662_ir(true, 16, bo);
    assert_eq!(cd, 0);
    assert_eq!(bo, 1);
}

#[test]
fn red_green_1662_gapped_json_200_object_template_resync() {
    // Realistic 30-token JSON record template with non-linear BPE IDs (580, 825, 738, 974, 981),
    // 4-way cycling categories (8607, 14071, 21917, 20143), non-linear values, and 2-way booleans.
    let cats = [8607u32, 14071, 21917, 20143];
    let bools = [6691u32, 3499];
    let ids = [29u32, 30, 31, 32, 33, 580, 825, 738, 974, 981];
    let vals = [35u32, 981, 1699, 1675, 2080, 2613, 3923, 6601, 7572, 4548];
    let make_rec = |i: usize| -> Vec<u32> {
        vec![
            321,
            1217,
            ids[i],
            3814,
            946,
            4971,
            1869,
            75,
            ids[i],
            3353,
            11266,
            4971,
            cats[i % 4],
            3353,
            1722,
            1217,
            vals[i],
            3814,
            4986,
            1217,
            bools[i % 2],
            3814,
            17359,
            57470,
            96,
            29,
            3353,
            96,
            30,
            138335,
        ]
    };
    let mut history = Vec::new();
    for i in 0..9 {
        history.extend(make_rec(i));
    }
    let rec9 = make_rec(9);
    // Suppose we are at the start of rec9 (`anchor = 321` pushed to history), and DFlash-2 drafts
    // the next 15 tokens `rec9[1..=15]` + `rec9[16..=17]` (`vals[9]=4548, 3814`) — specifically
    // test ending 1 token right after `<VAL_TOK>` (`vals[9] = 4548`, followed by `3814`):
    history.push(rec9[0]);
    let df2_15: Vec<u32> = rec9[1..=15]
        .iter()
        .copied()
        .take(13)
        .chain([rec9[16], rec9[17]])
        .collect();
    // More realistically, test exact 15-token slice `rec9[3..18]` where `rec9[16] = 4548` (never seen as val at %4=1!)
    // and `rec9[17] = 3814` is the closing delimiter:
    let mut h2 = Vec::new();
    for i in 0..9 {
        h2.extend(make_rec(i));
    }
    h2.extend_from_slice(&rec9[..3]);
    let extra = &rec9[3..18]; // ends with `[..., 1722, 1217, 4548, 3814]`!
    let ext = extrapolate_hybrid_suffix_1662(&h2, extra, 12).expect("gapped resync after val");
    // Must match rec9[18..30] (exact `bools[9 % 2] = 3499` from 4-record-ago template!)
    assert_eq!(&ext[..12], &rec9[18..30]);
    let _ = df2_15;
}
