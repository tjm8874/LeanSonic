//! Issue `#1653`: Gate 3 / Gate 5 Exact Parity, Counterexample & Boundary Tests for
//! Qwen3.8 `top_k = 0, 0.5 <= top_p < 1` AVX2 Prefilter (Arm B) & Exact `u128` Excluded-Mass
//! Bound (Arm C).

use leansonic_core::generated_low_ir::{
    sampling_avx2_any_prefilter_eligible_1653_ir, sampling_avx2_topp_only_eligible_1653_ir,
    sampling_topp_exact_bound_eligible_1653_ir, sampling_topp_exact_p_num_valid_1653_ir,
};
use leansonic_core::qwen38_gpu::Q38_VOCAB;
use leansonic_core::spec_sampling::{
    next_up_f32_ge_f64_1627, sample_from_sparse, truncated_distribution_with_all_modes,
    SamplingConfig, TruncatedDistScanMode, TruncatedDistSortMode, TruncatedDistToppBoundMode,
};

fn assert_dist_bit_exact(label: &str, a: &[(u32, f64)], b: &[(u32, f64)]) {
    assert_eq!(
        a.len(),
        b.len(),
        "{label}: support length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    for (idx, (&(id_a, pa), &(id_b, pb))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(id_a, id_b, "{label}: token ID mismatch at rank {idx}");
        assert_eq!(
            pa.to_bits(),
            pb.to_bits(),
            "{label}: f64 probability bits mismatch at rank {idx} (id={id_a})"
        );
    }
}

fn check_three_arms_exact(label: &str, logits: &[f32], cfg: SamplingConfig) {
    let arm_a = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Reference,
        TruncatedDistScanMode::Scalar,
        TruncatedDistToppBoundMode::Off,
    );
    let arm_b = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Auto,
        TruncatedDistScanMode::Avx2F32CeilMask,
        TruncatedDistToppBoundMode::Off,
    );
    let arm_c = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Auto,
        TruncatedDistScanMode::Avx2F32CeilMask,
        TruncatedDistToppBoundMode::ExactU128,
    );
    assert_dist_bit_exact(&format!("{label} (B vs A)"), &arm_b, &arm_a);
    assert_dist_bit_exact(&format!("{label} (C vs A)"), &arm_c, &arm_a);

    // Verify CDF boundary draws match bit-for-bit across all 3 arms (first 32 + last 32 ranks).
    let mut cdf = 0.0f64;
    let total = arm_a.len();
    for (idx, &(_, p)) in arm_a.iter().enumerate() {
        if idx < 32 || idx + 32 >= total {
            let mid = (cdf + 0.5 * p).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            let hi = (cdf + p).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            for u in [mid, hi] {
                let da = sample_from_sparse(&arm_a, u);
                let db = sample_from_sparse(&arm_b, u);
                let dc = sample_from_sparse(&arm_c, u);
                assert_eq!(da.0, db.0, "{label}: draw mismatch B vs A at u={u:e}");
                assert_eq!(da.0, dc.0, "{label}: draw mismatch C vs A at u={u:e}");
            }
        }
        cdf += p;
    }
}

#[test]
fn lean_ir_1653_eligibility_and_p_num_guards() {
    let p95 = (0.95f32 as f64).to_bits();
    let p50 = (0.50f32 as f64).to_bits();
    let p100 = 1.0f64.to_bits();
    let p49 = (0.49f32 as f64).to_bits();

    assert!(sampling_avx2_topp_only_eligible_1653_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0
    ));
    assert!(sampling_avx2_topp_only_eligible_1653_ir(
        0,
        p50,
        Q38_VOCAB as u64,
        0
    ));
    assert!(!sampling_avx2_topp_only_eligible_1653_ir(
        0,
        p100,
        Q38_VOCAB as u64,
        0
    ));
    assert!(!sampling_avx2_topp_only_eligible_1653_ir(
        0,
        p49,
        Q38_VOCAB as u64,
        0
    ));
    assert!(!sampling_avx2_topp_only_eligible_1653_ir(
        32,
        p95,
        Q38_VOCAB as u64,
        0
    ));
    assert!(!sampling_avx2_topp_only_eligible_1653_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        1
    ));
    assert!(sampling_avx2_any_prefilter_eligible_1653_ir(
        32,
        p95,
        Q38_VOCAB as u64,
        0
    ));
    assert!(sampling_avx2_any_prefilter_eligible_1653_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0
    ));
    assert!(sampling_topp_exact_bound_eligible_1653_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        100,
        2,
        10
    ));
    assert!(!sampling_topp_exact_bound_eligible_1653_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        0,
        2,
        10
    ));
    assert!(sampling_topp_exact_p_num_valid_1653_ir(1 << 23));
    assert!(sampling_topp_exact_p_num_valid_1653_ir((1 << 24) - 1));
    assert!(!sampling_topp_exact_p_num_valid_1653_ir(1 << 24));
    assert!(!sampling_topp_exact_p_num_valid_1653_ir((1 << 23) - 1));
}

#[test]
fn synthetic_1653_three_rows_and_1030_counterexample_bit_exact() {
    let cfg_95 = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };

    // Row 1 from #1653: i=0..511 has 8-(i%14), rest -32 -> 111 kept on first pass.
    let mut r1 = vec![-32.0f32; Q38_VOCAB];
    for (i, x) in r1.iter_mut().enumerate().take(512) {
        *x = 8.0 - (i % 14) as f32;
    }
    check_three_arms_exact("row1_first_pass_111", &r1, cfg_95);

    // Row 2 from #1653: 8.0, 5.055f32, rest -32.0 -> lower_cum ~0.949565 < 0.95,
    // exact full-vocab p0 ~0.950027 >= 0.95 -> Arm C certifies 1 token without full sort!
    let mut r2 = vec![-32.0f32; Q38_VOCAB];
    r2[0] = 8.0;
    r2[1] = 5.055f32;
    check_three_arms_exact("row2_arm_c_certifies_1", &r2, cfg_95);

    // Row 3 from #1653: 8.0, 5.055f32, rest -13.0 -> lower_cum ~0.949565 < 0.95,
    // exact full-vocab p0 ~0.949857 < 0.95 -> Arm C MUST abort and keep 2 tokens!
    let mut r3 = vec![-13.0f32; Q38_VOCAB];
    r3[0] = 8.0;
    r3[1] = 5.055f32;
    check_three_arms_exact("row3_arm_c_aborts_keeps_2", &r3, cfg_95);

    // #1030 counterexample (`34 -> 33` exact dyadic keep change with dropped finite tail):
    // 33 top equal weights + 1 tiny kept weight + remaining excluded tail.
    let mut r_1030 = vec![-25.0f32; Q38_VOCAB];
    for x in r_1030.iter_mut().take(33) {
        *x = 0.0;
    }
    r_1030[33] = -12.0;
    let p_1030 = (33.0f64 / (33.0 + (-12.0f64).exp())) as f32;
    check_three_arms_exact(
        "counterexample_1030_34_to_33",
        &r_1030,
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: p_1030,
            seed: 1561,
        },
    );
}

#[test]
fn boundary_f32_ties_nonfinite_underflow_and_p1_bit_exact_1653() {
    let cfg_95 = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        seed: 1562,
    };

    // Adjacent f32 values right around cutoff = max - 20*T, plus ties and deep underflow (-999).
    let max_l = 8.0f32;
    let cutoff_f64 = (max_l as f64) - 20.0;
    let h = next_up_f32_ge_f64_1627(cutoff_f64).unwrap();
    let mut r_adj = vec![-999.0f32; Q38_VOCAB];
    r_adj[10] = max_l;
    r_adj[20] = 5.055f32;
    r_adj[30] = h;
    r_adj[31] = h.next_down();
    r_adj[32] = h.next_up();
    r_adj[33] = 5.055f32; // exact tie
    check_three_arms_exact("adjacent_f32_ties_underflow", &r_adj, cfg_95);

    // Non-finite (NaN / -Inf) must fail closed identically across A, B, C.
    let mut r_nan = vec![-32.0f32; Q38_VOCAB];
    r_nan[0] = 8.0;
    r_nan[1] = 5.055f32;
    r_nan[777] = f32::NAN;
    r_nan[888] = f32::NEG_INFINITY;
    check_three_arms_exact("nonfinite_fail_closed", &r_nan, cfg_95);

    // Zero max_l (-0.0 / +0.0) fails closed cleanly.
    let mut r_zero = vec![-30.0f32; Q38_VOCAB];
    r_zero[0] = -0.0;
    r_zero[1] = -2.945;
    check_three_arms_exact("zero_max_fail_closed", &r_zero, cfg_95);

    // top_p = 1.0 remains completely untouched (matches #1637/#1646).
    let mut r_p1 = vec![-10.0f32; Q38_VOCAB];
    r_p1[0] = 4.0;
    r_p1[1] = 3.0;
    check_three_arms_exact(
        "top_p_one_control",
        &r_p1,
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 1563,
        },
    );

    // Extreme near-1 f32 top_p = 1 - 2^-24 (`0.99999994f32`).
    check_three_arms_exact(
        "top_p_one_minus_2e_neg24",
        &r_adj,
        SamplingConfig {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0f32.next_down(),
            seed: 1564,
        },
    );
}
