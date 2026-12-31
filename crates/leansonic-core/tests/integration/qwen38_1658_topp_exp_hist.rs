//! Issue `#1658`: Gate 3 / Gate 5 Exact `0-ULP` Parity, Counterexample, Bucket-Boundary,
//! Fallback-Permutation, and 20,000-Row Synthetic Stress Tests for Qwen3.8 30-Bucket
//! Exact `u128` Exponent Histogram + Prefix-Only Partition Sort.

use leansonic_core::generated_low_ir::{
    sampling_topp_exp_hist_bucket_idx_1658_ir, sampling_topp_exp_hist_eligible_1658_ir,
    sampling_topp_exp_hist_excl_bound_ok_1658_ir, sampling_topp_exp_hist_in_prefix_1658_ir,
    sampling_topp_exp_hist_min_bucket_bits_1658_ir, sampling_topp_exp_hist_partition_abort_1658_ir,
    sampling_topp_exp_hist_tail_strict_gt_1658_ir, sampling_topp_exp_hist_weight_in_range_1658_ir,
};
use leansonic_core::generated_spec::{
    TOPP_EXP_HIST_BUCKETS_1658_SSOT, TOPP_EXP_HIST_MIN_CANDS_1658_SSOT,
};
use leansonic_core::qwen38_gpu::Q38_VOCAB;
use leansonic_core::spec_sampling::{
    next_up_f32_ge_f64_1627, sample_from_sparse, truncated_distribution_with_all_modes,
    try_topp_exp_hist_truncate_1658, SamplingConfig, TruncatedDistScanMode, TruncatedDistSortMode,
    TruncatedDistToppBoundMode,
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

fn check_oracle_and_arms_exact(label: &str, logits: &[f32], cfg: SamplingConfig) {
    let oracle = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Reference,
        TruncatedDistScanMode::Scalar,
        TruncatedDistToppBoundMode::Off,
    );
    let arm_a = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Auto,
        TruncatedDistScanMode::Avx2F32CeilMask,
        TruncatedDistToppBoundMode::Off,
    );
    let arm_b = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Auto,
        TruncatedDistScanMode::Avx2F32CeilMask,
        TruncatedDistToppBoundMode::ExpHist1658,
    );
    let arm_auto = truncated_distribution_with_all_modes(
        logits,
        cfg,
        TruncatedDistSortMode::Auto,
        TruncatedDistScanMode::Auto,
        TruncatedDistToppBoundMode::Auto,
    );
    assert_dist_bit_exact(&format!("{label} (A vs Oracle)"), &arm_a, &oracle);
    assert_dist_bit_exact(&format!("{label} (B vs Oracle)"), &arm_b, &oracle);
    assert_dist_bit_exact(&format!("{label} (Auto vs A)"), &arm_auto, &arm_a);

    let mut cdf = 0.0f64;
    let total = oracle.len();
    for (idx, &(_, p)) in oracle.iter().enumerate() {
        if idx < 32 || idx + 32 >= total {
            let lo = (cdf + f64::EPSILON).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            let mid = (cdf + 0.5 * p).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            let hi = (cdf + p).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            for u in [lo, mid, hi] {
                let d_or = sample_from_sparse(&oracle, u);
                let d_a = sample_from_sparse(&arm_a, u);
                let d_b = sample_from_sparse(&arm_b, u);
                assert_eq!(
                    d_a.0, d_or.0,
                    "{label}: draw mismatch A vs Oracle at u={u:e}"
                );
                assert_eq!(
                    d_b.0, d_or.0,
                    "{label}: draw mismatch B vs Oracle at u={u:e}"
                );
            }
        }
        cdf += p;
    }
}

#[test]
fn lean_ir_1658_predicates_bucket_bounds_and_600b_stack_footprint() {
    assert_eq!(TOPP_EXP_HIST_BUCKETS_1658_SSOT, 30);
    assert_eq!(TOPP_EXP_HIST_MIN_CANDS_1658_SSOT, 4096);
    assert_eq!(
        core::mem::size_of::<[u128; TOPP_EXP_HIST_BUCKETS_1658_SSOT]>()
            + core::mem::size_of::<[u32; TOPP_EXP_HIST_BUCKETS_1658_SSOT]>(),
        600
    );

    let p95 = (0.95f32 as f64).to_bits();
    assert!(sampling_topp_exp_hist_eligible_1658_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        4096,
        (Q38_VOCAB - 4096) as u64,
        4096,
    ));
    assert!(!sampling_topp_exp_hist_eligible_1658_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        4095,
        (Q38_VOCAB - 4095) as u64,
        4096,
    ));
    assert!(!sampling_topp_exp_hist_eligible_1658_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        131_073,
        10_000,
        4096,
    ));
    assert!(!sampling_topp_exp_hist_eligible_1658_ir(
        0,
        p95,
        Q38_VOCAB as u64,
        0,
        5000,
        Q38_VOCAB as u64,
        4096,
    ));

    let w_exp_m20 = (-20.0f64).exp();
    let w_2m29 = 2.0f64.powi(-29);
    let w_2m28 = 2.0f64.powi(-28);
    assert!(sampling_topp_exp_hist_excl_bound_ok_1658_ir(
        w_exp_m20.to_bits()
    ));
    assert!(!sampling_topp_exp_hist_excl_bound_ok_1658_ir(
        w_2m28.to_bits()
    ));
    assert!(!sampling_topp_exp_hist_excl_bound_ok_1658_ir(
        f64::NAN.to_bits()
    ));
    assert!(!sampling_topp_exp_hist_excl_bound_ok_1658_ir(
        (-0.0f64).to_bits()
    ));

    assert!(sampling_topp_exp_hist_weight_in_range_1658_ir(
        w_2m29.to_bits()
    ));
    assert!(sampling_topp_exp_hist_weight_in_range_1658_ir(
        1.0f64.to_bits()
    ));
    assert!(!sampling_topp_exp_hist_weight_in_range_1658_ir(
        w_2m29.next_down().to_bits()
    ));
    assert!(!sampling_topp_exp_hist_weight_in_range_1658_ir(
        1.0f64.next_up().to_bits()
    ));

    for j in 0..=29u64 {
        let w = 2.0f64.powi(-(j as i32));
        assert_eq!(sampling_topp_exp_hist_bucket_idx_1658_ir(w.to_bits()), j);
        let min_b = sampling_topp_exp_hist_min_bucket_bits_1658_ir(j);
        assert!(sampling_topp_exp_hist_in_prefix_1658_ir(w.to_bits(), min_b));
        if j < 29 {
            let w_smaller = 2.0f64.powi(-((j + 1) as i32));
            assert!(!sampling_topp_exp_hist_in_prefix_1658_ir(
                w_smaller.to_bits(),
                min_b
            ));
        }
    }

    assert!(sampling_topp_exp_hist_partition_abort_1658_ir(
        29, 10, 10000
    ));
    assert!(sampling_topp_exp_hist_partition_abort_1658_ir(
        5, 5001, 10000
    ));
    assert!(!sampling_topp_exp_hist_partition_abort_1658_ir(
        5, 5000, 10000
    ));
    assert!(!sampling_topp_exp_hist_tail_strict_gt_1658_ir(
        w_2m28.to_bits()
    ));
    assert!(sampling_topp_exp_hist_tail_strict_gt_1658_ir(
        w_2m28.next_up().to_bits()
    ));
}

#[test]
fn counterexamples_1013_1020_1030_ties_boundaries_and_fallback_bit_exact_1658() {
    let cfg_95 = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };

    // 1. Peaked Zipf row with n >= 4096 candidates passing -20*T cutoff (exercises certified #1658 path).
    let mut r_zipf = vec![-32.0f32; Q38_VOCAB];
    for (i, slot) in r_zipf.iter_mut().enumerate().take(12_000) {
        *slot = 8.0 - 1.65 * ((i + 1) as f32).ln();
    }
    check_oracle_and_arms_exact("zipf_12k_peaked_certifies", &r_zipf, cfg_95);

    // 2. All-equal 12,000 candidates (`alpha = 0` -> `m > n / 2` early abort -> fallback to Arm A).
    let mut r_flat = vec![-32.0f32; Q38_VOCAB];
    for slot in r_flat.iter_mut().take(12_000) {
        *slot = 8.0;
    }
    check_oracle_and_arms_exact("flat_12k_all_ties_early_abort", &r_flat, cfg_95);

    // 3. Post-partition fallback row: `b <= 28`, `m <= n / 2`, but `F * D < (S + U) * P`
    //    forces swap-permuted `cands` to fall back to `sort_and_truncate_cands_1564` + `#1013/#1020/#1030`!
    let mut r_post_swap_fb = vec![-20.001f32; Q38_VOCAB];
    r_post_swap_fb[5000] = 0.0;
    r_post_swap_fb[10] = -2.945f32; // p0 ~ 0.95002 alone without tail, < 0.95 with 236k excluded tail!
    for slot in r_post_swap_fb.iter_mut().skip(100).take(6000) {
        *slot = -19.5;
    }
    check_oracle_and_arms_exact(
        "post_swap_fallback_to_full_recompute",
        &r_post_swap_fb,
        cfg_95,
    );

    // 4. `#1030` counterexample (`34 -> 33` dyadic shift with `n >= 4096` passing candidates + dropped tail).
    let mut r_1030 = vec![-25.0f32; Q38_VOCAB];
    for slot in r_1030.iter_mut().take(33) {
        *slot = 0.0;
    }
    r_1030[33] = -12.0;
    for slot in r_1030.iter_mut().skip(34).take(4500) {
        *slot = -19.9;
    }
    let p_1030 = (33.0f64 / (33.0 + (-12.0f64).exp() + 4500.0 * (-19.9f64).exp())) as f32;
    check_oracle_and_arms_exact(
        "counterexample_1030_with_4534_cands",
        &r_1030,
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: p_1030,
            seed: 1561,
        },
    );

    // 5. All 30 exponent bucket boundaries (`2^-j`, `next_up`, `next_down`), adjacent f32 cutoff, ties, underflow.
    let max_l = 8.0f32;
    let h = next_up_f32_ge_f64_1627((max_l as f64) - 20.0).unwrap();
    let mut r_bounds = vec![-999.0f32; Q38_VOCAB];
    r_bounds[0] = max_l;
    for j in 1..30usize {
        let target_l = (max_l as f64) - (j as f64) * core::f64::consts::LN_2;
        let lf = target_l as f32;
        r_bounds[j * 3] = lf;
        r_bounds[j * 3 + 1] = lf.next_up();
        r_bounds[j * 3 + 2] = lf.next_down();
    }
    for (idx, slot) in r_bounds.iter_mut().enumerate().take(5000).skip(200) {
        *slot = if idx % 3 == 0 {
            h
        } else if idx % 3 == 1 {
            h.next_up()
        } else {
            h.next_down()
        };
    }
    check_oracle_and_arms_exact("bucket_boundaries_and_adjacent_f32", &r_bounds, cfg_95);

    // 6. Non-finite (`NaN` / `-Inf`), `max_l == -0.0`, `p = 1.0`, and `p = 1 - 2^-24`.
    let mut r_nan = r_zipf.clone();
    r_nan[7777] = f32::NAN;
    r_nan[8888] = f32::NEG_INFINITY;
    check_oracle_and_arms_exact("nonfinite_fail_closed_1658", &r_nan, cfg_95);

    let mut r_zero = vec![-30.0f32; Q38_VOCAB];
    for slot in r_zero.iter_mut().take(5000) {
        *slot = -15.0;
    }
    r_zero[0] = -0.0;
    check_oracle_and_arms_exact("zero_max_fail_closed_1658", &r_zero, cfg_95);

    check_oracle_and_arms_exact(
        "near_one_p_1_minus_2e_neg24",
        &r_zipf,
        SamplingConfig {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0f32.next_down(),
            seed: 1564,
        },
    );
}

#[test]
fn small_scale_4000_rows_x_5_topp_direct_hist_vs_oracle_zero_mismatch_1658() {
    // Mirrors #1658's 4,000-row x 5-p (`0.5, 0.9, 0.95, 0.99, 1 - 2^-24`) = 20,000-case
    // verification with `min_cands = 1` so every CPU architecture (including aarch64 macOS CI
    // and x86_64 Linux CI) directly exercises certified truncation, early abort, and
    // post-partition swap recovery against the exact dyadic oracle (`#1020`).
    let ps: [f32; 5] = [0.5, 0.9, 0.95, 0.99, 1.0f32.next_down()];
    let mut state = 1653_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut certified = 0usize;
    let mut fallback = 0usize;
    let w_excl_ok_bits = (-20.0f64).exp().to_bits();

    for row in 0..4000usize {
        let len = 16 + ((next_u64() as usize) % 240);
        let dropped = match row % 4 {
            0 => 0u64,
            1 => 256u64,
            2 => (Q38_VOCAB - len) as u64,
            _ => next_u64() % ((Q38_VOCAB - len) as u64 + 1),
        };

        // Build full oracle candidate list (`cands` + `dropped` worst-case vs zero-tail check).
        // First build `cands` with unique shuffled token IDs and diverse weight regimes.
        let mut ids: Vec<u32> = (0..len as u32).map(|k| k * 7 + (row as u32 % 5)).collect();
        for i in (1..len).rev() {
            let j = (next_u64() as usize) % (i + 1);
            ids.swap(i, j);
        }

        let mut base_cands = Vec::with_capacity(len);
        for (idx, &id) in ids.iter().enumerate() {
            let delta: f64 = match row % 5 {
                0 => -1.75 * ((idx + 1) as f64).ln(), // Zipf peaked -> high certification rate
                1 => -((idx % 6) as f64) * 3.1,       // Exact multi-way ties
                2 => -((next_u64() % 2000) as f64) * 0.01, // Uniform spread across [-20, 0]
                3 => {
                    if idx == 0 {
                        0.0
                    } else if idx < 5 {
                        -2.94 - (idx as f64) * 0.01
                    } else {
                        -19.999_99
                    }
                } // Near -20 / boundary
                _ => {
                    if idx == 0 {
                        0.0
                    } else if idx == len - 1 {
                        -25.0 // Below 2^-29 -> triggers out-of-range fallback!
                    } else {
                        -1.5 * ((idx + 1) as f64).ln()
                    }
                }
            };
            let w = if idx == 0 { 1.0 } else { delta.exp() };
            base_cands.push((id, w));
        }

        for &p_f32 in &ps {
            let p_f64 = p_f32 as f64;
            let p_bits = p_f64.to_bits();
            let mut test_cands = base_cands.clone();
            let ok = try_topp_exp_hist_truncate_1658(
                &mut test_cands,
                0,
                p_f32,
                p_f64,
                p_bits,
                Q38_VOCAB,
                0,
                dropped,
                w_excl_ok_bits,
                1,
            );

            // Compute exact sorted reference over `base_cands`.
            let mut ref_sorted = base_cands.clone();
            ref_sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            if ok {
                certified += 1;
                let r = test_cands.len();
                assert!(r >= 1 && r <= len);
                assert_dist_bit_exact("certified_prefix_order", &test_cands, &ref_sorted[..r]);

                // Verify independently in exact 2^81 integer units that `r` is minimal both
                // with 0 excluded mass AND with maximum `dropped * 2^-28` excluded mass!
                let p_num = (p_f64 * ((1u64 << 24) as f64)) as u128;
                let d_denom = 1u128 << 24;
                let scale81 = |w: f64| -> u128 {
                    let bits = w.to_bits();
                    let exp = (bits >> 52) as i32;
                    let mant = ((1u64 << 52) | (bits & ((1u64 << 52) - 1))) as u128;
                    let sh = exp - 1023 - 52 + 81;
                    assert!(sh >= 0);
                    mant << (sh as u32)
                };
                let s_tot: u128 = ref_sorted.iter().map(|&(_, w)| scale81(w)).sum();
                let f_r: u128 = ref_sorted[..r].iter().map(|&(_, w)| scale81(w)).sum();
                let f_prev: u128 = ref_sorted[..r - 1].iter().map(|&(_, w)| scale81(w)).sum();
                let u_max = (dropped as u128) << 53;
                assert!(f_prev * d_denom < s_tot * p_num);
                assert!(f_r * d_denom >= (s_tot + u_max) * p_num);
                assert!(ref_sorted[r - 1].1 > 2.0f64.powi(-28));
            } else {
                fallback += 1;
                // Must NEVER drop or corrupt any candidate on fallback; re-sorting recovers `ref_sorted` bit-for-bit!
                assert_eq!(test_cands.len(), len);
                test_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                assert_dist_bit_exact("fallback_permutation_recovery", &test_cands, &ref_sorted);
            }
        }
    }

    assert!(
        certified >= 4000 && fallback >= 4000,
        "expected both certified ({certified}) and fallback ({fallback}) paths to be heavily exercised"
    );
}
