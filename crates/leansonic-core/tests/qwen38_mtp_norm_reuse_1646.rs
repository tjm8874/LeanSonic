//! Issue `#1646`: CPU Differential & Edge-Case Tests for Qwen3.8 Full-Vocab Normalization
//! Denominator Reuse (`sum_kept = sum_all`) & `O(1)` Sorted-Head Proposal Max Probability.

use leansonic_core::generated_low_ir::{
    sampling_head_max_eligible_1646_ir, sampling_norm_reuse_sum_all_1646_ir,
};
use leansonic_core::qwen38_gpu::Q38_VOCAB;
use leansonic_core::spec_sampling::{
    proposal_only_max_prob, sample_from_sparse, truncated_distribution_with_mode, SamplingConfig,
    TruncatedDistSortMode,
};

fn assert_dist_and_conf_0ulp(logits: &[f32], cfg: SamplingConfig, label: &str) {
    let ref_d = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Reference);
    let auto_d = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Auto);
    assert_eq!(ref_d.len(), auto_d.len(), "{label}: len mismatch");
    for (idx, (&(id_r, p_r), &(id_a, p_a))) in ref_d.iter().zip(auto_d.iter()).enumerate() {
        assert_eq!(id_r, id_a, "{label}: token ID mismatch at rank {idx}");
        assert_eq!(
            p_r.to_bits(),
            p_a.to_bits(),
            "{label}: f64 prob bits mismatch at rank {idx}"
        );
    }
    let fold_max = proposal_only_max_prob(&ref_d);
    let head_max = auto_d.first().map_or(0.0f32, |&(_, p)| p as f32);
    assert_eq!(
        fold_max.to_bits(),
        head_max.to_bits(),
        "{label}: sorted head f32 bits must match fold max"
    );
    if !ref_d.is_empty() {
        let mut cdf = 0.0f64;
        let mut probes = vec![1e-12, 0.25, 0.5, 0.75, 0.999999999];
        for &(_, p) in ref_d.iter().take(6) {
            cdf += p;
            if cdf > 0.0 && cdf < 1.0 {
                probes.push(cdf.next_down());
                probes.push(cdf);
                probes.push(cdf.next_up());
            }
        }
        for u in probes {
            let dr = sample_from_sparse(&ref_d, u);
            let da = sample_from_sparse(&auto_d, u);
            assert_eq!(dr.0, da.0, "{label}: CDF draw ID mismatch at u={u:e}");
            assert_eq!(
                dr.1.to_bits(),
                da.1.to_bits(),
                "{label}: CDF prob bits mismatch"
            );
        }
    }
}

#[test]
fn ssot_ir_guards_and_unsorted_public_api_1646() {
    let one_bits = 1.0_f64.to_bits();
    assert!(sampling_norm_reuse_sum_all_1646_ir(
        0, one_bits, one_bits, 248_320, 248_320, 0
    ));
    assert!(!sampling_norm_reuse_sum_all_1646_ir(
        1, one_bits, one_bits, 248_320, 248_320, 0
    ));
    assert!(!sampling_norm_reuse_sum_all_1646_ir(
        0,
        0.95_f64.to_bits(),
        one_bits,
        248_320,
        248_320,
        0
    ));
    assert!(!sampling_norm_reuse_sum_all_1646_ir(
        0, one_bits, one_bits, 248_320, 248_319, 0
    ));
    assert!(!sampling_norm_reuse_sum_all_1646_ir(
        0, one_bits, one_bits, 248_320, 248_320, 1
    ));
    assert!(sampling_head_max_eligible_1646_ir(
        0, one_bits, one_bits, 248_320, 248_320
    ));
    assert!(!sampling_head_max_eligible_1646_ir(
        0, one_bits, one_bits, 248_320, 0
    ));

    // Public `proposal_only_max_prob` MUST still handle empty & unsorted inputs exactly!
    assert_eq!(proposal_only_max_prob(&[]), 0.0f32);
    let unsorted = vec![(0, 0.1), (1, 0.7), (2, 0.2)];
    assert_eq!(
        proposal_only_max_prob(&unsorted).to_bits(),
        0.7f32.to_bits()
    );

    // Counterexample: 4 equal weights with top_p=0.5 truncates to 2 -> each must be 0.5, NOT 0.25!
    let eq4 = vec![0.0f32; 4];
    let d4 = truncated_distribution_with_mode(
        &eq4,
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            seed: 1,
        },
        TruncatedDistSortMode::Auto,
    );
    assert_eq!(d4.len(), 2);
    assert_eq!(d4[0].1.to_bits(), 0.5f64.to_bits());
    assert_eq!(d4[1].1.to_bits(), 0.5f64.to_bits());
}

#[test]
fn full_vocab_edge_cases_norm_reuse_and_head_max_0ulp_1646() {
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };

    let mut state: u64 = 0x1646_beef_cafe_0001;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut gauss = vec![0.0f32; Q38_VOCAB];
    for x in &mut gauss {
        let mut acc = -6.0f64;
        for _ in 0..12 {
            let u = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            acc += u;
        }
        *x = (acc * 3.0) as f32;
    }
    assert_dist_and_conf_0ulp(&gauss, cfg, "gaussian_248320");

    // All ties (±0.0)
    let mut ties = vec![0.0f32; Q38_VOCAB];
    for i in (1..Q38_VOCAB).step_by(2) {
        ties[i] = -0.0f32;
    }
    assert_dist_and_conf_0ulp(&ties, cfg, "pm_zero_ties");

    // Tiny spread (1e-8)
    let tiny: Vec<f32> = gauss.iter().map(|&v| v * 1e-8).collect();
    assert_dist_and_conf_0ulp(&tiny, cfg, "tiny_spread_1e8");

    // Non-finite + underflow (cands.len() < Q38_VOCAB -> fallback to full sum_kept)
    let mut nonfin = gauss.clone();
    nonfin[0] = f32::NAN;
    nonfin[5] = f32::NEG_INFINITY;
    nonfin[100] = -1000.0;
    assert_dist_and_conf_0ulp(&nonfin, cfg, "nonfinite_underflow");

    // Empty slice
    let empty_d = truncated_distribution_with_mode(&[], cfg, TruncatedDistSortMode::Auto);
    assert!(empty_d.is_empty());

    // Controls: top_p=0.95 (must NOT reuse sum_all!), top_k=32 p=0.95, greedy
    for (lbl, c) in [
        (
            "ctrl_k0_p95",
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                seed: 1560,
            },
        ),
        (
            "ctrl_k32_p95",
            SamplingConfig {
                temperature: 0.8,
                top_k: 32,
                top_p: 0.95,
                seed: 1560,
            },
        ),
        (
            "ctrl_greedy",
            SamplingConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1560,
            },
        ),
    ] {
        assert_dist_and_conf_0ulp(&gauss, c, lbl);
    }
}
