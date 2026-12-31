//! Issue `#1637`: CPU Differential & Edge-Case Tests for Qwen3.8 Full-Vocab (`248,320`)
//! Top-32-Bit 8-Bit LSD Radix Sort + Local Repair (`0-ULP` parity against `Reference`).

use leansonic_core::generated_low_ir::{
    sampling_radix_buckets_1637_ir, sampling_radix_byte_bits_1637_ir,
    sampling_radix_byte_mask_1637_ir, sampling_radix_full_vocab_eligible_1637_ir,
    sampling_radix_lsb_concentrated_1637_ir, sampling_radix_odd_passes_1637_ir,
    sampling_radix_passes_1637_ir, sampling_radix_skip_digit_1637_ir,
    sampling_radix_top32_shift_1637_ir,
};
use leansonic_core::qwen38_gpu::Q38_VOCAB;
use leansonic_core::spec_sampling::{
    sample_from_sparse, truncated_distribution_with_mode, SamplingConfig, TruncatedDistSortMode,
};

fn assert_dist_0ulp(logits: &[f32], cfg: SamplingConfig, label: &str) {
    let ref_d = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Reference);
    let auto_d = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Auto);
    assert_eq!(ref_d.len(), auto_d.len(), "{label}: length mismatch");
    for (idx, (&(id_r, p_r), &(id_a, p_a))) in ref_d.iter().zip(auto_d.iter()).enumerate() {
        assert_eq!(id_r, id_a, "{label}: token ID mismatch at rank {idx}");
        assert_eq!(
            p_r.to_bits(),
            p_a.to_bits(),
            "{label}: f64 probability bits mismatch at rank {idx}"
        );
    }
    // Check CDF boundary draws across representative quantiles
    if !ref_d.is_empty() {
        let mut cdf = 0.0f64;
        let mut probes = vec![1e-12, 0.25, 0.5, 0.75, 0.999999999];
        for &(_, p) in ref_d.iter().take(8) {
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
                "{label}: CDF draw prob bits mismatch at u={u:e}"
            );
        }
    }
}

#[test]
fn ssot_ir_constants_and_guards_1637() {
    assert_eq!(Q38_VOCAB, 248_320);
    assert_eq!(sampling_radix_buckets_1637_ir(), 256);
    assert_eq!(sampling_radix_passes_1637_ir(), 4);
    assert_eq!(sampling_radix_byte_bits_1637_ir(), 8);
    assert_eq!(sampling_radix_byte_mask_1637_ir(), 0xFF);
    assert_eq!(sampling_radix_top32_shift_1637_ir(), 32);

    let one_bits = 1.0_f64.to_bits();
    assert!(sampling_radix_full_vocab_eligible_1637_ir(
        0, one_bits, one_bits, 248_320, 248_320
    ));
    assert!(!sampling_radix_full_vocab_eligible_1637_ir(
        1, one_bits, one_bits, 248_320, 248_320
    ));
    assert!(!sampling_radix_full_vocab_eligible_1637_ir(
        0,
        0.95_f64.to_bits(),
        one_bits,
        248_320,
        248_320
    ));
    assert!(!sampling_radix_full_vocab_eligible_1637_ir(
        0, one_bits, one_bits, 248_320, 248_319
    ));
    assert!(sampling_radix_lsb_concentrated_1637_ir(124_160, 248_320));
    assert!(!sampling_radix_lsb_concentrated_1637_ir(124_159, 248_320));
    assert!(sampling_radix_skip_digit_1637_ir(248_320, 248_320));
    assert!(!sampling_radix_skip_digit_1637_ir(248_319, 248_320));
    assert!(sampling_radix_odd_passes_1637_ir(1));
    assert!(!sampling_radix_odd_passes_1637_ir(2));
    assert!(sampling_radix_odd_passes_1637_ir(3));
    assert!(!sampling_radix_odd_passes_1637_ir(4));
}

#[test]
fn full_vocab_edge_cases_and_repair_0ulp_1637() {
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };

    // 1. Realistic pseudo-Gaussian logits across 248,320 vocab (triggers radix + local repair)
    let mut state: u64 = 0x1637_cafe_babe_0001;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut gauss = vec![0.0f32; Q38_VOCAB];
    for x in &mut gauss {
        // Approximate N(0, 3) via Irwin-Hall sum of 12 uniforms - 6
        let mut acc = -6.0f64;
        for _ in 0..12 {
            let u = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            acc += u;
        }
        *x = (acc * 3.0) as f32;
    }
    assert_dist_0ulp(&gauss, cfg, "gaussian_248320");

    // 2. Deliberate same-top-32-bit lower-bit inversions + exact ties across large clusters
    //    (forces local repair pass across multiple adjacent equal-key runs).
    let mut inv_row = gauss.clone();
    for base in (0..4096).step_by(8) {
        let v = -1.25f32 - (base as f32) * 1e-4;
        // Ascending f32 values with identical top-32-bit exp(v - max) keys so ID order is reversed vs weight order!
        inv_row[base] = v;
        inv_row[base + 1] = v; // exact tie
        inv_row[base + 2] = v.next_up();
        inv_row[base + 3] = v.next_up().next_up();
        inv_row[base + 4] = v.next_up(); // tie with base+2
        inv_row[base + 5] = v.next_up().next_up().next_up();
    }
    assert_dist_0ulp(&inv_row, cfg, "same_top32_lower_bit_inversion_and_ties");

    // 3. All equal (±0.0 mix) -> concentrated LSB fallback
    let mut pm_zero = vec![0.0f32; Q38_VOCAB];
    for i in (1..Q38_VOCAB).step_by(2) {
        pm_zero[i] = -0.0f32;
    }
    assert_dist_0ulp(&pm_zero, cfg, "pm_zero_ties");

    // 4. Tiny logit spread (1e-8 scale) -> single-bucket upper digits & concentrated fallback
    let tiny: Vec<f32> = gauss.iter().map(|&v| v * 1e-8).collect();
    assert_dist_0ulp(&tiny, cfg, "tiny_spread_1e8");

    // 5. Underflow + non-finite + ID gaps (missing IDs via -Inf / NaN / deep negative)
    let mut edge = gauss.clone();
    edge[0] = f32::NAN;
    edge[17] = f32::NEG_INFINITY;
    edge[1000] = -1000.0; // exp(-1000) underflows to 0.0
    assert_dist_0ulp(&edge, cfg, "nan_neginf_underflow_id_gaps");

    // 6. Control configs on same full vocab (`top_k=32/64 p=0.95`, `top_k=0 p=0.95`, greedy)
    for (label, c) in [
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
            "ctrl_k0_p95",
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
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
        assert_dist_0ulp(&gauss, c, label);
    }
}
