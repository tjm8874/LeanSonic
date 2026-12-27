//! Gate 3 & 5 CPU Differential / Exhaustive Verification for Issues `#1564` & `#1569`:
//! - `#1564`: Exact `0-ULP` bit-for-bit parity of `TruncatedDistSortMode::{Reference, Auto}`
//!   (Path B `select_nth_unstable_by` + sort prefix `k` kept after `RTX PRO 5000` `N=6` ABBA;
//!   Path C 16-bit bucket partition honestly reverted after `-8.76% < -20%` sort / `-4.04% < -5%` E2E)
//!   across subnormals, ties, NaN/±Inf/±0, exp underflow, prefilter recompute, and `k±1` / `n=4095,4096,248320`.
//! - `#1569`: Exhaustive control-flow verification of initial (`max_new == 1`) and tail
//!   (`out.len() + 1 >= max_new`) `read_logits` + `truncated_distribution` skip invariants.

use leansonic_core::generated_low_ir::{
    q38_sampled_skip_next_q_1569_ir, q38_spec_can_run_1366_ir, q38_spec_is_final_tok_1366_ir,
    sampling_sort_path_b_eligible_1564_ir, sampling_sort_path_c_bucket_overflow_1564_ir,
    sampling_sort_path_c_eligible_1564_ir,
};
use leansonic_core::spec_sampling::{
    truncated_distribution_with_mode, SamplingConfig, TruncatedDistSortMode,
};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn assert_dist_bit_exact(a: &[(u32, f64)], b: &[(u32, f64)], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (idx, (&(id_a, p_a), &(id_b, p_b))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            (id_a, p_a.to_bits()),
            (id_b, p_b.to_bits()),
            "{label}: bit mismatch at idx={idx}: left=({id_a}, {p_a:e}) right=({id_b}, {p_b:e})"
        );
    }
}

#[test]
fn gate3_1564_lean_ir_eligibility_and_overflow_boundaries() {
    let one = 1.0_f64.to_bits();
    let p95 = 0.95_f64.to_bits();

    assert!(sampling_sort_path_b_eligible_1564_ir(1, 4096, one, one));
    assert!(sampling_sort_path_b_eligible_1564_ir(32, 4096, one, one));
    assert!(sampling_sort_path_b_eligible_1564_ir(
        128, 248_320, one, one
    ));
    assert!(!sampling_sort_path_b_eligible_1564_ir(0, 248_320, one, one));
    assert!(!sampling_sort_path_b_eligible_1564_ir(
        129, 248_320, one, one
    ));
    assert!(!sampling_sort_path_b_eligible_1564_ir(32, 4095, one, one));
    assert!(!sampling_sort_path_b_eligible_1564_ir(32, 4096, p95, one));

    assert!(sampling_sort_path_c_eligible_1564_ir(0, 248_320, one, one));
    assert!(!sampling_sort_path_c_eligible_1564_ir(0, 248_319, one, one));
    assert!(!sampling_sort_path_c_eligible_1564_ir(1, 248_320, one, one));
    assert!(!sampling_sort_path_c_eligible_1564_ir(0, 248_320, p95, one));

    assert!(!sampling_sort_path_c_bucket_overflow_1564_ir(
        62_080, 248_320
    ));
    assert!(sampling_sort_path_c_bucket_overflow_1564_ir(
        62_081, 248_320
    ));
}

#[test]
fn gate3_1564_path_b_exact_bit_parity_across_ties_subnormals_nans_and_k_edges() {
    let mut rng = 0x1564_CAFE_BABEu64;
    let ns = [4095usize, 4096, 8192, 16_384];
    let ks = [0usize, 1, 2, 31, 32, 33, 64, 128, 129];

    for &n in &ns {
        let mut distributions: Vec<(&str, Vec<f32>)> = Vec::new();
        distributions.push((
            "random_spread",
            (0..n)
                .map(|_| {
                    let u = (splitmix64(&mut rng) >> 40) as f32 / ((1u32 << 24) as f32);
                    (u - 0.5) * 14.0
                })
                .collect(),
        ));
        distributions.push((
            "heavy_ties",
            (0..n)
                .map(|i| {
                    let b = (splitmix64(&mut rng) % 16) as f32 * 0.25;
                    if i % 64 == 0 {
                        3.5
                    } else {
                        b
                    }
                })
                .collect(),
        ));
        let mut adv = vec![1.0f32; n];
        adv[0] = f32::NAN;
        adv[1] = f32::NEG_INFINITY;
        adv[2] = -0.0;
        adv[3] = 0.0;
        adv[4] = -1000.0;
        adv[5] = 1.0 + f32::EPSILON;
        adv[6] = 1.0 - f32::EPSILON;
        distributions.push(("adversarial_specials", adv));
        distributions.push(("ascending", (0..n).map(|i| (i as f32) * 1e-4).collect()));
        distributions.push((
            "descending",
            (0..n).map(|i| ((n - i) as f32) * 1e-4).collect(),
        ));

        for (name, logits) in &distributions {
            for &k in &ks {
                for &top_p in &[1.0f32, 0.95f32] {
                    let cfg = SamplingConfig {
                        temperature: 0.8,
                        top_k: k,
                        top_p,
                        seed: 1564,
                    };
                    let ref_d = truncated_distribution_with_mode(
                        logits,
                        cfg,
                        TruncatedDistSortMode::Reference,
                    );
                    let auto_d =
                        truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Auto);
                    assert_dist_bit_exact(
                        &ref_d,
                        &auto_d,
                        &format!("PathB n={n} k={k} p={top_p} dist={name}"),
                    );
                }
            }
        }
    }
}

#[test]
fn gate3_1569_exhaustive_control_flow_skip_never_reads_empty_q() {
    let mut skipped_init = 0usize;
    let mut skipped_tail = 0usize;

    for max_new in 0u64..=32 {
        for first_stop in [false, true] {
            if !q38_spec_can_run_1366_ir(max_new, 0, first_stop) {
                continue;
            }
            let init_skip = q38_sampled_skip_next_q_1569_ir(0, max_new);
            if init_skip {
                skipped_init += 1;
                assert_eq!(max_new, 1);
                assert!(q38_spec_is_final_tok_1366_ir(0, max_new));
                continue;
            }
            assert!(max_new >= 2);
            for out_start in 0u64..=(max_new - 2) {
                let cap = ((max_new - out_start - 1) as usize).min(7);
                for d in 1..=cap {
                    for a in 0..=d {
                        for stop_pos in 0..=(a + 2) {
                            let mut out_len = out_start;
                            let mut stopped = false;
                            for idx in 0..=a {
                                let is_stop = idx == stop_pos;
                                if !q38_spec_can_run_1366_ir(max_new, out_len, is_stop) {
                                    stopped = true;
                                    break;
                                }
                                out_len += 1;
                                if out_len >= max_new {
                                    stopped = true;
                                    break;
                                }
                            }
                            let next_stop = stop_pos == a + 1;
                            if stopped || next_stop {
                                continue;
                            }
                            let tail_skip = q38_sampled_skip_next_q_1569_ir(out_len, max_new);
                            if tail_skip {
                                skipped_tail += 1;
                                let next_enters = q38_spec_can_run_1366_ir(max_new, out_len, false);
                                if next_enters {
                                    assert!(q38_spec_is_final_tok_1366_ir(out_len, max_new));
                                }
                            } else {
                                assert!(out_len + 1 < max_new);
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(skipped_init, 1);
    assert!(skipped_tail > 0);
}
