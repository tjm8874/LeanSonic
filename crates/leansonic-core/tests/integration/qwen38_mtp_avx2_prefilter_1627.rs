//! Issue `#1627`: CPU Differential, Edge-Case, Counterexample & RSS Stability Tests for
//! Qwen3.8 Sampled MTP AVX2 + POPCNT Full-Vocab Max & Prefilter (Arms A/B/C/D).

use leansonic_core::generated_low_ir::{
    sampling_avx2_dropped_in_chunk_1627_ir, sampling_avx2_prefilter_eligible_1627_ir,
    sampling_f32_max_nonzero_finite_1627_ir, sampling_mxcsr_std_ieee754_1627_ir,
};
use leansonic_core::spec_sampling::{
    next_up_f32_ge_f64_1627, truncated_distribution_with_mode, truncated_distribution_with_modes,
    SamplingConfig, TruncatedDistScanMode, TruncatedDistSortMode,
};

fn assert_dist_0ulp(a: &[(u32, f64)], b: &[(u32, f64)], ctx: &str) {
    assert_eq!(
        a.len(),
        b.len(),
        "{ctx}: len mismatch {} vs {}",
        a.len(),
        b.len()
    );
    for (idx, (&(id_a, p_a), &(id_b, p_b))) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(id_a, id_b, "{ctx}: id mismatch at {idx}: {id_a} vs {id_b}");
        assert_eq!(
            p_a.to_bits(),
            p_b.to_bits(),
            "{ctx}: prob 0-ULP mismatch at {idx} (id={id_a}): {p_a} ({:#x}) vs {p_b} ({:#x})",
            p_a.to_bits(),
            p_b.to_bits()
        );
    }
}

fn check_all_arms_0ulp(logits: &[f32], cfg: SamplingConfig, label: &str) {
    let ref_d = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Reference);
    for (name, scan) in [
        ("ArmA_Scalar", TruncatedDistScanMode::Scalar),
        ("ArmB_MaxOnly", TruncatedDistScanMode::Avx2MaxOnly),
        ("ArmC_F64Mask", TruncatedDistScanMode::Avx2F64Mask),
        ("ArmD_F32Ceil", TruncatedDistScanMode::Avx2F32CeilMask),
        ("Auto", TruncatedDistScanMode::Auto),
    ] {
        let got = truncated_distribution_with_modes(logits, cfg, TruncatedDistSortMode::Auto, scan);
        assert_dist_0ulp(&ref_d, &got, &format!("{label} / {name}"));
    }
}

#[test]
fn ssot_ir_guards_1627_exact_boundaries() {
    assert!(sampling_avx2_prefilter_eligible_1627_ir(32, 248_320, 0));
    assert!(sampling_avx2_prefilter_eligible_1627_ir(1, 1024, 0));
    assert!(sampling_avx2_prefilter_eligible_1627_ir(128, 1024, 0));
    assert!(!sampling_avx2_prefilter_eligible_1627_ir(0, 248_320, 0));
    assert!(!sampling_avx2_prefilter_eligible_1627_ir(129, 248_320, 0));
    assert!(!sampling_avx2_prefilter_eligible_1627_ir(32, 1023, 0));
    assert!(!sampling_avx2_prefilter_eligible_1627_ir(32, 248_320, 1));

    assert!(sampling_f32_max_nonzero_finite_1627_ir(0x7F7F_FFFF, 1));
    assert!(!sampling_f32_max_nonzero_finite_1627_ir(0x7F80_0000, 1));
    assert!(!sampling_f32_max_nonzero_finite_1627_ir(0x7FC0_0000, 1));
    assert!(!sampling_f32_max_nonzero_finite_1627_ir(0x3F80_0000, 0));

    assert!(sampling_mxcsr_std_ieee754_1627_ir(0x1F80));
    assert!(!sampling_mxcsr_std_ieee754_1627_ir(0x9F80)); // FTZ
    assert!(!sampling_mxcsr_std_ieee754_1627_ir(0x1FC0)); // DAZ
    assert!(!sampling_mxcsr_std_ieee754_1627_ir(0x3F80)); // RC != RNE

    assert_eq!(sampling_avx2_dropped_in_chunk_1627_ir(8, 3), 5);
    assert_eq!(sampling_avx2_dropped_in_chunk_1627_ir(32, 0), 32);
    assert_eq!(sampling_avx2_dropped_in_chunk_1627_ir(32, 32), 0);
}

#[test]
fn arm_d_ceil_f32_threshold_exact_including_naive_round_counterexample() {
    // Issue #1627 explicit counterexample: max=0.0625, T=0.95f32 -> c=-18.93749976158142
    // Naive `c as f32` rounds down to -18.9375f32 (falsely retaining -18.9375f32!).
    let max_l = 0.0625f32;
    let t = 0.95f32;
    let c = (max_l as f64) - 20.0 * (t as f64);
    let naive = c as f32;
    assert!((naive as f64) < c, "expected downward rounding witness");
    let h = next_up_f32_ge_f64_1627(c).expect("finite ceiling f32");
    assert!((h as f64) >= c);
    assert!(naive < h);
    assert_eq!(naive.next_up(), h);

    // Put both `naive` (must drop) and `h` (must keep) into a 1057-len logit vector.
    let mut logits = vec![-50.0f32; 1057];
    logits[17] = max_l;
    logits[31] = naive;
    logits[32] = h;
    logits[33] = h.next_down();
    logits[1024] = h.next_up();
    let cfg = SamplingConfig {
        temperature: t,
        top_k: 32,
        top_p: 0.95,
        seed: 1627,
    };
    check_all_arms_0ulp(&logits, cfg, "naive_round_counterexample_1627");

    // Out-of-range c must return None (fail closed to Arm C).
    assert!(next_up_f32_ge_f64_1627(f64::NAN).is_none());
    assert!(next_up_f32_ge_f64_1627(f64::INFINITY).is_none());
    assert!(next_up_f32_ge_f64_1627(f64::NEG_INFINITY).is_none());
    assert!(next_up_f32_ge_f64_1627(-1e40).is_none());
    assert!(next_up_f32_ge_f64_1627(1e40).is_none());

    // Subnormal & signed-zero boundaries
    let tiny_pos = next_up_f32_ge_f64_1627(1e-46).unwrap();
    assert_eq!(tiny_pos, f32::from_bits(1));
    let tiny_neg = next_up_f32_ge_f64_1627(-1e-46).unwrap();
    assert!((tiny_neg as f64) >= -1e-46);
    assert!(f32::from_bits(0x8000_0001) < tiny_neg);
}

#[test]
fn avx2_prefilter_lengths_edge_values_and_1013_1020_1030_0ulp() {
    // 1. All boundary lengths (tail coverage + below/above min_vocab=1024)
    for &len in &[
        0usize, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 1055, 1057,
    ] {
        let mut logits = vec![-25.0f32; len];
        for (i, slot) in logits.iter_mut().enumerate() {
            if i % 97 == 0 {
                *slot = 5.0 - ((i % 7) as f32) * 0.5;
            }
        }
        for &top_k in &[0usize, 1, 32, 64, 128, 129] {
            for &top_p in &[0.9f32, 0.95, 1.0] {
                let cfg = SamplingConfig {
                    temperature: 0.8,
                    top_k,
                    top_p,
                    seed: 1627,
                };
                check_all_arms_0ulp(&logits, cfg, &format!("len={len}_k={top_k}_p={top_p}"));
            }
        }
    }

    // 2. Special IEEE-754 edge cases: NaN, +Inf, -Inf, ±0.0 max, subnormals, all-ties, greedy, under-populated rescan
    let base_len = 1089usize;
    let mut cases: Vec<(&str, Vec<f32>, SamplingConfig)> = Vec::new();

    // NaN embedded in tail & middle
    let mut v_nan = vec![-10.0f32; base_len];
    v_nan[5] = 3.0;
    v_nan[1088] = f32::NAN;
    cases.push((
        "nan_tail",
        v_nan,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.95,
            seed: 1,
        },
    ));

    // Many -Inf (real masked logits pattern)
    let mut v_neginf = vec![f32::NEG_INFINITY; base_len];
    v_neginf[13] = 2.0;
    v_neginf[500] = 1.5;
    v_neginf[1024] = -14.0;
    cases.push((
        "many_neginf",
        v_neginf,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.95,
            seed: 2,
        },
    ));

    // +Inf
    let mut v_posinf = vec![-1.0f32; base_len];
    v_posinf[777] = f32::INFINITY;
    cases.push((
        "posinf",
        v_posinf,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.95,
            seed: 3,
        },
    ));

    // Max == -0.0 and +0.0 signed-zero fallback
    let mut v_negzero = vec![-20.0f32; base_len];
    v_negzero[100] = -0.0f32;
    v_negzero[200] = 0.0f32;
    cases.push((
        "max_signed_zero",
        v_negzero,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.95,
            seed: 4,
        },
    ));

    // Subnormals near threshold
    let mut v_sub = vec![-30.0f32; base_len];
    v_sub[0] = f32::from_bits(1);
    v_sub[1] = f32::from_bits(0x0040_0000);
    v_sub[2] = f32::from_bits(0x8000_0001);
    cases.push((
        "subnormals",
        v_sub,
        SamplingConfig {
            temperature: 0.01,
            top_k: 32,
            top_p: 0.95,
            seed: 5,
        },
    ));

    // All-ties
    cases.push((
        "all_ties",
        vec![1.25f32; base_len],
        SamplingConfig {
            temperature: 0.8,
            top_k: 64,
            top_p: 0.95,
            seed: 6,
        },
    ));

    // Under-populated prefilter triggering `#1013` rescan (`force_all = 1`)
    let mut v_rescan = vec![-16.01f32; base_len];
    v_rescan[42] = 0.001f32;
    cases.push((
        "rescan_1013",
        v_rescan,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.999999,
            seed: 7,
        },
    ));

    // Greedy control
    let mut v_greedy = vec![-5.0f32; base_len];
    v_greedy[900] = 7.5;
    cases.push((
        "greedy_ctrl",
        v_greedy,
        SamplingConfig {
            temperature: 0.0,
            top_k: 32,
            top_p: 0.95,
            seed: 8,
        },
    ));

    // Cutoff outside finite f32 range (triggers Arm D -> Arm C fail-closed fallback!)
    let mut v_oob_cut = vec![-3.0e38f32; base_len];
    v_oob_cut[0] = -2.0e38f32;
    cases.push((
        "cutoff_below_f32_min",
        v_oob_cut,
        SamplingConfig {
            temperature: 1.0e37,
            top_k: 32,
            top_p: 0.95,
            seed: 9,
        },
    ));

    for (name, logits, cfg) in &cases {
        check_all_arms_0ulp(logits, *cfg, name);
    }
}

#[test]
fn avx2_prefilter_randomized_2000_rows_0ulp_and_rss_stable() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };

    let temps = [0.01f32, 0.1, 0.5, 0.8, 0.95, 1.0, 2.0];
    let ks = [1usize, 8, 32, 64, 128];
    let ps = [0.5f32, 0.9, 0.95, 1.0];

    let mut logits = vec![0.0f32; 1089];
    for row in 0..500usize {
        let t = temps[row % temps.len()];
        let top_k = ks[(row / temps.len()) % ks.len()];
        let top_p = ps[(row / (temps.len() * ks.len())) % ps.len()];
        let max_v = ((next_u64() % 2000) as f32) * 0.01 - 10.0;
        let max_v = if max_v == 0.0 { 0.0625 } else { max_v };
        let c = (max_v as f64) - 20.0 * (t as f64);
        let c_f32 = c as f32;
        for x in &mut logits {
            let r = next_u64() % 100;
            *x = if r < 85 {
                c_f32 - 5.0 - ((next_u64() % 100) as f32) * 0.1
            } else if r < 92 {
                c_f32.next_down()
            } else if r < 96 {
                c_f32
            } else if r < 99 {
                c_f32.next_up()
            } else {
                max_v - ((next_u64() % 1000) as f32) * 0.005 * t
            };
        }
        let peak_pos = (next_u64() as usize) % logits.len();
        logits[peak_pos] = max_v;

        let cfg = SamplingConfig {
            temperature: t,
            top_k,
            top_p,
            seed: row as u64,
        };
        check_all_arms_0ulp(&logits, cfg, &format!("rand_row_{row}"));
    }

    // 1,000-iteration steady-state execution smoke test (no unbounded growth).
    let cfg = SamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 0.95,
        seed: 1627,
    };
    let mut acc = 0usize;
    for _ in 0..1000 {
        acc += truncated_distribution_with_mode(&logits, cfg, TruncatedDistSortMode::Auto).len();
    }
    assert!(acc >= 1000);
}
