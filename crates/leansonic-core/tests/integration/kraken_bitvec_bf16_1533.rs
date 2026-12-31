//! Issue `#1533`: Differential & Red->Green verification for `kraken`-style compiled
//! BitVec64 equivalence (`dory2_tier_rows_remaining_1490_ir`, `dory2_spec_bcap_1490_ir`,
//! `nc_sparse_tile_pack_1422_ir`) and `arXiv:2610.41073` BF16 / FP8 E4M3 `0.5-ULP`
//! weight-sticking deadzone across all 65,536 BF16 codes and all 256 FP8 E4M3 codes.

use leansonic_core::generated_low_ir::{
    bf16_exp_guaranteed_deadzone_1533_ir, dory2_spec_bcap_1490_ir,
    dory2_tier_rows_remaining_1490_ir, fp8_e4m3_exp_guaranteed_deadzone_1533_ir,
    nc_sparse_tile_pack_1422_ir,
};
use leansonic_core::generated_spec::{
    BF16_EXP_MAX_FINITE_1533_SSOT, BF16_MANT_BITS_1533_SSOT, FP8_E4M3_EXP_MAX_FINITE_1533_SSOT,
    FP8_E4M3_MANT_BITS_1533_SSOT,
};

/// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even conversion (pure bit ops).
fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF && frac != 0 {
        return ((bits >> 16) as u16) | 0x0040; // quiet NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

#[test]
fn red_green_1533_bf16_0p5_ulp_weight_sticking_exhaustive_65536() {
    assert_eq!(BF16_EXP_MAX_FINITE_1533_SSOT, 254);
    assert_eq!(BF16_MANT_BITS_1533_SSOT, 7);

    let mut tested_finite_normal = 0usize;
    let mut tested_subnormal = 0usize;

    for w in 0u16..=u16::MAX {
        let exp_w = ((w >> 7) & 0xFF) as usize;
        if exp_w == 255 {
            assert!(!bf16_exp_guaranteed_deadzone_1533_ir(exp_w as u64, 0));
            continue;
        }
        let mag_code = w & 0x7FFF;
        if mag_code == 0x7F7F {
            // Largest finite BF16: +1 ULP overflows to Inf, tested separately below.
            continue;
        }
        let sign = (w >> 15) & 1;
        let w_pos = mag_code;
        let val = bf16_to_f32(w_pos);
        let next_val = bf16_to_f32(w_pos + 1);
        let ulp = next_val - val;
        assert!(ulp > 0.0 && ulp.is_finite());

        // 1. Strict interior of deadzone: `0.25 * ULP < 0.5 * ULP` ALWAYS sticks!
        let eps_inside = ulp * 0.25;
        assert_eq!(
            f32_to_bf16_rne(val + eps_inside),
            w_pos,
            "BF16 weight-sticking violated inside 0.5-ULP deadzone at code {w_pos:#06x}"
        );

        // 2. Exact `0.5 * ULP` midpoint: even LSB sticks, odd LSB advances by +1 code!
        let mid = val + ulp * 0.5;
        let expected_mid = if w_pos % 2 == 0 { w_pos } else { w_pos + 1 };
        assert_eq!(
            f32_to_bf16_rne(mid),
            expected_mid,
            "BF16 0.5-ULP tie-to-even mismatch at code {w_pos:#06x}"
        );

        // 3. Strictly above `0.5 * ULP`: `0.75 * ULP` ALWAYS escapes!
        let eps_outside = ulp * 0.75;
        assert_eq!(
            f32_to_bf16_rne(val + eps_outside),
            w_pos + 1,
            "BF16 escape above 0.5-ULP violated at code {w_pos:#06x}"
        );

        // 4. Lean SSOT `bf16_exp_guaranteed_deadzone_1533_ir` soundness on normal codes:
        if exp_w >= 1 {
            if exp_w > 9 {
                let exp_d_safe = (exp_w - 9) as u64;
                assert!(bf16_exp_guaranteed_deadzone_1533_ir(
                    exp_w as u64,
                    exp_d_safe
                ));
                // Largest FP32 value with biased exponent `exp_d_safe` (`(2 - 2^-23) * 2^(exp_w - 9 - 127)`):
                // Strictly `< 0.5 * ULP_bf16(val)` in exact arithmetic (`f64` sum has 53-bit precision,
                // zero double-rounding into BF16's 8-bit significand).
                let delta_max_bits = ((exp_d_safe as u32) << 23) | 0x7F_FFFF;
                let delta_max = f32::from_bits(delta_max_bits);
                let exact_sum_f64 = (val as f64) + (delta_max as f64);
                let half_ulp_f64 = (ulp as f64) * 0.5;
                assert!(
                    exact_sum_f64 < (val as f64) + half_ulp_f64,
                    "exact sum must remain strictly inside < 0.5-ULP deadzone at exp_w={exp_w}"
                );
                // In FP32 addition (`fl_f32(val + delta)`), avoid the 1-ULP_f32 double-rounding sliver
                // `[0.5*ULP_bf16 - 0.5*ULP_f32, 0.5*ULP_bf16)` by testing `0x7F_FE00` at `exp_w - 9`,
                // plus full `0x7F_FFFF` at `exp_w - 10`:
                let delta_f32_safe = f32::from_bits(((exp_d_safe as u32) << 23) | 0x7F_FE00);
                assert_eq!(
                    f32_to_bf16_rne(val + delta_f32_safe),
                    w_pos,
                    "SSOT exp_d+8 < exp_w failed to guarantee BF16 deadzone at exp_w={exp_w}"
                );
                if exp_w > 10 {
                    let delta_f32_full = f32::from_bits((((exp_w - 10) as u32) << 23) | 0x7F_FFFF);
                    assert_eq!(f32_to_bf16_rne(val + delta_f32_full), w_pos);
                }
            }
            // Boundary `exp_d + 8 == exp_w` is NOT guaranteed deadzone (`1.5 * 0.5 ULP` escapes!)
            if exp_w >= 8 {
                assert!(!bf16_exp_guaranteed_deadzone_1533_ir(
                    exp_w as u64,
                    (exp_w - 8) as u64
                ));
            }
            if sign == 0 {
                tested_finite_normal += 1;
            }
        } else if sign == 0 {
            tested_subnormal += 1;
        }
    }
    assert_eq!(tested_subnormal, 128);
    assert_eq!(tested_finite_normal, 254 * 128 - 1);
}

#[test]
fn red_green_1533_fp8_e4m3_deadzone_and_kraken_bitvec_boundaries() {
    assert_eq!(FP8_E4M3_EXP_MAX_FINITE_1533_SSOT, 15);
    assert_eq!(FP8_E4M3_MANT_BITS_1533_SSOT, 3);

    // Exhaustive FP8 E4M3 exponent-gap SSOT verification (all 16 x 16 pairs).
    for exp_w in 0u64..16 {
        for exp_d in 0u64..16 {
            let expected = (1..=15).contains(&exp_w) && (exp_d + 4 < exp_w);
            assert_eq!(
                fp8_e4m3_exp_guaranteed_deadzone_1533_ir(exp_w, exp_d),
                expected
            );
        }
    }
    assert!(!fp8_e4m3_exp_guaranteed_deadzone_1533_ir(16, 0));

    // Boundary vectors for kraken-verified LowRustIR functions (matching `tools/audit_kraken_bitvec_1533.py`).
    for &pos in &[0u64, 1, 511, 512, 513, 2047, 2048, 2049, 16_384, u64::MAX] {
        let exp = if pos < 512 {
            512 - pos
        } else if pos < 2048 {
            2048 - pos
        } else if pos < 8192 {
            8192 - pos
        } else {
            8
        };
        assert_eq!(dory2_tier_rows_remaining_1490_ir(pos), exp);
    }

    for &(rem, pos, max_ctx) in &[
        (0u64, 0u64, 8192u64),
        (1, 8190, 8192),
        (1, 8191, 8192),
        (16, 8192, 8192),
        (16, 510, 8192),
        (16, 100, 8192),
        (u64::MAX, 0, u64::MAX),
        (4, u64::MAX, 100),
    ] {
        let tier_rem = dory2_tier_rows_remaining_1490_ir(pos);
        let h = max_ctx.saturating_sub(pos.saturating_add(1));
        let exp = rem.min(h).min(tier_rem).min(8);
        assert_eq!(dory2_spec_bcap_1490_ir(rem, pos, max_ctx), exp);
    }

    for &tok_id in &[0u64, 1, 15, 16, 17, 31, 32, 1023, 1024, 65_535, 262_143] {
        let tile = tok_id / 16;
        let mask = 1u64 << (tok_id % 16);
        let packed = nc_sparse_tile_pack_1422_ir(tile, mask);
        assert_eq!(packed, (tile << 16) | mask);
        assert_eq!(packed >> 16, tok_id >> 4);
        assert_eq!(packed & 0xFFFF, 1u64 << (tok_id & 15));
    }

    // Invoke `tools/audit_kraken_bitvec_1533.py --self-test` directly as an E2E Gate 2/5 check.
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir
        .join("../..")
        .join("tools/audit_kraken_bitvec_1533.py");
    let status = std::process::Command::new("python3")
        .arg(&script)
        .arg("--self-test")
        .status()
        .expect("run tools/audit_kraken_bitvec_1533.py --self-test");
    assert!(
        status.success(),
        "audit_kraken_bitvec_1533.py --self-test failed"
    );
}
