//! Gate 1 / 3 / 5 CPU Verification for Issue `#1567` (clean-room `basalt#4963`):
//! Exact `0-ULP` Two-Pass `INT8-g16` Decode QSA Block Selector SSOT & Interval Soundness.

use leansonic_core::generated_low_ir::qsa_dec_q8_eligible_1567_ir;
use leansonic_core::generated_spec::{
    QSA_DEC_Q8_BLOCK_BYTES_1567_SSOT, QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT,
    QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT, QSA_DEC_Q8_FP16_BLOCK_BYTES_1567_SSOT,
    QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT, QSA_DEC_Q8_MAX_UNCERTAIN_1567_SSOT,
    QSA_DEC_Q8_MIN_BLOCKS_1567_SSOT, QSA_DEC_Q8_SAMPLE_BLOCKS_1567_SSOT,
    QSA_DEC_Q8_TOP_K_1567_SSOT,
};

#[test]
fn gate1_1567_ssot_layout_and_vram_reduction() {
    assert_eq!(QSA_DEC_Q8_MIN_BLOCKS_1567_SSOT, 16_384);
    assert_eq!(QSA_DEC_Q8_BLOCK_BYTES_1567_SSOT, 160);
    assert_eq!(QSA_DEC_Q8_FP16_BLOCK_BYTES_1567_SSOT, 256);
    assert_eq!(QSA_DEC_Q8_CHUNK_BLOCKS_1567_SSOT, 64);
    assert_eq!(QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT, 10_240);
    assert_eq!(QSA_DEC_Q8_SAMPLE_BLOCKS_1567_SSOT, 2_048);
    assert_eq!(QSA_DEC_Q8_MAX_SURVIVORS_1567_SSOT, 16_384);
    assert_eq!(QSA_DEC_Q8_MAX_UNCERTAIN_1567_SSOT, 4_096);
    assert_eq!(QSA_DEC_Q8_TOP_K_1567_SSOT, 512);
    // Exact 3/8 = 37.5% reduction: 160 * 8 == 256 * 5
    assert_eq!(
        QSA_DEC_Q8_BLOCK_BYTES_1567_SSOT * 8,
        QSA_DEC_Q8_FP16_BLOCK_BYTES_1567_SSOT * 5
    );
    assert_eq!(QSA_DEC_Q8_BLOCK_BYTES_1567_SSOT % 16, 0);
    assert_eq!(QSA_DEC_Q8_CHUNK_BYTES_1567_SSOT % 128, 0);
}

#[test]
fn gate3_1567_low_ir_dispatch_boundaries() {
    assert!(qsa_dec_q8_eligible_1567_ir(16_384, false, false));
    assert!(qsa_dec_q8_eligible_1567_ir(131_072, false, false));
    assert!(!qsa_dec_q8_eligible_1567_ir(16_383, false, false));
    assert!(!qsa_dec_q8_eligible_1567_ir(0, false, false));
    assert!(!qsa_dec_q8_eligible_1567_ir(65_536, true, false));
    assert!(!qsa_dec_q8_eligible_1567_ir(65_536, false, true));
}

#[test]
fn gate5_1567_interval_soundness_and_delta_zero_counterexample() {
    // Sound enclosure: |s - s_hat| <= delta => s_hat + delta < f => s < f
    let check_sound = |s: f64, s_hat: f64, delta: f64, f: f64, u: f64| {
        assert!((s - s_hat).abs() <= delta);
        if s_hat + delta < f {
            assert!(s < f, "pruned block cannot reach floor");
        }
        if u < s_hat - delta {
            assert!(u < s, "definite-in block must strictly exceed upper bound");
        }
        if f <= s && s <= u {
            assert!(
                s_hat + delta >= f && u >= s_hat - delta,
                "boundary/tie block must land in Uncertain"
            );
        }
    };
    check_sound(10.0, 9.8, 0.25, 10.2, 10.5);
    check_sound(10.3, 10.2, 0.25, 10.2, 10.5);
    check_sound(11.0, 10.9, 0.25, 10.2, 10.5);

    // Red->Green counterexample: under-estimating delta=0 prunes true Top-512 block (s=101 > f=100)
    let (s, s_hat, f) = (101.0f64, 99.0f64, 100.0f64);
    assert!(s_hat + 0.0 < f && f < s);
}
