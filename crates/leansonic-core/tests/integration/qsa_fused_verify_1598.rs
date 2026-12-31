//! Gate 5 CPU Red→Green & Lean 4 SSOT Differential Tests for `#1598`:
//! Zero-Scratch Single-CTA 2-Warp Tensor-Core Fused Multi-Span INT8 QSA Verify.

use leansonic_core::generated_low_ir::q4_ms_qsa_fused_eligible_1598_ir;
use leansonic_core::generated_spec::{
    Q4_PF_MOE_DOWN_ARGS_1598_SSOT, Q4_QSA_FUSED_CTAS_PER_SM_1598_SSOT,
    Q4_QSA_FUSED_I8_SMEM_BYTES_1598_SSOT, Q4_QSA_FUSED_MAX_ROWS_1598_SSOT,
    Q4_QSA_FUSED_MIN_WAVES_1598_SSOT,
};

#[test]
fn qsa_fused_1598_low_concurrency_never_activates_and_boundary_exact() {
    assert_eq!(Q4_QSA_FUSED_MIN_WAVES_1598_SSOT, 4);
    assert_eq!(Q4_QSA_FUSED_MAX_ROWS_1598_SSOT, 512);
    assert_eq!(Q4_QSA_FUSED_CTAS_PER_SM_1598_SSOT, 6);
    assert_eq!(Q4_PF_MOE_DOWN_ARGS_1598_SSOT, 14);
    const {
        assert!(Q4_QSA_FUSED_I8_SMEM_BYTES_1598_SSOT <= 31_744);
        assert!(
            Q4_QSA_FUSED_CTAS_PER_SM_1598_SSOT * Q4_QSA_FUSED_I8_SMEM_BYTES_1598_SSOT <= 65_536
        );
    }

    // Low- and medium-concurrency C=1..16 (n_rows * 2 < 4 * sm_count) MUST NEVER activate fused path!
    for sm_count in [70u64, 82, 110] {
        for c in 1u64..=16 {
            for m in [1u64, 8] {
                let n_rows = c * m;
                if n_rows < 2 * sm_count {
                    assert!(
                        !q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, sm_count, 1, false),
                        "low/mid-conc INT8 must stay on Split-K (C={c} M={m} sm={sm_count})"
                    );
                }
            }
        }
    }

    // High concurrency C=32, M=8 (n_rows=256 -> 512 CTAs >= 4*110=440) on INT8 (kv_mode=1):
    for n_rows in [224u64, 256] {
        assert!(q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, 110, 1, false));
        assert!(q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, 82, 1, false));
        // Reject FP16 (kv_mode=0), NVFP4 (kv_mode=2), and rotated KV (has_rot=true) fail-closed!
        assert!(!q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, 110, 0, false));
        assert!(!q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, 110, 2, false));
        assert!(!q4_ms_qsa_fused_eligible_1598_ir(n_rows, 2, 110, 1, true));
    }

    // Reject zero/overflow rows & zero SM count
    assert!(!q4_ms_qsa_fused_eligible_1598_ir(0, 2, 110, 1, false));
    assert!(!q4_ms_qsa_fused_eligible_1598_ir(513, 2, 110, 1, false));
    assert!(!q4_ms_qsa_fused_eligible_1598_ir(256, 2, 0, 1, false));
}

#[test]
fn qsa_fused_1598_xor_swizzle64_and_s8_fp16_bias_exact() {
    // 1. Verify w ^ (ki & 7) is a strict involution/bijection on 0..63 (256 B INT8 K/V row)
    //    and maps all 8 rows g=0..7 at fixed word_sub to 8 distinct banks (0 bank conflicts).
    for ki in 0usize..16 {
        let sw = ki & 7;
        let mut seen = [false; 64];
        for w in 0usize..64 {
            let dst = w ^ sw;
            assert!(dst < 64 && !seen[dst]);
            seen[dst] = true;
            assert_eq!(dst ^ sw, w);
        }
    }
    for ks in 0usize..16 {
        for word_sub in 0usize..2 {
            let mut banks = [false; 32];
            for g in 0usize..8 {
                let b = ((ks * 4 + word_sub) ^ (g & 7)) % 32;
                assert!(!banks[b], "bank conflict at ks={ks} sub={word_sub} g={g}");
                banks[b] = true;
            }
        }
    }

    // 2. Verify exact IEEE-754 FP16 biased conversion 0x6400 | (b ^ 0x80) - 0x6480 for ALL 256 i8!
    for raw in 0u16..=255u16 {
        let s8 = (raw as u8) as i8;
        let u = raw ^ 0x0080u16;
        let fp16_bits = 0x6400u16 | u;
        // Exponent 25 (bias 15 -> 2^10 = 1024), 10-bit mantissa = u -> exact float 1024.0 + u
        let exp = ((fp16_bits >> 10) & 0x1F) as i32;
        let mant = (fp16_bits & 0x03FF) as i32;
        assert_eq!(exp, 25);
        assert_eq!(mant, u as i32);
        let val = (1024 + mant) - 1152;
        assert_eq!(val, s8 as i32, "exact s8->fp16 bias failed for raw={raw}");
    }
}
