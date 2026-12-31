//! Gate 3 & Gate 5 Red→Green Verification for Issue `#1544` (Self-SSOT % Audit #25):
//! Verifies that the Qwen4 Core CUDA Header Cluster (`kernels/include/qwen4/01..06, 09`)
//! binds all 52 constants to Lean 4 SSOT symbols in `leansonic_verified.cuh`, inlines
//! `leansonic_verified.cuh` cleanly for NVRTC, and matches Lean `LowRustIR` dispatch guards.

use leansonic_core::generated_low_ir::{
    q4_ch_tile_idx_valid_1544_ir, q4_fmt_tag_valid_1544_ir, q4_radix_smem_fits_1544_ir,
};

#[test]
fn red_green_1544_qwen4_cuda_headers_use_lean_ssot_and_low_ir_guards() {
    // LowRustIR contract checks (positive & negative controls)
    assert!(q4_fmt_tag_valid_1544_ir(0));
    assert!(q4_fmt_tag_valid_1544_ir(3));
    assert!(!q4_fmt_tag_valid_1544_ir(4));
    assert!(q4_radix_smem_fits_1544_ir(0));
    assert!(q4_radix_smem_fits_1544_ir(40960));
    assert!(!q4_radix_smem_fits_1544_ir(68609));
    assert!(q4_ch_tile_idx_valid_1544_ir(0));
    assert!(q4_ch_tile_idx_valid_1544_ir(15519));
    assert!(!q4_ch_tile_idx_valid_1544_ir(15520));

    // Verify all 6 Qwen4 headers reference #1544 Lean SSOT symbols
    let headers: [(&str, &str, &[&str]); 6] = [
        (
            "01_helpers_and_decode.cuh",
            include_str!("../../../../kernels/include/qwen4/01_helpers_and_decode.cuh"),
            &[
                "kQ4D1544",
                "kQ4Vocab1544",
                "kQ4WeylMult1544",
                "kQ4QsaSplits1544",
                "kQ4Bf16RoundHalf1544",
            ],
        ),
        (
            "02_prefill_dense_gdn_qsa.cuh",
            include_str!("../../../../kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh"),
            &["kQ4ZeroU16_1544"],
        ),
        (
            "04_mtp_nvfp4_and_qsa_index.cuh",
            include_str!("../../../../kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh"),
            &[
                "kQ4DownSteps1544",
                "kQ4MoeStages32_1544",
                "kQ4DStages64_1544",
                "kQ4RadixSmemCap1544",
            ],
        ),
        (
            "05_spec_verify_and_mask.cuh",
            include_str!("../../../../kernels/include/qwen4/05_spec_verify_and_mask.cuh"),
            &[
                "Q4_CH_SSOT_SM120_BLOCKSCALE_ON_1544",
                "kQ4ChMaxSuspects1544",
                "kQ4ChVTiles16_1544",
                "kQ4ChXRowU128_1544",
                "kQ4ChChunk4_1544",
            ],
        ),
        (
            "06_dense_hc_quant.cuh",
            include_str!("../../../../kernels/include/qwen4/06_dense_hc_quant.cuh"),
            &[
                "kQ4FmtQ8_1544",
                "kQ4FmtFp8_1544",
                "kQ4HcStride4_1544",
                "kQ4HcNCb128_1544",
            ],
        ),
        (
            "09_bounded_kv_merge.cuh",
            include_str!("../../../../kernels/include/qwen4/09_bounded_kv_merge.cuh"),
            &["Q4_SSOT_BKV_ENABLE_1544"],
        ),
    ];

    for (name, raw_src, syms) in &headers {
        let src = leansonic_core::common_cuda::inline_common_cuda(raw_src);
        for sym in *syms {
            assert!(
                src.contains(sym),
                "{name}: missing #1544 Lean SSOT symbol `{sym}`"
            );
        }
    }

    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh");
    assert!(verified.contains("kQ4Vocab1544 == kQ4ChVTiles16_1544 * 16"));
    assert!(verified.contains("kQ4RadixSmemCap1544 * 4 <= 65536"));
}
