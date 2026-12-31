//! Differential & boundary tests for Issue `#1442` (Self-SSOT % Audit #20):
//! Muse-Glimmer GPU/Serving, Qwen4 Prefill/GDN-QSA, and `08_prefill_28k_w8a8_w4a4.cuh`.

use leansonic_core::generated_low_ir::{
    mg_atem_close_tag_fits_1442_ir, mg_atem_open_prefix_fits_1442_ir,
    mg_atem_open_tag_complete_1442_ir, mg_fused_scale_argmax_batch_ok_1442_ir,
    mg_header_span_nonempty_1442_ir, mg_recent_tokens_bulk_replace_1442_ir,
    mg_recent_tokens_drop_count_1442_ir, mg_recent_tokens_need_drain_1442_ir,
    q4_pf_cap_eff_max_b_unaligned_1442_ir, q4_pf_moe_up_1term_1442_ir,
    q4_pf_nvfp4_compact_16gb_1442_ir, q4_pf_release_bevy_cache_1442_ir,
    q4_pf_spilled_stage_eligible_1442_ir, q4_qsa_fp4_tc_eligible_1442_ir, q4_qsa_use_o_nv_1442_ir,
};
use leansonic_core::generated_spec::{
    MG_ATEM_CLOSE_TAG_1442_SSOT, MG_ATEM_OPEN_TAG_1442_SSOT, MG_FUSED_SCALE_ARGMAX_MAX_B_1442_SSOT,
    MG_RECENT_TOKENS_CAP_1442_SSOT, MG_RECENT_TOKENS_DRAIN_1442_SSOT,
    Q4_PF_CHUNK_32G_MAX_B_1442_SSOT, Q4_PF_SPILLED_STAGE_MIN_TOKENS_1442_SSOT,
    Q4_PF_UNALIGNED_CAP_1442_SSOT, Q4_QSA_FP4_TC_KV_MODE_1442_SSOT,
    Q4_QSA_FP4_TC_SM_MAJOR_1442_SSOT, Q4_QSA_O_NV_MIN_B_1442_SSOT, Q4_QSA_O_NV_ROW_BYTES_1442_SSOT,
};
use leansonic_core::qwen4_gpu::inline_qwen4_cuda;

#[test]
fn ssot_1442_muse_glimmer_ring_and_atem_boundaries() {
    assert_eq!(MG_RECENT_TOKENS_CAP_1442_SSOT, 2048);
    assert_eq!(MG_RECENT_TOKENS_DRAIN_1442_SSOT, 512);
    assert_eq!(MG_FUSED_SCALE_ARGMAX_MAX_B_1442_SSOT, 64);
    assert_eq!(MG_ATEM_OPEN_TAG_1442_SSOT, "<atem:function_calls>");
    assert_eq!(MG_ATEM_CLOSE_TAG_1442_SSOT, "</atem:function_calls>");

    assert!(!mg_recent_tokens_bulk_replace_1442_ir(2047, 2048));
    assert!(mg_recent_tokens_bulk_replace_1442_ir(2048, 2048));
    assert_eq!(mg_recent_tokens_drop_count_1442_ir(1800, 248, 2048), 0);
    assert_eq!(mg_recent_tokens_drop_count_1442_ir(1800, 300, 2048), 52);
    assert!(!mg_recent_tokens_need_drain_1442_ir(2047, 2048));
    assert!(mg_recent_tokens_need_drain_1442_ir(2048, 2048));

    assert!(mg_fused_scale_argmax_batch_ok_1442_ir(true, 64));
    assert!(!mg_fused_scale_argmax_batch_ok_1442_ir(true, 65));
    assert!(!mg_fused_scale_argmax_batch_ok_1442_ir(false, 1));

    let open_len = MG_ATEM_OPEN_TAG_1442_SSOT.len() as u64;
    let close_len = MG_ATEM_CLOSE_TAG_1442_SSOT.len() as u64;
    assert!(!mg_atem_close_tag_fits_1442_ir(close_len - 1, close_len));
    assert!(mg_atem_close_tag_fits_1442_ir(close_len, close_len));
    assert!(mg_atem_open_prefix_fits_1442_ir(open_len, open_len));
    assert!(!mg_atem_open_prefix_fits_1442_ir(open_len + 1, open_len));
    assert!(mg_atem_open_tag_complete_1442_ir(open_len, open_len));
    assert!(!mg_atem_open_tag_complete_1442_ir(open_len - 1, open_len));
    assert!(!mg_header_span_nonempty_1442_ir(5, 5));
    assert!(mg_header_span_nonempty_1442_ir(5, 6));
}

#[test]
fn ssot_1442_qwen4_prefill_and_gdn_qsa_guards() {
    assert_eq!(Q4_PF_SPILLED_STAGE_MIN_TOKENS_1442_SSOT, 128);
    assert_eq!(Q4_PF_UNALIGNED_CAP_1442_SSOT, 2048);
    assert_eq!(Q4_PF_CHUNK_32G_MAX_B_1442_SSOT, 8192);
    assert_eq!(Q4_QSA_FP4_TC_KV_MODE_1442_SSOT, 2);
    assert_eq!(Q4_QSA_FP4_TC_SM_MAJOR_1442_SSOT, 12);
    assert_eq!(Q4_QSA_O_NV_MIN_B_1442_SSOT, 32);
    assert_eq!(Q4_QSA_O_NV_ROW_BYTES_1442_SSOT, 8192);

    // NVFP4 compact-16GB is strictly disjoint from FLIST compact and loop mode.
    assert!(q4_pf_nvfp4_compact_16gb_1442_ir(
        false, true, true, true, true, false
    ));
    assert!(!q4_pf_nvfp4_compact_16gb_1442_ir(
        true, true, true, true, true, false
    ));
    assert!(!q4_pf_nvfp4_compact_16gb_1442_ir(
        false, true, true, true, true, true
    ));

    // Spilled stage & Bevy release thresholds (>= 128 tokens, > 0 spilled).
    assert!(!q4_pf_spilled_stage_eligible_1442_ir(0, 256, true));
    assert!(!q4_pf_spilled_stage_eligible_1442_ir(4, 127, true));
    assert!(!q4_pf_spilled_stage_eligible_1442_ir(4, 128, false));
    assert!(q4_pf_spilled_stage_eligible_1442_ir(4, 128, true));

    assert!(q4_pf_release_bevy_cache_1442_ir(1, 128, false));
    assert!(!q4_pf_release_bevy_cache_1442_ir(1, 128, true));
    assert!(!q4_pf_release_bevy_cache_1442_ir(1, 127, false));

    // Unaligned prefix continuation cap (<= input always).
    assert_eq!(
        q4_pf_cap_eff_max_b_unaligned_1442_ir(false, 4096, 17, true),
        2048
    );
    assert_eq!(
        q4_pf_cap_eff_max_b_unaligned_1442_ir(false, 4096, 32, true),
        4096
    );
    assert_eq!(
        q4_pf_cap_eff_max_b_unaligned_1442_ir(true, 4096, 17, true),
        4096
    );
    assert_eq!(
        q4_pf_cap_eff_max_b_unaligned_1442_ir(false, 4096, 17, false),
        4096
    );
    assert_eq!(
        q4_pf_cap_eff_max_b_unaligned_1442_ir(false, 16384, 17, true),
        16384
    );

    // 1-term W4A4 up-proj toggle.
    assert!(!q4_pf_moe_up_1term_1442_ir(false, false));
    assert!(q4_pf_moe_up_1term_1442_ir(true, false));
    assert!(q4_pf_moe_up_1term_1442_ir(false, true));

    // SM120 FP4 TC QSA & fused O-proj NVFP4 bounds.
    assert!(q4_qsa_fp4_tc_eligible_1442_ir(2, 12, true));
    assert!(!q4_qsa_fp4_tc_eligible_1442_ir(1, 12, true));
    assert!(!q4_qsa_fp4_tc_eligible_1442_ir(2, 9, true));
    assert!(!q4_qsa_fp4_tc_eligible_1442_ir(2, 12, false));

    assert!(q4_qsa_use_o_nv_1442_ir(false, true, 2, true, 32, 32 * 8192));
    assert!(!q4_qsa_use_o_nv_1442_ir(
        false,
        true,
        2,
        false,
        32,
        32 * 8192
    ));
    assert!(q4_qsa_use_o_nv_1442_ir(
        false,
        true,
        0,
        false,
        32,
        32 * 8192
    ));
    assert!(!q4_qsa_use_o_nv_1442_ir(
        false,
        true,
        0,
        false,
        31,
        32 * 8192
    ));
    assert!(!q4_qsa_use_o_nv_1442_ir(
        false,
        true,
        0,
        false,
        32,
        32 * 8192 - 1
    ));
    assert!(!q4_qsa_use_o_nv_1442_ir(true, true, 0, true, 64, 64 * 8192));
}

#[test]
fn ssot_1442_qwen4_inlined_cuda_includes_verified_cuh_after_nvrtc_typedefs() {
    let inlined = inline_qwen4_cuda(include_str!("../../../../kernels/qwen4_sm120.cu"));
    assert!(!inlined.contains("#include \"include/"));
    let typedef_pos = inlined
        .find("typedef unsigned int uint32_t;")
        .expect("NVRTC uint32_t typedef must be present");
    let ns_pos = inlined
        .find("namespace leansonic::verified {")
        .expect("leansonic_verified.cuh must be inlined for NVRTC");
    assert!(
        typedef_pos < ns_pos,
        "NVRTC integer typedefs must precede inlined leansonic::verified namespace"
    );
    assert!(inlined.contains("kQ4PfNcB1442"));
    assert!(inlined.contains("kQ4FastCand2PassCap1442"));
    assert!(inlined.contains("kQ4FastRadixCandCap1442"));
    assert!(inlined.contains("kQ4RadixClusterThreads1442"));
}
