//! Host-side per-kernel PTX launch declarations for `Qwen4-35B-A3B` (`#1040`).
//!
//! Every `.entry` in `kernels/qwen4_sm120.cu` is explicitly registered here with its
//! compiled `sm_120a`/`sm_121a` PTX `static_smem_bytes` and `min_bar_threads`.
//! Gate 2 (`tools/audit_ptx_lean.py`) cross-audits this table against compiled `.ptx`
//! and loaded kernel call sites so unregistered entries can never silently default to `(0, 0)`.

use crate::cuda_ffi::{CudaLaunchContract, KernelLaunchDecl};

/// Sorted per-entry PTX resource declarations for `kernels/qwen4_sm120.cu` (`#1040`).
pub const QWEN4_KERNEL_LAUNCH_DECLS: &[KernelLaunchDecl] = &[
    KernelLaunchDecl::new("q4_argmax_vocab", 2048, 0),
    KernelLaunchDecl::new("q4_bf16_gemv", 0, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_b8", 0, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_c4", 0, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_small", 32, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_small_b8", 256, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_small_c4", 128, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_small_pair", 32, 0),
    KernelLaunchDecl::new("q4_bf16_gemv_small_pair_b8", 1024, 0),
    KernelLaunchDecl::new("q4_bkv_apply_merge", 64, 0),
    KernelLaunchDecl::new("q4_bkv_assign_cosine", 0, 0),
    KernelLaunchDecl::new("q4_bkv_prep_summary_fp32", 32, 0),
    KernelLaunchDecl::new("q4_bkv_shift_commit", 64, 0),
    KernelLaunchDecl::new("q4_bkv_shift_stage", 256, 0),
    KernelLaunchDecl::new("q4_bq_gemv_1r_b8", 5120, 0),
    KernelLaunchDecl::new("q4_bq_gemv_b8", 10240, 0),
    KernelLaunchDecl::new("q4_bq_gemv_multi4_b1", 2112, 0),
    KernelLaunchDecl::new("q4_bq_gemv_multi4_b8", 16896, 0),
    KernelLaunchDecl::new("q4_bq_gemv_small_b8", 13056, 0),
    KernelLaunchDecl::new("q4_bq_hc_down_inj_b8", 10752, 0),
    KernelLaunchDecl::new("q4_bq_hc_up_mix4_b8", 8768, 0),
    KernelLaunchDecl::new("q4_bq_i8_quant_act_w8", 0, 0),
    KernelLaunchDecl::new("q4_bq_shared_gate_up_swiglu_b8", 4416, 0),
    KernelLaunchDecl::new("q4_cert_head_calibrate_nvfp4", 4608, 0),
    KernelLaunchDecl::new("q4_cert_head_exact_verify", 8256, 0),
    KernelLaunchDecl::new("q4_cert_head_exact_verify_masked", 8256, 0),
    KernelLaunchDecl::new("q4_cert_head_exact_verify_rowmask", 8256, 0),
    KernelLaunchDecl::new("q4_cert_head_exact_verify_topk", 12304, 0),
    KernelLaunchDecl::new("q4_cert_head_few_allowed_bf16", 8256, 0),
    KernelLaunchDecl::new("q4_cert_head_prep_act_nvfp4", 104, 0),
    KernelLaunchDecl::new("q4_cert_head_proxy_scan_mxf4", 10304, 0),
    KernelLaunchDecl::new("q4_cert_head_proxy_scan_mxf4_m64", 22784, 0),
    KernelLaunchDecl::new("q4_cert_head_proxy_scan_mxf4_m64_rowmask", 22784, 0),
    KernelLaunchDecl::new("q4_cert_head_proxy_scan_mxf4_masked", 10304, 0),
    KernelLaunchDecl::new("q4_cert_head_proxy_scan_mxf4_rowmask", 10304, 0),
    KernelLaunchDecl::new("q4_cert_head_prune_ballot", 0, 0),
    KernelLaunchDecl::new("q4_cert_head_prune_ballot_masked", 0, 0),
    KernelLaunchDecl::new("q4_cert_head_prune_ballot_rowmask", 0, 0),
    KernelLaunchDecl::new("q4_cert_head_prune_ballot_topk", 0, 0),
    KernelLaunchDecl::new("q4_cert_head_seed_cutoff", 8264, 0),
    KernelLaunchDecl::new("q4_cert_head_seed_cutoff_masked", 8256, 0),
    KernelLaunchDecl::new("q4_cert_head_seed_cutoff_rowmask", 8264, 0),
    KernelLaunchDecl::new("q4_cert_head_topk_seed_cutoff", 12292, 0),
    KernelLaunchDecl::new("q4_down_fix6occ", 0, 0),
    KernelLaunchDecl::new("q4_down_ordered", 0, 0),
    KernelLaunchDecl::new("q4_embed_hc4", 0, 0),
    KernelLaunchDecl::new("q4_flist_quant_act_fwht128", 0, 0),
    KernelLaunchDecl::new("q4_front_gdn", 8768, 0),
    KernelLaunchDecl::new("q4_front_short", 8320, 0),
    KernelLaunchDecl::new("q4_gdn_decode_step", 0, 0),
    KernelLaunchDecl::new("q4_gdn_decode_step_sm121", 2096, 0),
    KernelLaunchDecl::new("q4_gdn_rest_dequant_i8_vaxis", 0, 0),
    KernelLaunchDecl::new("q4_gdn_rest_quant_i8_vaxis", 0, 0),
    KernelLaunchDecl::new("q4_gdn_verify_8col", 8768, 0),
    KernelLaunchDecl::new("q4_hc_mix4", 0, 0),
    KernelLaunchDecl::new("q4_hc_norm4", 36, 0),
    KernelLaunchDecl::new("q4_hc_norm4_join", 36, 0),
    KernelLaunchDecl::new("q4_hc_up_mix4_b8", 0, 0),
    KernelLaunchDecl::new("q4_lm_head_certified_bf16", 0, 0),
    KernelLaunchDecl::new("q4_lm_head_certified_q8", 0, 0),
    KernelLaunchDecl::new("q4_loop_entry_finalize_f32", 544, 0),
    KernelLaunchDecl::new("q4_loop_fold_branch_f32", 0, 0),
    KernelLaunchDecl::new("q4_loop_grouped_rmsnorm_entry_f32", 64, 0),
    KernelLaunchDecl::new("q4_loop_grouped_rmsnorm_f32", 32, 0),
    KernelLaunchDecl::new("q4_loop_lowrank_a_f32", 32, 0),
    KernelLaunchDecl::new("q4_loop_mixer_finalize_f32", 576, 0),
    KernelLaunchDecl::new("q4_mask_logits_allow_bitset", 0, 0),
    KernelLaunchDecl::new("q4_moe_bf16_down_reduce", 0, 0),
    KernelLaunchDecl::new("q4_moe_bf16_up_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_moe_combine", 0, 0),
    KernelLaunchDecl::new("q4_moe_down_only", 0, 0),
    KernelLaunchDecl::new("q4_moe_flist_down_reduce", 12480, 0),
    KernelLaunchDecl::new("q4_moe_flist_up_swiglu", 10816, 0),
    KernelLaunchDecl::new("q4_moe_fp8_down_reduce", 0, 0),
    KernelLaunchDecl::new("q4_moe_fp8_up_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_moe_nvfp4_down_dual_1664", 0, 0),
    KernelLaunchDecl::new("q4_moe_nvfp4_down_reduce", 0, 0),
    KernelLaunchDecl::new("q4_moe_nvfp4_up_dual_1664", 0, 0),
    KernelLaunchDecl::new("q4_moe_nvfp4_up_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_moe_router_top8", 1088, 0),
    KernelLaunchDecl::new("q4_moe_up_early", 0, 0),
    KernelLaunchDecl::new("q4_ms_bcast_small_regions_884", 0, 0),
    KernelLaunchDecl::new("q4_ms_bcast_ssm_regions_884", 0, 0),
    KernelLaunchDecl::new("q4_ms_gdn_conv_commit_all", 0, 0),
    KernelLaunchDecl::new("q4_ms_gdn_conv_commit_ragged", 0, 0),
    KernelLaunchDecl::new("q4_ms_gdn_conv_norm_ragged", 32, 0),
    KernelLaunchDecl::new("q4_ms_gdn_conv_norm_verify", 16, 0),
    KernelLaunchDecl::new("q4_ms_gdn_decode_step", 0, 0),
    KernelLaunchDecl::new("q4_ms_gdn_ssm_commit_all", 8256, 0),
    KernelLaunchDecl::new("q4_ms_gdn_ssm_commit_all_persist", 8256, 0),
    KernelLaunchDecl::new("q4_ms_gdn_verify_8col", 10304, 0),
    KernelLaunchDecl::new("q4_ms_gdn_wy_ragged_prep", 30788, 0),
    KernelLaunchDecl::new("q4_ms_gdn_wy_ragged_prep_fp8", 28884, 0),
    KernelLaunchDecl::new("q4_ms_gdn_wy_ragged_rec", 45824, 0),
    KernelLaunchDecl::new("q4_ms_gdn_wy_ragged_rec_fp8", 23296, 0),
    KernelLaunchDecl::new("q4_ms_ple_gate_conv", 0, 0),
    KernelLaunchDecl::new("q4_ms_ple_gate_conv_commit", 0, 0),
    KernelLaunchDecl::new("q4_ms_ple_gate_conv_verify", 32768, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_m", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_m_nvfp4_tc", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_m_nvfp4_tc_prefix", 15200, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_m_prefix", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_nvfp4_tc", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_decode_prefix", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_i8_fused_f32", 9056, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_i8_fused_i8", 9056, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_verify_dense_2q", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_attn_verify_dense_4q_prefix", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_idx_prep_decode", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_idx_prep_m", 528, 0),
    KernelLaunchDecl::new("q4_ms_qsa_idx_ring_commit_all", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_norm_rope_kv_write", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_norm_rope_kv_write_m", 0, 0),
    KernelLaunchDecl::new("q4_ms_qsa_score_blocks_decode", 2048, 0),
    KernelLaunchDecl::new("q4_ms_qsa_score_blocks_m", 16384, 0),
    KernelLaunchDecl::new("q4_ms_qsa_score_blocks_prefix_m", 16384, 0),
    KernelLaunchDecl::new("q4_ms_ragged_gather_tail", 0, 0),
    KernelLaunchDecl::new("q4_mtp_embed_f32", 0, 0),
    KernelLaunchDecl::new("q4_mtp_fuse_hc", 0, 0),
    KernelLaunchDecl::new("q4_mtp_proxy_top1_prob", 648, 0),
    KernelLaunchDecl::new("q4_mtp_rmsnorm", 36, 0),
    KernelLaunchDecl::new("q4_pf_bf16_gemm_tc", 10240, 0),
    KernelLaunchDecl::new("q4_pf_bf16_gemm_tc_128", 24576, 0),
    KernelLaunchDecl::new("q4_pf_bf16_gemm_tc_128x128", 32768, 0),
    KernelLaunchDecl::new("q4_pf_bf16_inproj_ab_tc", 16384, 0),
    KernelLaunchDecl::new("q4_pf_bf16_small_n", 8192, 0),
    KernelLaunchDecl::new("q4_pf_bq_gemm_tc_128x128", 33792, 0),
    KernelLaunchDecl::new("q4_pf_bq_gemm_tc_64x128", 25344, 0),
    KernelLaunchDecl::new("q4_pf_branch_init_shared", 0, 0),
    KernelLaunchDecl::new("q4_pf_embed_hc4", 0, 0),
    KernelLaunchDecl::new("q4_pf_f32_to_bf16_vec", 0, 0),
    KernelLaunchDecl::new("q4_pf_flist_quant_act_fwht128", 0, 0),
    KernelLaunchDecl::new("q4_pf_fp8_quant_act", 0, 0),
    KernelLaunchDecl::new("q4_pf_fp8_streamk_gemm", 0, 0),
    KernelLaunchDecl::new("q4_pf_gdn_chunk", 0, 0),
    KernelLaunchDecl::new("q4_pf_gdn_conv_commit", 0, 0),
    KernelLaunchDecl::new("q4_pf_gdn_conv_norm", 64, 0),
    KernelLaunchDecl::new("q4_pf_gdn_out_norm", 16, 0),
    KernelLaunchDecl::new("q4_pf_gdn_out_norm_vec", 0, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_prep_chunk64", 27264, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_prep_vconv_chunk64", 30788, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_prep_vconv_chunk64_fp8", 28884, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_scan_128cta_b128", 41984, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_scan_128cta_chunk64", 45824, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_scan_128cta_chunk64_fp8", 23296, 0),
    KernelLaunchDecl::new("q4_pf_gdn_wy_scan_chunk64", 35840, 0),
    KernelLaunchDecl::new("q4_pf_hc_low_reduce4_quant", 0, 0),
    KernelLaunchDecl::new("q4_pf_hc_mix4", 0, 0),
    KernelLaunchDecl::new("q4_pf_hc_norm4", 144, 0),
    KernelLaunchDecl::new("q4_pf_hc_norm4_fused_inj", 256, 0),
    KernelLaunchDecl::new("q4_pf_hc_up_mix4_bq_tc", 25344, 0),
    KernelLaunchDecl::new("q4_pf_hc_up_mix4_fp8", 44800, 0),
    KernelLaunchDecl::new("q4_pf_hc_up_mix4_tc", 18432, 0),
    KernelLaunchDecl::new("q4_pf_hc_up_mix4_w8a8", 44800, 0),
    KernelLaunchDecl::new("q4_pf_moe_bf16_down_reduce", 0, 0),
    KernelLaunchDecl::new("q4_pf_moe_bf16_up_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_pf_moe_flist_down_grouped_tc", 46080, 0),
    KernelLaunchDecl::new("q4_pf_moe_flist_down_reduce", 4480, 0),
    KernelLaunchDecl::new("q4_pf_moe_flist_up_grouped_tc", 20480, 0),
    KernelLaunchDecl::new("q4_pf_moe_flist_up_grouped_tc_2m", 20992, 0),
    KernelLaunchDecl::new("q4_pf_moe_flist_up_swiglu", 2368, 0),
    KernelLaunchDecl::new("q4_pf_moe_fp8_down_grouped", 44032, 0),
    KernelLaunchDecl::new("q4_pf_moe_fp8_up_grouped", 16128, 0),
    KernelLaunchDecl::new("q4_pf_moe_group_sort", 2080, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_down_grouped", 26112, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_down_mxf4", 24064, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_down_w4a4_bm64", 47104, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b", 47104, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_up_grouped", 33792, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_up_mxf4", 29184, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_up_w4a4_bm64", 2048, 0),
    KernelLaunchDecl::new("q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b", 2048, 0),
    KernelLaunchDecl::new("q4_pf_moe_reduce8_shared", 0, 0),
    KernelLaunchDecl::new("q4_pf_moe_router_top8", 1088, 0),
    KernelLaunchDecl::new("q4_pf_moe_router_top8_shgate", 1120, 0),
    KernelLaunchDecl::new("q4_pf_moe_sort_hist", 1024, 0),
    KernelLaunchDecl::new("q4_pf_moe_sort_scan", 32, 0),
    KernelLaunchDecl::new("q4_pf_moe_sort_scatter", 1024, 0),
    KernelLaunchDecl::new("q4_pf_nvfp4_streamk_gemm", 1024, 0),
    KernelLaunchDecl::new("q4_pf_ple_conv_commit", 0, 0),
    KernelLaunchDecl::new("q4_pf_ple_conv_step2", 0, 0),
    KernelLaunchDecl::new("q4_pf_ple_gate_conv", 140, 0),
    KernelLaunchDecl::new("q4_pf_q8_gemm_tc", 18688, 0),
    KernelLaunchDecl::new("q4_pf_q8_gemm_tc_128", 30976, 0),
    KernelLaunchDecl::new("q4_pf_q8_quant_act", 0, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn", 29012, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q", 23220, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q_pdl", 47536, 128),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q_sparse", 21804, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q_sparse_fp4", 14188, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q_sparse_i8", 22060, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_bias", 0, 0),
    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_nvfp4", 0, 0),
    KernelLaunchDecl::new("q4_pf_qsa_idx_prep", 528, 0),
    KernelLaunchDecl::new("q4_pf_qsa_idx_ring_commit", 0, 0),
    KernelLaunchDecl::new("q4_pf_qsa_norm_rope_kv_write", 1184, 0),
    KernelLaunchDecl::new("q4_pf_qsa_score_blocks_tc", 16384, 0),
    KernelLaunchDecl::new("q4_pf_qsa_score_blocks_tc_bm128_1696", 16384, 0),
    KernelLaunchDecl::new("q4_pf_qsa_select_top512_cluster_2", 18704, 0),
    KernelLaunchDecl::new("q4_pf_qsa_select_top512_cluster_4", 18704, 0),
    KernelLaunchDecl::new("q4_pf_qsa_select_top512_cluster_8", 18704, 0),
    KernelLaunchDecl::new("q4_pf_qsa_select_top512_fast", 16584, 0),
    KernelLaunchDecl::new("q4_pf_quant_act_fp8_blk128", 0, 0),
    KernelLaunchDecl::new("q4_pf_quant_bf16_to_e4m3", 0, 0),
    KernelLaunchDecl::new("q4_pf_quant_nvfp4_1term", 24, 0),
    KernelLaunchDecl::new("q4_pf_quant_nvfp4_2term", 24, 0),
    KernelLaunchDecl::new("q4_pf_shared_gate_up_swiglu_w8a8", 0, 0),
    KernelLaunchDecl::new("q4_pf_shared_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_pf_swiglu_quant_nvfp4_512", 0, 0),
    KernelLaunchDecl::new("q4_pf_unpack_bq_to_i8", 0, 0),
    KernelLaunchDecl::new("q4_pf_w8a8_streamk_gemm", 0, 0),
    KernelLaunchDecl::new("q4_ple_gate_conv", 0, 0),
    KernelLaunchDecl::new("q4_q8_gemv", 4224, 0),
    KernelLaunchDecl::new("q4_q8_gemv_b8", 0, 0),
    KernelLaunchDecl::new("q4_q8_gemv_c4", 16896, 0),
    KernelLaunchDecl::new("q4_qsa_attn_decode", 0, 0),
    KernelLaunchDecl::new("q4_qsa_attn_decode_bias", 0, 0),
    KernelLaunchDecl::new("q4_qsa_attn_decode_nvfp4_tc", 0, 0),
    KernelLaunchDecl::new("q4_qsa_attn_reduce", 1024, 0),
    KernelLaunchDecl::new("q4_qsa_attn_reduce_s32_f32", 0, 0),
    KernelLaunchDecl::new("q4_qsa_attn_reduce_s32_i8", 1024, 0),
    KernelLaunchDecl::new("q4_qsa_attn_verify_dense_2q", 0, 0),
    KernelLaunchDecl::new("q4_qsa_idx_prep_decode", 0, 0),
    KernelLaunchDecl::new("q4_qsa_norm_rope_kv_write", 0, 0),
    KernelLaunchDecl::new("q4_qsa_q8_bracket_rescore_emit_1567", 40112, 0),
    KernelLaunchDecl::new("q4_qsa_q8_sample_floor_1567", 11552, 0),
    KernelLaunchDecl::new("q4_qsa_q8_scan_filter_1567", 22048, 0),
    KernelLaunchDecl::new("q4_qsa_quant_idx_q8_blocks_1567", 0, 0),
    KernelLaunchDecl::new("q4_qsa_quant_idx_q8_decode_1567", 0, 0),
    KernelLaunchDecl::new("q4_qsa_score_blocks_decode", 2048, 0),
    KernelLaunchDecl::new("q4_qsa_select_top512_radix", 57492, 0),
    KernelLaunchDecl::new("q4_rb_conv_qsa_all", 0, 0),
    KernelLaunchDecl::new("q4_rb_gdn_ssm_all", 12416, 0),
    KernelLaunchDecl::new("q4_reuse_pair", 0, 0),
    KernelLaunchDecl::new("q4_reuse_plan", 256, 0),
    KernelLaunchDecl::new("q4_reuse_shared", 4224, 0),
    KernelLaunchDecl::new("q4_sample_top64_exact", 520, 0),
    KernelLaunchDecl::new("q4_sample_top64_part", 128, 0),
    KernelLaunchDecl::new("q4_share_b1", 2112, 0),
    KernelLaunchDecl::new("q4_share_input", 0, 0),
    KernelLaunchDecl::new("q4_share_many", 7168, 0),
    KernelLaunchDecl::new("q4_share_one", 0, 0),
    KernelLaunchDecl::new("q4_share_output", 7168, 0),
    KernelLaunchDecl::new("q4_share_unpack", 9216, 0),
    KernelLaunchDecl::new("q4_shared_gate_up_swiglu", 64, 0),
    KernelLaunchDecl::new("q4_shared_gate_up_swiglu_b8", 512, 0),
    KernelLaunchDecl::new("q4_shared_swiglu", 0, 0),
    KernelLaunchDecl::new("q4_vf_bq_gemm_multi4_tc_b8", 10752, 0),
    KernelLaunchDecl::new("q4_vf_bq_gemm_multi4_tc_bn32_b8", 6656, 0),
    KernelLaunchDecl::new("q4_vf_bq_gemm_multi4_tc_m16", 14720, 128),
    KernelLaunchDecl::new("q4_vf_bq_gemm_tc_m16", 14336, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_down_inj_b8", 14208, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_down_inj_sm9k_b8", 9216, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_low_reduce_quant", 0, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_up_mix4_b64", 14208, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_up_mix4_b8", 9984, 0),
    KernelLaunchDecl::new("q4_vf_fp8_hc_up_mix4_sm7k_b8", 7104, 0),
    KernelLaunchDecl::new("q4_vf_moe_flist_down_grouped", 8192, 0),
    KernelLaunchDecl::new("q4_vf_moe_flist_up_grouped", 8192, 0),
    KernelLaunchDecl::new("q4_vf_moe_fp8_down_grouped", 0, 0),
    KernelLaunchDecl::new("q4_vf_moe_fp8_up_grouped", 0, 0),
    KernelLaunchDecl::new("q4_vf_moe_nvfp4_down_grouped", 0, 0),
    KernelLaunchDecl::new("q4_vf_moe_nvfp4_down_mxf4_n8", 5824, 0),
    KernelLaunchDecl::new("q4_vf_moe_nvfp4_up_grouped", 0, 0),
    KernelLaunchDecl::new("q4_vf_moe_nvfp4_up_mxf4_n8", 10464, 0),
    KernelLaunchDecl::new("q4_vf_moe_reduce8_shared", 0, 0),
    KernelLaunchDecl::new("q4_vf_moe_reduce8_shared_lut", 0, 0),
    KernelLaunchDecl::new("q4_vf_ple_gate_conv_batch", 0, 0),
    KernelLaunchDecl::new("q4_vf_qsa_idx_prep", 528, 0),
    KernelLaunchDecl::new("q4_vf_qsa_idx_ring_commit", 0, 0),
    KernelLaunchDecl::new("q4_vf_qsa_score_blocks", 16384, 0),
];

/// Look up a Qwen4 kernel declaration by `.entry` name (`None` = unregistered, fail-closed).
#[inline]
pub fn lookup_qwen4_kernel_decl(entry: &str) -> Option<KernelLaunchDecl> {
    lookup_kernel_decl_in(QWEN4_KERNEL_LAUNCH_DECLS, entry)
}

/// Look up a kernel declaration in an explicit sorted declaration slice (`#1040`).
#[inline]
pub fn lookup_kernel_decl_in(decls: &[KernelLaunchDecl], entry: &str) -> Option<KernelLaunchDecl> {
    decls
        .binary_search_by_key(&entry, |d| d.entry)
        .ok()
        .map(|idx| decls[idx])
}

/// Shared contract builder used by Qwen4 launches and Gate 3 tests (`#1040`).
///
/// Explicitly distinguishes unregistered entries (`None` -> `Err`) from verified `(0, 0)` entries.
#[inline]
pub fn build_qwen4_launch_contract(
    entry: &str,
    grid: (u32, u32, u32),
    block_x: u32,
    dynamic_smem_bytes: u32,
    opt_in_max_smem: bool,
) -> Result<CudaLaunchContract, String> {
    CudaLaunchContract::build_for_entry(
        entry,
        lookup_qwen4_kernel_decl(entry),
        grid,
        block_x,
        dynamic_smem_bytes,
        opt_in_max_smem,
    )
}

/// Shared contract builder parameterized over a declaration slice for Gate 3 fixtures (`#1040`).
#[inline]
pub fn build_qwen4_launch_contract_with_decls(
    decls: &[KernelLaunchDecl],
    entry: &str,
    grid: (u32, u32, u32),
    block_x: u32,
    dynamic_smem_bytes: u32,
    opt_in_max_smem: bool,
) -> Result<CudaLaunchContract, String> {
    CudaLaunchContract::build_for_entry(
        entry,
        lookup_kernel_decl_in(decls, entry),
        grid,
        block_x,
        dynamic_smem_bytes,
        opt_in_max_smem,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_ffi::VerifiedCuFunction;

    #[test]
    fn qwen4_launch_registry_sorted_unique_and_nonempty_1040() {
        assert!(!QWEN4_KERNEL_LAUNCH_DECLS.is_empty());
        for pair in QWEN4_KERNEL_LAUNCH_DECLS.windows(2) {
            assert!(
                pair[0].entry < pair[1].entry,
                "QWEN4_KERNEL_LAUNCH_DECLS must be strictly sorted & unique: `{}` vs `{}`",
                pair[0].entry,
                pair[1].entry
            );
        }
        for d in QWEN4_KERNEL_LAUNCH_DECLS {
            assert_eq!(lookup_qwen4_kernel_decl(d.entry), Some(*d));
        }
        // Real non-zero static SMEM + bar.sync kernels must not be zeroed out:
        let fa_pdl = lookup_qwen4_kernel_decl("q4_pf_qsa_flash_attn_2q_pdl")
            .expect("q4_pf_qsa_flash_attn_2q_pdl must be registered");
        assert_eq!(fa_pdl.static_smem_bytes, 47_536);
        assert_eq!(fa_pdl.min_bar_threads, 128);
        // Unregistered entries return None and fail closed (never default to 0, 0):
        assert_eq!(lookup_qwen4_kernel_decl("unregistered_kernel_1040"), None);
        assert!(
            build_qwen4_launch_contract("unregistered_kernel_1040", (4, 1, 1), 256, 0, false,)
                .is_err()
        );
    }

    #[test]
    fn red_green_1040_shared_launch_contract_builder_enforces_ptx_meta() {
        // Exact #1040 fixture matching tools/audit_ptx_lean.py::contract_kernel
        // (static_smem_bytes = 32_768, min_bar_threads = 256) + verified zero kernel.
        let fixture_decls = [
            KernelLaunchDecl::new("contract_kernel", 32_768, 256),
            KernelLaunchDecl::new("verified_zero_kernel", 0, 0),
        ];

        // 1. Rejection case A: block_x=128 < min_bar_threads=256 (128 threads short)
        assert!(
            build_qwen4_launch_contract_with_decls(
                &fixture_decls,
                "contract_kernel",
                (4, 1, 1),
                128,
                0,
                false,
            )
            .is_err(),
            "#1040: block_x=128 must be rejected when min_bar_threads=256"
        );

        // 2. Rejection case B: static(32768) + dyn(32784) = 65552 > 65536 (16 B overflow)
        assert!(
            build_qwen4_launch_contract_with_decls(
                &fixture_decls,
                "contract_kernel",
                (4, 1, 1),
                256,
                32_784,
                false,
            )
            .is_err(),
            "#1040: static 32768 + dyn 32784 must be rejected without opt-in"
        );

        // 3. Acceptance case: block_x=256, dyn=32768 -> total 65536 <= 65536
        let ok = build_qwen4_launch_contract_with_decls(
            &fixture_decls,
            "contract_kernel",
            (4, 1, 1),
            256,
            32_768,
            false,
        )
        .expect("#1040: block_x=256, dyn=32768 must pass for contract_kernel");
        assert_eq!(ok.static_smem_bytes, 32_768);
        assert_eq!(ok.dynamic_smem_bytes, 32_768);
        assert_eq!(ok.min_bar_threads, 256);

        // 4. VerifiedCuFunction (the exact handle type used by launch_pdl_dyn / launch_dyn / launch_3d)
        //    shares the exact same builder path:
        let handle = VerifiedCuFunction {
            func: core::ptr::null_mut(),
            decl: fixture_decls[0],
        };
        assert!(handle.build_contract((4, 1, 1), 128, 0, false).is_err());
        assert!(handle
            .build_contract((4, 1, 1), 256, 32_784, false)
            .is_err());
        assert!(handle.build_contract((4, 1, 1), 256, 32_768, false).is_ok());

        // 5. Unregistered vs verified zero distinction:
        assert!(
            build_qwen4_launch_contract_with_decls(
                &fixture_decls,
                "verified_zero_kernel",
                (4, 1, 1),
                128,
                0,
                false,
            )
            .is_ok(),
            "verified (0, 0) kernel must pass"
        );
        assert!(
            build_qwen4_launch_contract_with_decls(
                &fixture_decls,
                "missing_kernel",
                (4, 1, 1),
                256,
                0,
                false,
            )
            .is_err(),
            "unregistered kernel must be rejected even with benign launch args"
        );

        // 6. Real Qwen4 kernel with non-zero static SMEM & bar.sync enforces both constraints:
        assert!(
            build_qwen4_launch_contract("q4_pf_qsa_flash_attn_2q_pdl", (1, 1, 1), 64, 0, false,)
                .is_err(),
            "q4_pf_qsa_flash_attn_2q_pdl (min_bar=128) must reject block_x=64"
        );
        assert!(
            build_qwen4_launch_contract(
                "q4_pf_qsa_flash_attn_2q_pdl",
                (1, 1, 1),
                128,
                18_016,
                false,
            )
            .is_err(),
            "q4_pf_qsa_flash_attn_2q_pdl (static=47536) + dyn=18016 = 65552 must reject without opt-in"
        );
        assert!(build_qwen4_launch_contract(
            "q4_pf_qsa_flash_attn_2q_pdl",
            (1, 1, 1),
            128,
            0,
            false,
        )
        .is_ok());
    }
}
