//! Red->Green & Lean 4 SSOT differential tests for Issue `#1256`:
//! DFlash-2 single-quantization fused QKV (`192` CTAs) + 5-layer K/V commit.

use leansonic_core::generated_low_ir::{
    mg_df2_can_use_fused_kv5l_1256_ir, mg_df2_qkv_grid_x_1256_ir, mg_df2_use_kv5l_gemv_1256_ir,
};
use leansonic_core::generated_spec::{
    MG_DF2_BLOCK_SSOT, MG_DF2_KV_DIM_SSOT, MG_DF2_LAYERS_SSOT, MG_DF2_Q_DIM_SSOT, MG_D_SSOT,
};

#[test]
fn mg_df2_qkv_cta_partition_and_dispatch_1256() {
    // 128 Q CTAs (4096/32) + 32 K CTAs (1024/32) + 32 V CTAs (1024/32) = 192 CTAs.
    let q_ctas = MG_DF2_Q_DIM_SSOT / 32;
    let kv_ctas = MG_DF2_KV_DIM_SSOT / 32;
    assert_eq!(q_ctas + 2 * kv_ctas, 192);
    assert_eq!(mg_df2_qkv_grid_x_1256_ir() as usize, q_ctas + 2 * kv_ctas);

    // B=1 routes to single-row 5-layer GEMV; B=2..=16 routes to single-quantization 2-term TC.
    assert!(mg_df2_use_kv5l_gemv_1256_ir(1));
    for b in 2..=MG_DF2_BLOCK_SSOT as u64 {
        assert!(!mg_df2_use_kv5l_gemv_1256_ir(b));
    }
}

#[test]
fn mg_df2_fused_kv5l_scratch_capacity_guard_1256() {
    let min_ctx_f32_bytes = (64 * MG_D_SSOT * 4) as u64; // 1,703,936 B
    let row_bytes = (2 * MG_DF2_LAYERS_SSOT * MG_DF2_KV_DIM_SSOT * 4) as u64; // 40,960 B
    assert_eq!(row_bytes, 40_960);
    assert!(MG_DF2_BLOCK_SSOT as u64 * row_bytes <= min_ctx_f32_bytes);

    // Valid B = 1..=16 with full ctx_f32 succeeds.
    for n_tok in 1..=MG_DF2_BLOCK_SSOT as u64 {
        assert!(mg_df2_can_use_fused_kv5l_1256_ir(n_tok, min_ctx_f32_bytes));
    }
    // Boundary rejections (n_tok == 0, n_tok > 16, or undersized ctx_f32) must fall back safely.
    assert!(!mg_df2_can_use_fused_kv5l_1256_ir(0, min_ctx_f32_bytes));
    assert!(!mg_df2_can_use_fused_kv5l_1256_ir(
        (MG_DF2_BLOCK_SSOT + 1) as u64,
        min_ctx_f32_bytes
    ));
    assert!(!mg_df2_can_use_fused_kv5l_1256_ir(16, 16 * row_bytes - 1));
    assert!(mg_df2_can_use_fused_kv5l_1256_ir(16, 16 * row_bytes));
}
