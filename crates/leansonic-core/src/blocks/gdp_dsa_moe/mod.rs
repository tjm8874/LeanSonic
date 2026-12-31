//! Native `Mistral 5 / NemoChonk-Nano-95B-A7B-Preview` Blackwell (`sm_120a`) On-VRAM GPU Engine.
//!
//! Clean-room implementation governed by `spec/LeanSonic/Proofs/NemoChonk.lean`:
//! - 40 hybrid mixer blocks (`32` GDP `r=3` Householder + `8` DSA NoPE MQA `topk=2048`)
//! - 32 FFN sublayers (`4` Dense + `28` Shortcut Latent MoE `512` experts, `top-10`, `routed_scale=3.16`)
//! - Wide Residual (`3` streams, `max_forget = 0.1`)
//! - Algebraic Half-Rate `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` packing (`0 B` scale overhead,
//!   verified via `nc_mxfp4_exp_to_e4m3_1270_ir` in `generated_low_ir.rs`)
//! - Fits 100% On-VRAM on `NVIDIA RTX PRO 5000 72 GB Blackwell` (`~54.2 GiB / 71.69 GiB`).

pub use crate::blocks::head::nc_cert_head as cert_head;
pub use crate::cpu_nvfp4_moe as cpu_moe;
pub use crate::cublaslt_bf16;
pub use crate::dense_quant_nvfp4 as dense_quant;
pub mod mtp;
pub mod multislot;
pub use crate::moe_offload_lfu as offload;
pub mod prefill_macro;
pub mod tekken;

use cublaslt_bf16::CublasLtBf16;
use dense_quant::{NcDenseQuantMode, NcLinearPtr, NcLinearWeight, NcTokEmbedStorage};
use mtp::{NcGdpVerifyCkpt, NcMtpLayerGpu, NcMtpStats, NcRollbackMode, NC_MTP_DEPTH, NC_MTP_MAX_B};
use offload::{
    compute_cache_slots_per_layer, NcElasticVramConfig, NcElasticVramController, NcExpertStorage,
    NcMoeResolvePlan, NcOffloadRuntime, NcOffloadSchedule, NcOffloadTelemetry,
    NcOffloadedExpertLayer,
};
use prefill_macro::{NcMacroPrefillScratch, NC_MACRO_IDX_SUB_B, NC_MACRO_SUB_B};

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::copy_drafter::suffix_policy::SuffixDrafter;
use crate::cublaslt_nvfp4::CublasLtNvfp4;
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceBuf, PinnedHostBuf, CUDA_SUCCESS,
};
use crate::generated_low_ir::{
    nc_16gb_tier_active_1303_ir, nc_batch_ctx_valid_1387_ir, nc_batch_use_gemv_1387_ir,
    nc_batch_use_verify_dedup_1387_ir, nc_bf16_batch_use_lt_wide_1677_ir,
    nc_bf16_gemv_m1_fast_1387_ir, nc_block_has_next_1387_ir,
    nc_cert_head_single_token_eligible_1398_ir, nc_cert_head_uses_dev_pos_1398_ir,
    nc_cert_head_verify_chunk_rows_1677_ir, nc_cert_head_wide_verify_eligible_1677_ir,
    nc_cursor_has_more_1387_ir, nc_decode_graph_eligible_1387_ir, nc_decode_pos_valid_1387_ir,
    nc_default_mtp_adaptive_tau_milli_1677_ir, nc_dense_quant_needs_dequant_scratch_1677_ir,
    nc_dequant_scratch_fits_1677_ir, nc_dsa_kv_store_single_1387_ir,
    nc_dsa_mqa_needs_reduce_1387_ir, nc_dsa_mqa_use_prefetch_u4_1331_ir,
    nc_dsa_par_topk_eligible_1404_ir, nc_dsa_par_topk_n_chunks_1404_ir,
    nc_dsa_pass1_single_16x4_eligible_1416_ir, nc_dsa_pass1_single_16x4_grid_x_1416_ir,
    nc_dsa_use_split_kv_1387_ir, nc_dsa_use_topk_1387_ir, nc_dsa_verify_idx_share_eligible_1292_ir,
    nc_dsa_verify_idx_share_grid_x_1292_ir, nc_dsa_verify_mqa_batch_eligible_1339_ir,
    nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir,
    nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir, nc_dsa_verify_pass2_batch_eligible_1364_ir,
    nc_dual_split_promoted_byte_offset_1319_ir, nc_dual_split_should_split_1319_ir,
    nc_elastic_resize_needed_1387_ir, nc_fast_prefill_chunk_eligible_1387_ir,
    nc_gemv_warps_per_cta_1387_ir, nc_linear_gemv_chunk_rows_1677_ir,
    nc_logits_valid_after_single_step_1398_ir, nc_model_layer_counts_valid_1387_ir,
    nc_mtp_bridge_kv_ready_1387_ir, nc_mtp_can_speculate_1285_ir, nc_mtp_chain_copy_bytes_1421_ir,
    nc_mtp_chain_effective_depth_1421_ir, nc_mtp_chain_eligible_1421_ir,
    nc_mtp_chain_tok_id_valid_1421_ir, nc_mtp_depth_idx_valid_1387_ir, nc_mtp_needs_flush_1349_ir,
    nc_mtp_should_defer_sync_1349_ir, nc_mtp_skip_logits_1387_ir,
    nc_mtp_step_fallback_solo_1387_ir, nc_mxfp4_exp_to_e4m3_1270_ir, nc_nvfp4_batch_has8_1387_ir,
    nc_nvfp4_gemv_m1_fast_1387_ir, nc_nvfp4_gemv_small_batch_1387_ir,
    nc_nvfp4_lmhead_8r_eligible_1344_ir, nc_nvfp4_use_b16_smem_1680_ir,
    nc_offload_all_resident_1387_ir, nc_offload_dma_wait_lookahead_1387_ir,
    nc_offload_has_gpu_work_1387_ir, nc_offload_headroom_for_vram_1303_ir,
    nc_offload_lookahead_active_1387_ir, nc_offload_wait_dma_before_moe_1387_ir,
    nc_prefill_is_last_chunk_1387_ir, nc_prefill_use_macro_1387_ir, nc_small_batch_wshare_1387_ir,
    nc_tekken_text_nonempty_1387_ir, nc_wide_conn_valid_1387_ir, nc_wide_spec_step_can_try_1678_ir,
    nc_wide_suffix_defer_post_mtp_sync_1678_ir, nc_wide_suffix_draft_cap_1678_ir,
    nc_wide_suffix_next_backoff_1678_ir, nc_wide_suffix_next_cooldown_1678_ir,
    nc_wide_suffix_next_streak_1678_ir, nc_wide_suffix_post_admit_1678_ir,
    nc_wide_suffix_post_eligible_1678_ir, nc_wide_suffix_pre_admit_1678_ir,
    nc_wide_suffix_pre_eligible_1678_ir, pattern_extrap_enabled_1297_ir,
    pattern_verify_window_len_1297_ir,
};
use crate::generated_spec::{
    NC_ATTN_HEADS_SSOT, NC_ATTN_HEAD_DIM_SSOT, NC_CERT_HEAD_FAULT_FORCE_OVERFLOW_1398_SSOT,
    NC_DENSE_HIDDEN_SSOT, NC_DIM_SSOT, NC_DSA_IDX_DIM_SSOT, NC_DSA_IDX_HEADS_SSOT,
    NC_DSA_LAYERS_SSOT, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT,
    NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT, NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT,
    NC_DSA_SPLIT_KV_SSOT, NC_DSA_TOPK_SSOT, NC_ELASTIC_ACTION_GROW_1303_SSOT,
    NC_ELASTIC_ACTION_SHRINK_1303_SSOT, NC_EPS_IDX_LN_SSOT, NC_EPS_RMS_SSOT, NC_EXPERT_HIDDEN_SSOT,
    NC_EXPERT_LATENT_SSOT, NC_GDP_CONV_CH_SSOT, NC_GDP_CONV_K_SSOT, NC_GDP_HEADS_SSOT,
    NC_GDP_HOUSEHOLDER_SSOT, NC_GDP_IN_ROWS_SSOT, NC_GDP_LAYERS_SSOT, NC_GDP_QK_DIM_SSOT,
    NC_GDP_V_DIM_SSOT, NC_GDP_V_TOTAL_SSOT, NC_KV_BYTES_PER_TOK_BF16_1387_SSOT,
    NC_KV_BYTES_PER_TOK_INT8_1387_SSOT, NC_KV_RESERVE_THRESHOLD_1387_SSOT, NC_MOE_LAYERS_SSOT,
    NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
    NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT,
    NC_MTP_VERIFY_MAX_B_SSOT, NC_NUM_BLOCKS_SSOT, NC_NUM_EXPERTS_SSOT, NC_NUM_RESIDUALS_SSOT,
    NC_OUT_PROJ_FULL_LOGITS_1398_SSOT, NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
    NC_OUT_PROJ_NONE_1398_SSOT, NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT,
    NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT, NC_PREFILL_CHUNK_SSOT, NC_TOP_K_SSOT,
    NC_VERIFY_IDX_HIST_BINS_1292_SSOT, NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT, NC_VOCAB_SSOT,
    NC_WIDE_MAX_FORGET_SSOT, NC_WIDE_SUFFIX_LAZY_SCRATCH_MIN_FREE_BYTES_1678_SSOT,
    NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT, NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT,
};
use crate::pattern_extrap::{
    extrapolate_gapped_or_min_suffix_1678, extrapolate_pattern_tokens, pattern_extrap_env_enabled,
};
use crate::safetensors::ShardedSafeTensors;

// CUDA source injected by thin Blueprint adapter (`#1555`).

pub const NC_DIM: usize = NC_DIM_SSOT;
pub const NC_HIDDEN_DIM: usize = NC_DENSE_HIDDEN_SSOT;
pub const NC_VOCAB: usize = NC_VOCAB_SSOT;
pub const NC_STREAMS: usize = NC_NUM_RESIDUALS_SSOT;
pub const NC_GDP_LAYERS: usize = NC_GDP_LAYERS_SSOT;
pub const NC_DSA_LAYERS: usize = NC_DSA_LAYERS_SSOT;
pub const NC_MOE_LAYERS: usize = NC_MOE_LAYERS_SSOT;
pub const NC_GDP_HEADS: usize = NC_GDP_HEADS_SSOT;
pub const NC_GDP_DK: usize = NC_GDP_QK_DIM_SSOT;
pub const NC_GDP_DV: usize = NC_GDP_V_DIM_SSOT;
pub const NC_GDP_R: usize = NC_GDP_HOUSEHOLDER_SSOT;
pub const NC_GDP_CONV_K: usize = NC_GDP_CONV_K_SSOT;
pub const NC_GDP_CONV_CH: usize = NC_GDP_CONV_CH_SSOT; // 16,896
pub const NC_GDP_V_TOTAL: usize = NC_GDP_V_TOTAL_SSOT; // 1,536
pub const NC_GDP_IN_ROWS: usize = NC_GDP_IN_ROWS_SSOT; // 18,528
pub const NC_DSA_HEADS: usize = NC_ATTN_HEADS_SSOT;
pub const NC_DSA_HEAD_DIM: usize = NC_ATTN_HEAD_DIM_SSOT;
pub const NC_DSA_IDX_HEADS: usize = NC_DSA_IDX_HEADS_SSOT;
pub const NC_DSA_IDX_DIM: usize = NC_DSA_IDX_DIM_SSOT;
pub const NC_DSA_TOPK: usize = NC_DSA_TOPK_SSOT;
pub const NC_MOE_EXPERTS: usize = NC_NUM_EXPERTS_SSOT;
pub const NC_MOE_TOPK: usize = NC_TOP_K_SSOT;
pub const NC_MOE_LATENT: usize = NC_EXPERT_LATENT_SSOT;
pub const NC_MOE_HIDDEN: usize = NC_EXPERT_HIDDEN_SSOT;

pub(crate) const NC_EPS_RMS: f32 = NC_EPS_RMS_SSOT;
pub(crate) const NC_EPS_IDX_LN: f32 = NC_EPS_IDX_LN_SSOT;
pub(crate) const NC_WIDE_MAX_FORGET: f32 = NC_WIDE_MAX_FORGET_SSOT;
pub(crate) const NC_PREFILL_CHUNK: usize = NC_PREFILL_CHUNK_SSOT;
pub(crate) const NC_DSA_SPLIT_KV: usize = NC_DSA_SPLIT_KV_SSOT;

/// SSOT `#1282`/`#1285`: overflow-safe check that NemoChonk MTP can run a speculative verify step.
#[inline]
pub fn nc_mtp_can_speculate(pos: usize, max_ctx: usize, kv_int8: bool) -> bool {
    nc_mtp_can_speculate_1285_ir(pos as u64, max_ctx as u64, kv_int8)
}

/// Issue `#1422`: `128 B` (`32 × u32`) by-value sparse-tile kernel argument (`#[repr(C)]`),
/// matching `struct NcSparseTileArg1422` in `kernels/nemochonk_sm120.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NcSparseTileArg1422 {
    pub packed: [u32; crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT],
}

/// Issue `#1422`: Single linear pass over `allow_words` (`8,192 × u32`) packing all ascending
/// non-zero 16-row tiles as `(tile_id << 16) | h16`. Returns `None` without truncation if `T == 0`
/// or `T > 32` (or if `allow_words.len() != 8,192`).
#[inline]
pub fn build_sparse_tile_table_1422(allow_words: &[u32]) -> Option<(NcSparseTileArg1422, usize)> {
    use crate::generated_low_ir::nc_sparse_tile_pack_1422_ir;
    use crate::generated_spec::{
        NC_SPARSE_TILE_MASK_WORDS_1422_SSOT, NC_SPARSE_TILE_MAX_TILES_1422_SSOT,
    };
    if allow_words.len() != NC_SPARSE_TILE_MASK_WORDS_1422_SSOT {
        return None;
    }
    let mut arg = NcSparseTileArg1422::default();
    let mut count = 0usize;
    for (wi, &w) in allow_words.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let lo = w & 0xFFFFu32;
        if lo != 0 {
            if count >= NC_SPARSE_TILE_MAX_TILES_1422_SSOT {
                return None;
            }
            arg.packed[count] = nc_sparse_tile_pack_1422_ir((wi * 2) as u64, lo as u64) as u32;
            count += 1;
        }
        let hi = w >> 16;
        if hi != 0 {
            if count >= NC_SPARSE_TILE_MAX_TILES_1422_SSOT {
                return None;
            }
            arg.packed[count] = nc_sparse_tile_pack_1422_ir((wi * 2 + 1) as u64, hi as u64) as u32;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((arg, count))
    }
}

/// Issue `#1422`: CPU mirror of `#1381` / `#1422` FTZ-immune `u64` rank key (`-0 -> +0`,
/// exclude `NaN` / `-Inf`, allow `+Inf`, tie -> smaller vocab ID) for out-of-timing 0-ULP checks.
#[inline]
pub fn nc_grammar_f32_to_u64_key_cpu_1422(val: f32, row_id: u32) -> u64 {
    let mut u = val.to_bits();
    if u == 0x8000_0000 {
        u = 0;
    }
    let mag = u & 0x7FFF_FFFF;
    if mag > 0x7F80_0000 || u == 0xFF80_0000 {
        return 0;
    }
    let rank = if (u & 0x8000_0000) != 0 {
        !u
    } else {
        u | 0x8000_0000
    };
    ((rank as u64) << 32) | ((!row_id) as u64)
}

/// Detects a `Mistral 5 / NemoChonk-Nano-95B` weights directory via `params.json`.
pub fn is_nemochonk_dir(dir: &Path) -> bool {
    if let Ok(cfg) = std::fs::read_to_string(dir.join("params.json")) {
        return cfg.contains("\"hybrid_layer_pattern\"")
            && cfg.contains("\"gdp\"")
            && cfg.contains("\"wide_residual\"");
    }
    false
}

/// Pure algebraic `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` host converter for one expert matrix.
///
/// Exact algebraic identity proven in `LeanSonic.Proofs.NemoChonk.nc_mxfp4_to_nvfp4_exact_identity_1270`:
///   `2^(e - 127) == decode_ue4m3(nc_mxfp4_exp_to_e4m3_1270_ir(e, e_max)) * 2^(e_max - 135)`
/// whenever `e_max >= 17` and `e_max - 17 <= e <= e_max`.
/// Blocks with `e < e_max - 17` (relative magnitude `< 2^-18` of peak) flush cleanly to `0x00`.
pub fn pack_mxfp4_scales_to_nvfp4_half_rate(
    mxfp4_scales: &[u8],
    out_e4m3: &mut [u8],
) -> (f32, u64, u64) {
    debug_assert_eq!(mxfp4_scales.len(), out_e4m3.len());
    let mut e_max: u8 = 0;
    for &e in mxfp4_scales {
        if e > e_max {
            e_max = e;
        }
    }
    // Guard against degenerate all-zero scale matrices (`e_max < 17`).
    let e_max_eff: u32 = (e_max as u32).clamp(17, 254);
    let scale2 = f32::from_bits((e_max_eff - 8) << 23); // 2^(e_max_eff - 135)
    let mut exact = 0u64;
    let mut clamped_zero = 0u64;
    for (&e, dst) in mxfp4_scales.iter().zip(out_e4m3.iter_mut()) {
        let code = nc_mxfp4_exp_to_e4m3_1270_ir(e as u64, e_max_eff as u64) as u8;
        *dst = code;
        if code != 0 || e == 0 {
            exact += 1;
        } else {
            clamped_zero += 1;
        }
    }
    (scale2, exact, clamped_zero)
}

#[inline]
pub(crate) fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        let b = u16::from_le_bytes([c[0], c[1]]);
        out.push(f32::from_bits((b as u32) << 16));
    }
    out
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WideConnHost {
    pub(crate) read_w: [f32; 3],
    pub(crate) ret_w: [f32; 3],
    pub(crate) write_w: [f32; 3],
}

pub(crate) fn load_wide_conn(
    st: &ShardedSafeTensors,
    prefix: &str,
) -> Result<WideConnHost, String> {
    let r = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.reader.read_logit"))
            .ok_or_else(|| format!("missing {prefix}.reader.read_logit"))?
            .data,
    );
    let ret = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.writer.discount.retention_logit"))
            .ok_or_else(|| format!("missing {prefix}.writer.discount.retention_logit"))?
            .data,
    );
    let w = bf16_bytes_to_f32_vec(
        st.get(&format!("{prefix}.writer.write_logit"))
            .ok_or_else(|| format!("missing {prefix}.writer.write_logit"))?
            .data,
    );
    if !nc_wide_conn_valid_1387_ir(r.len() as u64, ret.len() as u64, w.len() as u64) {
        return Err(format!("bad wide_residual len at {prefix}"));
    }
    Ok(WideConnHost {
        read_w: [sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])],
        ret_w: [
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[0]),
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[1]),
            1.0 - NC_WIDE_MAX_FORGET * sigmoid_f32(-ret[2]),
        ],
        write_w: [
            2.0 * sigmoid_f32(w[0]),
            2.0 * sigmoid_f32(w[1]),
            2.0 * sigmoid_f32(w[2]),
        ],
    })
}

pub(crate) fn load_read_weights(st: &ShardedSafeTensors, key: &str) -> Result<[f32; 3], String> {
    let r = bf16_bytes_to_f32_vec(st.get(key).ok_or_else(|| format!("missing {key}"))?.data);
    if r.len() != 3 {
        return Err(format!("bad read_logit len at {key}: {}", r.len()));
    }
    Ok([sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])])
}

/// Reorder a row-major BF16 tensor of shape `[H=24, R=3, sub_rows, cols]` -> `[R=3, H=24, sub_rows, cols]`.
pub(crate) fn reorder_gdp_hr_bf16(
    src: &[u8],
    heads: usize,
    r_steps: usize,
    sub_rows: usize,
    cols: usize,
) -> Vec<u8> {
    let row_bytes = cols * 2;
    let chunk_bytes = sub_rows * row_bytes;
    assert_eq!(src.len(), heads * r_steps * chunk_bytes);
    let mut dst = vec![0u8; src.len()];
    for r in 0..r_steps {
        for h in 0..heads {
            let s_off = (h * r_steps + r) * chunk_bytes;
            let d_off = (r * heads + h) * chunk_bytes;
            dst[d_off..d_off + chunk_bytes].copy_from_slice(&src[s_off..s_off + chunk_bytes]);
        }
    }
    dst
}

pub(crate) struct NcKernelFns {
    pub(crate) _module: CUmodule,
    pub(crate) embed_wide_init: CUfunction,
    pub(crate) wide_read_rmsnorm: CUfunction,
    pub(crate) wide_read_rmsnorm_dual: CUfunction,
    pub(crate) wide_write_and_read_rmsnorm: CUfunction,
    pub(crate) wide_write_and_read_rmsnorm_dual: CUfunction,
    pub(crate) bf16_gemv: CUfunction,
    pub(crate) bf16_gemv_2r: CUfunction,
    pub(crate) bf16_gemv_batch_wshare: CUfunction,
    pub(crate) gdp_conv_silu_step: CUfunction,
    pub(crate) gdp_householder3_step: CUfunction,
    pub(crate) dsa_kv_and_idx_k_store: CUfunction,
    pub(crate) layernorm_3072: CUfunction,
    pub(crate) dsa_indexer_scores: CUfunction,
    pub(crate) dsa_mqa_decode_split: CUfunction,
    pub(crate) dsa_mqa_decode_split_u4: CUfunction,
    pub(crate) dsa_mqa_split_merge: CUfunction,
    pub(crate) moe_router_topk10: CUfunction,
    pub(crate) moe_nvfp4_w1_clamped_relu2: CUfunction,
    pub(crate) moe_nvfp4_w2_part: CUfunction,
    pub(crate) moe_w2_reduce_rmsnorm_768: CUfunction,
    pub(crate) argmax_stage1: CUfunction,
    pub(crate) grammar_masked_argmax_stage1: CUfunction,
    pub(crate) argmax_stage2: CUfunction,
    // Batched prefill kernels
    pub(crate) embed_wide_init_batch: CUfunction,
    pub(crate) clamped_relu2_f32_to_bf16: CUfunction,
    pub(crate) gdp_conv_silu_chunk: CUfunction,
    pub(crate) gdp_householder3_chunk: CUfunction,
    pub(crate) dsa_kv_and_idx_k_store_batch: CUfunction,
    pub(crate) dsa_mqa_prefill: CUfunction,
    pub(crate) moe_router_topk10_batch: CUfunction,
    pub(crate) moe_nvfp4_w1_clamped_relu2_batch: CUfunction,
    pub(crate) moe_nvfp4_w2_part_batch: CUfunction,
    pub(crate) moe_w2_reduce_rmsnorm_768_batch: CUfunction,
    // Phase 2 (`#1270`): DualSlotReplaySSM + Native 3-Token MTP kernels
    pub(crate) gdp_conv_silu_verify_b: CUfunction,
    pub(crate) gdp_conv_commit_b: CUfunction,
    pub(crate) gdp_householder3_verify_b: CUfunction,
    pub(crate) gdp_replay_commit_r3: CUfunction,
    pub(crate) wide_write_read_final_with_h: CUfunction,
    pub(crate) mtp_concat_norm: CUfunction,
    pub(crate) mtp_concat_norm_chain: CUfunction,
    pub(crate) single_rmsnorm_dual: CUfunction,
    pub(crate) argmax_batch_stage1: CUfunction,
    pub(crate) argmax_batch_stage2: CUfunction,
    // Stage 1+2 Pro 4500 kernels: Lossless MXFP8, NVFP4 dense trunk & LM head, adaptive margin argmax
    pub(crate) mxfp8_gemv_batch_wshare: CUfunction,
    pub(crate) nvfp4_gemv_batch_wshare: CUfunction,
    pub(crate) nvfp4_gemv_2r: CUfunction,
    pub(crate) nvfp4_gemv_2r_masked: CUfunction,
    pub(crate) nvfp4_gemv_2r_sparse_tile_argmax_1422: CUfunction,
    pub(crate) argmax_stage2_margin: CUfunction,
    pub(crate) dequant_mxfp8_to_bf16: CUfunction,
    pub(crate) dequant_nvfp4_to_bf16: CUfunction,
    // Stage 3 kernels: 2-Row Dynamic-SMEM NVFP4 Batch GEMV & Deduplicated Verify MoE
    pub(crate) nvfp4_gemv_batch_2r: CUfunction,
    pub(crate) nvfp4_gemv_lmhead_8r_ksplit: CUfunction,
    pub(crate) nvfp4_gemv_lmhead_8r_ksplit_xor: CUfunction,
    pub(crate) moe_group_dedup_b: CUfunction,
    pub(crate) moe_nvfp4_w1_dedup_b: CUfunction,
    pub(crate) moe_nvfp4_w2_dedup_b: CUfunction,
    pub(crate) moe_w2_reduce_rmsnorm_768_hybrid_batch: CUfunction,
    // Stage 4 kernels: INT8 64K DSA KV + GPU Radix Top-2048 + sm_120a mxf4nvf4 TC Prefill
    pub(crate) wide_write_f32: CUfunction,
    pub(crate) dsa_kv_and_idx_k_store_batch_int8: CUfunction,
    pub(crate) layernorm_3072_batch: CUfunction,
    pub(crate) dsa_indexer_scores_hist_batch_int8: CUfunction,
    pub(crate) dsa_indexer_scores_hist_single_16x4_int8: CUfunction,
    pub(crate) dsa_topk2048_select_batch: CUfunction,
    pub(crate) dsa_topk2048_find_thresh_batch: CUfunction,
    pub(crate) dsa_topk2048_par_count_batch: CUfunction,
    pub(crate) dsa_topk2048_par_scatter_batch: CUfunction,
    pub(crate) dsa_mqa_decode_split_int8: CUfunction,
    pub(crate) dsa_mqa_decode_split_int8_u4: CUfunction,
    pub(crate) dsa_mqa_decode_split_int8_u4_batch: CUfunction,
    pub(crate) dsa_mqa_split_merge_batch: CUfunction,
    pub(crate) dsa_mqa_prefill_fused16_int8: CUfunction,
    pub(crate) quant_act_nvfp4_1term: CUfunction,
    pub(crate) nvfp4_tc_gemm_128x64: CUfunction,
    pub(crate) moe_bucket_count: CUfunction,
    pub(crate) moe_bucket_scatter: CUfunction,
    pub(crate) moe_gather_quant_wave_nvfp4: CUfunction,
    pub(crate) moe_grouped_w1_tc: CUfunction,
    pub(crate) moe_grouped_w2_tc: CUfunction,
    pub(crate) rmsnorm_768_f32_to_bf16_batch: CUfunction,
    pub(crate) extract_latent_in_batch: CUfunction,
    pub(crate) mtp_concat_norm_batch: CUfunction,
    pub(crate) rmsnorm_3072_f32_to_bf16_batch: CUfunction,
    pub(crate) gdp_prep_chunk: CUfunction,
    pub(crate) gdp_householder3_recur_split8: CUfunction,
    pub(crate) gdp_out_gate_rmsnorm_chunk: CUfunction,
    // Stage 4C kernels: cuBLASLt NVFP4 quant+epilogue & Chunked WY TF32 Tensor Core GDP r=3
    pub(crate) quant_bf16_to_nvfp4_swizzle: CUfunction,
    pub(crate) nvfp4_epilogue_scale: CUfunction,
    pub(crate) gdp_wy_prep_c16: CUfunction,
    pub(crate) gdp_wy_scan_c16: CUfunction,
    // Issue #1680: Multi-Slot (C = 2..16) 0-ULP Decode, 16x Weight-Shared NVFP4/BF16 GEMV & MoE Dedup
    pub(crate) embed_wide_init_multislot_1680: CUfunction,
    pub(crate) gdp_conv_silu_multislot_1680: CUfunction,
    pub(crate) gdp_householder3_multislot_1680: CUfunction,
    pub(crate) dsa_kv_and_idx_k_store_multislot_int8_1680: CUfunction,
    pub(crate) dsa_kv_and_idx_k_store_multislot_bf16_1680: CUfunction,
    pub(crate) dsa_mqa_decode_split_int8_u4_multislot_1680: CUfunction,
    pub(crate) dsa_mqa_decode_split_bf16_u4_multislot_1680: CUfunction,
    pub(crate) nvfp4_gemv_b16_1680: CUfunction,
    pub(crate) bf16_gemv_b16_1680: CUfunction,
    pub(crate) moe_group_dedup_b16_1680: CUfunction,
    pub(crate) moe_nvfp4_w1_dedup_b16_1680: CUfunction,
    pub(crate) moe_nvfp4_w2_dedup_b16_1680: CUfunction,
}

impl NcKernelFns {
    pub(crate) fn compile_from_src(
        ctx: &Arc<CudaContextHandle>,
        src: &str,
    ) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
                "cuModuleLoadData(nemochonk_sm120)",
            )?;
        }
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, c.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        Ok(Self {
            _module: module,
            embed_wide_init: get_fn("nc_embed_wide_init")?,
            wide_read_rmsnorm: get_fn("nc_wide_read_rmsnorm")?,
            wide_read_rmsnorm_dual: get_fn("nc_wide_read_rmsnorm_dual")?,
            wide_write_and_read_rmsnorm: get_fn("nc_wide_write_and_read_rmsnorm")?,
            wide_write_and_read_rmsnorm_dual: get_fn("nc_wide_write_and_read_rmsnorm_dual")?,
            bf16_gemv: get_fn("nc_bf16_gemv")?,
            bf16_gemv_2r: get_fn("nc_bf16_gemv_2r")?,
            bf16_gemv_batch_wshare: get_fn("nc_bf16_gemv_batch_wshare")?,
            gdp_conv_silu_step: get_fn("nc_gdp_conv_silu_step")?,
            gdp_householder3_step: get_fn("nc_gdp_householder3_step")?,
            dsa_kv_and_idx_k_store: get_fn("nc_dsa_kv_and_idx_k_store")?,
            layernorm_3072: get_fn("nc_layernorm_3072")?,
            dsa_indexer_scores: get_fn("nc_dsa_indexer_scores")?,
            dsa_mqa_decode_split: get_fn("nc_dsa_mqa_decode_split")?,
            dsa_mqa_decode_split_u4: get_fn("nc_dsa_mqa_decode_split_u4")?,
            dsa_mqa_split_merge: get_fn("nc_dsa_mqa_split_merge")?,
            moe_router_topk10: get_fn("nc_moe_router_topk10")?,
            moe_nvfp4_w1_clamped_relu2: get_fn("nc_moe_nvfp4_w1_clamped_relu2")?,
            moe_nvfp4_w2_part: get_fn("nc_moe_nvfp4_w2_part")?,
            moe_w2_reduce_rmsnorm_768: get_fn("nc_moe_w2_reduce_rmsnorm_768")?,
            argmax_stage1: get_fn("nc_argmax_stage1")?,
            grammar_masked_argmax_stage1: get_fn("nc_grammar_masked_argmax_stage1")?,
            argmax_stage2: get_fn("nc_argmax_stage2")?,
            embed_wide_init_batch: get_fn("nc_embed_wide_init_batch")?,
            clamped_relu2_f32_to_bf16: get_fn("nc_clamped_relu2_f32_to_bf16")?,
            gdp_conv_silu_chunk: get_fn("nc_gdp_conv_silu_chunk")?,
            gdp_householder3_chunk: get_fn("nc_gdp_householder3_chunk")?,
            dsa_kv_and_idx_k_store_batch: get_fn("nc_dsa_kv_and_idx_k_store_batch")?,
            dsa_mqa_prefill: get_fn("nc_dsa_mqa_prefill")?,
            moe_router_topk10_batch: get_fn("nc_moe_router_topk10_batch")?,
            moe_nvfp4_w1_clamped_relu2_batch: get_fn("nc_moe_nvfp4_w1_clamped_relu2_batch")?,
            moe_nvfp4_w2_part_batch: get_fn("nc_moe_nvfp4_w2_part_batch")?,
            moe_w2_reduce_rmsnorm_768_batch: get_fn("nc_moe_w2_reduce_rmsnorm_768_batch")?,
            gdp_conv_silu_verify_b: get_fn("nc_gdp_conv_silu_verify_b")?,
            gdp_conv_commit_b: get_fn("nc_gdp_conv_commit_b")?,
            gdp_householder3_verify_b: get_fn("nc_gdp_householder3_verify_b")?,
            gdp_replay_commit_r3: get_fn("nc_gdp_replay_commit_r3")?,
            wide_write_read_final_with_h: get_fn("nc_wide_write_read_final_with_h")?,
            mtp_concat_norm: get_fn("nc_mtp_concat_norm")?,
            mtp_concat_norm_chain: get_fn("nc_mtp_concat_norm_chain")?,
            single_rmsnorm_dual: get_fn("nc_single_rmsnorm_dual")?,
            argmax_batch_stage1: get_fn("nc_argmax_batch_stage1")?,
            argmax_batch_stage2: get_fn("nc_argmax_batch_stage2")?,
            mxfp8_gemv_batch_wshare: get_fn("nc_mxfp8_gemv_batch_wshare")?,
            nvfp4_gemv_batch_wshare: get_fn("nc_nvfp4_gemv_batch_wshare")?,
            nvfp4_gemv_2r: get_fn("nc_nvfp4_gemv_2r")?,
            nvfp4_gemv_2r_masked: get_fn("nc_nvfp4_gemv_2r_masked")?,
            nvfp4_gemv_2r_sparse_tile_argmax_1422: get_fn(
                "nc_nvfp4_gemv_2r_sparse_tile_argmax_1422",
            )?,
            argmax_stage2_margin: get_fn("nc_argmax_stage2_margin")?,
            dequant_mxfp8_to_bf16: get_fn("nc_dequant_mxfp8_to_bf16")?,
            dequant_nvfp4_to_bf16: get_fn("nc_dequant_nvfp4_to_bf16")?,
            nvfp4_gemv_batch_2r: get_fn("nc_nvfp4_gemv_batch_2r")?,
            nvfp4_gemv_lmhead_8r_ksplit: get_fn("nc_nvfp4_gemv_lmhead_8r_ksplit")?,
            nvfp4_gemv_lmhead_8r_ksplit_xor: get_fn("nc_nvfp4_gemv_lmhead_8r_ksplit_xor")?,
            moe_group_dedup_b: get_fn("nc_moe_group_dedup_b")?,
            moe_nvfp4_w1_dedup_b: get_fn("nc_moe_nvfp4_w1_dedup_b")?,
            moe_nvfp4_w2_dedup_b: get_fn("nc_moe_nvfp4_w2_dedup_b")?,
            moe_w2_reduce_rmsnorm_768_hybrid_batch: get_fn(
                "nc_moe_w2_reduce_rmsnorm_768_hybrid_batch",
            )?,
            wide_write_f32: get_fn("nc_wide_write_f32")?,
            dsa_kv_and_idx_k_store_batch_int8: get_fn("nc_dsa_kv_and_idx_k_store_batch_int8")?,
            layernorm_3072_batch: get_fn("nc_layernorm_3072_batch")?,
            dsa_indexer_scores_hist_batch_int8: get_fn("nc_dsa_indexer_scores_hist_batch_int8")?,
            dsa_indexer_scores_hist_single_16x4_int8: get_fn(
                "nc_dsa_indexer_scores_hist_single_16x4_int8",
            )?,
            dsa_topk2048_select_batch: get_fn("nc_dsa_topk2048_select_batch")?,
            dsa_topk2048_find_thresh_batch: get_fn("nc_dsa_topk2048_find_thresh_batch")?,
            dsa_topk2048_par_count_batch: get_fn("nc_dsa_topk2048_par_count_batch")?,
            dsa_topk2048_par_scatter_batch: get_fn("nc_dsa_topk2048_par_scatter_batch")?,
            dsa_mqa_decode_split_int8: get_fn("nc_dsa_mqa_decode_split_int8")?,
            dsa_mqa_decode_split_int8_u4: get_fn("nc_dsa_mqa_decode_split_int8_u4")?,
            dsa_mqa_decode_split_int8_u4_batch: get_fn("nc_dsa_mqa_decode_split_int8_u4_batch")?,
            dsa_mqa_split_merge_batch: get_fn("nc_dsa_mqa_split_merge_batch")?,
            dsa_mqa_prefill_fused16_int8: get_fn("nc_dsa_mqa_prefill_fused16_int8")?,
            quant_act_nvfp4_1term: get_fn("nc_quant_act_nvfp4_1term")?,
            nvfp4_tc_gemm_128x64: get_fn("nc_nvfp4_tc_gemm_128x64")?,
            moe_bucket_count: get_fn("nc_moe_bucket_count")?,
            moe_bucket_scatter: get_fn("nc_moe_bucket_scatter")?,
            moe_gather_quant_wave_nvfp4: get_fn("nc_moe_gather_quant_wave_nvfp4")?,
            moe_grouped_w1_tc: get_fn("nc_moe_grouped_w1_tc")?,
            moe_grouped_w2_tc: get_fn("nc_moe_grouped_w2_tc")?,
            rmsnorm_768_f32_to_bf16_batch: get_fn("nc_rmsnorm_768_f32_to_bf16_batch")?,
            extract_latent_in_batch: get_fn("nc_extract_latent_in_batch")?,
            mtp_concat_norm_batch: get_fn("nc_mtp_concat_norm_batch")?,
            rmsnorm_3072_f32_to_bf16_batch: get_fn("nc_rmsnorm_3072_f32_to_bf16_batch")?,
            gdp_prep_chunk: get_fn("nc_gdp_prep_chunk")?,
            gdp_householder3_recur_split8: get_fn("nc_gdp_householder3_recur_split8")?,
            gdp_out_gate_rmsnorm_chunk: get_fn("nc_gdp_out_gate_rmsnorm_chunk")?,
            quant_bf16_to_nvfp4_swizzle: get_fn("nc_quant_bf16_to_nvfp4_swizzle")?,
            nvfp4_epilogue_scale: get_fn("nc_nvfp4_epilogue_scale")?,
            gdp_wy_prep_c16: get_fn("nc_gdp_wy_prep_c16")?,
            gdp_wy_scan_c16: get_fn("nc_gdp_wy_scan_c16")?,
            embed_wide_init_multislot_1680: get_fn("nc_embed_wide_init_multislot_1680")?,
            gdp_conv_silu_multislot_1680: get_fn("nc_gdp_conv_silu_multislot_1680")?,
            gdp_householder3_multislot_1680: get_fn("nc_gdp_householder3_multislot_1680")?,
            dsa_kv_and_idx_k_store_multislot_int8_1680: get_fn(
                "nc_dsa_kv_and_idx_k_store_multislot_int8_1680",
            )?,
            dsa_kv_and_idx_k_store_multislot_bf16_1680: get_fn(
                "nc_dsa_kv_and_idx_k_store_multislot_bf16_1680",
            )?,
            dsa_mqa_decode_split_int8_u4_multislot_1680: get_fn(
                "nc_dsa_mqa_decode_split_int8_u4_multislot_1680",
            )?,
            dsa_mqa_decode_split_bf16_u4_multislot_1680: get_fn(
                "nc_dsa_mqa_decode_split_bf16_u4_multislot_1680",
            )?,
            nvfp4_gemv_b16_1680: get_fn("nc_nvfp4_gemv_b16_1680")?,
            bf16_gemv_b16_1680: get_fn("nc_bf16_gemv_b16_1680")?,
            moe_group_dedup_b16_1680: get_fn("nc_moe_group_dedup_b16_1680")?,
            moe_nvfp4_w1_dedup_b16_1680: get_fn("nc_moe_nvfp4_w1_dedup_b16_1680")?,
            moe_nvfp4_w2_dedup_b16_1680: get_fn("nc_moe_nvfp4_w2_dedup_b16_1680")?,
        })
    }
}

pub(crate) struct GdpMixerGpu {
    pub(crate) gdp_idx: usize,
    /// Fused `[wq(3072), wk(9216), wv(4608), wo_gate(1536), w_beta(72), w_decay(24)]` = `[18528, 3072]`
    pub(crate) w_in: NcLinearWeight,
    /// Concatenated `[q_conv(3072,4), k_conv(9216,4), v_conv(4608,4)]` = `[16896, 4]` BF16
    pub(crate) conv_w: DeviceBuf,
    pub(crate) neg_exp_a: DeviceBuf, // [24] F32
    pub(crate) dt_bias: DeviceBuf,   // [24] F32
    pub(crate) o_norm_w: DeviceBuf,  // [1536] BF16
    pub(crate) wo: NcLinearWeight,   // [3072, 1536]
}

pub(crate) struct NcDsaKvLayer {
    pub(crate) k_cache: DeviceBuf,             // [max_ctx, 256] BF16 or I8
    pub(crate) k_scale: Option<DeviceBuf>,     // [max_ctx] F32 (Some => INT8)
    pub(crate) v_cache: DeviceBuf,             // [max_ctx, 256] BF16 or I8
    pub(crate) v_scale: Option<DeviceBuf>,     // [max_ctx] F32
    pub(crate) idx_k_cache: DeviceBuf,         // [max_ctx, 128] BF16 or I8
    pub(crate) idx_k_scale: Option<DeviceBuf>, // [max_ctx] F32
}

impl NcDsaKvLayer {
    pub(crate) fn alloc(
        ctx: &Arc<CudaContextHandle>,
        max_ctx: usize,
        int8: bool,
    ) -> Result<Self, String> {
        if int8 {
            Ok(Self {
                k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM)?,
                k_scale: Some(DeviceBuf::alloc_zeroed(ctx, max_ctx * 4)?),
                v_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM)?,
                v_scale: Some(DeviceBuf::alloc_zeroed(ctx, max_ctx * 4)?),
                idx_k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_IDX_DIM)?,
                idx_k_scale: Some(DeviceBuf::alloc_zeroed(ctx, max_ctx * 4)?),
            })
        } else {
            Ok(Self {
                k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM * 2)?,
                k_scale: None,
                v_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_HEAD_DIM * 2)?,
                v_scale: None,
                idx_k_cache: DeviceBuf::alloc_zeroed(ctx, max_ctx * NC_DSA_IDX_DIM * 2)?,
                idx_k_scale: None,
            })
        }
    }

    #[inline]
    pub(crate) fn is_int8(&self) -> bool {
        self.k_scale.is_some()
    }
}

pub(crate) struct DsaMixerGpu {
    pub(crate) dsa_idx: usize,
    /// Fused `[wq(4096), wk(256), wv(256)]` = `[4608, 3072]`
    pub(crate) w_qkv: NcLinearWeight,
    pub(crate) wo: NcLinearWeight, // [3072, 4096]
    // Lightning Indexer weights
    pub(crate) idx_wk: DeviceBuf,           // [128, 3072] BF16
    pub(crate) idx_k_norm_w: DeviceBuf,     // [128] BF16
    pub(crate) idx_k_norm_b: DeviceBuf,     // [128] BF16
    pub(crate) idx_q_in_norm_w: DeviceBuf,  // [3072] BF16
    pub(crate) idx_q_in_norm_b: DeviceBuf,  // [3072] BF16
    pub(crate) idx_wq_b: NcLinearWeight,    // [512, 3072] BF16 / MXFP8 / NVFP4
    pub(crate) idx_weights_proj: DeviceBuf, // [4, 3072] BF16
}

pub(crate) enum MixerGpu {
    Gdp(GdpMixerGpu),
    Dsa(DsaMixerGpu),
}

pub(crate) struct DenseFfnGpu {
    pub(crate) conn: WideConnHost,
    pub(crate) norm_w: DeviceBuf,  // [3072] BF16
    pub(crate) w1: NcLinearWeight, // [12288, 3072]
    pub(crate) w2: NcLinearWeight, // [3072, 12288]
}

pub(crate) struct MoeFfnGpu {
    pub(crate) conn: WideConnHost,
    pub(crate) norm_w: DeviceBuf, // [3072] BF16
    pub(crate) shortcut_read_w: [f32; 3],
    pub(crate) shortcut_norm_w: DeviceBuf, // [3072] BF16
    /// Fused `[gate(512), routed_expert_down_proj(768)]` = `[1280, 3072]` BF16
    pub(crate) w_gate_down: DeviceBuf,
    pub(crate) router_biases: DeviceBuf,       // [512] F32
    pub(crate) routed_norm_w: DeviceBuf,       // [768] BF16
    pub(crate) routed_up_proj: NcLinearWeight, // [3072, 768] BF16 / MXFP8 / NVFP4
    pub(crate) shared_w1: NcLinearWeight,      // [4096, 3072]
    pub(crate) shared_w2: NcLinearWeight,      // [3072, 4096]
    // Algebraic Half-Rate NVFP4 Routed Experts (`512` experts: Resident on 72GB or Offloaded on 32GB!)
    pub(crate) experts: NcExpertStorage,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum FfnGpu {
    None,
    Dense(DenseFfnGpu),
    Moe(MoeFfnGpu),
}

pub(crate) struct NcBlockGpu {
    pub(crate) attn_conn: WideConnHost,
    pub(crate) attn_norm_w: DeviceBuf,
    pub(crate) mixer: MixerGpu,
    pub(crate) ffn: FfnGpu,
}

#[derive(Clone, Debug)]
pub(crate) struct PatternBlock {
    pub(crate) mixer_layer: usize,
    pub(crate) is_gdp: bool,
    pub(crate) ffn_kind: char, // ' ', '-', 'E'
    pub(crate) ffn_layer: usize,
}

pub(crate) fn parse_hybrid_pattern(pattern: &str) -> Result<Vec<PatternBlock>, String> {
    let bytes = pattern.as_bytes();
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        let is_gdp = match ch {
            'M' => true,
            '*' => false,
            _ => return Err(format!("unexpected pattern char `{ch}` at {i}")),
        };
        let next = bytes.get(i + 1).copied().map(|b| b as char);
        match next {
            Some('-') => {
                // Dense FFN lives at `layers.{i+1}.*`
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: '-',
                    ffn_layer: i + 1,
                });
                i += 2;
            }
            Some('E') => {
                // MoE tensors live inside `layers.{i}.*` (the mixer layer index!)
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: 'E',
                    ffn_layer: i,
                });
                i += 2;
            }
            _ => {
                blocks.push(PatternBlock {
                    mixer_layer: i,
                    is_gdp,
                    ffn_kind: ' ',
                    ffn_layer: i,
                });
                i += 1;
            }
        }
    }
    Ok(blocks)
}

pub(crate) type PackedHostExperts = (Vec<u8>, Vec<u8>, Vec<f32>, u64, u64);

pub(crate) fn pack_moe_experts_host_prefix(
    st: &ShardedSafeTensors,
    prefix: &str,
    proj: &str,
    rows: usize,
    packed_cols: usize,
    scale_cols: usize,
) -> Result<PackedHostExperts, String> {
    let w_stride = rows * packed_cols;
    let s_stride = rows * scale_cols;
    let mut all_w = vec![0u8; NC_MOE_EXPERTS * w_stride];
    let mut all_s = vec![0u8; NC_MOE_EXPERTS * s_stride];
    let mut all_s2 = vec![0.0f32; NC_MOE_EXPERTS];

    // Collect tensor byte slices first (mmap references)
    let mut refs: Vec<(&[u8], &[u8])> = Vec::with_capacity(NC_NUM_EXPERTS_SSOT);
    for e in 0..NC_NUM_EXPERTS_SSOT {
        let wk = format!("{prefix}.experts.{e}.{proj}.weight");
        let sk = format!("{prefix}.experts.{e}.{proj}.weight_scale");
        let w = st.get(&wk).ok_or_else(|| format!("missing {wk}"))?.data;
        let s = st.get(&sk).ok_or_else(|| format!("missing {sk}"))?.data;
        if w.len() != w_stride || s.len() != s_stride {
            return Err(format!(
                "shape mismatch at {wk}: w={} (exp {}), s={} (exp {})",
                w.len(),
                w_stride,
                s.len(),
                s_stride
            ));
        }
        refs.push((w, s));
    }

    let exact_total = AtomicU64::new(0);
    let clamped_total = AtomicU64::new(0);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16);
    let chunk_e = NC_MOE_EXPERTS.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_rem = all_w.as_mut_slice();
        let mut s_rem = all_s.as_mut_slice();
        let mut s2_rem = all_s2.as_mut_slice();
        let mut e_start = 0usize;
        while nc_cursor_has_more_1387_ir(e_start as u64, NC_NUM_EXPERTS_SSOT as u64) {
            let count = chunk_e.min(NC_MOE_EXPERTS - e_start);
            let (w_part, w_next) = w_rem.split_at_mut(count * w_stride);
            let (s_part, s_next) = s_rem.split_at_mut(count * s_stride);
            let (s2_part, s2_next) = s2_rem.split_at_mut(count);
            w_rem = w_next;
            s_rem = s_next;
            s2_rem = s2_next;
            let slice_refs = &refs[e_start..e_start + count];
            let exact_ref = &exact_total;
            let clamped_ref = &clamped_total;
            scope.spawn(move || {
                let mut ex = 0u64;
                let mut cl = 0u64;
                for i in 0..count {
                    let (w_src, s_src) = slice_refs[i];
                    w_part[i * w_stride..(i + 1) * w_stride].copy_from_slice(w_src);
                    let (s2, e_cnt, c_cnt) = pack_mxfp4_scales_to_nvfp4_half_rate(
                        s_src,
                        &mut s_part[i * s_stride..(i + 1) * s_stride],
                    );
                    s2_part[i] = s2;
                    ex += e_cnt;
                    cl += c_cnt;
                }
                exact_ref.fetch_add(ex, Ordering::Relaxed);
                clamped_ref.fetch_add(cl, Ordering::Relaxed);
            });
            e_start += count;
        }
    });

    Ok((
        all_w,
        all_s,
        all_s2,
        exact_total.load(Ordering::Relaxed),
        clamped_total.load(Ordering::Relaxed),
    ))
}

pub(crate) fn pack_moe_experts_storage(
    ctx: &Arc<CudaContextHandle>,
    st: &ShardedSafeTensors,
    layer_idx: usize,
    cache_slots: usize,
    max_elastic_slots: usize,
    enable_elastic_vmm: bool,
) -> Result<(NcExpertStorage, usize, u64, u64), String> {
    let prefix = format!("layers.{layer_idx}");
    let (w1_d, w1_s, w1_s2, ex1, cl1) = pack_moe_experts_host_prefix(
        st,
        &prefix,
        "w1",
        NC_MOE_HIDDEN,
        NC_MOE_LATENT / 2,
        NC_MOE_LATENT / 32,
    )?;
    let (w2_d, w2_s, w2_s2, ex2, cl2) = pack_moe_experts_host_prefix(
        st,
        &prefix,
        "w2",
        NC_MOE_LATENT,
        NC_MOE_HIDDEN / 2,
        NC_MOE_HIDDEN / 32,
    )?;
    if nc_offload_all_resident_1387_ir(cache_slots as u64) {
        let s2_w1 =
            unsafe { core::slice::from_raw_parts(w1_s2.as_ptr().cast::<u8>(), w1_s2.len() * 4) };
        let s2_w2 =
            unsafe { core::slice::from_raw_parts(w2_s2.as_ptr().cast::<u8>(), w2_s2.len() * 4) };
        let d_w1 = DeviceBuf::from_host_bytes(ctx, &w1_d)?;
        let d_s1 = DeviceBuf::from_host_bytes(ctx, &w1_s)?;
        let d_s1_2 = DeviceBuf::from_host_bytes(ctx, s2_w1)?;
        let d_w2 = DeviceBuf::from_host_bytes(ctx, &w2_d)?;
        let d_s2 = DeviceBuf::from_host_bytes(ctx, &w2_s)?;
        let d_s2_2 = DeviceBuf::from_host_bytes(ctx, s2_w2)?;
        let vram_bytes = d_w1.byte_len
            + d_s1.byte_len
            + d_s1_2.byte_len
            + d_w2.byte_len
            + d_s2.byte_len
            + d_s2_2.byte_len;
        Ok((
            NcExpertStorage::Resident {
                w1_data: d_w1,
                w1_scale: d_s1,
                w1_scale2: d_s1_2,
                w2_data: d_w2,
                w2_scale: d_s2,
                w2_scale2: d_s2_2,
            },
            vram_bytes,
            ex1 + ex2,
            cl1 + cl2,
        ))
    } else {
        let off = NcOffloadedExpertLayer::from_host_packed_elastic(
            ctx,
            cache_slots,
            max_elastic_slots,
            enable_elastic_vmm,
            &w1_d,
            &w1_s,
            &w1_s2,
            &w2_d,
            &w2_s,
            &w2_s2,
        )?;
        let vram_bytes = off.physical_vram_bytes();
        Ok((
            NcExpertStorage::Offloaded(Box::new(off)),
            vram_bytes,
            ex1 + ex2,
            cl1 + cl2,
        ))
    }
}

/// Host-RAM (~24.6 MiB, `+0 B` VRAM) snapshot of NemoChonk's 32-layer GDP recurrent state
/// for `0-ULP` multi-turn `C=1` Prefix Reuse (`#1353`) while retaining the 8-layer DSA KV cache in VRAM.
pub struct NemoChonkPrefixSnapshot {
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub mtp_kv_pos: usize,
    pub prompt_history: Vec<u32>,
    pub gdp_states: Vec<Vec<u8>>,
    pub gdp_conv: Vec<Vec<u8>>,
    pub last_h_raw: Vec<u8>,
    pub last_h_norm: Vec<u8>,
}

/// Issue `#1425`: Complete multi-session Host-RAM snapshot of NemoChonk (`32L` GDP `ExactFp32` +
/// conv + `last_h` + `8L` DSA KV `[0..pos)` + optional MTP KV `[0..mtp_kv_pos)`).
/// When DSA KV is BF16 (`!kv_int8`), the KV payload is `0-ULP` compressed with `ExpPack`.
pub struct NemoChonkFullSessionSnapshot {
    pub gdp: NemoChonkPrefixSnapshot,
    pub kv_int8: bool,
    pub kv_compressed: bool,
    pub has_mtp_kv: bool,
    pub raw_kv_bytes: usize,
    pub stored_bytes: usize,
    pub kv_payload: Vec<u8>,
    pub kv_scales_raw: Vec<u8>, // non-empty only when kv_int8 == true
}

impl crate::prefix_park::ParkedSnapshot for NemoChonkFullSessionSnapshot {
    #[inline]
    fn stored_bytes(&self) -> usize {
        self.stored_bytes
    }

    #[inline]
    fn snap_pos(&self) -> usize {
        self.gdp.pos
    }

    #[inline]
    fn is_pure_prefill(&self) -> bool {
        self.gdp.pos > 0 && self.gdp.pos == self.gdp.tokens.len()
    }
}

/// Issue `#1385`: Prefix-snapshot Host⇄Device copy transport mode (Arms A / B / C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcPrefixCopyMode {
    /// Arm A: Legacy 66× pageable `Vec<u8>` alloc + 66× sync D2H / 66× fenced H2D.
    LegacySync = 0,
    /// Arm B: 1× reusable `PinnedHostBuf` (`31,672,320 B`) + 66× async copies on `compute_stream` + 1× sync.
    PinnedAsync = 1,
    /// Arm C: 1× reusable `PinnedHostBuf` (`31,672,320 B`) + 1× `cuMemcpyBatchAsync(_v2)` + 1× sync (auto-falls back to B if driver lacks symbol).
    PinnedBatch = 2,
}

impl NcPrefixCopyMode {
    pub fn from_env() -> Self {
        match std::env::var("LEANSONIC_NC_PREFIX_COPY_MODE")
            .unwrap_or_else(|_| "auto".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "legacy" | "a" | "sync" => Self::LegacySync,
            "pinned" | "b" | "async" => Self::PinnedAsync,
            "batch" | "c" => Self::PinnedBatch,
            _ => Self::PinnedBatch,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::LegacySync => "A(legacy)",
            Self::PinnedAsync => "B(pinned_async)",
            Self::PinnedBatch => "C(pinned_batch)",
        }
    }
}

/// Issue `#1385`: Detailed per-transfer telemetry separating CPU issue, wait, GPU event, and first-pin time.
#[derive(Debug, Default, Clone, Copy)]
pub struct NcPrefixTransferTiming {
    pub first_pin_ns: u64,
    pub issue_ns: u64,
    pub wait_ns: u64,
    pub total_ns: u64,
    pub gpu_event_ns: u64,
    pub mode_used: Option<NcPrefixCopyMode>,
}

/// Issue `#1385`: Single reusable pinned-host slot (`31,672,320 B` = `30.205 MiB`, `+0 B` VRAM)
/// holding the 66 contiguous NemoChonk prefix regions (`32 GDP + 32 conv + last_h_raw + last_h_norm`).
///
/// Overwrite atomicity: `snapshot_prefix_into_slot` invalidates `valid` BEFORE issuing D2H and
/// republishes `(tokens, pos, mtp_kv_pos, prompt_history)` ONLY after DMA completion succeeds.
pub struct NemoChonkPinnedPrefixSlot {
    pub(crate) buf: Option<PinnedHostBuf>,
    pub valid: bool,
    pub tokens: Vec<u32>,
    pub pos: usize,
    pub mtp_kv_pos: usize,
    pub prompt_history: Vec<u32>,
    pub last_mode: Option<NcPrefixCopyMode>,
    /// Issue `#1390`: Prompt-end greedy first token ID captured from cold prefill (`+0 B` VRAM).
    pub first_tok: Option<u32>,
    /// Issue `#1390`: True iff this snapshot originated directly from a cold prefill (`mode == 0`).
    pub from_cold: bool,
    /// Issue `#1390`: Effective MTP enablement used during the cold prefill that produced this slot.
    pub mtp_enabled: bool,
    /// Issue `#1390`: True iff the producing request was unconstrained greedy (no grammar/budget/tools/sampling).
    pub unconstrained_greedy: bool,
    /// Issue `#1390`: Monotonic engine KV generation counter preventing cross-generation stale hits.
    pub engine_gen: u64,
    /// Issue `#1390`: Flipped to `true` ONLY after the producing request completed cleanly without cancel/error.
    pub prev_completed_ok: bool,
    /// Issue `#1568`: Monotonic `NemoChonkGpuEngine::gpu_state_gen` at the moment the live GPU
    /// 66 GDP regions matched this pinned slot (`0` = unbound/stale).
    pub live_gpu_gen: u64,
    /// Issue `#1568`: `ssm_parity` recorded when `live_gpu_gen` was bound.
    pub live_ssm_parity: usize,
    /// Issue `#1568`: FNV-1a digest of the 66 active GPU buffer pointers when `live_gpu_gen` was bound.
    pub live_gdp_ptr_digest: u64,
    /// Issue `#1568`: Single-use latch set ONLY after clean non-cancelled `clamped max_new == 1`
    /// completion with unchanged `gpu_state_gen == live_gpu_gen`. Consumed before each request.
    pub live_gdp_reusable: bool,
}

impl Default for NemoChonkPinnedPrefixSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl NemoChonkPinnedPrefixSlot {
    pub fn new() -> Self {
        Self {
            buf: None,
            valid: false,
            tokens: Vec::new(),
            pos: 0,
            mtp_kv_pos: 0,
            prompt_history: Vec::new(),
            last_mode: None,
            first_tok: None,
            from_cold: false,
            mtp_enabled: false,
            unconstrained_greedy: false,
            engine_gen: 0,
            prev_completed_ok: false,
            live_gpu_gen: 0,
            live_ssm_parity: 0,
            live_gdp_ptr_digest: 0,
            live_gdp_reusable: false,
        }
    }

    /// Hide any previous generation immediately (before overwriting the single pinned buffer or on reset/cancel).
    pub fn invalidate(&mut self) {
        self.valid = false;
        self.tokens.clear();
        self.pos = 0;
        self.mtp_kv_pos = 0;
        self.prompt_history.clear();
        self.first_tok = None;
        self.from_cold = false;
        self.mtp_enabled = false;
        self.unconstrained_greedy = false;
        self.engine_gen = 0;
        self.prev_completed_ok = false;
        self.live_gpu_gen = 0;
        self.live_ssm_parity = 0;
        self.live_gdp_ptr_digest = 0;
        self.live_gdp_reusable = false;
    }

    /// Issue `#1568`: Bind live GPU generation/parity/buffer digest to this slot after save or full restore.
    #[inline]
    pub fn bind_live_gpu(&mut self, gpu_gen: u64, ssm_parity: usize, ptr_digest: u64) {
        if self.valid && gpu_gen > 0 {
            self.live_gpu_gen = gpu_gen;
            self.live_ssm_parity = ssm_parity;
            self.live_gdp_ptr_digest = ptr_digest;
        } else {
            self.live_gpu_gen = 0;
            self.live_ssm_parity = 0;
            self.live_gdp_ptr_digest = 0;
        }
        self.live_gdp_reusable = false;
    }

    /// Issue `#1568`: Atomically consume and clear the single-use live-GPU reuse latch before execution.
    #[inline]
    pub fn take_live_gdp_reusable(&mut self) -> bool {
        let was = self.live_gdp_reusable;
        self.live_gdp_reusable = false;
        was
    }

    /// Issue `#1568`: Re-publish live-GPU reuse latch ONLY after clean `max_new == 1` completion.
    #[inline]
    pub fn publish_live_gdp_reusable(&mut self, eligible: bool) {
        self.live_gdp_reusable = self.valid && self.live_gpu_gen > 0 && eligible;
    }

    /// Issue `#1390`: Atomically associate exact-resend provenance metadata AFTER DMA completion.
    /// Leaves `prev_completed_ok = false` until `mark_prev_completed_ok(true)` is called upon clean completion.
    pub fn publish_exact_resend_meta(
        &mut self,
        first_tok: u32,
        from_cold: bool,
        mtp_enabled: bool,
        unconstrained_greedy: bool,
        engine_gen: u64,
    ) {
        if self.valid {
            self.first_tok = Some(first_tok);
            self.from_cold = from_cold;
            self.mtp_enabled = mtp_enabled;
            self.unconstrained_greedy = unconstrained_greedy;
            self.engine_gen = engine_gen;
            self.prev_completed_ok = false;
        }
    }

    /// Issue `#1390`: Mark whether the request that produced/reused this slot completed cleanly.
    #[inline]
    pub fn mark_prev_completed_ok(&mut self, ok: bool) {
        self.prev_completed_ok = self.valid && ok;
    }

    pub fn is_pinned_allocated(&self) -> bool {
        self.buf.is_some()
    }

    pub fn pinned_bytes(&self) -> usize {
        self.buf.as_ref().map_or(0, |b| b.byte_len)
    }

    /// Read a byte copy of all 66 regions (for Gate 3 differential comparison against Arm A).
    pub fn export_legacy_copy(&self) -> Option<NemoChonkPrefixSnapshot> {
        use crate::generated_low_ir::{
            nc_prefix_region_len_1385_ir, nc_prefix_region_offset_1385_ir,
        };
        if !self.valid {
            return None;
        }
        let buf = self.buf.as_ref()?;
        let slice = unsafe { core::slice::from_raw_parts(buf.host_ptr, buf.byte_len) };
        let mut gdp_states = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        for i in 0..NC_GDP_LAYERS_SSOT as u64 {
            let off = nc_prefix_region_offset_1385_ir(i) as usize;
            let len = nc_prefix_region_len_1385_ir(i) as usize;
            gdp_states.push(slice[off..off + len].to_vec());
        }
        let mut gdp_conv = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        for i in (NC_GDP_LAYERS_SSOT as u64)..((NC_GDP_LAYERS_SSOT * 2) as u64) {
            let off = nc_prefix_region_offset_1385_ir(i) as usize;
            let len = nc_prefix_region_len_1385_ir(i) as usize;
            gdp_conv.push(slice[off..off + len].to_vec());
        }
        let off64 = nc_prefix_region_offset_1385_ir(64) as usize;
        let len64 = nc_prefix_region_len_1385_ir(64) as usize;
        let off65 = nc_prefix_region_offset_1385_ir(65) as usize;
        let len65 = nc_prefix_region_len_1385_ir(65) as usize;
        Some(NemoChonkPrefixSnapshot {
            tokens: self.tokens.clone(),
            pos: self.pos,
            mtp_kv_pos: self.mtp_kv_pos,
            prompt_history: self.prompt_history.clone(),
            gdp_states,
            gdp_conv,
            last_h_raw: slice[off64..off64 + len64].to_vec(),
            last_h_norm: slice[off65..off65 + len65].to_vec(),
        })
    }
}

/// Issue `#1398`: Single-token output projection requirement decoupled from `use_dev_state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NcOutputProjMode {
    None,
    GreedyIdOnly,
    FullLogits,
}

impl NcOutputProjMode {
    #[inline]
    pub(crate) fn to_u64(self) -> u64 {
        match self {
            Self::None => NC_OUT_PROJ_NONE_1398_SSOT,
            Self::GreedyIdOnly => NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
            Self::FullLogits => NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
        }
    }
}

pub struct NemoChonkGpuEngine {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) fns: NcKernelFns,
    pub(crate) max_ctx: usize,
    pub(crate) pos: usize,
    // Root weights
    pub(crate) tok_embd: NcTokEmbedStorage, // [262144, 3072] BF16 (VRAM on 72GB, HostMapped on <=32GB!)
    pub(crate) final_norm_w: DeviceBuf,     // [3072] BF16
    pub(crate) final_read_w: [f32; 3],
    pub(crate) output_weight: NcLinearWeight, // [262144, 3072] BF16 / MXFP8 / NVFP4
    pub(crate) cert_head: Option<cert_head::NcCertHeadGpu>, // Issue #1388: 0-ULP Cauchy-Schwarz Certified LM Head
    pub(crate) cert_head_enabled: bool,
    pub(crate) cert_head_non_graph_enabled: bool, // Issue #1398: non-graph GreedyIdOnly CertHead (`pos >= 2048` / `--no-graph`)
    pub(crate) cert_head_force_overflow: bool, // Issue #1398: Gate 5 forced-overflow test hook (`fault_mode=7`)
    pub(crate) logits_valid: bool, // Issue #1398: fail-closed validity flag for `logits_f32` / `argmax_vals`
    pub(crate) diag_graph_cert_head_steps: u64,
    pub(crate) diag_non_graph_cert_head_steps: u64,
    pub(crate) diag_full_vocab_steps: u64,
    #[allow(dead_code)]
    pub(crate) dense_quant: NcDenseQuantMode,
    pub(crate) dequant_bf16_scratch: Option<DeviceBuf>, // [18528, 3072] BF16 (~108.6 MiB) for quantized prefill TC
    pub(crate) out_margin_dev: DeviceBuf, // [1] F32 top1-top2 margin for Adaptive MTP Depth
    pub(crate) blocks: Vec<NcBlockGpu>,
    // Recurrent GDP states (32 layers)
    pub(crate) gdp_conv_states: Vec<DeviceBuf>, // each [16896, 3] F32
    pub(crate) gdp_states: Vec<DeviceBuf>, // each [24, 64, 128] F32 (768 KiB x 32 = 24 MiB exact)
    // DSA KV + Indexer K caches (8 layers; BF16 for <=8K default, INT8 for >8K/64K!)
    pub(crate) kv_int8: bool,
    pub(crate) dsa_kv: Vec<NcDsaKvLayer>,
    pub(crate) idx_hist_single: DeviceBuf, // [2048] U32 for 0-host-sync GPU Radix Top-2048 decode!
    pub(crate) idx_par_topk_scratch: DeviceBuf, // Issue #1404: 8,256 B (< 16 KiB) chunk-parallel Top-2048 scratch
    pub(crate) dsa_par_topk_enabled: bool, // Issue #1404: chunk-parallel Pass-2 Top-2048 toggle (default ON)
    pub(crate) dsa_pass1_single_16x4_enabled: bool, // Issue #1416: 16-key x 4-head single-row INT8 Pass 1 toggle
    // Scratch buffers (sized for `NC_PREFILL_CHUNK = 64`; decode uses row 0)
    pub(crate) d_pos_dev: DeviceBuf,           // [1] I32
    pub(crate) prefill_tok_ids_dev: DeviceBuf, // [64] U32
    pub(crate) streams_buf: DeviceBuf,         // [64, 3, 3072] F32
    pub(crate) x_buf: DeviceBuf,               // [64, 3072] BF16
    pub(crate) shortcut_buf: DeviceBuf,        // [64, 3072] BF16
    pub(crate) update_buf: DeviceBuf,          // [64, 3072] F32
    pub(crate) gdp_in_buf: DeviceBuf,          // [64, 18528] F32
    pub(crate) gdp_conv_out: DeviceBuf,        // [64, 16896] F32
    pub(crate) gdp_out_bf16: DeviceBuf,        // [64, 1536] BF16
    pub(crate) dsa_qkv_buf: DeviceBuf,         // [128, 4608] F32
    pub(crate) dsa_out_bf16: DeviceBuf,        // [128, 4096] BF16
    pub(crate) dsa_split_o: DeviceBuf,         // [8, 16, 256] F32
    pub(crate) dsa_split_ml: DeviceBuf,        // [8, 16, 2] F32
    pub(crate) idx_k_raw: DeviceBuf,           // [64, 128] F32
    pub(crate) idx_q_norm: DeviceBuf,          // [3072] BF16
    pub(crate) idx_q_buf: DeviceBuf,           // [512] F32
    pub(crate) idx_w_buf: DeviceBuf,           // [4] F32
    pub(crate) idx_scores: DeviceBuf,          // [max_ctx] F32
    pub(crate) idx_topk_dev: DeviceBuf,        // [2048] I32
    pub(crate) dense_mid_f32: DeviceBuf,       // [64, 12288] F32 (cuBLASLt prefill output)
    pub(crate) dense_mid_bf16: DeviceBuf,      // [64, 12288] BF16
    pub(crate) moe_gate_down: DeviceBuf,       // [64, 1280] F32
    pub(crate) moe_top_ids: DeviceBuf,         // [64, 10] I32
    pub(crate) moe_top_weights: DeviceBuf,     // [64, 10] F32
    pub(crate) moe_mid_f16: DeviceBuf,         // [64, 10, 4096] FP16
    pub(crate) moe_w2_part_f32: DeviceBuf,     // [64, 10, 768] F32
    pub(crate) moe_out_lat_bf16: DeviceBuf,    // [64, 768] BF16
    pub(crate) moe_uniq_ids: DeviceBuf,        // [40] I32 (dedup verify MoE B<=4)
    pub(crate) moe_uniq_mask: DeviceBuf,       // [40] U32
    pub(crate) moe_uniq_slots: DeviceBuf,      // [40] U32
    pub(crate) logits_f32: DeviceBuf,          // [262144] F32
    pub(crate) argmax_vals: DeviceBuf,         // [256] F32
    pub(crate) argmax_ids: DeviceBuf,          // [256] U32
    pub(crate) out_tok_dev: DeviceBuf,         // [1] U32
    // Batched BF16 + NVFP4 Tensor Core GEMM backends (`libcublasLt`, sharing `lt_ws`)
    pub(crate) cublaslt: Option<CublasLtBf16>,
    pub(crate) cublaslt_nvfp4: Option<CublasLtNvfp4>,
    pub(crate) lt_ws: Option<DeviceBuf>,
    // Full-step CUDA Graph capture for B=1 decode (`pos < NC_DSA_TOPK`, resident mode only)
    pub(crate) use_graph: bool,
    pub(crate) decode_graph: Option<CapturedGraphExec>,
    // 2-parity CUDA Graph capture for speculative verify (`B in 2..=4`, mode in {Naive, DualSlot}, parity in {0, 1})
    pub(crate) use_verify_graph: bool,
    // Issue #1292: share INT8 DSA Lightning Indexer Pass 1 key reads across up to B=4 verify rows (0 B extra VRAM).
    pub(crate) verify_idx_share: bool,
    // Issue #1297: zero-weight Repeat/Periodic-Cycle/Constant-Step/Periodic-Step pattern extrapolation + wide verify.
    pub(crate) pattern_extrap: bool,
    // Issue #1678: two-stage wide (`B <= 32`) prompt+output SuffixDrafter + gapped template speculative decode.
    pub(crate) wide_suffix_1678: bool,
    // Issue #1331: 4-step KV prefetch unrolling for Split-KV DSA MQA decode (default true, 0-ULP exact).
    pub(crate) mqa_prefetch_u4: bool,
    // Issue #1350: load-time cached hot-path env toggles (0 getenv calls in prefill/decode loops).
    pub(crate) use_wy_gdp: bool,
    pub(crate) pattern_max_b_override: Option<usize>,
    pub(crate) mtp_depth: usize,
    pub(crate) mtp_adaptive_tau: f32,
    // Issue #1346 / #1339: batched B-row Split-KV INT8 MQA u4 + merge in long-context MTP verify (0 B extra VRAM).
    pub(crate) verify_mqa_batch: bool,
    // Issue #1364: row-parallel grid=(B,1,1) Pass-2 deterministic Top-2048 launch inside use_mqa_batch (32 -> 8 launches/step).
    pub(crate) verify_pass2_batch: bool,
    // Issue #1344: 8-row K-split NVFP4 LM Head (`0`=4r default, `1`=8r K-split, `2`=8r K-split+XOR).
    pub(crate) nvfp4_lmhead_8r_mode: u8,
    pub(crate) prefill_early_stop: bool,
    // Issue #1433 (Part B kept; Part C reverted): Block-39 last-block tail-subbatch pruning
    // (updates GDP/conv state on ALL rows, restricts GDP out-proj/wide_write & Dense to final tail).
    pub(crate) last_block_tail_prune_1433: bool,
    // Issue #1349: defer serial B=1 MTP KV sync during pattern steps and batch-flush on native MTP resume (0 B extra VRAM).
    pub(crate) mtp_defer_sync: bool,
    // Issue #1421: GPU-chained fixed-depth MTP draft -> verify (`0` = Arm A legacy, `1` = Arm B 1-sync GPU chain, `2` = Arm C skip margin D2H only).
    pub(crate) mtp_gpu_chain_mode: u8,
    pub(crate) mtp_chain_pinned: Option<PinnedHostBuf>,
    pub(crate) mtp_chain_pinned_in_flight: bool,
    pub(crate) mtp_chain_fault_inject: Option<(usize, u32)>,
    pub(crate) pending_mtp_h: Vec<u8>,
    pub(crate) pending_mtp_toks: Vec<u32>,
    pub(crate) pending_mtp_h_is_bf16: bool,
    pub(crate) prompt_history: Vec<u32>,
    pub(crate) ssm_parity: usize,
    /// Issue `#1568`: Strictly monotonic generation bumped on EVERY GPU GDP / pos / parity / MTP mutation.
    pub(crate) gpu_state_gen: u64,
    pub(crate) verify_graphs: [[[Option<CapturedGraphExec>; 2]; 2]; 3],
    // Phase 2 (`#1270`) + `#1303`: Offload Clock-LFU runtime, Live OS Elastic VRAM controller,
    // DualSlotReplaySSM verify checkpoint, and Native 3-Token MTP
    pub(crate) cache_slots_per_layer: usize,
    pub(crate) elastic_vram: Option<NcElasticVramController>,
    pub(crate) offload_rt: Option<NcOffloadRuntime>,
    pub(crate) verify_ckpt: Option<NcGdpVerifyCkpt>,
    pub(crate) mtp: Option<NcMtpLayerGpu>,
    pub(crate) last_h_raw_f32: DeviceBuf, // [3072] F32 last pre-norm readout for MTP seeding
    pub(crate) last_h_norm_bf16: DeviceBuf, // [3072] BF16 last post-norm readout for MTP seeding
    pub(crate) prefill_h_raw_f32: DeviceBuf, // [NC_PREFILL_CHUNK, 3072] F32 for MTP prompt KV prefill
    pub(crate) prefill_h_norm_bf16: DeviceBuf, // [NC_PREFILL_CHUNK, 3072] BF16 for MTP prompt KV prefill
    pub(crate) mtp_kv_pos: usize, // number of committed tokens currently in MTP DSA KV cache
    // Stage 4: Lazy macro-chunk mxf4nvf4 TC prefill scratch (`16K` / `64K`!)
    pub(crate) macro_prefill: Option<NcMacroPrefillScratch>,
    // Issue #1680: Multi-slot (`C = 2..16`) per-slot GDP/DSA state pool & graph cache
    pub(crate) multislot_pool: Option<multislot::NcMultiSlotPool>,
}

unsafe impl Send for NemoChonkGpuEngine {}

impl NemoChonkGpuEngine {
    pub fn load_from_dir_with_cuda(
        dir: &Path,
        max_ctx: usize,
        nc_cuda_src: &str,
        cert_cuda_src: &str,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let device_ordinal = std::env::var("LEANSONIC_GPU")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let ctx = CudaContextHandle::init(device_ordinal)?;
        let fns = NcKernelFns::compile_from_src(&ctx, nc_cuda_src)?;
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("ShardedSafeTensors::open_dir: {e}"))?;

        let params_raw = std::fs::read_to_string(dir.join("params.json"))
            .map_err(|e| format!("read params.json: {e}"))?;
        let pat_key = "\"hybrid_layer_pattern\"";
        let pat_start = params_raw
            .find(pat_key)
            .ok_or("params.json missing hybrid_layer_pattern")?
            + pat_key.len();
        let pat_rest = params_raw[pat_start..].trim_start();
        let pat_rest = pat_rest
            .strip_prefix(':')
            .ok_or("bad hybrid_layer_pattern")?
            .trim_start();
        let pat_rest = pat_rest
            .strip_prefix('"')
            .ok_or("bad hybrid_layer_pattern quote")?;
        let pat_end = pat_rest
            .find('"')
            .ok_or("unterminated hybrid_layer_pattern")?;
        let pattern = &pat_rest[..pat_end];
        let plan = parse_hybrid_pattern(pattern)?;

        let (_free_init, total_vram_init) = ctx.mem_info().unwrap_or((0, 0));
        let is_16gb_tier = nc_16gb_tier_active_1303_ir(total_vram_init as u64);
        let host_embed = matches!(
            std::env::var("LEANSONIC_NC_HOST_EMBED").as_deref(),
            Ok("1") | Ok("true")
        ) || (total_vram_init > 0
            && total_vram_init <= 40 * 1024 * 1024 * 1024
            && !matches!(
                std::env::var("LEANSONIC_NC_HOST_EMBED").as_deref(),
                Ok("0") | Ok("false")
            ));
        let dense_quant = NcDenseQuantMode::from_env(total_vram_init as u64);

        // Load root weights
        let (tok_embd, tok_embd_vram) = NcTokEmbedStorage::from_host_bytes(
            &ctx,
            st.get("tok_embeddings.weight")
                .ok_or("missing tok_embeddings.weight")?
                .data,
            host_embed,
        )?;
        let final_norm_bytes = st.get("norm.weight").ok_or("missing norm.weight")?.data;
        let final_norm_hint: Vec<f32> = final_norm_bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect();
        let final_norm_w = DeviceBuf::from_host_bytes(&ctx, final_norm_bytes)?;
        let final_read_w = load_read_weights(&st, "wide_residual_readout.read_logit")?;
        let output_weight = NcLinearWeight::from_bf16_bytes(
            &ctx,
            st.get("output.weight").ok_or("missing output.weight")?.data,
            None,
            NC_VOCAB,
            NC_DIM,
            dense_quant,
            true,
        )?;

        let mut weight_bytes = tok_embd_vram + final_norm_w.byte_len + output_weight.vram_bytes();
        let load_mtp = !matches!(
            std::env::var("LEANSONIC_NC_DISABLE_MTP").as_deref(),
            Ok("1") | Ok("true")
        ) && st.get("mtp_linear.weight").is_some();
        let n_moe_total = NC_MOE_LAYERS + usize::from(load_mtp);
        let kv_int8 = match std::env::var("LEANSONIC_NC_KV_INT8").as_deref() {
            Ok("1") | Ok("true") => true,
            Ok("0") | Ok("false") => false,
            _ => max_ctx > 8192 || is_16gb_tier,
        };
        let (free_after_root, _) = ctx.mem_info().unwrap_or((0, 0));
        // Reserve non-expert block weights + KV/GDP/scratch scaled accurately to dense_quant & max_ctx!
        let kv_reserve_extra: usize = if max_ctx > NC_KV_RESERVE_THRESHOLD_1387_SSOT {
            let per_tok = if kv_int8 {
                NC_KV_BYTES_PER_TOK_INT8_1387_SSOT
            } else {
                NC_KV_BYTES_PER_TOK_BF16_1387_SSOT
            };
            (9 * max_ctx * per_tok).saturating_sub(90 * 1024 * 1024)
        } else {
            0
        };
        let non_expert_reserve_bytes: usize = match dense_quant {
            NcDenseQuantMode::Bf16 => 7_000 * 1024 * 1024 + kv_reserve_extra,
            NcDenseQuantMode::Mxfp8 => 5_850 * 1024 * 1024 + kv_reserve_extra,
            NcDenseQuantMode::Nvfp4 | NcDenseQuantMode::Nvfp4TrunkFp8Head => {
                // Measured on `RTX 5070 Ti 16 GB`: dense trunk + scratch + lt_ws + verify_ckpt ≈ 2.48 GiB.
                2_480 * 1024 * 1024 + kv_reserve_extra
            }
        };
        let offload_headroom_bytes =
            nc_offload_headroom_for_vram_1303_ir(total_vram_init as u64) as usize;
        let est_vram_for_experts = free_after_root.saturating_sub(non_expert_reserve_bytes);
        let cache_slots_per_layer = compute_cache_slots_per_layer(
            est_vram_for_experts,
            n_moe_total,
            offload_headroom_bytes,
        );
        // Compute theoretical VMM VA ceiling from `total_vram_init` so if external apps release
        // VRAM after startup, Elastic VRAM (`#1303`) can regrow beyond launch slots!
        let elastic_vram_cfg = if !nc_offload_all_resident_1387_ir(cache_slots_per_layer as u64) {
            let total_est_experts = total_vram_init
                .saturating_sub(weight_bytes + non_expert_reserve_bytes + 512 * 1024 * 1024);
            let max_by_total = compute_cache_slots_per_layer(
                total_est_experts,
                n_moe_total,
                offload_headroom_bytes,
            )
            .max(cache_slots_per_layer);
            Some(NcElasticVramConfig::from_env(
                ctx.vmm_granule_bytes().is_some(),
                cache_slots_per_layer,
                max_by_total,
            ))
        } else {
            None
        };
        let enable_elastic_vmm = elastic_vram_cfg.is_some_and(|c| c.enabled);
        let max_elastic_slots = elastic_vram_cfg
            .map(|c| c.max_slots)
            .unwrap_or(cache_slots_per_layer);
        let mut exact_blocks_total = 0u64;
        let mut clamped_blocks_total = 0u64;
        let mut gdp_count = 0usize;
        let mut dsa_count = 0usize;
        let mut moe_count = 0usize;
        let mut blocks = Vec::with_capacity(plan.len());

        for pb in plan.iter().take(NC_NUM_BLOCKS_SSOT) {
            let ml = pb.mixer_layer;
            let attn_conn = load_wide_conn(&st, &format!("layers.{ml}.attention_connection"))?;
            let attn_norm_w = DeviceBuf::from_host_bytes(
                &ctx,
                st.get(&format!("layers.{ml}.attention_norm.weight"))
                    .ok_or_else(|| format!("missing layers.{ml}.attention_norm.weight"))?
                    .data,
            )?;
            weight_bytes += attn_norm_w.byte_len;

            let mixer = if pb.is_gdp {
                let idx = gdp_count;
                gdp_count += 1;
                let wq = st
                    .get(&format!("layers.{ml}.attention.wq.weight"))
                    .ok_or("missing gdp wq")?
                    .data;
                let wk_raw = st
                    .get(&format!("layers.{ml}.attention.wk.weight"))
                    .ok_or("missing gdp wk")?
                    .data;
                let wv_raw = st
                    .get(&format!("layers.{ml}.attention.wv.weight"))
                    .ok_or("missing gdp wv")?
                    .data;
                let wg = st
                    .get(&format!("layers.{ml}.attention.wo_gate.weight"))
                    .ok_or("missing gdp wo_gate")?
                    .data;
                let wbeta_raw = st
                    .get(&format!("layers.{ml}.attention.w_beta.weight"))
                    .ok_or("missing gdp w_beta")?
                    .data;
                let wdec = st
                    .get(&format!("layers.{ml}.attention.w_decay.weight"))
                    .ok_or("missing gdp w_decay")?
                    .data;

                let wk = reorder_gdp_hr_bf16(wk_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DK, NC_DIM);
                let wv = reorder_gdp_hr_bf16(wv_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DV, NC_DIM);
                let wbeta = reorder_gdp_hr_bf16(wbeta_raw, NC_GDP_HEADS, NC_GDP_R, 1, NC_DIM);

                let mut w_in_host = Vec::with_capacity(NC_GDP_IN_ROWS * NC_DIM * 2);
                w_in_host.extend_from_slice(wq);
                w_in_host.extend_from_slice(&wk);
                w_in_host.extend_from_slice(&wv);
                w_in_host.extend_from_slice(wg);
                w_in_host.extend_from_slice(&wbeta);
                w_in_host.extend_from_slice(wdec);
                let w_in = NcLinearWeight::from_bf16_bytes(
                    &ctx,
                    &w_in_host,
                    None,
                    NC_GDP_IN_ROWS,
                    NC_DIM,
                    dense_quant,
                    false,
                )?;

                let qc = st
                    .get(&format!("layers.{ml}.attention.q_conv1d.weight"))
                    .ok_or("missing q_conv1d")?
                    .data;
                let kc_raw = st
                    .get(&format!("layers.{ml}.attention.k_conv1d.weight"))
                    .ok_or("missing k_conv1d")?
                    .data;
                let vc_raw = st
                    .get(&format!("layers.{ml}.attention.v_conv1d.weight"))
                    .ok_or("missing v_conv1d")?
                    .data;
                let kc =
                    reorder_gdp_hr_bf16(kc_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DK, NC_GDP_CONV_K);
                let vc =
                    reorder_gdp_hr_bf16(vc_raw, NC_GDP_HEADS, NC_GDP_R, NC_GDP_DV, NC_GDP_CONV_K);
                let mut conv_host = Vec::with_capacity(NC_GDP_CONV_CH * NC_GDP_CONV_K * 2);
                conv_host.extend_from_slice(qc);
                conv_host.extend_from_slice(&kc);
                conv_host.extend_from_slice(&vc);
                let conv_w = DeviceBuf::from_host_bytes(&ctx, &conv_host)?;

                let a_log = bf16_bytes_to_f32_vec(
                    st.get(&format!("layers.{ml}.attention.decay.A_log"))
                        .ok_or("missing A_log")?
                        .data,
                );
                let neg_exp_a_vec: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
                let dt_bias_vec = bf16_bytes_to_f32_vec(
                    st.get(&format!("layers.{ml}.attention.decay.dt_bias"))
                        .ok_or("missing dt_bias")?
                        .data,
                );
                let neg_exp_a = DeviceBuf::from_host_bytes(&ctx, unsafe {
                    core::slice::from_raw_parts(
                        neg_exp_a_vec.as_ptr().cast::<u8>(),
                        neg_exp_a_vec.len() * 4,
                    )
                })?;
                let dt_bias = DeviceBuf::from_host_bytes(&ctx, unsafe {
                    core::slice::from_raw_parts(
                        dt_bias_vec.as_ptr().cast::<u8>(),
                        dt_bias_vec.len() * 4,
                    )
                })?;
                let o_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.o_norm.weight"))
                        .ok_or("missing o_norm")?
                        .data,
                )?;
                let wo = NcLinearWeight::from_bf16_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.wo.weight"))
                        .ok_or("missing gdp wo")?
                        .data,
                    None,
                    NC_DIM,
                    NC_GDP_V_TOTAL,
                    dense_quant,
                    false,
                )?;
                weight_bytes += w_in.vram_bytes()
                    + conv_w.byte_len
                    + neg_exp_a.byte_len
                    + dt_bias.byte_len
                    + o_norm_w.byte_len
                    + wo.vram_bytes();
                MixerGpu::Gdp(GdpMixerGpu {
                    gdp_idx: idx,
                    w_in,
                    conv_w,
                    neg_exp_a,
                    dt_bias,
                    o_norm_w,
                    wo,
                })
            } else {
                let idx = dsa_count;
                dsa_count += 1;
                let wq = st
                    .get(&format!("layers.{ml}.attention.wq.weight"))
                    .ok_or("missing dsa wq")?
                    .data;
                let wk = st
                    .get(&format!("layers.{ml}.attention.wk.weight"))
                    .ok_or("missing dsa wk")?
                    .data;
                let wv = st
                    .get(&format!("layers.{ml}.attention.wv.weight"))
                    .ok_or("missing dsa wv")?
                    .data;
                let mut qkv_host = Vec::with_capacity(wq.len() + wk.len() + wv.len());
                qkv_host.extend_from_slice(wq);
                qkv_host.extend_from_slice(wk);
                qkv_host.extend_from_slice(wv);
                let qkv_qs = match (
                    st.get(&format!("layers.{ml}.attention.wq.qscale_weight")),
                    st.get(&format!("layers.{ml}.attention.wk.qscale_weight")),
                    st.get(&format!("layers.{ml}.attention.wv.qscale_weight")),
                ) {
                    (Some(sq), Some(sk), Some(sv)) => {
                        let mut v =
                            Vec::with_capacity(sq.data.len() + sk.data.len() + sv.data.len());
                        v.extend_from_slice(sq.data);
                        v.extend_from_slice(sk.data);
                        v.extend_from_slice(sv.data);
                        Some(v)
                    }
                    _ => None,
                };
                let w_qkv = NcLinearWeight::from_bf16_bytes(
                    &ctx,
                    &qkv_host,
                    qkv_qs.as_deref(),
                    NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512,
                    NC_DIM,
                    dense_quant,
                    false,
                )?;
                let wo = NcLinearWeight::from_bf16_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.wo.weight"))
                        .ok_or("missing dsa wo")?
                        .data,
                    st.get(&format!("layers.{ml}.attention.wo.qscale_weight"))
                        .map(|t| t.data),
                    NC_DIM,
                    NC_DSA_HEADS * NC_DSA_HEAD_DIM,
                    dense_quant,
                    false,
                )?;
                let idx_wk = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.wk.weight"))
                        .ok_or("missing indexer.wk")?
                        .data,
                )?;
                let idx_k_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.k_norm.weight"))
                        .ok_or("missing indexer.k_norm.weight")?
                        .data,
                )?;
                let idx_k_norm_b = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.k_norm.bias"))
                        .ok_or("missing indexer.k_norm.bias")?
                        .data,
                )?;
                let idx_q_in_norm_w = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!(
                        "layers.{ml}.attention.indexer.q_input_norm.weight"
                    ))
                    .ok_or("missing indexer.q_input_norm.weight")?
                    .data,
                )?;
                let idx_q_in_norm_b = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.q_input_norm.bias"))
                        .ok_or("missing indexer.q_input_norm.bias")?
                        .data,
                )?;
                let idx_wq_b = NcLinearWeight::from_bf16_bytes(
                    &ctx,
                    st.get(&format!("layers.{ml}.attention.indexer.wq_b.weight"))
                        .ok_or("missing indexer.wq_b")?
                        .data,
                    st.get(&format!("layers.{ml}.attention.indexer.wq_b.qscale_weight"))
                        .map(|t| t.data),
                    NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM,
                    NC_DIM,
                    dense_quant,
                    false,
                )?;
                let idx_weights_proj = DeviceBuf::from_host_bytes(
                    &ctx,
                    st.get(&format!(
                        "layers.{ml}.attention.indexer.weights_proj.weight"
                    ))
                    .ok_or("missing indexer.weights_proj")?
                    .data,
                )?;
                weight_bytes += w_qkv.vram_bytes()
                    + wo.vram_bytes()
                    + idx_wk.byte_len
                    + idx_k_norm_w.byte_len
                    + idx_k_norm_b.byte_len
                    + idx_q_in_norm_w.byte_len
                    + idx_q_in_norm_b.byte_len
                    + idx_wq_b.vram_bytes()
                    + idx_weights_proj.byte_len;
                MixerGpu::Dsa(DsaMixerGpu {
                    dsa_idx: idx,
                    w_qkv,
                    wo,
                    idx_wk,
                    idx_k_norm_w,
                    idx_k_norm_b,
                    idx_q_in_norm_w,
                    idx_q_in_norm_b,
                    idx_wq_b,
                    idx_weights_proj,
                })
            };

            let ffn = match pb.ffn_kind {
                '-' => {
                    let fl = pb.ffn_layer;
                    let conn = load_wide_conn(&st, &format!("layers.{fl}.ffn_connection"))?;
                    let norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn_norm.weight"))
                            .ok_or("missing dense ffn_norm")?
                            .data,
                    )?;
                    let w1 = NcLinearWeight::from_bf16_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn.ffn.w1.weight"))
                            .ok_or("missing dense ffn.ffn.w1")?
                            .data,
                        st.get(&format!("layers.{fl}.ffn.ffn.w1.qscale_weight"))
                            .map(|t| t.data),
                        NC_HIDDEN_DIM,
                        NC_DIM,
                        dense_quant,
                        false,
                    )?;
                    let w2 = NcLinearWeight::from_bf16_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn.ffn.w2.weight"))
                            .ok_or("missing dense ffn.ffn.w2")?
                            .data,
                        st.get(&format!("layers.{fl}.ffn.ffn.w2.qscale_weight"))
                            .map(|t| t.data),
                        NC_DIM,
                        NC_HIDDEN_DIM,
                        dense_quant,
                        false,
                    )?;
                    weight_bytes += norm_w.byte_len + w1.vram_bytes() + w2.vram_bytes();
                    FfnGpu::Dense(DenseFfnGpu {
                        conn,
                        norm_w,
                        w1,
                        w2,
                    })
                }
                'E' => {
                    let fl = pb.ffn_layer;
                    moe_count += 1;
                    let conn = load_wide_conn(&st, &format!("layers.{fl}.ffn_connection"))?;
                    let norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.ffn_norm.weight"))
                            .ok_or("missing moe ffn_norm")?
                            .data,
                    )?;
                    let shortcut_read_w = load_read_weights(
                        &st,
                        &format!("layers.{fl}.shortcut_moe_reader.read_logit"),
                    )?;
                    let shortcut_norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shortcut_moe_pre_norm.weight"))
                            .ok_or("missing shortcut_moe_pre_norm")?
                            .data,
                    )?;
                    let gate_raw = st
                        .get(&format!("layers.{fl}.gate.weight"))
                        .ok_or("missing gate.weight")?
                        .data;
                    let down_raw = st
                        .get(&format!("layers.{fl}.routed_expert_down_proj.weight"))
                        .ok_or("missing routed_expert_down_proj")?
                        .data;
                    let mut gd_host = Vec::with_capacity(gate_raw.len() + down_raw.len());
                    gd_host.extend_from_slice(gate_raw);
                    gd_host.extend_from_slice(down_raw);
                    let w_gate_down = DeviceBuf::from_host_bytes(&ctx, &gd_host)?;
                    let router_biases = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.router_biases"))
                            .ok_or("missing router_biases")?
                            .data,
                    )?;
                    let routed_norm_w = DeviceBuf::from_host_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.routed_expert_norm.weight"))
                            .ok_or("missing routed_expert_norm")?
                            .data,
                    )?;
                    let routed_up_proj = NcLinearWeight::from_bf16_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.routed_expert_up_proj.weight"))
                            .ok_or("missing routed_expert_up_proj")?
                            .data,
                        None,
                        NC_DIM,
                        NC_MOE_LATENT,
                        dense_quant,
                        false,
                    )?;
                    let shared_w1 = NcLinearWeight::from_bf16_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shared_experts.w1.weight"))
                            .ok_or("missing shared_experts.w1")?
                            .data,
                        st.get(&format!("layers.{fl}.shared_experts.w1.qscale_weight"))
                            .map(|t| t.data),
                        NC_MOE_HIDDEN,
                        NC_DIM,
                        dense_quant,
                        false,
                    )?;
                    let shared_w2 = NcLinearWeight::from_bf16_bytes(
                        &ctx,
                        st.get(&format!("layers.{fl}.shared_experts.w2.weight"))
                            .ok_or("missing shared_experts.w2")?
                            .data,
                        st.get(&format!("layers.{fl}.shared_experts.w2.qscale_weight"))
                            .map(|t| t.data),
                        NC_DIM,
                        NC_MOE_HIDDEN,
                        dense_quant,
                        false,
                    )?;

                    let (experts, exp_vram_bytes, ex_cnt, cl_cnt) = pack_moe_experts_storage(
                        &ctx,
                        &st,
                        fl,
                        cache_slots_per_layer,
                        max_elastic_slots,
                        enable_elastic_vmm,
                    )?;
                    exact_blocks_total += ex_cnt;
                    clamped_blocks_total += cl_cnt;

                    weight_bytes += norm_w.byte_len
                        + shortcut_norm_w.byte_len
                        + w_gate_down.byte_len
                        + router_biases.byte_len
                        + routed_norm_w.byte_len
                        + routed_up_proj.vram_bytes()
                        + shared_w1.vram_bytes()
                        + shared_w2.vram_bytes()
                        + exp_vram_bytes;
                    FfnGpu::Moe(MoeFfnGpu {
                        conn,
                        norm_w,
                        shortcut_read_w,
                        shortcut_norm_w,
                        w_gate_down,
                        router_biases,
                        routed_norm_w,
                        routed_up_proj,
                        shared_w1,
                        shared_w2,
                        experts,
                    })
                }
                _ => FfnGpu::None,
            };

            blocks.push(NcBlockGpu {
                attn_conn,
                attn_norm_w,
                mixer,
                ffn,
            });
        }

        if !nc_model_layer_counts_valid_1387_ir(
            gdp_count as u64,
            dsa_count as u64,
            moe_count as u64,
        ) {
            return Err(format!(
                "block count mismatch: gdp={gdp_count} dsa={dsa_count} moe={moe_count}"
            ));
        }

        // Allocate GDP recurrent states (24 MiB exact) + conv1d states (6.2 MiB)
        let mut gdp_conv_states = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        let mut gdp_states = Vec::with_capacity(NC_GDP_LAYERS_SSOT);
        for _ in 0..NC_GDP_LAYERS_SSOT {
            gdp_conv_states.push(DeviceBuf::alloc_zeroed(&ctx, NC_GDP_CONV_CH * 3 * 4)?);
            gdp_states.push(DeviceBuf::alloc_zeroed(
                &ctx,
                NC_GDP_HEADS * NC_GDP_DV * NC_GDP_DK * 4,
            )?);
        }

        // Allocate DSA KV + Indexer K caches (BF16 or INT8 64K)
        let mut dsa_kv = Vec::with_capacity(NC_DSA_LAYERS_SSOT);
        for _ in 0..NC_DSA_LAYERS_SSOT {
            dsa_kv.push(NcDsaKvLayer::alloc(&ctx, max_ctx, kv_int8)?);
        }
        let idx_hist_single = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4)?;
        let idx_par_topk_scratch =
            DeviceBuf::alloc_zeroed(&ctx, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT)?;

        // Scratch buffers sized for `NC_PREFILL_CHUNK = 64` (~58 MiB total including 32 MiB cuBLASLt ws)
        let c = NC_PREFILL_CHUNK;
        let d_pos_dev = DeviceBuf::alloc_zeroed(&ctx, 4)?;
        let prefill_tok_ids_dev = DeviceBuf::alloc_zeroed(&ctx, c * 4)?;
        let streams_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_STREAMS * NC_DIM * 4)?;
        let x_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 2)?;
        let shortcut_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 2)?;
        let update_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_DIM * 4)?;
        let gdp_in_buf = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_IN_ROWS * 4)?;
        let gdp_conv_out = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_CONV_CH * 4)?;
        let gdp_out_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_GDP_V_TOTAL * 2)?;
        let dsa_qkv_buf =
            DeviceBuf::alloc_zeroed(&ctx, c * (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) * 4)?;
        let dsa_out_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2)?;
        let dsa_split_o =
            DeviceBuf::alloc_zeroed(&ctx, NC_DSA_SPLIT_KV * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 4)?;
        let dsa_split_ml = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_SPLIT_KV * NC_DSA_HEADS * 2 * 4)?;
        let idx_k_raw = DeviceBuf::alloc_zeroed(&ctx, c * NC_DSA_IDX_DIM * 4)?;
        let idx_q_norm = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2)?;
        let idx_q_buf = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4)?;
        let idx_w_buf = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_IDX_HEADS * 4)?;
        let idx_scores = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4)?;
        let idx_topk_dev = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_TOPK * 4)?;
        let dense_mid_f32 = DeviceBuf::alloc_zeroed(&ctx, c * NC_HIDDEN_DIM * 4)?;
        let dense_mid_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_HIDDEN_DIM * 2)?;
        let moe_gate_down =
            DeviceBuf::alloc_zeroed(&ctx, c * (NC_MOE_EXPERTS + NC_MOE_LATENT) * 4)?;
        let moe_top_ids = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * 4)?;
        let moe_top_weights = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * 4)?;
        let moe_mid_f16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * NC_MOE_HIDDEN * 2)?;
        let moe_w2_part_f32 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_TOPK * NC_MOE_LATENT * 4)?;
        let moe_out_lat_bf16 = DeviceBuf::alloc_zeroed(&ctx, c * NC_MOE_LATENT * 2)?;
        let moe_uniq_ids = DeviceBuf::alloc_zeroed(&ctx, NC_MTP_MAX_B * NC_MOE_TOPK * 4)?;
        let moe_uniq_mask = DeviceBuf::alloc_zeroed(&ctx, NC_MTP_MAX_B * NC_MOE_TOPK * 4)?;
        let moe_uniq_slots = DeviceBuf::alloc_zeroed(&ctx, NC_MTP_MAX_B * NC_MOE_TOPK * 4)?;
        let logits_f32 = DeviceBuf::alloc_zeroed(&ctx, NC_VOCAB * 4)?;
        let argmax_vals = DeviceBuf::alloc_zeroed(&ctx, 256 * 4)?;
        let argmax_ids = DeviceBuf::alloc_zeroed(&ctx, 256 * 4)?;
        let out_tok_dev = DeviceBuf::alloc_zeroed(&ctx, 4)?;

        let lt_ws_bytes: usize = 32 * 1024 * 1024;
        let cublaslt = CublasLtBf16::try_load(lt_ws_bytes);
        let cublaslt_nvfp4 = CublasLtNvfp4::try_load(lt_ws_bytes);
        let lt_ws = if cublaslt.is_some() || cublaslt_nvfp4.is_some() {
            Some(DeviceBuf::alloc_uninit(&ctx, lt_ws_bytes)?)
        } else {
            None
        };

        let dequant_bf16_scratch =
            if nc_dense_quant_needs_dequant_scratch_1677_ir(dense_quant.mode_code()) {
                Some(DeviceBuf::alloc_uninit(&ctx, NC_GDP_IN_ROWS * NC_DIM * 2)?)
            } else {
                None
            };
        let out_margin_dev = DeviceBuf::alloc_zeroed(&ctx, 4)?;
        let mtp = if load_mtp {
            NcMtpLayerGpu::try_load(
                &ctx,
                &st,
                max_ctx,
                cache_slots_per_layer,
                max_elastic_slots,
                enable_elastic_vmm,
                dense_quant,
                kv_int8,
            )?
        } else {
            None
        };
        let offload_rt = if !nc_offload_all_resident_1387_ir(cache_slots_per_layer as u64) {
            let max_off_b = (max_elastic_slots / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK);
            Some(NcOffloadRuntime::new(
                &ctx,
                max_off_b,
                NcOffloadSchedule::from_env(),
                is_16gb_tier,
            )?)
        } else {
            None
        };
        let last_h_raw_f32 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 4)?;
        let last_h_norm_bf16 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2)?;
        let prefill_h_raw_f32 = DeviceBuf::alloc_zeroed(&ctx, NC_PREFILL_CHUNK * NC_DIM * 4)?;
        let prefill_h_norm_bf16 = DeviceBuf::alloc_zeroed(&ctx, NC_PREFILL_CHUNK * NC_DIM * 2)?;

        let total_blks = (exact_blocks_total + clamped_blocks_total).max(1);
        let exact_pct = (exact_blocks_total as f64) * 100.0 / (total_blks as f64);
        let (free_vram, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let mode_str = if nc_offload_all_resident_1387_ir(cache_slots_per_layer as u64) {
            "On-VRAM".to_string()
        } else {
            let rt = offload_rt.as_ref().unwrap();
            let cpu_info = match rt.cpu_pool {
                Some(ref p) => format!("cpu_cold={}t/{}", p.n_threads(), p.simd_label()),
                None => "cpu_cold=off".to_string(),
            };
            let elastic_info = match elastic_vram_cfg {
                Some(c) if c.enabled => format!(
                    "elastic=vmm({}..{},wm={}/{}MiB)",
                    c.min_slots,
                    c.max_slots,
                    c.low_wm_bytes / (1024 * 1024),
                    c.high_wm_bytes / (1024 * 1024)
                ),
                _ => "elastic=off".to_string(),
            };
            format!(
                "Offload Clock-LFU ({}/512 slots/layer, sched={:?}, {}, {})",
                cache_slots_per_layer, rt.schedule, cpu_info, elastic_info
            )
        };
        eprintln!(
            "[nemochonk] loaded 40-block (32 GDP + 8 DSA, 28 MoE + 4 Dense, mtp={}, dense={}, embed={}, kv={}) on `{}` in {:.2}s \
             [{}] (vram_weights={:.2} GiB, free={:.2}/{:.2} GiB, max_ctx={}, algebraic MXFP4->NVFP4 exact={:.4}% [{}/{}])",
            mtp.is_some(),
            dense_quant.label(),
            if tok_embd.is_host_mapped() { "host" } else { "vram" },
            if kv_int8 { "int8" } else { "bf16" },
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            mode_str,
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            max_ctx,
            exact_pct,
            exact_blocks_total,
            total_blks,
        );

        let cert_head = cert_head::NcCertHeadGpu::try_new_with_cuda(
            &ctx,
            output_weight.as_ptr(),
            Some(&final_norm_hint),
            offload_rt.is_some(),
            cert_cuda_src,
        )?;
        let cert_head_enabled = cert_head.is_some();
        let cert_head_non_graph_enabled = cert_head_enabled
            && !matches!(
                std::env::var("LEANSONIC_NC_NON_GRAPH_CERT_HEAD").as_deref(),
                Ok("0") | Ok("false")
            );
        if cert_head_enabled {
            eprintln!(
                "[nemochonk] Issue #1388/#1398 CertHead enabled (dense_cfg={}, output_weight={}, output_bytes={}, proxy={:.1} MiB, non_graph={}, cert_head_active={}, 0-ULP)",
                dense_quant.label(),
                output_weight.format_label(),
                output_weight.vram_bytes(),
                cert_head::NcCertHeadGpu::required_vram_bytes() as f64 / (1024.0 * 1024.0),
                cert_head_non_graph_enabled,
                cert_head_enabled,
            );
        }

        let mtp_chain_pinned = if offload_rt.is_none() && mtp.is_some() {
            Some(PinnedHostBuf::alloc_zeroed(
                &ctx,
                NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
            )?)
        } else {
            None
        };

        Ok(Self {
            ctx,
            fns,
            max_ctx,
            pos: 0,
            tok_embd,
            final_norm_w,
            final_read_w,
            output_weight,
            cert_head,
            cert_head_enabled,
            cert_head_non_graph_enabled,
            cert_head_force_overflow: false,
            logits_valid: false,
            diag_graph_cert_head_steps: 0,
            diag_non_graph_cert_head_steps: 0,
            diag_full_vocab_steps: 0,
            dense_quant,
            dequant_bf16_scratch,
            out_margin_dev,
            blocks,
            gdp_conv_states,
            gdp_states,
            kv_int8,
            dsa_kv,
            idx_hist_single,
            idx_par_topk_scratch,
            dsa_par_topk_enabled: true,
            dsa_pass1_single_16x4_enabled: match std::env::var("LEANSONIC_NC_DSA_PASS1_16X4")
                .as_deref()
            {
                Ok("1") | Ok("true") => true,
                Ok("0") | Ok("false") => false,
                _ => offload_rt.is_none(),
            },
            d_pos_dev,
            prefill_tok_ids_dev,
            streams_buf,
            x_buf,
            shortcut_buf,
            update_buf,
            gdp_in_buf,
            gdp_conv_out,
            gdp_out_bf16,
            dsa_qkv_buf,
            dsa_out_bf16,
            dsa_split_o,
            dsa_split_ml,
            idx_k_raw,
            idx_q_norm,
            idx_q_buf,
            idx_w_buf,
            idx_scores,
            idx_topk_dev,
            dense_mid_f32,
            dense_mid_bf16,
            moe_gate_down,
            moe_top_ids,
            moe_top_weights,
            moe_mid_f16,
            moe_w2_part_f32,
            moe_out_lat_bf16,
            moe_uniq_ids,
            moe_uniq_mask,
            moe_uniq_slots,
            logits_f32,
            argmax_vals,
            argmax_ids,
            out_tok_dev,
            cublaslt,
            cublaslt_nvfp4,
            lt_ws,
            use_graph: cache_slots_per_layer >= NC_MOE_EXPERTS,
            decode_graph: None,
            use_verify_graph: cache_slots_per_layer >= NC_MOE_EXPERTS
                && !matches!(
                    std::env::var("LEANSONIC_NC_VERIFY_GRAPH").as_deref(),
                    Ok("0") | Ok("false")
                ),
            verify_idx_share: !matches!(
                std::env::var("LEANSONIC_NC_VERIFY_IDX_SHARE").as_deref(),
                Ok("0") | Ok("false")
            ),
            pattern_extrap: pattern_extrap_env_enabled(),
            wide_suffix_1678: !matches!(
                std::env::var("LEANSONIC_NC_WIDE_SUFFIX").as_deref(),
                Ok("0") | Ok("false")
            ),
            mqa_prefetch_u4: true,
            use_wy_gdp: std::env::var("LEANSONIC_NC_GDP_WY").ok().as_deref() != Some("0"),
            pattern_max_b_override: std::env::var("LEANSONIC_NC_PATTERN_MAX_B")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok()),
            mtp_depth: std::env::var("LEANSONIC_NC_MTP_DEPTH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(NC_MTP_DEPTH)
                .clamp(1, NC_MTP_DEPTH),
            mtp_adaptive_tau: {
                let is_offloaded = offload_rt.is_some();
                let default_tau: f32 =
                    (nc_default_mtp_adaptive_tau_milli_1677_ir(is_16gb_tier, is_offloaded) as f32)
                        / 1000.0;
                std::env::var("LEANSONIC_NC_MTP_ADAPTIVE_TAU")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(default_tau)
            },
            verify_mqa_batch: !matches!(
                std::env::var("LEANSONIC_NC_VERIFY_MQA_BATCH").as_deref(),
                Ok("0") | Ok("false")
            ),
            verify_pass2_batch: !matches!(
                std::env::var("LEANSONIC_NC_VERIFY_PASS2_BATCH").as_deref(),
                Ok("0") | Ok("false")
            ),
            nvfp4_lmhead_8r_mode: match std::env::var("LEANSONIC_NC_NVFP4_LMHEAD_8R").as_deref() {
                Ok("1") => 1,
                Ok("2") | Ok("xor") => 2,
                _ => 0,
            },
            prefill_early_stop: std::env::var("LEANSONIC_PREFILL_EARLY_STOP")
                .ok()
                .as_deref()
                != Some("0"),
            last_block_tail_prune_1433: true,
            mtp_defer_sync: !matches!(
                std::env::var("LEANSONIC_NC_MTP_DEFER_SYNC").as_deref(),
                Ok("0") | Ok("false")
            ),
            mtp_gpu_chain_mode: match std::env::var("LEANSONIC_NC_MTP_GPU_CHAIN").as_deref() {
                Ok("1") | Ok("true") | Ok("b") | Ok("B") => 1,
                Ok("2") | Ok("c") | Ok("C") => 2,
                _ => 0,
            },
            mtp_chain_pinned,
            mtp_chain_pinned_in_flight: false,
            mtp_chain_fault_inject: None,
            pending_mtp_h: Vec::new(),
            pending_mtp_toks: Vec::new(),
            pending_mtp_h_is_bf16: true,
            prompt_history: Vec::new(),
            ssm_parity: 0,
            gpu_state_gen: 1,
            verify_graphs: Default::default(),
            cache_slots_per_layer,
            elastic_vram: elastic_vram_cfg.map(NcElasticVramController::new),
            offload_rt,
            verify_ckpt: None,
            mtp,
            last_h_raw_f32,
            last_h_norm_bf16,
            prefill_h_raw_f32,
            prefill_h_norm_bf16,
            mtp_kv_pos: 0,
            macro_prefill: None,
            multislot_pool: None,
        })
    }

    pub fn set_use_graph(&mut self, use_graph: bool) {
        self.use_graph = use_graph && !self.is_offloaded();
        if !self.use_graph {
            self.decode_graph = None;
            if let Some(ref mut pool) = self.multislot_pool {
                pool.decode_graphs.clear();
            }
        }
    }

    pub fn set_use_verify_graph(&mut self, use_verify_graph: bool) {
        self.use_verify_graph = use_verify_graph && !self.is_offloaded();
    }

    /// Sets Issue `#1421` MTP GPU-chaining mode (`0` = Arm A legacy, `1` = Arm B 1-sync GPU chain,
    /// `2` = Arm C skip margin D2H control).
    pub fn set_mtp_gpu_chain_mode(&mut self, mode: u8) {
        self.mtp_gpu_chain_mode = mode;
    }

    pub fn mtp_gpu_chain_mode(&self) -> u8 {
        self.mtp_gpu_chain_mode
    }

    /// Gate-5 test hook (`#1421`): injects an abnormal out-of-range token ID into `prefill_tok_ids_dev[slot]`
    /// right after draft step `slot - 1` so GPU bounds-clamping + post-sync error rejection can be tested.
    pub fn set_mtp_chain_fault_inject(&mut self, fault: Option<(usize, u32)>) {
        self.mtp_chain_fault_inject = fault;
    }

    /// Toggles `#1292` shared 4-row INT8 DSA Pass 1 indexer in long-context MTP verify (for same-binary A/B testing).
    pub fn set_verify_idx_share(&mut self, enable: bool) {
        self.verify_idx_share = enable;
    }

    /// Toggles `#1297` greedy Repeat/Periodic/Constant-Step pattern extrapolation (for same-binary A/B testing).
    pub fn set_pattern_extrap(&mut self, enable: bool) {
        self.pattern_extrap = enable;
    }

    /// Toggles `#1678` wide (`B <= 32`) prompt+output `SuffixDrafter` + gapped template decode (for same-engine ABBA).
    pub fn set_wide_suffix_1678(&mut self, enable: bool) {
        self.wide_suffix_1678 = enable;
    }

    /// Issue `#1678`: Lazily allocates a compact (`b_macro = NC_MACRO_SUB_B`) resident verify/MTP-sync
    /// scratch buffer on short prompts (`prompt_len < 128`) so `#1349` batched MTP KV sync (`0` serial
    /// `B = 1` MTP launches) and `#1339`/`#1364` shared long-context DSA verify work out-of-the-box.
    pub(crate) fn ensure_verify_macro_scratch_1678(&mut self) {
        if nc_wide_suffix_pre_eligible_1678_ir(
            self.wide_suffix_1678
                && self.mtp_defer_sync
                && !self.is_offloaded()
                && self.macro_prefill.is_none(),
            0,
            NC_MACRO_SUB_B as u64,
        ) {
            let (free_bytes, _) = self.ctx.mem_info().unwrap_or((0, 0));
            if !nc_cursor_has_more_1387_ir(
                free_bytes as u64,
                NC_WIDE_SUFFIX_LAZY_SCRATCH_MIN_FREE_BYTES_1678_SSOT,
            ) {
                self.macro_prefill =
                    NcMacroPrefillScratch::alloc(&self.ctx, self.max_ctx, false, NC_MACRO_SUB_B)
                        .ok();
            }
        }
    }

    /// Toggles `#1331` 4-step KV prefetch unrolling in Split-KV DSA MQA decode (for same-binary A/B testing).
    pub fn set_mqa_prefetch_u4(&mut self, enable: bool) {
        if self.mqa_prefetch_u4 != enable {
            self.mqa_prefetch_u4 = enable;
            self.decode_graph = None;
            self.verify_graphs = Default::default();
        }
    }

    /// Toggles `#1346` / `#1339` batched B-row Split-KV INT8 MQA u4 + merge in long-context MTP verify.
    pub fn set_verify_mqa_batch(&mut self, enable: bool) {
        self.verify_mqa_batch = enable;
    }

    /// Toggles `#1364` row-parallel `grid=(B,1,1)` Pass-2 deterministic Top-2048 launch (same-binary ABBA).
    pub fn set_verify_pass2_batch(&mut self, enable: bool) {
        self.verify_pass2_batch = enable;
    }

    pub fn set_nvfp4_lmhead_8r_mode(&mut self, mode: u8) {
        self.nvfp4_lmhead_8r_mode = mode;
    }

    pub fn set_mtp_defer_sync(&mut self, enable: bool) {
        self.mtp_defer_sync = enable;
    }

    /// Issue `#1349`: Flush any deferred pattern-step `(h, tok)` rows into the MTP DSA KV cache
    /// in a single batched pass (`sync_mtp_kv_from_h_batch`, `0 B` extra VRAM).
    pub(crate) fn flush_pending_mtp_kv(&mut self) -> Result<usize, String> {
        let n = self.pending_mtp_toks.len();
        if !nc_tekken_text_nonempty_1387_ir(n as u64) {
            return Ok(0);
        }
        self.bump_gpu_state_gen();
        let max_sync = if self.kv_int8 {
            self.max_ctx
        } else {
            self.max_ctx.min(NC_DSA_TOPK)
        };
        let avail = max_sync.saturating_sub(self.mtp_kv_pos).min(n);
        if nc_tekken_text_nonempty_1387_ir(avail as u64) {
            let row_bytes = if self.pending_mtp_h_is_bf16 {
                NC_DIM * 2
            } else {
                NC_DIM * 4
            };
            if let Some(sc) = self.macro_prefill.take() {
                let res = unsafe {
                    self.sync_mtp_kv_from_h_batch(
                        &sc,
                        &self.pending_mtp_h[..avail * row_bytes],
                        self.pending_mtp_h_is_bf16,
                        &self.pending_mtp_toks[..avail],
                        self.mtp_kv_pos,
                        self.ctx.compute_stream,
                    )
                };
                self.macro_prefill = Some(sc);
                res?;
                self.ctx.sync_compute()?;
                self.mtp_kv_pos =
                    (self.mtp_kv_pos + avail).min(self.max_ctx.saturating_sub(NC_MTP_MAX_B));
            }
        }
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        Ok(avail)
    }

    /// Maximum speculative verify window `B` permitted for `#1297` pattern extrapolation.
    /// Resident mode allows up to `NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT` (`32`); offloaded mode
    /// clamps by both `NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT` (`16`) and the per-layer expert cache
    /// budget (`cache_slots_per_layer / NC_MOE_TOPK`) so `h_top_ids`/`d_slot_ids` never overflow.
    pub fn pattern_verify_max_b(&self) -> usize {
        let hw_max = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK)
                .clamp(NC_MTP_MAX_B, NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT)
        } else {
            NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT
        };
        self.pattern_max_b_override
            .map(|v| v.clamp(NC_MTP_MAX_B, hw_max))
            .unwrap_or(hw_max)
    }

    pub fn set_mtp_depth(&mut self, depth: usize) {
        self.mtp_depth = depth.clamp(1, NC_MTP_DEPTH);
    }

    pub fn set_mtp_adaptive_tau(&mut self, tau: f32) {
        self.mtp_adaptive_tau = tau;
    }

    pub fn set_prefill_early_stop(&mut self, enable: bool) {
        self.prefill_early_stop = enable;
    }

    /// Issue `#1433`: Toggle Block-39 tail-subbatch pruning (Part B) for controlled ABBA evaluation.
    pub fn set_last_block_tail_prune_1433(&mut self, enable: bool) {
        self.last_block_tail_prune_1433 = enable;
    }

    #[inline]
    pub fn is_offloaded(&self) -> bool {
        self.offload_rt.is_some()
    }

    pub fn cache_slots_per_layer(&self) -> usize {
        self.cache_slots_per_layer
    }

    /// Returns current Elastic VRAM controller config (if offloaded).
    pub fn elastic_vram_config(&self) -> Option<NcElasticVramConfig> {
        self.elastic_vram.as_ref().map(|c| c.cfg)
    }

    /// Overrides Elastic VRAM controller parameters at runtime (used by live pressure tests).
    pub fn set_elastic_vram_config(&mut self, cfg: NcElasticVramConfig) {
        if let Some(ref mut ctrl) = self.elastic_vram {
            ctrl.cfg = cfg;
            ctrl.cooldown_rem = 0;
            ctrl.step_counter = 0;
        }
    }

    /// Issue `#1388`: Returns `true` iff the `0-ULP` Cauchy-Schwarz Certified Proxy LM Head is active.
    pub fn cert_head_active(&self) -> bool {
        self.cert_head_enabled && self.cert_head.is_some()
    }

    /// Issue `#1388`: Toggle `CertHead` at runtime (invalidates captured decode/verify CUDA graphs
    /// so `A-B-B-A` benchmarks can compare full-vocab vs CertHead on the same loaded engine).
    pub fn set_cert_head_enabled(&mut self, enabled: bool) {
        self.cert_head_enabled = enabled && self.cert_head.is_some();
        self.decode_graph = None;
        self.verify_graphs = Default::default();
    }

    /// Issue `#1398`: Returns `true` iff non-graph `GreedyIdOnly` CertHead is active (`pos >= 2048` / `--no-graph`).
    pub fn cert_head_non_graph_active(&self) -> bool {
        self.cert_head_active() && self.cert_head_non_graph_enabled
    }

    /// Issue `#1398`: Toggle ONLY the non-graph `GreedyIdOnly` CertHead route while keeping
    /// the same resident CertHead proxy table and CUDA Graph CertHead unchanged (for clean A/B).
    pub fn set_cert_head_non_graph_enabled(&mut self, enabled: bool) {
        self.cert_head_non_graph_enabled = enabled && self.cert_head.is_some();
    }

    /// Issue `#1398`: Test-only forced-overflow switch (`fault_mode=7` -> full-vocab exact fallback).
    pub fn set_cert_head_force_overflow_for_test(&mut self, force: bool) {
        self.cert_head_force_overflow = force;
        self.decode_graph = None;
    }

    /// Issue `#1402`: Configure single-row (`M = 1`) greedy `CertHead` suspect cap (`16384..=262144`).
    pub fn set_cert_head_m1_max_suspects(&mut self, cap: usize) {
        if let Some(ref mut ch) = self.cert_head {
            ch.set_single_row_max_suspects(cap);
            self.decode_graph = None;
        }
    }

    pub fn cert_head_m1_max_suspects(&self) -> usize {
        self.cert_head
            .as_ref()
            .map_or(0, |ch| ch.single_row_max_suspects())
    }

    /// Issue `#1398`: Effective storage format label of `output_weight` (`"bf16"`, `"mxfp8"`, `"nvfp4"`).
    pub fn output_weight_format_label(&self) -> &'static str {
        self.output_weight.format_label()
    }

    /// Issue `#1398`: Exact VRAM bytes backing `output_weight`.
    pub fn output_weight_vram_bytes(&self) -> usize {
        self.output_weight.vram_bytes()
    }

    /// Issue `#1406`: True iff effective `output_weight` storage is NVFP4 (`dense_quant=nvfp4`).
    pub fn is_output_weight_nvfp4(&self) -> bool {
        matches!(self.output_weight.as_ptr(), NcLinearPtr::Nvfp4 { .. })
    }

    /// Issue `#1406`: Lean 4 SSOT eligibility check for grammar-mask-aware 2-row NVFP4 LM head
    /// warp-skip (`+0 B` VRAM, reuses `dsa_qkv_buf` + `dsa_out_bf16` + `logits_f32`).
    pub fn nvfp4_masked_lmhead_eligible(
        &self,
        mask_words: usize,
        active_pairs: usize,
        enabled: bool,
    ) -> bool {
        crate::generated_low_ir::nc_nvfp4_masked_gemv_eligible_1406_ir(
            enabled,
            self.is_output_weight_nvfp4(),
            active_pairs as u64,
            crate::generated_spec::NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_VOCAB as u64,
            mask_words as u64,
            self.dsa_qkv_buf.byte_len as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_qkv_buf.ptr % 8,
            self.dsa_out_bf16.ptr % 8,
        )
    }

    /// Issue `#1398`: Returns `true` iff `logits_f32` and `argmax_vals` hold current full-vocab scores.
    pub fn logits_valid(&self) -> bool {
        self.logits_valid
    }

    /// Issue `#1398`: Reset per-route single-token projection counters.
    pub fn reset_proj_counters(&mut self) {
        self.diag_graph_cert_head_steps = 0;
        self.diag_non_graph_cert_head_steps = 0;
        self.diag_full_vocab_steps = 0;
    }

    /// Issue `#1398`: Return `(graph_cert_head_steps, non_graph_cert_head_steps, full_vocab_steps)`.
    pub fn proj_counters(&self) -> (u64, u64, u64) {
        (
            self.diag_graph_cert_head_steps,
            self.diag_non_graph_cert_head_steps,
            self.diag_full_vocab_steps,
        )
    }

    /// Issue `#1398`: Verification-only readback of `(suspect_count, winner_id, winner_score_f32_bits)`
    /// from the most recent `CertHead` greedy step.
    pub fn read_last_cert_head_greedy_diag(&self) -> Result<Option<(i32, u32, u32)>, String> {
        let Some(ref ch) = self.cert_head else {
            return Ok(None);
        };
        ch.read_last_greedy_m0_diag().map(Some)
    }

    /// Issue `#1388`: Run `0-ULP` Certified Top-K (`1 <= k <= 64`) on the current `x_buf[0]` hidden state.
    pub fn eval_cert_head_topk(
        &self,
        k: usize,
    ) -> Result<Option<cert_head::NcCertShortlist>, String> {
        let Some(ref ch) = self.cert_head else {
            return Ok(None);
        };
        ch.eval_topk_exact(self.x_buf.ptr, k)
    }

    /// Issue `#1388`: Run `0-ULP` Analytical `min_p` Cutoff (`min_p >= 0.001`) on `x_buf[0]`.
    pub fn eval_cert_head_minp(
        &self,
        temp: f32,
        min_p: f32,
        has_penalties: bool,
        has_logit_bias: bool,
        wants_logprobs: bool,
    ) -> Result<Option<cert_head::NcCertShortlist>, String> {
        let Some(ref ch) = self.cert_head else {
            return Ok(None);
        };
        ch.eval_minp_exact(
            self.x_buf.ptr,
            temp,
            min_p,
            has_penalties,
            has_logit_bias,
            wants_logprobs,
        )
    }

    /// Current free VRAM in bytes reported by CUDA `cuMemGetInfo_v2` (`#1390`).
    pub fn free_vram_bytes(&self) -> Result<usize, String> {
        self.ctx.mem_info().map(|(free, _)| free)
    }

    /// Total physical VRAM bytes currently backing all offloaded MoE layers (28 main + MTP).
    pub fn offloaded_expert_vram_bytes(&self) -> usize {
        let mut total = 0usize;
        for blk in self.blocks.iter().take(NC_NUM_BLOCKS_SSOT) {
            if let FfnGpu::Moe(ref moe) = blk.ffn {
                if let NcExpertStorage::Offloaded(ref off) = moe.experts {
                    total += off.physical_vram_bytes();
                }
            }
        }
        if let Some(ref m) = self.mtp {
            if let NcExpertStorage::Offloaded(ref off) = m.experts {
                total += off.physical_vram_bytes();
            }
        }
        total
    }

    /// Synchronizes compute + H2D streams and applies a step-boundary physical VMM resize across
    /// every offloaded MoE layer (`28` main + `1` MTP) (`#1303`). Returns signed physical byte delta
    /// (`< 0` released to OS, `> 0` reclaimed from OS).
    pub fn resize_elastic_vram_at_step_boundary(
        &mut self,
        target_slots: usize,
    ) -> Result<isize, String> {
        let cur = self.cache_slots_per_layer;
        if !nc_elastic_resize_needed_1387_ir(self.is_offloaded(), target_slots as u64, cur as u64) {
            return Ok(0);
        }
        // Synchronize both streams so zero GPU kernels or H2D copies touch tail granules!
        self.ctx.sync_compute()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream),
                "cuStreamSynchronize(elastic_vram_h2d)",
            )?;
        }
        for blk in self.blocks.iter_mut().take(NC_NUM_BLOCKS_SSOT) {
            if let FfnGpu::Moe(ref mut moe) = blk.ffn {
                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                    off.bg_promote_in_flight = false;
                }
            }
        }
        if let Some(ref mut m) = self.mtp {
            if let NcExpertStorage::Offloaded(ref mut off) = m.experts {
                off.bg_promote_in_flight = false;
            }
        }

        if nc_cursor_has_more_1387_ir(target_slots as u64, cur as u64) {
            // Also drop idle macro prefill scratch on pressure to immediately relieve extra VRAM
            // (`verify_idx_share` automatically falls back 0-ULP cleanly when `macro_prefill` is None).
            self.macro_prefill = None;
            let mut freed_total = 0usize;
            for blk in self.blocks.iter_mut().take(NC_NUM_BLOCKS_SSOT) {
                if let FfnGpu::Moe(ref mut moe) = blk.ffn {
                    if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                        freed_total += off.shrink_slots_vmm(target_slots)?;
                    }
                }
            }
            if let Some(ref mut m) = self.mtp {
                if let NcExpertStorage::Offloaded(ref mut off) = m.experts {
                    freed_total += off.shrink_slots_vmm(target_slots)?;
                }
            }
            self.cache_slots_per_layer = target_slots;
            if let Some(ref mut rt) = self.offload_rt {
                rt.telemetry.elastic_shrinks += 1;
                rt.telemetry.elastic_bytes_released += freed_total as u64;
            }
            Ok(-(freed_total as isize))
        } else {
            let mut added_total = 0usize;
            let mut grown_blocks: Vec<usize> = Vec::new();
            let mut grow_err: Option<String> = None;
            for (bi, blk) in self.blocks.iter_mut().enumerate() {
                if let FfnGpu::Moe(ref mut moe) = blk.ffn {
                    if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                        match off.grow_slots_vmm(target_slots) {
                            Ok(b) => {
                                added_total += b;
                                grown_blocks.push(bi);
                            }
                            Err(e) => {
                                grow_err = Some(e);
                                break;
                            }
                        }
                    }
                }
            }
            if grow_err.is_none() {
                if let Some(ref mut m) = self.mtp {
                    if let NcExpertStorage::Offloaded(ref mut off) = m.experts {
                        match off.grow_slots_vmm(target_slots) {
                            Ok(b) => added_total += b,
                            Err(e) => grow_err = Some(e),
                        }
                    }
                }
            }
            if grow_err.is_some() {
                // OOM backoff during Grow: roll back already-grown layers cleanly to `cur` (`0 OOM`!).
                for bi in grown_blocks {
                    if let FfnGpu::Moe(ref mut moe) = self.blocks[bi].ffn {
                        if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                            let _ = off.shrink_slots_vmm(cur);
                        }
                    }
                }
                return Ok(0);
            }
            self.cache_slots_per_layer = target_slots;
            if let Some(ref mut rt) = self.offload_rt {
                rt.telemetry.elastic_grows += 1;
                rt.telemetry.elastic_bytes_reclaimed += added_total as u64;
            }
            Ok(added_total as isize)
        }
    }

    /// Samples OS live free VRAM (`cuMemGetInfo`) strictly at a decode step boundary and applies
    /// Lean-verified hysteresis VMM Shrink/Grow (`#1303`). Amortized cost `< 1 µs/step` (`0.00%`).
    pub fn poll_elastic_vram_step_boundary(
        &mut self,
    ) -> Result<Option<(usize, usize, isize)>, String> {
        let should_sample = match self.elastic_vram.as_mut() {
            Some(ctrl) => ctrl.should_sample_step(),
            None => return Ok(None),
        };
        if !should_sample {
            return Ok(None);
        }
        let Ok((free_bytes, _)) = self.ctx.mem_info() else {
            return Ok(None);
        };
        let cur = self.cache_slots_per_layer;
        let decision = self
            .elastic_vram
            .as_ref()
            .and_then(|ctrl| ctrl.decide_at_boundary(free_bytes, cur, true));
        let Some((action, next_slots)) = decision else {
            return Ok(None);
        };
        debug_assert!(
            action == NC_ELASTIC_ACTION_SHRINK_1303_SSOT
                || action == NC_ELASTIC_ACTION_GROW_1303_SSOT
        );
        // `#1308`: before synchronizing streams for Grow, compute the exact 4-plane physical
        // CUDA VMM granule increment across all offloaded layers (main MoE + MTP) and skip Grow
        // cleanly if `free_bytes - grow_delta < low_wm`, preventing self-inflicted Grow->Shrink!
        if action == NC_ELASTIC_ACTION_GROW_1303_SSOT {
            let mut n_vmm_layers = 0usize;
            for blk in self.blocks.iter().take(NC_NUM_BLOCKS_SSOT) {
                if let FfnGpu::Moe(ref moe) = blk.ffn {
                    if let NcExpertStorage::Offloaded(ref off) = moe.experts {
                        if off.vmm_backed {
                            n_vmm_layers += 1;
                        }
                    }
                }
            }
            if let Some(ref m) = self.mtp {
                if let NcExpertStorage::Offloaded(ref off) = m.experts {
                    if off.vmm_backed {
                        n_vmm_layers += 1;
                    }
                }
            }
            if nc_tekken_text_nonempty_1387_ir(n_vmm_layers as u64) {
                let low_wm = self
                    .elastic_vram
                    .as_ref()
                    .map(|c| c.cfg.low_wm_bytes)
                    .unwrap_or(0);
                let gran_bytes = self.ctx.vmm_granule_bytes().unwrap_or(0);
                let grow_delta = offload::elastic_vmm_grow_delta_bytes(
                    cur,
                    next_slots,
                    n_vmm_layers,
                    gran_bytes,
                );
                if !offload::elastic_grow_is_safe(free_bytes, low_wm, grow_delta) {
                    return Ok(None);
                }
            }
        }
        let delta = self.resize_elastic_vram_at_step_boundary(next_slots)?;
        if let Some(ref mut ctrl) = self.elastic_vram {
            ctrl.arm_cooldown();
        }
        Ok(Some((cur, self.cache_slots_per_layer, delta)))
    }

    pub fn set_offload_schedule(&mut self, sched: NcOffloadSchedule) {
        if let Some(ref mut rt) = self.offload_rt {
            rt.schedule = sched;
        }
    }

    pub fn offload_telemetry(&self) -> Option<NcOffloadTelemetry> {
        self.offload_rt.as_ref().map(|rt| rt.telemetry)
    }

    pub fn reset_offload_telemetry(&mut self) {
        if let Some(ref mut rt) = self.offload_rt {
            rt.reset_telemetry();
        }
    }

    pub fn set_mtp_e_first(&mut self, e_first: bool) {
        if let Some(ref mut m) = self.mtp {
            m.e_first = e_first;
        }
    }

    pub fn set_mtp_use_normed_h(&mut self, use_normed_h: bool) {
        if let Some(ref mut m) = self.mtp {
            m.use_normed_h = use_normed_h;
        }
    }

    #[inline]
    pub(crate) unsafe fn launch_raw(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch(func, grid, block, params, stream)
    }

    #[inline]
    pub(crate) unsafe fn launch_smem_raw(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_smem(func, grid, block, shared_mem_bytes, params, stream)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn launch_bf16_gemv_raw(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_bf16_gemv(w_ptr, x_ptr, out_ptr, m, k, b, mode, stream)
    }

    /// Issue `#1568`: Monotonically advance `gpu_state_gen` (never 0) on every live GPU state write.
    #[inline]
    pub(crate) fn bump_gpu_state_gen(&mut self) {
        self.gpu_state_gen = self.gpu_state_gen.wrapping_add(1).max(1);
    }

    /// Issue `#1568`: Current monotonic live GPU state generation.
    #[inline]
    pub fn gpu_state_gen(&self) -> u64 {
        self.gpu_state_gen
    }

    /// Issue `#1568`: Current `DualSlotReplaySSM` parity.
    #[inline]
    pub fn ssm_parity(&self) -> usize {
        self.ssm_parity
    }

    /// Issue `#1568`: Current MTP KV cache position.
    #[inline]
    pub fn mtp_kv_pos(&self) -> usize {
        self.mtp_kv_pos
    }

    /// Issue `#1568`: True iff both pending MTP deferred queues are empty.
    #[inline]
    pub fn pending_mtp_empty(&self) -> bool {
        self.pending_mtp_h.is_empty() && self.pending_mtp_toks.is_empty()
    }

    /// Issue `#1568`: Exact equality check against `prompt_history`.
    #[inline]
    pub fn prompt_history_eq(&self, other: &[u32]) -> bool {
        self.prompt_history == other
    }

    /// Issue `#1568`: Deterministic FNV-1a digest of the 66 active GPU GDP/conv/hidden buffer pointers.
    pub fn gdp_buffer_ptr_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for b in self.gdp_states.iter().take(NC_GDP_LAYERS_SSOT) {
            mix(&mut h, b.ptr);
        }
        for b in self.gdp_conv_states.iter().take(NC_GDP_LAYERS_SSOT) {
            mix(&mut h, b.ptr);
        }
        mix(&mut h, self.last_h_raw_f32.ptr);
        mix(&mut h, self.last_h_norm_bf16.ptr);
        h
    }

    /// Issue `#1568`: Test-only fault injection simulating an unseen GPU write that rewinds `pos`.
    pub fn force_bump_gpu_state_gen_for_test(&mut self) {
        self.bump_gpu_state_gen();
    }

    /// Issue `#1568`: Reuse already-resident live GPU 66 GDP regions (`0 B` H2D) after verifying
    /// generation/parity/pointer/position/history invariants against `slot`.
    pub fn reuse_live_prefix_from_slot(
        &mut self,
        slot: &NemoChonkPinnedPrefixSlot,
    ) -> Result<usize, String> {
        if !slot.valid
            || self.gpu_state_gen == 0
            || self.gpu_state_gen != slot.live_gpu_gen
            || self.pos != slot.pos
            || self.mtp_kv_pos != slot.mtp_kv_pos
            || !self.pending_mtp_empty()
            || self.ssm_parity != slot.live_ssm_parity
            || self.gdp_buffer_ptr_digest() != slot.live_gdp_ptr_digest
            || self.prompt_history != slot.prompt_history
        {
            return Err("#1568 live GPU GDP state does not match pinned slot".to_string());
        }
        self.logits_valid = false;
        self.pos = slot.pos;
        self.mtp_kv_pos = slot.mtp_kv_pos;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clone_from(&slot.prompt_history);
        Ok(slot.pos)
    }

    /// Issue `#1568`: Read back all 66 live GPU GDP regions (`31,672,320 B`) for Gate 3 byte-exact
    /// verification against the pinned slot (test-only helper, never called on hot path).
    pub fn dump_prefix_66_regions_bytes(&self) -> Result<Vec<u8>, String> {
        use crate::generated_spec::NC_PREFIX_TOTAL_BYTES_1385_SSOT;
        self.ctx.sync_compute()?;
        let regions = self.collect_prefix_66_regions(NC_PREFIX_TOTAL_BYTES_1385_SSOT)?;
        let mut out = vec![0u8; NC_PREFIX_TOTAL_BYTES_1385_SSOT];
        for &(dev_ptr, off, len) in &regions {
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        out[off..off + len].as_mut_ptr().cast(),
                        dev_ptr,
                        len,
                    ),
                    "dump_prefix_66_regions_bytes",
                )?;
            }
        }
        Ok(out)
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.sync_compute()?;
        self.bump_gpu_state_gen();
        self.pos = 0;
        self.mtp_kv_pos = 0;
        self.logits_valid = false;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clear();
        for buf in self.gdp_conv_states.iter().chain(self.gdp_states.iter()) {
            unsafe {
                if buf.byte_len % 4 == 0 {
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(
                            buf.ptr,
                            0,
                            buf.byte_len / 4,
                            self.ctx.compute_stream,
                        ),
                        "cuMemsetD32Async(gdp_state)",
                    )?;
                } else {
                    check_cu(
                        (self.ctx.api.cuMemsetD8Async)(
                            buf.ptr,
                            0,
                            buf.byte_len,
                            self.ctx.compute_stream,
                        ),
                        "cuMemsetD8Async(gdp_state)",
                    )?;
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Current KV/GDP sequence length (`#1353`).
    pub fn current_pos(&self) -> usize {
        self.pos
    }

    /// Configured maximum context length (`#1353`).
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Bind the engine's CUDA context to the calling OS thread (`#1353` HTTP worker threads).
    pub fn bind_cuda_ctx(&self) -> Result<(), String> {
        self.ctx.bind_current()
    }

    /// Physical CUDA device label (`#1353`).
    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    /// Copy current FP32 logits `[NC_VOCAB]` to host (`#1353` `CompiledGrammar` masking).
    pub fn read_logits(&self) -> Result<Vec<f32>, String> {
        if !self.logits_valid {
            return Err(
                "logits_f32 invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        let mut out = vec![0.0_f32; NC_VOCAB];
        let bytes =
            unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_to_host_bytes(bytes)?;
        Ok(out)
    }

    /// Copy the existing 256 per-1024-token block max FP32 values (`1,024 B`, zero heap alloc,
    /// `+0 B` VRAM) produced by `nc_argmax_stage1` to host (`#1368` FTZ-safe grammar short-circuit).
    pub fn read_argmax_block_vals(
        &self,
        dst: &mut [f32; crate::generated_spec::NC_ARGMAX_BLOCKS_1368_SSOT],
    ) -> Result<(), String> {
        if !self.logits_valid {
            return Err(
                "argmax_vals invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        self.argmax_vals.copy_to_host_f32(dst)
    }

    /// Issue `#1381`: Zero-allocation GPU masked argmax for rejected grammar steps (`+0 B` VRAM).
    ///
    /// Borrows the leading `32 KiB` of `dsa_qkv_buf` for the packed `AllowBitset` (`8,192 × u32`)
    /// and the leading `2 KiB` of `dsa_out_bf16` for per-CTA `uint64_t` sortable max keys (`256 × u64`).
    /// Reads `logits_f32` strictly read-only (`0`-bit mutation) using FTZ-immune integer rank keys
    /// matching CPU ascending `val > best_val` scan (ties -> smallest ID, empty -> `eos_id`).
    ///
    /// Returns `Ok(None)` if Lean 4 SSOT eligibility (`nc_grammar_gpu_masked_eligible_1381_ir`) does
    /// not hold (caller safely falls back to `read_logits()`). Otherwise returns
    /// `Ok(Some((chosen_id, h2d_bytes, d2h_bytes, h2d_ns, gpu_ns, d2h_ns, cpu_ns)))`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_masked_argmax_u64(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<Option<(u32, u64, u64, u64, u64, u64, u64)>, String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_grammar_gpu_masked_eligible_1381_ir,
        };
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
        };
        use std::time::Instant;

        if !self.logits_valid {
            return Err(
                "logits_f32 invalid after ID-only/non-logits step; call forward_token(_, true) or prefill first"
                    .to_string(),
            );
        }
        if !nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB as u64,
            allow_words.len() as u64,
            self.dsa_qkv_buf.byte_len as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_qkv_buf.ptr % 8,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return Ok(None);
        }

        // Ensure prior forward pass using `dsa_qkv_buf` / `dsa_out_bf16` has fully retired before
        // overwriting scratch with the 32 KiB allow-bitset (eliminates any WAW race).
        self.ctx.sync_compute()?;
        let t0 = Instant::now();
        let mask_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                allow_words.as_ptr().cast::<u8>(),
                NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            )
        };
        self.dsa_qkv_buf.copy_from_host_bytes_fenced(mask_bytes)?;
        let t1 = Instant::now();

        let mut p_logits = self.logits_f32.ptr;
        let mut p_mask = self.dsa_qkv_buf.ptr;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut pv = NC_VOCAB as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_logits as *mut CUdeviceptr).cast(),
            (&mut p_mask as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.grammar_masked_argmax_stage1,
                (NC_ARGMAX_BLOCKS_1368_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let t2 = Instant::now();

        let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(
                block_keys.as_mut_ptr().cast::<u8>(),
                NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
            )
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t3 = Instant::now();

        let best_key = block_keys.into_iter().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t4 = Instant::now();

        Ok(Some((
            chosen,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            (t4 - t3).as_nanos() as u64,
        )))
    }

    /// Issue `#1406`: Grammar-mask-aware 2-row NVFP4 LM Head GEMV + `#1381` integer-key masked
    /// argmax (`+0 B` VRAM, `0-ULP` on every allowed row, keeps `self.logits_valid = false`).
    ///
    /// Caller MUST have already called `forward_token(cur, false)` so `self.x_buf` holds the final
    /// RMSNorm'd hidden state and `self.logits_valid == false`. Copies the `32 KiB` `allow_words`
    /// ONCE into `dsa_qkv_buf` after retiring the forward pass, launches `nc_nvfp4_gemv_2r_masked`
    /// followed immediately by `nc_grammar_masked_argmax_stage1` on `compute_stream`, reads back
    /// only `2 KiB` (`256 × u64`), and decodes the winning token ID via Lean 4 SSOT.
    ///
    /// Returns `(chosen_id, h2d_bytes, d2h_bytes, h2d_ns, gpu_ns, d2h_ns, cpu_ns)`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_masked_nvfp4_lmhead_argmax_u64(
        &self,
        allow_words: &[u32],
        eos_id: u32,
        force_all_warps: bool,
    ) -> Result<(u32, u64, u64, u64, u64, u64, u64), String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_grammar_gpu_masked_eligible_1381_ir,
        };
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT,
        };
        use std::time::Instant;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err(
                "grammar_masked_nvfp4_lmhead_argmax_u64 requires effective output_weight=nvfp4"
                    .to_string(),
            );
        };
        if !nc_grammar_gpu_masked_eligible_1381_ir(
            NC_VOCAB as u64,
            allow_words.len() as u64,
            self.dsa_qkv_buf.byte_len as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_qkv_buf.ptr % 8,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return Err(
                "grammar_masked_nvfp4_lmhead_argmax_u64 scratch/mask contract failed".into(),
            );
        }

        self.ctx.sync_compute()?;
        let t0 = Instant::now();
        let mask_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                allow_words.as_ptr().cast::<u8>(),
                NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            )
        };
        self.dsa_qkv_buf.copy_from_host_bytes_fenced(mask_bytes)?;
        let t1 = Instant::now();

        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut p_mask = self.dsa_qkv_buf.ptr;
        let mut p_logits = self.logits_f32.ptr;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut p_force: i32 = if force_all_warps { 1 } else { 0 };
        let mut gemv_args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_mask as *mut CUdeviceptr).cast(),
            (&mut p_logits as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
            (&mut p_force as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.nvfp4_gemv_2r_masked,
                (NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut gemv_args,
                self.ctx.compute_stream,
            )?;
        }

        let mut p_logits2 = self.logits_f32.ptr;
        let mut p_mask2 = self.dsa_qkv_buf.ptr;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut pv = NC_VOCAB as i32;
        let mut arg_args: [*mut c_void; 4] = [
            (&mut p_logits2 as *mut CUdeviceptr).cast(),
            (&mut p_mask2 as *mut CUdeviceptr).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.grammar_masked_argmax_stage1,
                (NC_ARGMAX_BLOCKS_1368_SSOT as u32, 1, 1),
                (256, 1, 1),
                &mut arg_args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let t2 = Instant::now();

        let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(
                block_keys.as_mut_ptr().cast::<u8>(),
                NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
            )
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t3 = Instant::now();

        let best_key = block_keys.into_iter().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t4 = Instant::now();

        Ok((
            chosen,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            (t4 - t3).as_nanos() as u64,
        ))
    }

    /// Issue `#1422`: Fail-closed eligibility check for the 128 B sparse-tile fused NVFP4
    /// projection + `u64` rank-key argmax kernel (`1 <= T <= 32`, `!force_all_warps`, exact count
    /// consistency `built_tiles == 16384 - empty_ctas`, effective `output_weight=nvfp4`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn nvfp4_sparse_tile_eligible(
        &self,
        allow_words_len: usize,
        active_pairs: usize,
        empty_ctas: usize,
        built_tiles: usize,
        enabled: bool,
        base_1406_enabled: bool,
        normal_visible_step: bool,
        force_all_warps: bool,
    ) -> bool {
        let base_ok =
            self.nvfp4_masked_lmhead_eligible(allow_words_len, active_pairs, base_1406_enabled);
        crate::generated_low_ir::nc_sparse_tile_eligible_1422_ir(
            enabled,
            base_ok,
            normal_visible_step,
            force_all_warps,
            self.is_output_weight_nvfp4(),
            NC_VOCAB as u64,
            allow_words_len as u64,
            empty_ctas as u64,
            built_tiles as u64,
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_out_bf16.ptr % 8,
        )
    }

    /// Issue `#1513` Arm C: Dedicated Lean-verified fail-closed eligibility check and direct
    /// `O(1)` 1-tile `NcSparseTileArg1422` encoding for `ToolChoiceEnforcer` `mode 2/4` forced
    /// single-token steps (`0` bitset words allocated, `1` tile, `1` pair, `16,383` empty CTAs,
    /// `8 B` D2H key; never spoofs grammar `normal_visible_step`).
    #[inline]
    pub fn tool_force_single_tile_1513(
        &self,
        enabled: bool,
        forcing_active: bool,
        step_mode: u64,
        single_tok: Option<usize>,
        conflict_forbid_think: bool,
    ) -> Option<(NcSparseTileArg1422, u32)> {
        use crate::generated_low_ir::{
            nc_sparse_tile_pack_1422_ir, nc_tool_force_single_tile_eligible_1513_ir,
        };
        let tok_id = single_tok.unwrap_or(NC_VOCAB);
        if !nc_tool_force_single_tile_eligible_1513_ir(
            enabled,
            forcing_active,
            step_mode,
            single_tok.is_some(),
            tok_id as u64,
            NC_VOCAB as u64,
            conflict_forbid_think,
            self.is_output_weight_nvfp4(),
            self.dsa_out_bf16.byte_len as u64,
            self.dsa_out_bf16.ptr % 8,
        ) {
            return None;
        }
        let mut arg = NcSparseTileArg1422::default();
        let tile_id = (tok_id >> 4) as u64;
        let lane_mask = 1u64 << (tok_id & 15);
        arg.packed[0] = nc_sparse_tile_pack_1422_ir(tile_id, lane_mask) as u32;
        Some((arg, tok_id as u32))
    }

    /// Issue `#1422`: Single-kernel fused sparse-tile NVFP4 LM Head projection + FTZ-immune `u64`
    /// rank-key argmax (`+0 B` device VRAM, `0 B` explicit mask H2D, `<= 256 B` D2H, `logits_valid = false`).
    ///
    /// Caller MUST have already enqueued `forward_token(cur, false)` on `compute_stream` (producing
    /// `self.x_buf` and retiring the last layer's `dsa_out_bf16` strictly earlier on `compute_stream`).
    /// Passing `sync_before_launch = false` avoids a pre-launch host stall, letting CPU sparse-tile
    /// table construction overlap with the 40-block forward pass.
    ///
    /// Returns `(chosen_id, d2h_bytes, launch_and_wait_ns, d2h_ns, cpu_ns, gpu_event_ns)`.
    #[allow(clippy::type_complexity)]
    pub fn grammar_sparse_tile_nvfp4_lmhead_argmax_u64(
        &self,
        tiles: &NcSparseTileArg1422,
        tile_count: usize,
        eos_id: u32,
        sync_before_launch: bool,
        measure_gpu_event: bool,
    ) -> Result<(u32, u64, u64, u64, u64, u64), String> {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_d2h_bytes_1422_ir,
        };
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;
        use std::time::Instant;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err(
                "grammar_sparse_tile_nvfp4_lmhead_argmax_u64 requires effective output_weight=nvfp4"
                    .to_string(),
            );
        };
        if tile_count == 0 || tile_count > NC_SPARSE_TILE_MAX_TILES_1422_SSOT {
            return Err(format!(
                "grammar_sparse_tile_nvfp4_lmhead_argmax_u64 invalid tile_count={tile_count}"
            ));
        }
        let d2h_bytes = nc_sparse_tile_d2h_bytes_1422_ir(tile_count as u64) as usize;
        if d2h_bytes > self.dsa_out_bf16.byte_len || !self.dsa_out_bf16.ptr.is_multiple_of(8) {
            return Err("grammar_sparse_tile_nvfp4_lmhead_argmax_u64 out buffer invalid".into());
        }
        if sync_before_launch {
            self.ctx.sync_compute()?;
        }

        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        if measure_gpu_event {
            unsafe {
                check_cu((self.ctx.api.cuEventCreate)(&mut ev0, 0), "1422 ev0")?;
                check_cu((self.ctx.api.cuEventCreate)(&mut ev1, 0), "1422 ev1")?;
            }
        }

        let t0 = Instant::now();
        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut tiles_arg = *tiles;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut p_dbg: CUdeviceptr = 0;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut tiles_arg as *mut NcSparseTileArg1422).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_dbg as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
        ];
        unsafe {
            if measure_gpu_event {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev0, self.ctx.compute_stream),
                    "1422 rec ev0",
                )?;
            }
            self.launch(
                self.fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                (tile_count as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
            if measure_gpu_event {
                check_cu(
                    (self.ctx.api.cuEventRecord)(ev1, self.ctx.compute_stream),
                    "1422 rec ev1",
                )?;
            }
        }
        self.ctx.sync_compute()?;
        let t1 = Instant::now();

        let gpu_event_ns = if measure_gpu_event {
            let mut ms: f32 = 0.0;
            unsafe {
                let res = (self.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
                check_cu(res, "1422 elapsed")?;
            }
            (ms.max(0.0) as f64 * 1e6) as u64
        } else {
            0
        };

        let mut tile_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
        let out_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(tile_keys.as_mut_ptr().cast::<u8>(), d2h_bytes)
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_bytes)?;
        let t2 = Instant::now();

        let best_key = tile_keys[..tile_count].iter().copied().max().unwrap_or(0);
        let chosen = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;
        let t3 = Instant::now();

        Ok((
            chosen,
            d2h_bytes as u64,
            (t1 - t0).as_nanos() as u64,
            (t2 - t1).as_nanos() as u64,
            (t3 - t2).as_nanos() as u64,
            gpu_event_ns,
        ))
    }

    /// Issue `#1422`: Out-of-timing step verification against full `nc_nvfp4_gemv_2r` on the exact
    /// same `self.x_buf`. Verifies:
    /// 1. Production call (`debug_logits_out = 0`) leaves poisoned `logits_f32` (`+Inf`) 100% untouched
    ///    and ignores stale `0xFFFF_FFFF_FFFF_FFFF` poison in `dsa_out_bf16[T..64]`.
    /// 2. Debug call (`debug_logits_out = self.logits_f32.ptr`) matches full `nc_nvfp4_gemv_2r` FP32
    ///    raw bits `0-ULP` on EVERY allowed row, leaves every skipped pair untouched `+Inf`, matches
    ///    EVERY per-tile `u64` partial key `0-bit`, and matches CPU ascending scan winning token ID!
    pub fn debug_verify_nvfp4_sparse_tile_from_current_x(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<(u32, usize, usize), String> {
        use crate::generated_low_ir::nc_sparse_tile_d2h_bytes_1422_ir;
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;

        let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = self.output_weight.as_ptr()
        else {
            return Err("requires nvfp4 output_weight".to_string());
        };
        let (tile_arg, tile_count) = build_sparse_tile_table_1422(allow_words)
            .ok_or_else(|| "debug_verify_nvfp4_sparse_tile called with T==0 or T>32".to_string())?;

        // 1. Full reference projection from `self.x_buf`
        self.ctx.sync_compute()?;
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut ref_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut ref_logits)?;

        // 2. Poison `logits_f32` with `+Inf` and `dsa_out_bf16[0..64]` with `0xFFFF_FFFF_FFFF_FFFF`
        let poison_inf = vec![f32::INFINITY; NC_VOCAB];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_from_host_bytes_fenced(poison_bytes)?;
        let poison_keys = [u64::MAX; 64];
        let poison_key_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_keys.as_ptr().cast::<u8>(), 64 * 8) };
        self.dsa_out_bf16
            .copy_from_host_bytes_fenced(poison_key_bytes)?;

        // 3. Production call (`debug_logits_out = 0`): must return exact ID, leave `logits_f32` untouched,
        //    and leave `dsa_out_bf16[tile_count..64]` poisoned!
        let (prod_id, ..) = self.grammar_sparse_tile_nvfp4_lmhead_argmax_u64(
            &tile_arg, tile_count, eos_id, true, false,
        )?;
        let mut prod_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut prod_logits)?;
        if prod_logits
            .iter()
            .any(|v| v.to_bits() != f32::INFINITY.to_bits())
        {
            return Err("production #1422 kernel mutated logits_f32!".to_string());
        }
        let mut out_keys_64 = [0u64; 64];
        let out_keys_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(out_keys_64.as_mut_ptr().cast::<u8>(), 64 * 8)
        };
        self.dsa_out_bf16.copy_to_host_bytes(out_keys_bytes)?;
        if out_keys_64[tile_count..64].iter().any(|&k| k != u64::MAX) {
            return Err("production #1422 kernel wrote past out_tile_keys[0..T]!".to_string());
        }

        // 4. Debug-output call (`debug_logits_out = self.logits_f32.ptr`) to verify raw FP32 bits
        self.dsa_out_bf16
            .copy_from_host_bytes_fenced(poison_key_bytes)?;
        let mut p_d = data;
        let mut p_s = scale;
        let mut p_s2 = scale2;
        let mut p_x = self.x_buf.ptr;
        let mut tiles_arg = tile_arg;
        let mut p_out = self.dsa_out_bf16.ptr;
        let mut p_dbg = self.logits_f32.ptr;
        let mut pm = NC_VOCAB as i32;
        let mut pk = NC_DIM as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_d as *mut CUdeviceptr).cast(),
            (&mut p_s as *mut CUdeviceptr).cast(),
            (&mut p_s2 as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut tiles_arg as *mut NcSparseTileArg1422).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
            (&mut p_dbg as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
        ];
        unsafe {
            self.launch(
                self.fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                (tile_count as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut dbg_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut dbg_logits)?;
        let mut dbg_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
        let d2h_bytes = nc_sparse_tile_d2h_bytes_1422_ir(tile_count as u64) as usize;
        let dbg_key_bytes: &mut [u8] = unsafe {
            core::slice::from_raw_parts_mut(dbg_keys.as_mut_ptr().cast::<u8>(), d2h_bytes)
        };
        self.dsa_out_bf16.copy_to_host_bytes(dbg_key_bytes)?;

        // 5. Compare every allowed row's FP32 raw bits, every tile's partial key, and CPU winning ID
        let mut cpu_best_id = eos_id;
        let mut cpu_best_val = f32::NEG_INFINITY;
        let mut allowed_checked = 0usize;
        for ti in 0..tile_count {
            let entry = tile_arg.packed[ti];
            let tile_id = (entry >> 16) as usize;
            let h16 = entry & 0xFFFFu32;
            let mut expected_tile_key = 0u64;
            for bit in 0..16usize {
                if ((h16 >> bit) & 1) != 0 {
                    let row = tile_id * 16 + bit;
                    let r = ref_logits[row];
                    let g = dbg_logits[row];
                    if g.to_bits() != r.to_bits() {
                        return Err(format!(
                            "sparse-tile #1422 row {row} FP32 bit mismatch: got=0x{:08x} ref=0x{:08x}",
                            g.to_bits(),
                            r.to_bits()
                        ));
                    }
                    let k = nc_grammar_f32_to_u64_key_cpu_1422(r, row as u32);
                    if k > expected_tile_key {
                        expected_tile_key = k;
                    }
                    allowed_checked += 1;
                    if r > cpu_best_val {
                        cpu_best_val = r;
                        cpu_best_id = row as u32;
                    }
                }
            }
            if dbg_keys[ti] != expected_tile_key || out_keys_64[ti] != expected_tile_key {
                return Err(format!(
                    "sparse-tile #1422 tile {ti} (tile_id={tile_id}) key mismatch: prod=0x{:016x} dbg=0x{:016x} ref=0x{:016x}",
                    out_keys_64[ti], dbg_keys[ti], expected_tile_key
                ));
            }
        }
        if prod_id != cpu_best_id {
            return Err(format!(
                "sparse-tile #1422 chosen token mismatch: gpu={prod_id} cpu_ref={cpu_best_id}"
            ));
        }
        Ok((prod_id, tile_count, allowed_checked))
    }

    /// Issue `#1406`: Out-of-timing step verification against full `nc_nvfp4_gemv_2r` on the
    /// exact same `self.x_buf`, poisoning every row of `logits_f32` with `+Inf` before running
    /// `nc_nvfp4_gemv_2r_masked` + `#1381` argmax. Verifies:
    /// 1. Every allowed row has `0-ULP` bit-exact FP32 parity with full `nc_nvfp4_gemv_2r`.
    /// 2. Every row in a completely forbidden 2-row pair remains untouched `+Inf`.
    /// 3. GPU masked chosen ID equals CPU ascending scan over full logits (`0` mismatch).
    /// 4. Leaves `self.logits_valid` unchanged (`false`).
    pub fn debug_verify_nvfp4_masked_gemv_from_current_x(
        &self,
        allow_words: &[u32],
        eos_id: u32,
    ) -> Result<(u32, usize), String> {
        let NcLinearPtr::Nvfp4 { .. } = self.output_weight.as_ptr() else {
            return Err("requires nvfp4 output_weight".to_string());
        };
        // 1. Full reference projection from `self.x_buf`
        self.ctx.sync_compute()?;
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut ref_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut ref_logits)?;

        // 2. Poison ALL 262,144 rows with `+Inf` (`0x7F80_0000`) so untouched forbidden rows stay +Inf
        let poison_inf = vec![f32::INFINITY; NC_VOCAB];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
        self.logits_f32.copy_from_host_bytes_fenced(poison_bytes)?;

        // 3. Run masked NVFP4 GEMV + #1381 argmax
        let (gpu_id, ..) =
            self.grammar_masked_nvfp4_lmhead_argmax_u64(allow_words, eos_id, false)?;
        let mut masked_logits = vec![0.0_f32; NC_VOCAB];
        self.logits_f32.copy_to_host_f32(&mut masked_logits)?;

        // 4. Verify bit-exact parity on every allowed row, untouched +Inf on skipped pairs, and CPU argmax
        let mut cpu_best_id = eos_id;
        let mut cpu_best_val = f32::NEG_INFINITY;
        let mut allowed_checked = 0usize;
        for (pair_idx, (&r0, &r1)) in ref_logits
            .chunks_exact(2)
            .map(|c| (&c[0], &c[1]))
            .enumerate()
        {
            let row0 = pair_idx * 2;
            let row1 = row0 + 1;
            let w = allow_words[row0 >> 5];
            let a0 = ((w >> (row0 & 31)) & 1) != 0;
            let a1 = ((w >> (row1 & 31)) & 1) != 0;
            if a0 || a1 {
                if masked_logits[row0].to_bits() != r0.to_bits() {
                    return Err(format!(
                        "row {row0} bit mismatch: masked=0x{:08x} ref=0x{:08x}",
                        masked_logits[row0].to_bits(),
                        r0.to_bits()
                    ));
                }
                if masked_logits[row1].to_bits() != r1.to_bits() {
                    return Err(format!(
                        "row {row1} bit mismatch: masked=0x{:08x} ref=0x{:08x}",
                        masked_logits[row1].to_bits(),
                        r1.to_bits()
                    ));
                }
                if a0 {
                    allowed_checked += 1;
                    if r0 > cpu_best_val {
                        cpu_best_val = r0;
                        cpu_best_id = row0 as u32;
                    }
                }
                if a1 {
                    allowed_checked += 1;
                    if r1 > cpu_best_val {
                        cpu_best_val = r1;
                        cpu_best_id = row1 as u32;
                    }
                }
            } else if masked_logits[row0].to_bits() != f32::INFINITY.to_bits()
                || masked_logits[row1].to_bits() != f32::INFINITY.to_bits()
            {
                return Err(format!(
                    "skipped pair ({row0},{row1}) was overwritten (0x{:08x}, 0x{:08x})",
                    masked_logits[row0].to_bits(),
                    masked_logits[row1].to_bits()
                ));
            }
        }
        if gpu_id != cpu_best_id {
            return Err(format!(
                "chosen token mismatch: gpu={gpu_id} cpu_ref={cpu_best_id}"
            ));
        }
        Ok((gpu_id, allowed_checked))
    }

    /// Snapshot the 32-layer GDP recurrent state (~24.6 MiB host RAM, `+0 B` VRAM) for
    /// `0-ULP` multi-turn `C=1` Prefix Reuse (`#1353`) while retaining the 8-layer DSA KV cache in VRAM.
    pub fn snapshot_prefix_state(
        &self,
        prefix_tokens: &[u32],
    ) -> Result<NemoChonkPrefixSnapshot, String> {
        self.ctx.sync_compute()?;
        let mut gdp_states = Vec::with_capacity(self.gdp_states.len());
        for b in self.gdp_states.iter().take(NC_GDP_LAYERS_SSOT) {
            let mut v = vec![0u8; b.byte_len];
            b.copy_to_host_bytes(&mut v)?;
            gdp_states.push(v);
        }
        let mut gdp_conv = Vec::with_capacity(self.gdp_conv_states.len());
        for b in self.gdp_conv_states.iter().take(NC_GDP_LAYERS_SSOT) {
            let mut v = vec![0u8; b.byte_len];
            b.copy_to_host_bytes(&mut v)?;
            gdp_conv.push(v);
        }
        let mut last_h_raw = vec![0u8; self.last_h_raw_f32.byte_len];
        self.last_h_raw_f32.copy_to_host_bytes(&mut last_h_raw)?;
        let mut last_h_norm = vec![0u8; self.last_h_norm_bf16.byte_len];
        self.last_h_norm_bf16.copy_to_host_bytes(&mut last_h_norm)?;
        Ok(NemoChonkPrefixSnapshot {
            tokens: prefix_tokens.to_vec(),
            pos: self.pos,
            mtp_kv_pos: self.mtp_kv_pos,
            prompt_history: self.prompt_history.clone(),
            gdp_states,
            gdp_conv,
            last_h_raw,
            last_h_norm,
        })
    }

    /// Restore a host `NemoChonkPrefixSnapshot` (`31,672,320 B` = `30.205 MiB`) into the active GDP
    /// buffers without altering `self.ssm_parity` (preserving `DualSlotReplaySSM` graph coherence, `#1353`).
    pub fn restore_prefix_snapshot(
        &mut self,
        snap: &NemoChonkPrefixSnapshot,
    ) -> Result<(), String> {
        self.bump_gpu_state_gen();
        self.pos = snap.pos;
        self.mtp_kv_pos = snap.mtp_kv_pos;
        self.logits_valid = false;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clone_from(&snap.prompt_history);
        for (b, v) in self
            .gdp_states
            .iter()
            .zip(&snap.gdp_states)
            .take(NC_GDP_LAYERS_SSOT)
        {
            b.copy_from_host_bytes_fenced(v)?;
        }
        for (b, v) in self
            .gdp_conv_states
            .iter()
            .zip(&snap.gdp_conv)
            .take(NC_GDP_LAYERS_SSOT)
        {
            b.copy_from_host_bytes_fenced(v)?;
        }
        self.last_h_raw_f32
            .copy_from_host_bytes_fenced(&snap.last_h_raw)?;
        self.last_h_norm_bf16
            .copy_from_host_bytes_fenced(&snap.last_h_norm)?;
        self.ctx.sync_compute()
    }

    /// Issue `#1425`: Capture complete multi-session Host-RAM state (32L GDP + 8L DSA KV +
    /// optional MTP KV) with `ExpPack` `0-ULP` BF16 compression when `!self.kv_int8 && use_exppack`.
    /// Issue `#1651`: Zero-allocation, zero-sync conservative upper-bound estimate (in Host RAM
    /// bytes) of `snapshot_full_session_state`, used by `park_with_pinned_budget_fits_1651_ir`
    /// to reject oversized parks BEFORE allocating host snapshot buffers.
    pub fn estimate_full_session_snapshot_bytes(&self) -> usize {
        let gdp_bytes: usize = self
            .gdp_states
            .iter()
            .take(NC_GDP_LAYERS_SSOT)
            .map(|b| b.byte_len)
            .sum::<usize>()
            .saturating_add(
                self.gdp_conv_states
                    .iter()
                    .take(NC_GDP_LAYERS_SSOT)
                    .map(|b| b.byte_len)
                    .sum::<usize>(),
            )
            .saturating_add(self.last_h_raw_f32.byte_len)
            .saturating_add(self.last_h_norm_bf16.byte_len);
        let pos = crate::generated_low_ir::gdp_dsa_kv_pos_clamped_1650_ir(
            self.pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let elem_bytes =
            crate::generated_low_ir::gdp_dsa_kv_elem_bytes_1650_ir(self.kv_int8) as usize;
        let dsa_layer_bytes = pos
            .saturating_mul(NC_DSA_HEAD_DIM * 2 + NC_DSA_IDX_DIM)
            .saturating_mul(elem_bytes);
        let mtp_pos = crate::generated_low_ir::gdp_dsa_mtp_active_pos_1650_ir(
            self.mtp.is_some(),
            self.mtp_kv_pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let mtp_layer_bytes = mtp_pos
            .saturating_mul(NC_DSA_HEAD_DIM * 2 + NC_DSA_IDX_DIM)
            .saturating_mul(elem_bytes);
        let raw_kv_bytes = NC_DSA_LAYERS_SSOT
            .saturating_mul(dsa_layer_bytes)
            .saturating_add(mtp_layer_bytes);
        let scale_bytes = if self.kv_int8 {
            let sc_bytes = pos.saturating_mul(4);
            let mtp_sc_bytes = mtp_pos.saturating_mul(4);
            NC_DSA_LAYERS_SSOT
                .saturating_mul(3)
                .saturating_mul(sc_bytes)
                .saturating_add(if self.mtp.is_some() {
                    3usize.saturating_mul(mtp_sc_bytes)
                } else {
                    0
                })
        } else {
            0
        };
        gdp_bytes
            .saturating_add(raw_kv_bytes)
            .saturating_add(scale_bytes)
    }

    pub fn snapshot_full_session_state(
        &self,
        prefix_tokens: &[u32],
        use_exppack: bool,
    ) -> Result<NemoChonkFullSessionSnapshot, String> {
        let gdp = self.snapshot_prefix_state(prefix_tokens)?;
        let pos = crate::generated_low_ir::gdp_dsa_kv_pos_clamped_1650_ir(
            self.pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let elem_bytes =
            crate::generated_low_ir::gdp_dsa_kv_elem_bytes_1650_ir(self.kv_int8) as usize;
        let k_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let v_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let idx_bytes = pos * NC_DSA_IDX_DIM * elem_bytes;
        let dsa_layer_bytes = k_bytes + v_bytes + idx_bytes;

        let mtp_pos = crate::generated_low_ir::gdp_dsa_mtp_active_pos_1650_ir(
            self.mtp.is_some(),
            self.mtp_kv_pos as u64,
            self.max_ctx as u64,
        ) as usize;
        let mtp_k_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_v_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_idx_bytes = mtp_pos * NC_DSA_IDX_DIM * elem_bytes;
        let mtp_layer_bytes = mtp_k_bytes + mtp_v_bytes + mtp_idx_bytes;

        let raw_kv_bytes = NC_DSA_LAYERS_SSOT * dsa_layer_bytes + mtp_layer_bytes;
        let mut raw_kv = vec![0u8; raw_kv_bytes];
        let mut off = 0usize;
        for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
            if crate::generated_low_ir::gdn_qsa_weight_plane_has_bytes_1650_ir(k_bytes as u64) {
                kv.k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + k_bytes])?;
                off += k_bytes;
                kv.v_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + v_bytes])?;
                off += v_bytes;
                kv.idx_k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + idx_bytes])?;
                off += idx_bytes;
            }
        }
        if let Some(ref mtp) = self.mtp {
            if mtp_k_bytes > 0 {
                mtp.kv
                    .k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_k_bytes])?;
                off += mtp_k_bytes;
                mtp.kv
                    .v_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_v_bytes])?;
                off += mtp_v_bytes;
                mtp.kv
                    .idx_k_cache
                    .copy_to_host_bytes(&mut raw_kv[off..off + mtp_idx_bytes])?;
            }
        }

        let mut kv_scales_raw = Vec::new();
        if self.kv_int8 {
            let sc_bytes = pos * 4;
            let mtp_sc_bytes = mtp_pos * 4;
            let total_sc = NC_DSA_LAYERS_SSOT * 3 * sc_bytes
                + if self.mtp.is_some() {
                    3 * mtp_sc_bytes
                } else {
                    0
                };
            kv_scales_raw.resize(total_sc, 0u8);
            let mut soff = 0usize;
            for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
                if sc_bytes > 0 {
                    for sbuf in [&kv.k_scale, &kv.v_scale, &kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_to_host_bytes(&mut kv_scales_raw[soff..soff + sc_bytes])?;
                        }
                        soff += sc_bytes;
                    }
                }
            }
            if let Some(ref mtp) = self.mtp {
                if mtp_sc_bytes > 0 {
                    for sbuf in [&mtp.kv.k_scale, &mtp.kv.v_scale, &mtp.kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_to_host_bytes(&mut kv_scales_raw[soff..soff + mtp_sc_bytes])?;
                        }
                        soff += mtp_sc_bytes;
                    }
                }
            }
        }

        let kv_compressed =
            crate::generated_low_ir::gdp_dsa_kv_compress_enabled_1650_ir(self.kv_int8, use_exppack);
        let kv_payload = if kv_compressed {
            crate::exppack::exppack_compress_bf16_bytes(&raw_kv)?
        } else {
            raw_kv
        };
        let gdp_bytes: usize = gdp.gdp_states.iter().map(|v| v.len()).sum::<usize>()
            + gdp.gdp_conv.iter().map(|v| v.len()).sum::<usize>()
            + gdp.last_h_raw.len()
            + gdp.last_h_norm.len();
        let stored_bytes = gdp_bytes + kv_payload.len() + kv_scales_raw.len();
        Ok(NemoChonkFullSessionSnapshot {
            gdp,
            kv_int8: self.kv_int8,
            kv_compressed,
            has_mtp_kv: self.mtp.is_some(),
            raw_kv_bytes,
            stored_bytes,
            kv_payload,
            kv_scales_raw,
        })
    }

    /// Issue `#1425`: Restore a `NemoChonkFullSessionSnapshot` into active GPU GDP + DSA KV + MTP KV
    /// buffers with fail-closed `ExpPack` decompression and `100% 0-ULP` fidelity.
    pub fn restore_full_session_state(
        &mut self,
        snap: &NemoChonkFullSessionSnapshot,
    ) -> Result<(), String> {
        if snap.kv_int8 != self.kv_int8 {
            return Err("nc restore_full_session_state: kv_int8 mode mismatch".to_string());
        }
        if snap.gdp.pos > self.max_ctx || snap.gdp.mtp_kv_pos > self.max_ctx {
            return Err("nc restore_full_session_state: snapshot exceeds max_ctx".to_string());
        }
        if snap.has_mtp_kv != self.mtp.is_some() {
            return Err("nc restore_full_session_state: MTP presence mismatch".to_string());
        }
        self.bump_gpu_state_gen();
        let raw_owned: Vec<u8>;
        let raw_kv: &[u8] = if snap.kv_compressed {
            raw_owned = crate::exppack::exppack_decompress_bf16_bytes(&snap.kv_payload)?;
            &raw_owned
        } else {
            &snap.kv_payload
        };
        if raw_kv.len() != snap.raw_kv_bytes {
            return Err(format!(
                "nc restore_full_session_state: decoded KV len {} != {}",
                raw_kv.len(),
                snap.raw_kv_bytes
            ));
        }

        // Restore GDP + conv + metadata first
        self.restore_prefix_snapshot(&snap.gdp)?;

        let pos = snap.gdp.pos;
        let mtp_pos = if self.mtp.is_some() {
            snap.gdp.mtp_kv_pos
        } else {
            0
        };
        let elem_bytes = if self.kv_int8 { 1usize } else { 2usize };
        let k_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let v_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let idx_bytes = pos * NC_DSA_IDX_DIM * elem_bytes;
        let mut off = 0usize;
        for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
            if k_bytes > 0 {
                kv.k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + k_bytes])?;
                off += k_bytes;
                kv.v_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + v_bytes])?;
                off += v_bytes;
                kv.idx_k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + idx_bytes])?;
                off += idx_bytes;
            }
        }
        if let Some(ref mtp) = self.mtp {
            let mk = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
            let mv = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
            let mi = mtp_pos * NC_DSA_IDX_DIM * elem_bytes;
            if mk > 0 {
                mtp.kv
                    .k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mk])?;
                off += mk;
                mtp.kv
                    .v_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mv])?;
                off += mv;
                mtp.kv
                    .idx_k_cache
                    .copy_from_host_bytes_fenced(&raw_kv[off..off + mi])?;
            }
        }
        if self.kv_int8 {
            let sc_bytes = pos * 4;
            let mtp_sc_bytes = mtp_pos * 4;
            let mut soff = 0usize;
            for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
                if sc_bytes > 0 {
                    for sbuf in [&kv.k_scale, &kv.v_scale, &kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_from_host_bytes_fenced(
                                &snap.kv_scales_raw[soff..soff + sc_bytes],
                            )?;
                        }
                        soff += sc_bytes;
                    }
                }
            }
            if let Some(ref mtp) = self.mtp {
                if mtp_sc_bytes > 0 {
                    for sbuf in [&mtp.kv.k_scale, &mtp.kv.v_scale, &mtp.kv.idx_k_scale] {
                        if let Some(ref sb) = sbuf {
                            sb.copy_from_host_bytes_fenced(
                                &snap.kv_scales_raw[soff..soff + mtp_sc_bytes],
                            )?;
                        }
                        soff += mtp_sc_bytes;
                    }
                }
            }
        }
        self.ctx.sync_compute()
    }

    /// Issue `#1385`: Validate current live 66 GPU region byte lengths against Lean 4 SSOT
    /// (`nc_prefix_region_len_1385_ir`) and collect `(dev_ptr, offset, len)` dynamically
    /// (safe across `DualSlotReplay` pointer swaps; never touches `self.ssm_parity`).
    pub(crate) fn collect_prefix_66_regions(
        &self,
        pinned_bytes: usize,
    ) -> Result<
        [(CUdeviceptr, usize, usize); crate::generated_spec::NC_PREFIX_REGION_COUNT_1385_SSOT],
        String,
    > {
        use crate::generated_low_ir::{
            nc_prefix_batch_eligible_1385_ir, nc_prefix_region_len_1385_ir,
            nc_prefix_region_offset_1385_ir,
        };
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };
        let total: usize = self.gdp_states.iter().map(|b| b.byte_len).sum::<usize>()
            + self
                .gdp_conv_states
                .iter()
                .map(|b| b.byte_len)
                .sum::<usize>()
            + self.last_h_raw_f32.byte_len
            + self.last_h_norm_bf16.byte_len;
        if !nc_prefix_batch_eligible_1385_ir(
            self.gdp_states.len() as u64,
            self.gdp_conv_states.len() as u64,
            pinned_bytes as u64,
            total as u64,
        ) {
            return Err(format!(
                "#1385 prefix layout ineligible: gdp={} conv={} total={} (expected {}) pinned={}",
                self.gdp_states.len(),
                self.gdp_conv_states.len(),
                total,
                NC_PREFIX_TOTAL_BYTES_1385_SSOT,
                pinned_bytes
            ));
        }
        let mut out = [(0u64, 0usize, 0usize); NC_PREFIX_REGION_COUNT_1385_SSOT];
        for (i, b) in self.gdp_states.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            if b.byte_len != len {
                return Err(format!("gdp_states[{i}] byte_len {} != {len}", b.byte_len));
            }
            out[i] = (b.ptr, off, len);
        }
        for (i, b) in self.gdp_conv_states.iter().enumerate() {
            let idx = 32 + i;
            let len = nc_prefix_region_len_1385_ir(idx as u64) as usize;
            let off = nc_prefix_region_offset_1385_ir(idx as u64) as usize;
            if b.byte_len != len {
                return Err(format!(
                    "gdp_conv_states[{i}] byte_len {} != {len}",
                    b.byte_len
                ));
            }
            out[idx] = (b.ptr, off, len);
        }
        let len64 = nc_prefix_region_len_1385_ir(64) as usize;
        let off64 = nc_prefix_region_offset_1385_ir(64) as usize;
        if self.last_h_raw_f32.byte_len != len64 {
            return Err(format!(
                "last_h_raw_f32 byte_len {} != {len64}",
                self.last_h_raw_f32.byte_len
            ));
        }
        out[64] = (self.last_h_raw_f32.ptr, off64, len64);
        let len65 = nc_prefix_region_len_1385_ir(65) as usize;
        let off65 = nc_prefix_region_offset_1385_ir(65) as usize;
        if self.last_h_norm_bf16.byte_len != len65 {
            return Err(format!(
                "last_h_norm_bf16 byte_len {} != {len65}",
                self.last_h_norm_bf16.byte_len
            ));
        }
        out[65] = (self.last_h_norm_bf16.ptr, off65, len65);
        Ok(out)
    }

    /// Issue `#1385`: Snapshot 66 prefix regions (`31,672,320 B`, `+0 B` VRAM) into a reusable
    /// `NemoChonkPinnedPrefixSlot` using Arm B (`PinnedAsync`) or Arm C (`PinnedBatch`).
    ///
    /// Invalidates `slot` before issuing DMA and republishes metadata ONLY after stream sync succeeds.
    pub fn snapshot_prefix_into_slot(
        &self,
        slot: &mut NemoChonkPinnedPrefixSlot,
        prefix_tokens: &[u32],
        requested_mode: NcPrefixCopyMode,
        record_gpu_events: bool,
    ) -> Result<NcPrefixTransferTiming, String> {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };
        use std::time::Instant;

        let t_total = Instant::now();
        // Hide prior generation before overwriting the single reusable pinned buffer!
        slot.invalidate();

        let mut first_pin_ns = 0u64;
        if slot.buf.is_none() {
            let tp = Instant::now();
            let pinned = PinnedHostBuf::alloc_uninit(&self.ctx, NC_PREFIX_TOTAL_BYTES_1385_SSOT)?;
            first_pin_ns = tp.elapsed().as_nanos() as u64;
            slot.buf = Some(pinned);
        }

        let pinned_bytes = slot.buf.as_ref().unwrap().byte_len;
        let regions = self.collect_prefix_66_regions(pinned_bytes)?;

        // Resolve Arm C -> Arm B before issuing if driver lacks `cuMemcpyBatchAsync(_v2)`.
        let effective_mode = match requested_mode {
            NcPrefixCopyMode::PinnedBatch if self.ctx.has_memcpy_batch_async() => {
                NcPrefixCopyMode::PinnedBatch
            }
            NcPrefixCopyMode::PinnedBatch | NcPrefixCopyMode::PinnedAsync => {
                NcPrefixCopyMode::PinnedAsync
            }
            NcPrefixCopyMode::LegacySync => {
                return Err(
                    "snapshot_prefix_into_slot called with LegacySync; use snapshot_prefix_state"
                        .to_string(),
                );
            }
        };

        // Preserve producer completion boundary on compute_stream (and any prior aux work).
        let stream = self.ctx.compute_stream;
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        let have_events = record_gpu_events
            && unsafe {
                (self.ctx.api.cuEventCreate)(&mut ev0, 0) == CUDA_SUCCESS
                    && (self.ctx.api.cuEventCreate)(&mut ev1, 0) == CUDA_SUCCESS
            };
        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev0, stream);
            }
        }

        let t_issue = Instant::now();
        let pinned = slot.buf.as_mut().unwrap();
        let issue_res: Result<(), String> = match effective_mode {
            NcPrefixCopyMode::PinnedBatch => {
                let host_base = pinned.host_ptr as u64;
                let mut dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
                for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
                    let (dev_ptr, off, len) = regions[i];
                    dsts[i] = host_base + off as u64;
                    srcs[i] = dev_ptr;
                    sizes[i] = len;
                }
                let mut attrs = CUmemcpyAttributes::stream_ordered();
                self.ctx
                    .memcpy_batch_async_compute(&mut dsts, &mut srcs, &mut sizes, &mut attrs)
            }
            NcPrefixCopyMode::PinnedAsync => {
                let mut r: Result<(), String> = Ok(());
                for (i, b) in self.gdp_states.iter().enumerate().take(NC_GDP_LAYERS_SSOT) {
                    let (_, off, len) = regions[i];
                    if let Err(e) = b.copy_to_pinned_compute_async(pinned, off, len) {
                        r = Err(e);
                        break;
                    }
                }
                if r.is_ok() {
                    for (i, b) in self
                        .gdp_conv_states
                        .iter()
                        .enumerate()
                        .take(NC_GDP_LAYERS_SSOT)
                    {
                        let (_, off, len) = regions[32 + i];
                        if let Err(e) = b.copy_to_pinned_compute_async(pinned, off, len) {
                            r = Err(e);
                            break;
                        }
                    }
                }
                if r.is_ok() {
                    let (_, off, len) = regions[64];
                    r = self
                        .last_h_raw_f32
                        .copy_to_pinned_compute_async(pinned, off, len);
                }
                if r.is_ok() {
                    let (_, off, len) = regions[65];
                    r = self
                        .last_h_norm_bf16
                        .copy_to_pinned_compute_async(pinned, off, len);
                }
                r
            }
            NcPrefixCopyMode::LegacySync => unreachable!(),
        };
        let issue_ns = t_issue.elapsed().as_nanos() as u64;

        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev1, stream);
            }
        }
        let t_wait = Instant::now();
        // Always drain stream even on partial issue failure so pinned buffer is never accessed after err!
        let sync_res = self.ctx.sync_compute();
        let wait_ns = t_wait.elapsed().as_nanos() as u64;

        let mut gpu_event_ns = 0u64;
        if have_events {
            if let Some(elapsed_fn) = self.ctx.api.cuEventElapsedTime {
                let mut ms = 0.0_f32;
                if unsafe { elapsed_fn(&mut ms, ev0, ev1) } == CUDA_SUCCESS && ms >= 0.0 {
                    gpu_event_ns = (ms as f64 * 1_000_000.0) as u64;
                }
            }
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        issue_res?;
        sync_res?;

        // Publish metadata atomically ONLY after all 66 regions landed cleanly in pinned host RAM.
        slot.tokens = prefix_tokens.to_vec();
        slot.pos = self.pos;
        slot.mtp_kv_pos = self.mtp_kv_pos;
        slot.prompt_history = self.prompt_history.clone();
        slot.last_mode = Some(effective_mode);
        slot.valid = true;
        slot.bind_live_gpu(
            self.gpu_state_gen,
            self.ssm_parity,
            self.gdp_buffer_ptr_digest(),
        );

        Ok(NcPrefixTransferTiming {
            first_pin_ns,
            issue_ns,
            wait_ns,
            total_ns: t_total.elapsed().as_nanos() as u64,
            gpu_event_ns,
            mode_used: Some(effective_mode),
        })
    }

    /// Issue `#1385`: Restore 66 prefix regions (`31,672,320 B`, `+0 B` VRAM) from a valid
    /// `NemoChonkPinnedPrefixSlot` into active GPU GDP buffers using Arm B (`PinnedAsync`) or
    /// Arm C (`PinnedBatch`). Never overwrites `self.ssm_parity` (`DualSlotReplay` safe).
    pub fn restore_prefix_from_slot(
        &mut self,
        slot: &NemoChonkPinnedPrefixSlot,
        requested_mode: NcPrefixCopyMode,
        record_gpu_events: bool,
    ) -> Result<NcPrefixTransferTiming, String> {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_spec::NC_PREFIX_REGION_COUNT_1385_SSOT;
        use std::time::Instant;

        let t_total = Instant::now();
        if !slot.valid {
            return Err("#1385 restore_prefix_from_slot called on invalid slot".to_string());
        }
        let pinned = slot
            .buf
            .as_ref()
            .ok_or_else(|| "#1385 restore_prefix_from_slot missing pinned buffer".to_string())?;
        let regions = self.collect_prefix_66_regions(pinned.byte_len)?;

        let effective_mode = match requested_mode {
            NcPrefixCopyMode::PinnedBatch if self.ctx.has_memcpy_batch_async() => {
                NcPrefixCopyMode::PinnedBatch
            }
            NcPrefixCopyMode::PinnedBatch | NcPrefixCopyMode::PinnedAsync => {
                NcPrefixCopyMode::PinnedAsync
            }
            NcPrefixCopyMode::LegacySync => {
                return Err(
                    "restore_prefix_from_slot called with LegacySync; use restore_prefix_snapshot"
                        .to_string(),
                );
            }
        };

        self.logits_valid = false;
        self.bump_gpu_state_gen();
        let stream = self.ctx.compute_stream;
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        let have_events = record_gpu_events
            && unsafe {
                (self.ctx.api.cuEventCreate)(&mut ev0, 0) == CUDA_SUCCESS
                    && (self.ctx.api.cuEventCreate)(&mut ev1, 0) == CUDA_SUCCESS
            };
        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev0, stream);
            }
        }

        let t_issue = Instant::now();
        let issue_res: Result<(), String> = match effective_mode {
            NcPrefixCopyMode::PinnedBatch => {
                let host_base = pinned.host_ptr as u64;
                let mut dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
                let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
                for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
                    let (dev_ptr, off, len) = regions[i];
                    dsts[i] = dev_ptr;
                    srcs[i] = host_base + off as u64;
                    sizes[i] = len;
                }
                let mut attrs = CUmemcpyAttributes::stream_ordered();
                self.ctx
                    .memcpy_batch_async_compute(&mut dsts, &mut srcs, &mut sizes, &mut attrs)
            }
            NcPrefixCopyMode::PinnedAsync => {
                let mut r: Result<(), String> = Ok(());
                for (i, b) in self.gdp_states.iter().enumerate().take(NC_GDP_LAYERS_SSOT) {
                    let (_, off, len) = regions[i];
                    if let Err(e) = b.copy_from_pinned_compute_async(pinned, off, len) {
                        r = Err(e);
                        break;
                    }
                }
                if r.is_ok() {
                    for (i, b) in self
                        .gdp_conv_states
                        .iter()
                        .enumerate()
                        .take(NC_GDP_LAYERS_SSOT)
                    {
                        let (_, off, len) = regions[32 + i];
                        if let Err(e) = b.copy_from_pinned_compute_async(pinned, off, len) {
                            r = Err(e);
                            break;
                        }
                    }
                }
                if r.is_ok() {
                    let (_, off, len) = regions[64];
                    r = self
                        .last_h_raw_f32
                        .copy_from_pinned_compute_async(pinned, off, len);
                }
                if r.is_ok() {
                    let (_, off, len) = regions[65];
                    r = self
                        .last_h_norm_bf16
                        .copy_from_pinned_compute_async(pinned, off, len);
                }
                r
            }
            NcPrefixCopyMode::LegacySync => unreachable!(),
        };
        let issue_ns = t_issue.elapsed().as_nanos() as u64;

        if have_events {
            unsafe {
                let _ = (self.ctx.api.cuEventRecord)(ev1, stream);
            }
        }
        let t_wait = Instant::now();
        let sync_res = self.ctx.sync_compute();
        let wait_ns = t_wait.elapsed().as_nanos() as u64;

        let mut gpu_event_ns = 0u64;
        if have_events {
            if let Some(elapsed_fn) = self.ctx.api.cuEventElapsedTime {
                let mut ms = 0.0_f32;
                if unsafe { elapsed_fn(&mut ms, ev0, ev1) } == CUDA_SUCCESS && ms >= 0.0 {
                    gpu_event_ns = (ms as f64 * 1_000_000.0) as u64;
                }
            }
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        issue_res?;
        sync_res?;

        // Commit engine position & clear pending MTP queues ONLY after all 66 H2D copies landed!
        self.pos = slot.pos;
        self.mtp_kv_pos = slot.mtp_kv_pos;
        self.pending_mtp_h.clear();
        self.pending_mtp_toks.clear();
        self.prompt_history.clone_from(&slot.prompt_history);

        Ok(NcPrefixTransferTiming {
            first_pin_ns: 0,
            issue_ns,
            wait_ns,
            total_ns: t_total.elapsed().as_nanos() as u64,
            gpu_event_ns,
            mode_used: Some(effective_mode),
        })
    }

    /// Issue `#1353`: Prefill `delta_ids` starting at current `self.pos` (preserving prior DSA KV
    /// & GDP state for `0-ULP` multi-turn prefix reuse!). Bridges the boundary MTP KV slot
    /// `(last_h[pos-1], delta_ids[0])` when `sync_mtp_kv` is enabled.
    pub fn prefill_delta_tokens(
        &mut self,
        delta_ids: &[u32],
        sync_mtp_kv: bool,
    ) -> Result<u32, String> {
        if !nc_tekken_text_nonempty_1387_ir(delta_ids.len() as u64) {
            return Err("empty delta prompt".to_string());
        }
        self.bump_gpu_state_gen();
        let use_mtp = sync_mtp_kv
            && self.has_native_mtp()
            && nc_mtp_can_speculate(self.pos + delta_ids.len(), self.max_ctx, self.kv_int8);
        // Bridge the previous prefix's final hidden state into MTP KV slot `pos - 1`
        if nc_mtp_bridge_kv_ready_1387_ir(use_mtp, self.pos as u64, self.mtp_kv_pos as u64) {
            let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
            let h_p = if use_normed_h {
                self.last_h_norm_bf16.ptr
            } else {
                self.last_h_raw_f32.ptr
            };
            let _ =
                self.run_mtp_single_step(h_p, use_normed_h, delta_ids[0], self.pos - 1, false)?;
            self.mtp_kv_pos = self.pos;
        }
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            delta_ids.len() as u64,
            (self.pos + delta_ids.len()) as u64,
        ) {
            return self.prefill_macro_chunked_from_pos(delta_ids, use_mtp);
        }
        self.prompt_history.extend_from_slice(delta_ids);
        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let total = delta_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            let pos0 = self.pos;
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last = offset + take == total;
                let res = self.prefill_chunk_batched(&delta_ids[offset..offset + take], is_last)?;
                if use_mtp {
                    for i in 0..take.min(NC_PREFILL_CHUNK_SSOT) {
                        let next_idx = offset + i + 1;
                        if nc_cursor_has_more_1387_ir(next_idx as u64, total as u64) {
                            let h_p = if use_normed_h {
                                self.prefill_h_norm_bf16.ptr + (i * NC_DIM * 2) as u64
                            } else {
                                self.prefill_h_raw_f32.ptr + (i * NC_DIM * 4) as u64
                            };
                            let _ = self.run_mtp_single_step(
                                h_p,
                                use_normed_h,
                                delta_ids[next_idx],
                                pos0 + i,
                                false,
                            )?;
                            self.mtp_kv_pos = pos0 + i + 1;
                        }
                    }
                }
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res
                        .ok_or_else(|| "missing batched delta prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(delta_ids[offset], is_last)?;
                if use_mtp && nc_cursor_has_more_1387_ir((offset + 1) as u64, total as u64) {
                    let h_p = if use_normed_h {
                        self.x_buf.ptr
                    } else {
                        self.last_h_raw_f32.ptr
                    };
                    let _ = self.run_mtp_single_step(
                        h_p,
                        use_normed_h,
                        delta_ids[offset + 1],
                        pos0,
                        false,
                    )?;
                    self.mtp_kv_pos = pos0 + 1;
                }
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing delta prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    #[inline]
    pub(crate) unsafe fn launch_smem(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        check_cu(
            (self.ctx.api.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                stream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            ),
            "cuLaunchKernel(nemochonk)",
        )
    }

    #[inline]
    pub(crate) unsafe fn launch(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_smem(func, grid, block, 0, params, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_bf16_gemv(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        // Use 2-row register-sharing GEMV for B=1 large projections (2x less X traffic + 2x weight MLP!).
        if nc_bf16_gemv_m1_fast_1387_ir(b.max(0) as u64, m.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pmode = mode;
            let mut args: [*mut c_void; 6] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            let gx = (m as u32) / 16;
            return self.launch(
                self.fns.bf16_gemv_2r,
                (gx, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        // Single-read weight-sharing GEMV for `2 <= B <= 4` speculative verify: loads every weight
        // ONCE from GDDR7 (`4x` less DRAM traffic than `nc_bf16_gemv` at B=4, 100% 0-ULP identical!).
        if nc_small_batch_wshare_1387_ir(b.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pb = b;
            let mut pmode = mode;
            let mut args: [*mut c_void; 7] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
            let gx = (m as u32).div_ceil(warps_per_cta);
            return self.launch(
                self.fns.bf16_gemv_batch_wshare,
                (gx, 1, 1),
                (warps_per_cta * 32, 1, 1),
                &mut args,
                stream,
            );
        }
        // Issue #1680 (`nc_sm120_smem_cliffs_b16_1680`): `5 <= B <= 16` conflict-free `8 KiB` SMEM
        // + pre-barrier `__ldcs` BF16 GEMV (`16x` less GDDR7 router/indexer weight traffic, `0-ULP`!).
        if nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
            let mut p_w = w_ptr;
            let mut p_x = x_ptr;
            let mut p_o = out_ptr;
            let mut pm = m;
            let mut pk = k;
            let mut pb = b;
            let mut pmode = mode;
            let mut args: [*mut c_void; 7] = [
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pmode as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.bf16_gemv_b16_1680,
                ((m as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        let mut p_w = w_ptr;
        let mut p_x = x_ptr;
        let mut p_o = out_ptr;
        let mut pm = m;
        let mut pk = k;
        let mut pb = b;
        let mut pmode = mode;
        let mut args: [*mut c_void; 7] = [
            (&mut p_w as *mut CUdeviceptr).cast(),
            (&mut p_x as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut pm as *mut i32).cast(),
            (&mut pk as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pmode as *mut i32).cast(),
        ];
        // Adaptive warps/CTA to eliminate wave quantization on small-M shapes (idx_wk M=128, w_gate_down M=1280).
        let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
        let gx = (m as u32).div_ceil(warps_per_cta);
        self.launch(
            self.fns.bf16_gemv,
            (gx, b as u32, 1),
            (warps_per_cta * 32, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_bf16_linear_batch(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        // Use cuBLASLt BF16 Tensor Cores for wide prefill (`b > 32`); for `1 <= b <= 32` speculative
        // verify (`#1677`) use `nc_bf16_gemv` so accumulation order is 100% 0-ULP bit-identical to B=1 solo!
        if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
            if let (Some(ref lt), Some(ref ws)) = (&self.cublaslt, &self.lt_ws) {
                return lt.gemm_bf16(
                    w_ptr,
                    x_ptr,
                    out_f32_ptr,
                    m,
                    b,
                    k,
                    true,
                    if accumulate { 1.0 } else { 0.0 },
                    ws.ptr,
                    stream,
                );
            }
        }
        self.launch_bf16_gemv(
            w_ptr,
            x_ptr,
            out_f32_ptr,
            m,
            k,
            b,
            if accumulate { 1 } else { 0 },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn launch_bf16_linear_batch_raw(
        &self,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_bf16_linear_batch(w_ptr, x_ptr, out_f32_ptr, m, k, b, accumulate, stream)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn launch_linear_batch_raw(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_linear_batch(w, x_ptr, out_f32_ptr, m, k, b, accumulate, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_kv_store_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        qkv_ptr: CUdeviceptr,
        idx_k_ptr: CUdeviceptr,
        d_pos_ptr: CUdeviceptr,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if kv.is_int8() {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos0 = pos0 as i32;
            let mut pb = b as i32;
            let mut args: [*mut c_void; 13] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_ks as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_vs as *mut CUdeviceptr).cast(),
                (&mut p_ik as *mut CUdeviceptr).cast(),
                (&mut p_iks as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            return self.launch(
                self.fns.dsa_kv_and_idx_k_store_batch_int8,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            );
        }
        if nc_dsa_kv_store_single_1387_ir(b as u64) {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_ikc = kv.idx_k_cache.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos = pos0 as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_ikc as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_kv_and_idx_k_store,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )
        } else {
            let mut p_qkv = qkv_ptr;
            let mut p_ikr = idx_k_ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_ikc = kv.idx_k_cache.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_pos0 = pos0 as i32;
            let mut pb = b as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_ikc as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_kv_and_idx_k_store_batch,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )
        }
    }

    /// Runtime toggle for Issue `#1416` 16-key x 4-head single-row INT8 DSA Pass 1 (ABBA harness).
    pub fn set_dsa_pass1_single_16x4_enabled(&mut self, enabled: bool) {
        self.dsa_pass1_single_16x4_enabled = enabled;
    }

    pub(crate) unsafe fn launch_dsa_indexer_single_decode_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_single_impl(kv, dsa, x_ptr, seq_len, true, stream)
    }

    pub(crate) unsafe fn launch_dsa_indexer_single_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_single_impl(kv, dsa, x_ptr, seq_len, false, stream)
    }

    pub(crate) unsafe fn launch_dsa_indexer_single_impl(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        x_ptr: CUdeviceptr,
        seq_len: usize,
        is_single_decode: bool,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        {
            let mut p_x = x_ptr;
            let mut p_w = dsa.idx_q_in_norm_w.ptr;
            let mut p_b = dsa.idx_q_in_norm_b.ptr;
            let mut p_o = self.idx_q_norm.ptr;
            let mut eps = NC_EPS_IDX_LN;
            let mut args: [*mut c_void; 5] = [
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_w as *mut CUdeviceptr).cast(),
                (&mut p_b as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut eps as *mut f32).cast(),
            ];
            self.launch(
                self.fns.layernorm_3072,
                (1, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.launch_linear_gemv(
            dsa.idx_wq_b.as_ptr(),
            self.idx_q_norm.ptr,
            self.idx_q_buf.ptr,
            (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
            NC_DIM as i32,
            1,
            0,
            stream,
        )?;
        self.launch_bf16_gemv(
            dsa.idx_weights_proj.ptr,
            x_ptr,
            self.idx_w_buf.ptr,
            NC_DSA_IDX_HEADS as i32,
            NC_DIM as i32,
            1,
            0,
            stream,
        )?;
        if kv.is_int8() {
            // 0-host-sync GPU 2-Pass 11-bit Radix Top-2048!
            check_cu(
                (self.ctx.api.cuMemsetD32Async)(self.idx_hist_single.ptr, 0, 2048, stream),
                "memset(idx_hist_single)",
            )?;
            let pos0 = (seq_len - 1) as i32;
            if nc_dsa_pass1_single_16x4_eligible_1416_ir(
                self.dsa_pass1_single_16x4_enabled,
                is_single_decode,
                kv.is_int8(),
                seq_len as u64,
                self.max_ctx as u64,
            ) {
                let mut p_qi = self.idx_q_buf.ptr;
                let mut p_wi = self.idx_w_buf.ptr;
                let mut p_ik = kv.idx_k_cache.ptr;
                let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_sc = self.idx_scores.ptr;
                let mut p_h = self.idx_hist_single.ptr;
                let mut p_sl = seq_len as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_sl as *mut i32).cast(),
                ];
                let tile_part = crate::tile_partition::TilePartition2D::new(
                    1,
                    seq_len,
                    1,
                    crate::generated_spec::NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
                    self.max_ctx,
                )
                .map_err(|e| format!("nc_dsa_pass1_16x4 TilePartition2D invalid: {e:?}"))?;
                let grid_x = tile_part.grid_c as u32;
                debug_assert_eq!(
                    grid_x,
                    nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32
                );
                self.launch(
                    self.fns.dsa_indexer_scores_hist_single_16x4_int8,
                    (grid_x, 1, 1),
                    (NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
                let mut p_qi = self.idx_q_buf.ptr;
                let mut p_wi = self.idx_w_buf.ptr;
                let mut p_ik = kv.idx_k_cache.ptr;
                let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_sc = self.idx_scores.ptr;
                let mut p_h = self.idx_hist_single.ptr;
                let mut p_p0 = pos0;
                let mut pb = 1i32;
                let mut pstr = self.max_ctx as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_qi as *mut CUdeviceptr).cast(),
                    (&mut p_wi as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_iks as *mut CUdeviceptr).cast(),
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_indexer_scores_hist_batch_int8,
                    ((seq_len as u32).div_ceil(256), 1, 1),
                    (128, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_dsa_topk2048_dispatch_raw(
                self.idx_scores.ptr,
                self.idx_hist_single.ptr,
                self.idx_topk_dev.ptr,
                pos0 as usize,
                1,
                self.max_ctx,
                stream,
            )?;
            return Ok((self.idx_topk_dev.ptr, NC_DSA_TOPK as i32));
        }

        // BF16 exact host sort fallback
        {
            let mut p_qi = self.idx_q_buf.ptr;
            let mut p_wi = self.idx_w_buf.ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_sc = self.idx_scores.ptr;
            let mut p_sl = seq_len as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut p_qi as *mut CUdeviceptr).cast(),
                (&mut p_wi as *mut CUdeviceptr).cast(),
                (&mut p_ik as *mut CUdeviceptr).cast(),
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut p_sl as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_indexer_scores,
                ((seq_len as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut scores_host = vec![0.0f32; seq_len];
        self.idx_scores.copy_to_host_f32(&mut scores_host)?;
        let mut order: Vec<i32> = (0..seq_len as i32).collect();
        order.select_nth_unstable_by(NC_DSA_TOPK, |&a, &b| {
            scores_host[b as usize]
                .total_cmp(&scores_host[a as usize])
                .then_with(|| a.cmp(&b))
        });
        order.truncate(NC_DSA_TOPK);
        order.sort_unstable();
        let bytes = core::slice::from_raw_parts(order.as_ptr().cast::<u8>(), order.len() * 4);
        self.idx_topk_dev.copy_from_host_bytes_fenced(bytes)?;
        Ok((self.idx_topk_dev.ptr, NC_DSA_TOPK as i32))
    }

    /// Issue `#1292`: Shared INT8 DSA Lightning Indexer Pass 1 across `B ∈ [2, 4]` verify rows
    /// (`P >= 2048`). Runs the exact single-row LayerNorm + Q/weight GEMVs into borrowed idle
    /// `NcMacroPrefillScratch` rows `0..B` (`0 B` extra VRAM), then launches
    /// `nc_dsa_indexer_scores_hist_batch_int8` ONCE to share all INT8 index key reads across `B` rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_indexer_verify_batch_pass1_raw(
        &self,
        kv: &NcDsaKvLayer,
        dsa: &DsaMixerGpu,
        sc: &NcMacroPrefillScratch,
        x_base: CUdeviceptr,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let q_row_bytes = NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4;
        let w_row_bytes = NC_DSA_IDX_HEADS * 4;
        for t in 0..b {
            let x_row = x_base + (t * NC_DIM * 2) as u64;
            {
                let mut p_x = x_row;
                let mut p_w = dsa.idx_q_in_norm_w.ptr;
                let mut p_b = dsa.idx_q_in_norm_b.ptr;
                let mut p_o = self.idx_q_norm.ptr;
                let mut eps = NC_EPS_IDX_LN;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_w as *mut CUdeviceptr).cast(),
                    (&mut p_b as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                self.launch(
                    self.fns.layernorm_3072,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_linear_gemv(
                dsa.idx_wq_b.as_ptr(),
                self.idx_q_norm.ptr,
                sc.idx_q_sub.ptr + (t * q_row_bytes) as u64,
                (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            self.launch_bf16_gemv(
                dsa.idx_weights_proj.ptr,
                x_row,
                sc.idx_w_sub.ptr + (t * w_row_bytes) as u64,
                NC_DSA_IDX_HEADS as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
        }
        check_cu(
            (self.ctx.api.cuMemsetD32Async)(
                sc.idx_hist_sub.ptr,
                0,
                b * NC_VERIFY_IDX_HIST_BINS_1292_SSOT,
                stream,
            ),
            "memset(idx_hist_sub_verify)",
        )?;
        let grid_x = nc_dsa_verify_idx_share_grid_x_1292_ir(pos0 as u64, b as u64) as u32;
        let mut p_qi = sc.idx_q_sub.ptr;
        let mut p_wi = sc.idx_w_sub.ptr;
        let mut p_ik = kv.idx_k_cache.ptr;
        let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
        let mut p_sc = sc.idx_scores_sub.ptr;
        let mut p_h = sc.idx_hist_sub.ptr;
        let mut p_p0 = pos0 as i32;
        let mut pb = b as i32;
        let mut pstr = sc.max_ctx_alloc as i32;
        let mut args: [*mut c_void; 9] = [
            (&mut p_qi as *mut CUdeviceptr).cast(),
            (&mut p_wi as *mut CUdeviceptr).cast(),
            (&mut p_ik as *mut CUdeviceptr).cast(),
            (&mut p_iks as *mut CUdeviceptr).cast(),
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut p_h as *mut CUdeviceptr).cast(),
            (&mut p_p0 as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pstr as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_indexer_scores_hist_batch_int8,
            (grid_x, 1, 1),
            (128, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Issue `#1404`: Toggle chunk-parallel 0-ULP Exact Top-2048 Pass 2 (`seq_len > 16384`, `B <= 8`).
    pub fn set_dsa_par_topk_enabled(&mut self, enabled: bool) {
        self.dsa_par_topk_enabled = enabled;
    }

    /// Issue `#1404`: Unified Pass-2 Top-2048 dispatch routing long contexts (`seq_len > 16384`, `B <= 8`)
    /// through DSMEM-free, CUDA-Graph-safe chunk-parallel (`chunk=4096`) exact selection, and shorter
    /// contexts directly through single-CTA `nc_dsa_topk2048_select_batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_topk2048_dispatch_raw(
        &self,
        scores_ptr: CUdeviceptr,
        hist_ptr: CUdeviceptr,
        topk_ptr: CUdeviceptr,
        pos0: usize,
        b: usize,
        score_stride: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let max_seq_len = pos0.saturating_add(b);
        if nc_dsa_par_topk_eligible_1404_ir(
            self.dsa_par_topk_enabled,
            max_seq_len as u64,
            b as u64,
            score_stride as u64,
        ) {
            let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(max_seq_len as u64) as u32;
            let thresh_ptr = self.idx_par_topk_scratch.ptr;
            let counts_ptr = thresh_ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;
            {
                let mut p_h = hist_ptr;
                let mut p_th = thresh_ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_topk2048_find_thresh_batch,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_sc = scores_ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = score_stride as i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.dsa_topk2048_par_count_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_sc = scores_ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_tk = topk_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = score_stride as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                return self.launch(
                    self.fns.dsa_topk2048_par_scatter_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                );
            }
        }
        let mut p_sc = scores_ptr;
        let mut p_h = hist_ptr;
        let mut p_tk = topk_ptr;
        let mut p_p0 = pos0 as i32;
        let mut pb = b as i32;
        let mut pstr = score_stride as i32;
        let mut args: [*mut c_void; 6] = [
            (&mut p_sc as *mut CUdeviceptr).cast(),
            (&mut p_h as *mut CUdeviceptr).cast(),
            (&mut p_tk as *mut CUdeviceptr).cast(),
            (&mut p_p0 as *mut i32).cast(),
            (&mut pb as *mut i32).cast(),
            (&mut pstr as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_topk2048_select_batch,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Issue `#1364` / `#1404`: Batched Pass-2 deterministic Top-2048 launch across all `B` verify rows.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_batch_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos0: usize,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_dsa_topk2048_dispatch_raw(
            sc.idx_scores_sub.ptr,
            sc.idx_hist_sub.ptr,
            sc.idx_topk_sub.ptr,
            pos0,
            b,
            sc.max_ctx_alloc,
            stream,
        )
    }

    /// Issue `#1292` / `#1346` / `#1404`: Per-row Pass 2 deterministic Top-2048 selection into `dst_topk`.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_row_to_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos_row: usize,
        row_idx: usize,
        dst_topk: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        let p_sc = sc.idx_scores_sub.ptr + (row_idx * sc.max_ctx_alloc * 4) as u64;
        let p_h = sc.idx_hist_sub.ptr + (row_idx * NC_VERIFY_IDX_HIST_BINS_1292_SSOT * 4) as u64;
        self.launch_dsa_topk2048_dispatch_raw(
            p_sc,
            p_h,
            dst_topk,
            pos_row,
            1,
            sc.max_ctx_alloc,
            stream,
        )?;
        Ok((dst_topk, NC_DSA_TOPK as i32))
    }

    /// Issue `#1292`: Per-row Pass 2 Top-2048 selection into `self.idx_topk_dev`.
    pub(crate) unsafe fn launch_dsa_indexer_pass2_row_raw(
        &self,
        sc: &NcMacroPrefillScratch,
        pos_row: usize,
        row_idx: usize,
        stream: CUstream,
    ) -> Result<(CUdeviceptr, i32), String> {
        self.launch_dsa_indexer_pass2_row_to_raw(
            sc,
            pos_row,
            row_idx,
            self.idx_topk_dev.ptr,
            stream,
        )
    }

    /// Issue `#1346` / `#1339`: Batched B-row Split-KV INT8 MQA (`u4`) + merge (`0 B` extra VRAM).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_mqa_decode_batch_raw(
        &self,
        kv: &NcDsaKvLayer,
        qkv_ptr: CUdeviceptr,
        topk_sub_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        split_o_ptr: CUdeviceptr,
        split_ml_ptr: CUdeviceptr,
        n_attend: i32,
        n_splits: i32,
        b: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_q = qkv_ptr;
        let mut p_kc = kv.k_cache.ptr;
        let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
        let mut p_vc = kv.v_cache.ptr;
        let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
        let mut p_tk = topk_sub_ptr;
        let mut p_so = split_o_ptr;
        let mut p_sml = split_ml_ptr;
        let mut p_na = n_attend;
        let mut p_ns = n_splits;
        let mut p_b = b as i32;
        let mut args: [*mut c_void; 11] = [
            (&mut p_q as *mut CUdeviceptr).cast(),
            (&mut p_kc as *mut CUdeviceptr).cast(),
            (&mut p_ks as *mut CUdeviceptr).cast(),
            (&mut p_vc as *mut CUdeviceptr).cast(),
            (&mut p_vs as *mut CUdeviceptr).cast(),
            (&mut p_tk as *mut CUdeviceptr).cast(),
            (&mut p_so as *mut CUdeviceptr).cast(),
            (&mut p_sml as *mut CUdeviceptr).cast(),
            (&mut p_na as *mut i32).cast(),
            (&mut p_ns as *mut i32).cast(),
            (&mut p_b as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_mqa_decode_split_int8_u4_batch,
            (NC_DSA_HEADS as u32, n_splits as u32, b as u32),
            (256, 1, 1),
            &mut args,
            stream,
        )?;
        let mut p_so2 = split_o_ptr;
        let mut p_sml2 = split_ml_ptr;
        let mut p_o2 = out_ptr;
        let mut p_ns2 = n_splits;
        let mut p_b2 = b as i32;
        let mut margs: [*mut c_void; 5] = [
            (&mut p_so2 as *mut CUdeviceptr).cast(),
            (&mut p_sml2 as *mut CUdeviceptr).cast(),
            (&mut p_o2 as *mut CUdeviceptr).cast(),
            (&mut p_ns2 as *mut i32).cast(),
            (&mut p_b2 as *mut i32).cast(),
        ];
        self.launch(
            self.fns.dsa_mqa_split_merge_batch,
            (NC_DSA_HEADS as u32, 1, b as u32),
            (256, 1, 1),
            &mut margs,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dsa_mqa_decode_raw(
        &self,
        kv: &NcDsaKvLayer,
        q_ptr: CUdeviceptr,
        topk_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        d_pos_ptr: CUdeviceptr,
        n_attend: i32,
        n_splits: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        if kv.is_int8() {
            let mut p_q = q_ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
            let mut p_tk = topk_ptr;
            let mut p_o = out_ptr;
            let mut p_so = self.dsa_split_o.ptr;
            let mut p_sml = self.dsa_split_ml.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_na = n_attend;
            let mut p_ns = n_splits;
            let mut args: [*mut c_void; 12] = [
                (&mut p_q as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_ks as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_vs as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut p_so as *mut CUdeviceptr).cast(),
                (&mut p_sml as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_na as *mut i32).cast(),
                (&mut p_ns as *mut i32).cast(),
            ];
            let use_u4 =
                nc_dsa_mqa_use_prefetch_u4_1331_ir(self.mqa_prefetch_u4, n_splits.max(0) as u64);
            let mqa_fn = if use_u4 {
                self.fns.dsa_mqa_decode_split_int8_u4
            } else {
                self.fns.dsa_mqa_decode_split_int8
            };
            self.launch(
                mqa_fn,
                (NC_DSA_HEADS as u32, n_splits as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        } else {
            let mut p_q = q_ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_tk = topk_ptr;
            let mut p_o = out_ptr;
            let mut p_so = self.dsa_split_o.ptr;
            let mut p_sml = self.dsa_split_ml.ptr;
            let mut p_dp = d_pos_ptr;
            let mut p_na = n_attend;
            let mut p_ns = n_splits;
            let mut args: [*mut c_void; 10] = [
                (&mut p_q as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut p_so as *mut CUdeviceptr).cast(),
                (&mut p_sml as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_na as *mut i32).cast(),
                (&mut p_ns as *mut i32).cast(),
            ];
            let use_u4 =
                nc_dsa_mqa_use_prefetch_u4_1331_ir(self.mqa_prefetch_u4, n_splits.max(0) as u64);
            let mqa_fn = if use_u4 {
                self.fns.dsa_mqa_decode_split_u4
            } else {
                self.fns.dsa_mqa_decode_split
            };
            self.launch(
                mqa_fn,
                (NC_DSA_HEADS as u32, n_splits as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        if nc_dsa_mqa_needs_reduce_1387_ir(n_splits.max(0) as u64) {
            let mut p_so2 = self.dsa_split_o.ptr;
            let mut p_sml2 = self.dsa_split_ml.ptr;
            let mut p_o2 = out_ptr;
            let mut p_ns2 = n_splits;
            let mut margs: [*mut c_void; 4] = [
                (&mut p_so2 as *mut CUdeviceptr).cast(),
                (&mut p_sml2 as *mut CUdeviceptr).cast(),
                (&mut p_o2 as *mut CUdeviceptr).cast(),
                (&mut p_ns2 as *mut i32).cast(),
            ];
            self.launch(
                self.fns.dsa_mqa_split_merge,
                (NC_DSA_HEADS as u32, 1, 1),
                (256, 1, 1),
                &mut margs,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_gemv_raw(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_linear_gemv(w, x_ptr, out_ptr, m, k, b, mode, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_gemv(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        mode: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        match w {
            NcLinearPtr::Bf16(w_ptr) => {
                self.launch_bf16_gemv(w_ptr, x_ptr, out_ptr, m, k, b, mode, stream)
            }
            NcLinearPtr::Mxfp8 { data, scale } => {
                let mut p_d = data;
                let mut p_s = scale;
                let mut p_x = x_ptr;
                let mut p_o = out_ptr;
                let mut pm = m;
                let mut pk = k;
                let mut pb = b;
                let mut pmode = mode;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pmode as *mut i32).cast(),
                ];
                let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
                let gx = (m as u32).div_ceil(warps_per_cta);
                self.launch(
                    self.fns.mxfp8_gemv_batch_wshare,
                    (gx, 1, 1),
                    (warps_per_cta * 32, 1, 1),
                    &mut args,
                    stream,
                )
            }
            NcLinearPtr::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                if nc_nvfp4_gemv_m1_fast_1387_ir(b.max(0) as u64, m.max(0) as u64, k.max(0) as u64)
                {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_2r,
                        ((m as u32) / 16, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                if nc_nvfp4_gemv_small_batch_1387_ir(
                    b.max(0) as u64,
                    m.max(0) as u64,
                    k.max(0) as u64,
                ) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    let smem = (b as u32) * (k as u32) * 2;
                    return self.launch_smem(
                        self.fns.nvfp4_gemv_batch_2r,
                        ((m as u32) / 16, 1, 1),
                        (256, 1, 1),
                        smem,
                        &mut args,
                        stream,
                    );
                }
                if nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_b16_1680,
                        ((m as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                let mut p_d = data;
                let mut p_s = scale;
                let mut p_s2 = scale2;
                let mut p_x = x_ptr;
                let mut p_o = out_ptr;
                let mut pm = m;
                let mut pk = k;
                let mut pb = b;
                let mut pmode = mode;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pmode as *mut i32).cast(),
                ];
                let warps_per_cta = nc_gemv_warps_per_cta_1387_ir(m.max(0) as u64) as u32;
                let gx = (m as u32).div_ceil(warps_per_cta);
                self.launch(
                    self.fns.nvfp4_gemv_batch_wshare,
                    (gx, 1, 1),
                    (warps_per_cta * 32, 1, 1),
                    &mut args,
                    stream,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_batch(
        &self,
        w: NcLinearPtr,
        x_ptr: CUdeviceptr,
        out_f32_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        accumulate: bool,
        stream: CUstream,
    ) -> Result<(), String> {
        if nc_batch_use_gemv_1387_ir(b.max(0) as u64) {
            return self.launch_linear_gemv(
                w,
                x_ptr,
                out_f32_ptr,
                m,
                k,
                b,
                if accumulate { 1 } else { 0 },
                stream,
            );
        }
        match w {
            NcLinearPtr::Bf16(w_ptr) => self.launch_bf16_linear_batch(
                w_ptr,
                x_ptr,
                out_f32_ptr,
                m,
                k,
                b,
                accumulate,
                stream,
            ),
            NcLinearPtr::Mxfp8 { data, scale } => {
                if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
                    if let Some(ref scr) = self.dequant_bf16_scratch {
                        if nc_dequant_scratch_fits_1677_ir(
                            scr.byte_len as u64,
                            m.max(0) as u64,
                            k.max(0) as u64,
                        ) {
                            let mut p_d = data;
                            let mut p_s = scale;
                            let mut p_o = scr.ptr;
                            let mut pm = m;
                            let mut pk = k;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_d as *mut CUdeviceptr).cast(),
                                (&mut p_s as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut pm as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let pairs = ((m as u64) * (k as u64)) / 2;
                            self.launch(
                                self.fns.dequant_mxfp8_to_bf16,
                                (pairs.div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                            return self.launch_bf16_linear_batch(
                                scr.ptr,
                                x_ptr,
                                out_f32_ptr,
                                m,
                                k,
                                b,
                                accumulate,
                                stream,
                            );
                        }
                    }
                }
                // Issue #1677: When `dequant_bf16_scratch` is omitted (`Nvfp4TrunkFp8Head`) or
                // `[m, k]` exceeds scratch (`output_weight` 1.50 GiB > 108.56 MiB), slice safely
                // into `<= 4`-row `mxfp8_gemv_batch_wshare` sub-batches (`0` OOB, `+0 B` VRAM).
                let mut off = 0i32;
                let mode = if accumulate { 1 } else { 0 };
                while nc_cursor_has_more_1387_ir(off.max(0) as u64, b.max(0) as u64) {
                    let take = nc_linear_gemv_chunk_rows_1677_ir(off.max(0) as u64, b.max(0) as u64)
                        as i32;
                    self.launch_linear_gemv(
                        w,
                        x_ptr + (off as u64) * (k as u64) * 2,
                        out_f32_ptr + (off as u64) * (m as u64) * 4,
                        m,
                        k,
                        take,
                        mode,
                        stream,
                    )?;
                    off += take;
                }
                Ok(())
            }
            NcLinearPtr::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                if nc_bf16_batch_use_lt_wide_1677_ir(b.max(0) as u64) {
                    if let Some(ref scr) = self.dequant_bf16_scratch {
                        if nc_dequant_scratch_fits_1677_ir(
                            scr.byte_len as u64,
                            m.max(0) as u64,
                            k.max(0) as u64,
                        ) {
                            let mut p_d = data;
                            let mut p_s = scale;
                            let mut p_s2 = scale2;
                            let mut p_o = scr.ptr;
                            let mut pm = m;
                            let mut pk = k;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_d as *mut CUdeviceptr).cast(),
                                (&mut p_s as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut pm as *mut i32).cast(),
                                (&mut pk as *mut i32).cast(),
                            ];
                            let pairs = ((m as u64) * (k as u64)) / 2;
                            self.launch(
                                self.fns.dequant_nvfp4_to_bf16,
                                (pairs.div_ceil(256) as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                            return self.launch_bf16_linear_batch(
                                scr.ptr,
                                x_ptr,
                                out_f32_ptr,
                                m,
                                k,
                                b,
                                accumulate,
                                stream,
                            );
                        }
                    }
                }
                // Slice into `<= 4`-row fast NVFP4 GEMV batches when `dequant_bf16_scratch` is omitted
                // (frees +108.56 MiB VRAM for `b_macro = 16384` single-pass 16K prefill on 32 GB GPUs!).
                // Issue #1344: When `M=262144, K=3072, mode=0, B>=8` and `nvfp4_lmhead_8r_mode > 0`,
                // process full 8-row tiles via 24 KiB K-split kernel and handle remainder `0..7` below.
                let mut off = 0i32;
                let mode = if accumulate { 1 } else { 0 };
                let lmhead_8r = nc_nvfp4_lmhead_8r_eligible_1344_ir(
                    true,
                    true,
                    self.nvfp4_lmhead_8r_mode > 0,
                    m as u64,
                    k as u64,
                    b as u64,
                    mode as u64,
                );
                // Issue #1680 (`nc_sm120_smem_cliffs_b16_1680`): For `5 <= B <= 16` and `256`-aligned `K`,
                // run `16 KiB` (`3 CTAs/SM`) 2-row/warp (`16` rows/CTA) conflict-free SMEM + software-pipelined
                // `__ldcs` NVFP4 GEMV in ONE launch (`4x` less GDDR7 weight traffic, `100% 0-ULP` bit-exact!).
                if !lmhead_8r && nc_nvfp4_use_b16_smem_1680_ir(b.max(0) as u64, k.max(0) as u64) {
                    let mut p_d = data;
                    let mut p_s = scale;
                    let mut p_s2 = scale2;
                    let mut p_x = x_ptr;
                    let mut p_o = out_f32_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = mode;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_d as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    return self.launch(
                        self.fns.nvfp4_gemv_b16_1680,
                        ((m as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    );
                }
                if lmhead_8r {
                    let func = if self.nvfp4_lmhead_8r_mode == 2 {
                        self.fns.nvfp4_gemv_lmhead_8r_ksplit_xor
                    } else {
                        self.fns.nvfp4_gemv_lmhead_8r_ksplit
                    };
                    let gx = (m as u32).div_ceil(16);
                    while nc_nvfp4_batch_has8_1387_ir(b.max(0) as u64, off.max(0) as u64) {
                        let mut p_d = data;
                        let mut p_s = scale;
                        let mut p_s2 = scale2;
                        let mut p_x = x_ptr + (off as u64) * (k as u64) * 2;
                        let mut p_o = out_f32_ptr + (off as u64) * (m as u64) * 4;
                        let mut pm = m;
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_d as *mut CUdeviceptr).cast(),
                            (&mut p_s as *mut CUdeviceptr).cast(),
                            (&mut p_s2 as *mut CUdeviceptr).cast(),
                            (&mut p_x as *mut CUdeviceptr).cast(),
                            (&mut p_o as *mut CUdeviceptr).cast(),
                            (&mut pm as *mut i32).cast(),
                        ];
                        self.launch_smem(func, (gx, 1, 1), (256, 1, 1), 24_576, &mut args, stream)?;
                        off += 8;
                    }
                }
                while nc_cursor_has_more_1387_ir(off.max(0) as u64, b.max(0) as u64) {
                    let take = nc_linear_gemv_chunk_rows_1677_ir(off.max(0) as u64, b.max(0) as u64)
                        as i32;
                    self.launch_linear_gemv(
                        w,
                        x_ptr + (off as u64) * (k as u64) * 2,
                        out_f32_ptr + (off as u64) * (m as u64) * 4,
                        m,
                        k,
                        take,
                        mode,
                        stream,
                    )?;
                    off += take;
                }
                Ok(())
            }
        }
    }

    pub(crate) unsafe fn launch_wide_write_and_read_batch(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 15] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0 as *mut f32).cast(),
            (&mut rw1 as *mut f32).cast(),
            (&mut rw2 as *mut f32).cast(),
            (&mut p_nw as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_wide_write_and_read_dual_batch(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    pub(crate) unsafe fn launch_wide_write_and_read(
        &self,
        write_conn: WideConnHost,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 15] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0 as *mut f32).cast(),
            (&mut rw1 as *mut f32).cast(),
            (&mut rw2 as *mut f32).cast(),
            (&mut p_nw as *mut CUdeviceptr).cast(),
            (&mut p_o as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_wide_write_and_read_dual(
        &self,
        write_conn: WideConnHost,
        read_wa: [f32; 3],
        norm_wa_ptr: CUdeviceptr,
        out_a_ptr: CUdeviceptr,
        read_wb: [f32; 3],
        norm_wb_ptr: CUdeviceptr,
        out_b_ptr: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = self.streams_buf.ptr;
        let mut p_upd = self.update_buf.ptr;
        let mut r0 = write_conn.ret_w[0];
        let mut r1 = write_conn.ret_w[1];
        let mut r2 = write_conn.ret_w[2];
        let mut w0 = write_conn.write_w[0];
        let mut w1 = write_conn.write_w[1];
        let mut w2 = write_conn.write_w[2];
        let mut rw0a = read_wa[0];
        let mut rw1a = read_wa[1];
        let mut rw2a = read_wa[2];
        let mut p_nwa = norm_wa_ptr;
        let mut p_oa = out_a_ptr;
        let mut rw0b = read_wb[0];
        let mut rw1b = read_wb[1];
        let mut rw2b = read_wb[2];
        let mut p_nwb = norm_wb_ptr;
        let mut p_ob = out_b_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = 1i32;
        let mut args: [*mut c_void; 20] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_upd as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut rw0a as *mut f32).cast(),
            (&mut rw1a as *mut f32).cast(),
            (&mut rw2a as *mut f32).cast(),
            (&mut p_nwa as *mut CUdeviceptr).cast(),
            (&mut p_oa as *mut CUdeviceptr).cast(),
            (&mut rw0b as *mut f32).cast(),
            (&mut rw1b as *mut f32).cast(),
            (&mut rw2b as *mut f32).cast(),
            (&mut p_nwb as *mut CUdeviceptr).cast(),
            (&mut p_ob as *mut CUdeviceptr).cast(),
            (&mut eps as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch(
            self.fns.wide_write_and_read_rmsnorm_dual,
            (1, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Record a full single-token forward pass on `stream`.
    /// When `use_dev_state` is true (CUDA Graph capture mode), reads `tok_id` from `out_tok_dev`
    /// and `pos` from `d_pos_dev`, assumes `pos < NC_DSA_TOPK`, and increments `d_pos_dev` inside
    /// `nc_argmax_stage2` / `CertHead` so the captured graph replays across all decode steps with ZERO host copies!
    /// Returns `Ok(true)` iff the `0-ULP` Certified Proxy LM Head (`CertHead`) executed.
    pub(crate) fn record_single_token_on_stream(
        &self,
        stream: CUstream,
        use_dev_state: bool,
        token_id_imm: u32,
        pos_imm: usize,
        proj_mode: NcOutputProjMode,
    ) -> Result<bool, String> {
        let seq_len = pos_imm + 1;
        let d_pos_ptr: CUdeviceptr = if use_dev_state { self.d_pos_dev.ptr } else { 0 };
        let d_tok_ptr: CUdeviceptr = if use_dev_state {
            self.out_tok_dev.ptr
        } else {
            0
        };

        unsafe {
            // 1. Embedding -> 3 Wide Residual streams
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_dtok = d_tok_ptr;
                let mut tid_val = token_id_imm;
                let mut p_str = self.streams_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_dtok as *mut CUdeviceptr).cast(),
                    (&mut tid_val as *mut u32).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init,
                    ((NC_DIM as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Initial Wide Residual read for block 0 (all subsequent reads are fused with the previous write!)
            {
                let b0 = &self.blocks[0];
                if let FfnGpu::Moe(ref moe) = b0.ffn {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0a = b0.attn_conn.read_w[0];
                    let mut rw1a = b0.attn_conn.read_w[1];
                    let mut rw2a = b0.attn_conn.read_w[2];
                    let mut p_nwa = b0.attn_norm_w.ptr;
                    let mut p_oa = self.x_buf.ptr;
                    let mut rw0b = moe.shortcut_read_w[0];
                    let mut rw1b = moe.shortcut_read_w[1];
                    let mut rw2b = moe.shortcut_read_w[2];
                    let mut p_nwb = moe.shortcut_norm_w.ptr;
                    let mut p_ob = self.shortcut_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 13] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0a as *mut f32).cast(),
                        (&mut rw1a as *mut f32).cast(),
                        (&mut rw2a as *mut f32).cast(),
                        (&mut p_nwa as *mut CUdeviceptr).cast(),
                        (&mut p_oa as *mut CUdeviceptr).cast(),
                        (&mut rw0b as *mut f32).cast(),
                        (&mut rw1b as *mut f32).cast(),
                        (&mut rw2b as *mut f32).cast(),
                        (&mut p_nwb as *mut CUdeviceptr).cast(),
                        (&mut p_ob as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm_dual,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                } else {
                    let mut p_str = self.streams_buf.ptr;
                    let mut rw0 = b0.attn_conn.read_w[0];
                    let mut rw1 = b0.attn_conn.read_w[1];
                    let mut rw2 = b0.attn_conn.read_w[2];
                    let mut p_nw = b0.attn_norm_w.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_read_rmsnorm,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            // 2. All 40 hybrid blocks (every write is FUSED with the next sublayer's read+RMSNorm!)
            let n_blocks = self.blocks.len().min(NC_NUM_BLOCKS_SSOT);
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                let blk = &self.blocks[bi];

                // 2a. Mixer: GDP (M) or DSA (*)
                match &blk.mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_gemv(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_step,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_gate = self.gdp_in_buf.ptr + (NC_GDP_CONV_CH * 4) as u64;
                            let mut p_beta = p_gate + (NC_GDP_V_TOTAL * 4) as u64;
                            let mut p_dec = p_beta + (NC_GDP_HEADS * NC_GDP_R * 4) as u64;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_gate as *mut CUdeviceptr).cast(),
                                (&mut p_beta as *mut CUdeviceptr).cast(),
                                (&mut p_dec as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_step,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_gemv(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_gemv(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            d_pos_ptr,
                            pos_imm,
                            1,
                            stream,
                        )?;
                        let (topk_ptr, n_attend) =
                            if !use_dev_state && nc_dsa_use_topk_1387_ir(seq_len as u64) {
                                self.launch_dsa_indexer_single_decode_raw(
                                    &self.dsa_kv[dsa.dsa_idx],
                                    dsa,
                                    self.x_buf.ptr,
                                    seq_len,
                                    stream,
                                )?
                            } else {
                                (0u64, seq_len as i32)
                            };
                        let n_splits: i32 = if use_dev_state
                            || nc_dsa_use_split_kv_1387_ir(n_attend.max(0) as u64)
                        {
                            NC_DSA_SPLIT_KV as i32
                        } else {
                            1
                        };
                        self.launch_dsa_mqa_decode_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            self.dsa_qkv_buf.ptr,
                            topk_ptr,
                            self.dsa_out_bf16.ptr,
                            d_pos_ptr,
                            if use_dev_state { 0 } else { n_attend },
                            n_splits,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                }

                // Helper closure-like transition: write `post_conn` and read the next block (or final readout).
                let post_conn = match &blk.ffn {
                    FfnGpu::None => blk.attn_conn,
                    FfnGpu::Dense(dense) => {
                        // FUSED: attn write + dense FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            dense.conn.read_w,
                            dense.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dense.w1.as_ptr(),
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dense.w2.as_ptr(),
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        dense.conn
                    }
                    FfnGpu::Moe(moe) => {
                        // FUSED: attn write + MoE shared FFN read!
                        self.launch_wide_write_and_read(
                            blk.attn_conn,
                            moe.conn.read_w,
                            moe.norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        // Fused [gate(512), routed_expert_down_proj(768)] on shortcut_buf
                        self.launch_bf16_gemv(
                            moe.w_gate_down.ptr,
                            self.shortcut_buf.ptr,
                            self.moe_gate_down.ptr,
                            (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Top-10 NORMALIZED_SIGMOID router
                        {
                            let mut p_log = self.moe_gate_down.ptr;
                            let mut p_rb = moe.router_biases.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_ws = self.moe_top_weights.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_log as *mut CUdeviceptr).cast(),
                                (&mut p_rb as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_ws as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_router_topk10,
                                (1, 1, 1),
                                (NC_MOE_EXPERTS as u32, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Algebraic Half-Rate NVFP4 W1 + Clamped ReLU^2 (converts F32 latent -> FP16 in SMEM!)
                        let (w1_d, w1_s, w1_s2, w2_d, w2_s, w2_s2) = moe.experts.dev_ptrs();
                        {
                            let mut p_w1 = w1_d;
                            let mut p_s1 = w1_s;
                            let mut p_s2 = w1_s2;
                            let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_w1 as *mut CUdeviceptr).cast(),
                                (&mut p_s1 as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_x as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_mid as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_nvfp4_w1_clamped_relu2,
                                ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Expert-sharded NVFP4 W2 (960 CTAs, 8 KiB SMEM mid_f16) -> moe_w2_part_f32 [10, 768]
                        {
                            let mut p_w2 = w2_d;
                            let mut p_s1 = w2_s;
                            let mut p_s2 = w2_s2;
                            let mut p_mid = self.moe_mid_f16.ptr;
                            let mut p_ids = self.moe_top_ids.ptr;
                            let mut p_ws = self.moe_top_weights.ptr;
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut args: [*mut c_void; 7] = [
                                (&mut p_w2 as *mut CUdeviceptr).cast(),
                                (&mut p_s1 as *mut CUdeviceptr).cast(),
                                (&mut p_s2 as *mut CUdeviceptr).cast(),
                                (&mut p_mid as *mut CUdeviceptr).cast(),
                                (&mut p_ids as *mut CUdeviceptr).cast(),
                                (&mut p_ws as *mut CUdeviceptr).cast(),
                                (&mut p_part as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.moe_nvfp4_w2_part,
                                ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Deterministic Top-10 reduce + RMSNorm(768) -> moe_out_lat_bf16
                        {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = moe.routed_norm_w.ptr;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768,
                                (1, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        // Shared expert: w1 + clamped_relu2 -> dense_mid_bf16, w2 -> update_buf
                        self.launch_linear_gemv(
                            moe.shared_w1.as_ptr(),
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_MOE_HIDDEN as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            moe.shared_w2.as_ptr(),
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_HIDDEN as i32,
                            1,
                            0,
                            stream,
                        )?;
                        // Add routed_expert_up_proj @ moe_out_lat_bf16 into update_buf (mode = 1)
                        self.launch_linear_gemv(
                            moe.routed_up_proj.as_ptr(),
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            1,
                            1,
                            stream,
                        )?;
                        moe.conn
                    }
                };

                // FUSED write of `post_conn` + read of NEXT block (or final readout if last block!)
                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                    }
                } else {
                    // Last block: FUSED write + final Wide Residual readout + RMSNorm -> x_buf + last_h_raw_f32!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.last_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            if nc_mtp_skip_logits_1387_ir(proj_mode != NcOutputProjMode::None) {
                return Ok(false);
            }

            // Issue #1388 / #1398: 0-ULP Certified Proxy LM Head (`3.53x` less DRAM vs BF16)
            // decoupled from `use_dev_state` so BOTH Graph (`pos < 2048`) AND host-stepped long-context
            // `GreedyIdOnly` decode (`pos >= 2048` / `--no-graph`, preserving DSA Top-2048 indexer!)
            // use `CertHead` while `FullLogits` consumers always execute full-vocab GEMV.
            if nc_cert_head_single_token_eligible_1398_ir(
                !self.is_offloaded(),
                self.cert_head_enabled,
                proj_mode.to_u64(),
                use_dev_state,
                self.cert_head_non_graph_enabled,
            ) {
                if let Some(ref ch) = self.cert_head {
                    let ch_d_pos = if nc_cert_head_uses_dev_pos_1398_ir(use_dev_state) {
                        d_pos_ptr
                    } else {
                        0
                    };
                    let fm = if self.cert_head_force_overflow {
                        NC_CERT_HEAD_FAULT_FORCE_OVERFLOW_1398_SSOT
                    } else {
                        0
                    };
                    ch.enqueue_greedy(
                        self.x_buf.ptr,
                        self.out_tok_dev.ptr,
                        ch_d_pos,
                        1,
                        fm,
                        stream,
                    )?;
                    return Ok(true);
                }
            }

            // 3. FP32 Unembedding LM Head [262144, 3072] -> logits_f32
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;

            // 4. 2-Stage Deterministic Argmax (+ increments d_pos_dev in CUDA Graph mode!)
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024); // 256
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = d_pos_ptr;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        Ok(false)
    }

    /// Execute one token forward pass through all 40 blocks, updating GDP recurrent states and
    /// DSA KV/Indexer caches at `self.pos`. If `compute_logits` is true, runs final readout +
    /// full-vocab FP32 LM head + deterministic argmax and returns `Some(next_token_id)` with
    /// `self.logits_valid = true`.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
            return Err(format!(
                "context length {} exceeded max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        if self.is_offloaded() {
            return self.forward_token_offloaded(token_id, compute_logits);
        }
        let proj_mode = if compute_logits {
            NcOutputProjMode::FullLogits
        } else {
            NcOutputProjMode::None
        };
        let used_ch = self.record_single_token_on_stream(
            self.ctx.compute_stream,
            false,
            token_id,
            self.pos,
            proj_mode,
        )?;
        self.bump_gpu_state_gen();
        self.pos += 1;
        self.logits_valid = nc_logits_valid_after_single_step_1398_ir(proj_mode.to_u64(), used_ch);
        if nc_mtp_skip_logits_1387_ir(compute_logits) {
            return Ok(None);
        }
        self.diag_full_vocab_steps += 1;
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    /// Issue `#1398`: Internal single-token forward pass for greedy ID-only consumers
    /// (`decode_streaming` outside CUDA Graph and `decode_mtp_streaming` solo fallback).
    /// Keeps `use_dev_state = false` (preserving long-context DSA Top-2048 indexer) while
    /// allowing resident `CertHead` with `d_pos_dev_ptr = 0`, host `self.pos += 1`, and
    /// fail-closed `self.logits_valid = false`.
    pub(crate) fn forward_token_greedy_id_only(&mut self, token_id: u32) -> Result<u32, String> {
        if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
            return Err(format!(
                "context length {} exceeded max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        if self.is_offloaded() {
            let tok = self
                .forward_token_offloaded(token_id, true)?
                .ok_or_else(|| "missing offloaded decode token".to_string())?;
            self.logits_valid = nc_logits_valid_after_single_step_1398_ir(
                NcOutputProjMode::GreedyIdOnly.to_u64(),
                false,
            );
            return Ok(tok);
        }
        let proj_mode = NcOutputProjMode::GreedyIdOnly;
        let used_ch = self.record_single_token_on_stream(
            self.ctx.compute_stream,
            false,
            token_id,
            self.pos,
            proj_mode,
        )?;
        self.bump_gpu_state_gen();
        self.pos += 1;
        self.logits_valid = nc_logits_valid_after_single_step_1398_ir(proj_mode.to_u64(), used_ch);
        if used_ch {
            self.diag_non_graph_cert_head_steps += 1;
        } else {
            self.diag_full_vocab_steps += 1;
        }
        self.ctx.sync_compute()?;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Single-token forward pass for 24–32 GB Offloaded MoE (`RTX PRO 4500 32GB`), supporting
    /// clean `A-B-B-A` comparison between:
    /// - `NcOffloadSchedule::SerialPostMixer` (Arm A: Mixer -> Router -> H2D stall -> Routed -> Shared)
    /// - `NcOffloadSchedule::ExactRouterLookahead` (Arm B: Early Exact Router on pre-mixer `shortcut_buf`
    ///   BEFORE Mixer -> async D2H 40 B -> overlap Clock-LFU + split `w1`/`w2` `h2d_stream` DMA
    ///   behind BOTH GDP/DSA Mixer AND Shared Expert — `100% 0-ULP` bit-exact with `72 GB` On-VRAM!).
    pub(crate) fn forward_token_offloaded(
        &mut self,
        token_id: u32,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        let stream = self.ctx.compute_stream;
        let pos_imm = self.pos;
        let seq_len = pos_imm + 1;
        let schedule = self
            .offload_rt
            .as_ref()
            .map(|r| r.schedule)
            .unwrap_or(NcOffloadSchedule::ExactRouterLookahead);
        let lookahead = schedule == NcOffloadSchedule::ExactRouterLookahead;

        unsafe {
            // 1. Embedding -> 3 Wide Residual streams
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_dtok: CUdeviceptr = 0;
                let mut tid_val = token_id;
                let mut p_str = self.streams_buf.ptr;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_dtok as *mut CUdeviceptr).cast(),
                    (&mut tid_val as *mut u32).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init,
                    ((NC_DIM as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // 1b. Block 0 initial read
            {
                let b0 = &self.blocks[0];
                let mut p_str = self.streams_buf.ptr;
                let mut rw0 = b0.attn_conn.read_w[0];
                let mut rw1 = b0.attn_conn.read_w[1];
                let mut rw2 = b0.attn_conn.read_w[2];
                let mut p_nw = b0.attn_norm_w.ptr;
                let mut p_o = self.x_buf.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = 1i32;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut rw0 as *mut f32).cast(),
                    (&mut rw1 as *mut f32).cast(),
                    (&mut rw2 as *mut f32).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.wide_read_rmsnorm,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            let n_blocks = self.blocks.len().min(NC_NUM_BLOCKS_SSOT);
            let mut moe_ring_idx = 0usize;
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                // Arm B (`ExactRouterLookahead`): fire Exact MoE Router BEFORE GDP/DSA mixer!
                // `shortcut_buf` is ALREADY populated from block `bi - 1` (zero data dependency!).
                let mut lookahead_fired = false;
                if lookahead {
                    if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                        if nc_offload_lookahead_active_1387_ir(
                            lookahead,
                            moe.experts.is_offloaded(),
                        ) {
                            self.launch_bf16_gemv(
                                moe.w_gate_down.ptr,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            {
                                let mut p_log = self.moe_gate_down.ptr;
                                let mut p_rb = moe.router_biases.ptr;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_log as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10,
                                    (1, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let Some(ref rt) = self.offload_rt {
                                rt.enqueue_router_dtoh_hybrid_async(
                                    self.moe_top_ids.ptr,
                                    self.moe_top_weights.ptr,
                                    self.moe_gate_down.ptr,
                                    1,
                                    stream,
                                )?;
                            }
                            lookahead_fired = true;
                        }
                    }
                }

                // 2a. Mixer: GDP (M) or DSA (*) — runs on `compute_stream` while router D2H lands!
                match &self.blocks[bi].mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_gemv(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        {
                            let mut p_raw = self.gdp_in_buf.ptr;
                            let mut p_cw = gdp.conv_w.ptr;
                            let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut args: [*mut c_void; 4] = [
                                (&mut p_raw as *mut CUdeviceptr).cast(),
                                (&mut p_cw as *mut CUdeviceptr).cast(),
                                (&mut p_cs as *mut CUdeviceptr).cast(),
                                (&mut p_co as *mut CUdeviceptr).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_conv_silu_step,
                                ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        {
                            let mut p_co = self.gdp_conv_out.ptr;
                            let mut p_gate = self.gdp_in_buf.ptr + (NC_GDP_CONV_CH * 4) as u64;
                            let mut p_beta = p_gate + (NC_GDP_V_TOTAL * 4) as u64;
                            let mut p_dec = p_beta + (NC_GDP_HEADS * NC_GDP_R * 4) as u64;
                            let mut p_nea = gdp.neg_exp_a.ptr;
                            let mut p_dtb = gdp.dt_bias.ptr;
                            let mut p_onw = gdp.o_norm_w.ptr;
                            let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                            let mut p_out = self.gdp_out_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut args: [*mut c_void; 10] = [
                                (&mut p_co as *mut CUdeviceptr).cast(),
                                (&mut p_gate as *mut CUdeviceptr).cast(),
                                (&mut p_beta as *mut CUdeviceptr).cast(),
                                (&mut p_dec as *mut CUdeviceptr).cast(),
                                (&mut p_nea as *mut CUdeviceptr).cast(),
                                (&mut p_dtb as *mut CUdeviceptr).cast(),
                                (&mut p_onw as *mut CUdeviceptr).cast(),
                                (&mut p_st as *mut CUdeviceptr).cast(),
                                (&mut p_out as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                            ];
                            self.launch(
                                self.fns.gdp_householder3_step,
                                (NC_GDP_HEADS as u32, 1, 1),
                                (512, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_gemv(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_gemv(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_bf16_gemv(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            0,
                            pos_imm,
                            1,
                            stream,
                        )?;
                        let (topk_ptr, n_attend) = if nc_dsa_use_topk_1387_ir(seq_len as u64) {
                            self.launch_dsa_indexer_single_decode_raw(
                                &self.dsa_kv[dsa.dsa_idx],
                                dsa,
                                self.x_buf.ptr,
                                seq_len,
                                stream,
                            )?
                        } else {
                            (0u64, seq_len as i32)
                        };
                        self.launch_dsa_mqa_decode_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            self.dsa_qkv_buf.ptr,
                            topk_ptr,
                            self.dsa_out_bf16.ptr,
                            0,
                            n_attend,
                            NC_DSA_SPLIT_KV as i32,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            1,
                            0,
                            stream,
                        )?;
                    }
                }

                // 2b. FFN (None / Dense / Offloaded Shortcut MoE)
                let attn_conn = self.blocks[bi].attn_conn;
                let post_conn = match self.blocks[bi].ffn {
                    FfnGpu::None => attn_conn,
                    FfnGpu::Dense(ref dense) => {
                        let d_conn = dense.conn;
                        let nw = dense.norm_w.ptr;
                        let w1 = dense.w1.as_ptr();
                        let w2 = dense.w2.as_ptr();
                        self.launch_wide_write_and_read(
                            attn_conn,
                            d_conn.read_w,
                            nw,
                            self.x_buf.ptr,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            w1,
                            self.x_buf.ptr,
                            self.dense_mid_bf16.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            1,
                            3,
                            stream,
                        )?;
                        self.launch_linear_gemv(
                            w2,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            1,
                            0,
                            stream,
                        )?;
                        d_conn
                    }
                    FfnGpu::Moe(_) => {
                        let (m_conn, m_norm_w, m_w_gd, m_rb, m_rnw, m_rup, m_sw1, m_sw2, m_ptrs) =
                            if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                                (
                                    moe.conn,
                                    moe.norm_w.ptr,
                                    moe.w_gate_down.ptr,
                                    moe.router_biases.ptr,
                                    moe.routed_norm_w.ptr,
                                    moe.routed_up_proj.as_ptr(),
                                    moe.shared_w1.as_ptr(),
                                    moe.shared_w2.as_ptr(),
                                    moe.experts.dev_ptrs(),
                                )
                            } else {
                                unreachable!()
                            };

                        // Fused attn write + MoE shared FFN read!
                        self.launch_wide_write_and_read(
                            attn_conn,
                            m_conn.read_w,
                            m_norm_w,
                            self.x_buf.ptr,
                            stream,
                        )?;

                        if lookahead_fired {
                            // Arm B (`ExactRouterLookahead`): enqueue Shared Expert IMMEDIATELY on
                            // `compute_stream` BEFORE waiting on H2D so DMA overlaps BOTH Mixer + Shared!
                            self.launch_linear_gemv(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_bf16.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                1,
                                3,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                1,
                                0,
                                stream,
                            )?;
                            // Resolve Clock-LFU / Hybrid CPU cold-MoE & overlap with GPU!
                            let ring_slot = moe_ring_idx;
                            moe_ring_idx += 1;
                            let mut plan = NcMoeResolvePlan {
                                had_blocking_dma: false,
                                gpu_uniq_cnt: NC_MOE_TOPK,
                                gpu_resident_cnt: 0,
                                gpu_promoted_cnt: NC_MOE_TOPK,
                                has_cpu_work: false,
                                cpu_accum_dev_ptr: 0,
                            };
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    plan = rt.resolve_hybrid_or_h2d(off, 1, ring_slot, stream)?;
                                }
                            }
                            let split_resident_first = nc_dual_split_should_split_1319_ir(
                                plan.had_blocking_dma,
                                true,
                                plan.gpu_resident_cnt as u64,
                                plan.gpu_promoted_cnt as u64,
                            );
                            if nc_offload_wait_dma_before_moe_1387_ir(
                                plan.had_blocking_dma,
                                split_resident_first,
                            ) {
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                            }
                            let (ids_ptr, uid_ptr, umk_ptr, usl_ptr) = self
                                .offload_rt
                                .as_ref()
                                .map(|r| {
                                    (
                                        r.d_slot_ids.ptr,
                                        r.d_uniq_ids_ptr(),
                                        r.d_uniq_mask_ptr(),
                                        r.d_uniq_slots_ptr(),
                                    )
                                })
                                .unwrap_or((
                                    self.moe_top_ids.ptr,
                                    self.moe_uniq_ids.ptr,
                                    self.moe_uniq_mask.ptr,
                                    self.moe_uniq_slots.ptr,
                                ));
                            if split_resident_first {
                                // `#1319`: Run already-resident experts (W1 -> W2) immediately while PCIe H2D is in flight!
                                let h_cnt = plan.gpu_resident_cnt;
                                let d_cnt = plan.gpu_promoted_cnt;
                                let off_b =
                                    nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64);
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, h_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, h_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, d_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, d_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else if nc_offload_has_gpu_work_1387_ir(plan.gpu_uniq_cnt as u64) {
                                // Routed W1 (overlaps with CPU cold-expert spin-pool OR remaining W2 H2D!)
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if nc_offload_wait_dma_before_moe_1387_ir(
                                    plan.had_blocking_dma,
                                    false,
                                ) {
                                    if let Some(ref rt) = self.offload_rt {
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (256, 1, 1),
                                        8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            }
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_bg_promote_after_moe(off, stream)?;
                                }
                                if plan.has_cpu_work {
                                    rt.join_cpu_cold_moe();
                                }
                            }
                            if plan.has_cpu_work {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_sids = ids_ptr;
                                let mut p_cpu = plan.cpu_accum_dev_ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = 1i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_sids as *mut CUdeviceptr).cast(),
                                    (&mut p_cpu as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768_hybrid_batch,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            } else {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_gemv(
                                m_rup,
                                self.moe_out_lat_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_LATENT as i32,
                                1,
                                1,
                                stream,
                            )?;
                        } else {
                            // Arm A (`SerialPostMixer` Baseline): post-mixer router -> sync H2D stall -> routed -> shared!
                            self.launch_bf16_gemv(
                                m_w_gd,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                1,
                                0,
                                stream,
                            )?;
                            {
                                let mut p_log = self.moe_gate_down.ptr;
                                let mut p_rb = m_rb;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_log as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10,
                                    (1, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_router_dtoh_async(self.moe_top_ids.ptr, 1, stream)?;
                                    if rt.resolve_and_enqueue_h2d(off, 1, stream)? {
                                        // Serial baseline waits for full H2D before routed compute
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                            }
                            let ids_ptr = self
                                .offload_rt
                                .as_ref()
                                .map(|r| r.d_slot_ids.ptr)
                                .unwrap_or(self.moe_top_ids.ptr);
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_x = self.moe_gate_down.ptr + (NC_MOE_EXPERTS * 4) as u64;
                                let mut p_ids = ids_ptr;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_x as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w1_clamped_relu2,
                                    ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, 1),
                                    (128, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_w2 = m_ptrs.3;
                                let mut p_s1 = m_ptrs.4;
                                let mut p_s2 = m_ptrs.5;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_w2 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w2_part,
                                    ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut p_nw = m_rnw;
                                let mut p_dst = self.moe_out_lat_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut args: [*mut c_void; 4] = [
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_w2_reduce_rmsnorm_768,
                                    (1, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_gemv(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_bf16.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                1,
                                3,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                1,
                                0,
                                stream,
                            )?;
                            self.launch_linear_gemv(
                                m_rup,
                                self.moe_out_lat_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_LATENT as i32,
                                1,
                                1,
                                stream,
                            )?;
                        }
                        m_conn
                    }
                };

                // 2c. Fused write + next block read (or final readout with h_raw)
                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            stream,
                        )?;
                    }
                } else {
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.last_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = 1i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }

            self.bump_gpu_state_gen();
            self.pos += 1;
            if !compute_logits {
                self.logits_valid = false;
                return Ok(None);
            }
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.x_buf.ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;
            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        self.diag_full_vocab_steps += 1;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(Some(u32::from_le_bytes(out_bytes)))
    }

    /// Batched prefill chunk (`4 <= chunk.len() <= NC_PREFILL_CHUNK`, `self.pos + chunk.len() <= NC_DSA_TOPK`)
    /// using `libcublasLt` BF16 Tensor Core GEMMs + Register-Resident Chunked GDP + Batched DSA MQA + Batched MoE.
    /// Unified batched forward pass for BOTH prompt prefill (`verify_mode == None`) AND
    /// speculative MTP verification (`verify_mode == Some(mode)`, `1 <= B <= 4`), supporting
    /// BOTH `72 GB` Resident AND `32 GB` Offloaded (`ExactRouterLookahead` / `SerialPostMixer`).
    pub(crate) fn forward_batch_internal(
        &mut self,
        chunk: &[u32],
        verify_mode: Option<NcRollbackMode>,
        compute_last_logits: bool,
    ) -> Result<Vec<u32>, String> {
        let b = chunk.len();
        debug_assert!((1..=NC_PREFILL_CHUNK).contains(&b));
        let pos0 = self.pos;
        if !nc_batch_ctx_valid_1387_ir(
            pos0 as u64,
            b as u64,
            self.max_ctx as u64,
            verify_mode.is_some(),
        ) {
            return Err("forward_batch_internal out of bounds".to_string());
        }
        if verify_mode.is_some() {
            let max_verify_b = self.pattern_verify_max_b();
            if nc_cursor_has_more_1387_ir(max_verify_b as u64, b as u64) {
                return Err(format!(
                    "verify batch {b} exceeds max verify window {max_verify_b}"
                ));
            }
            self.ensure_verify_ckpt_cap(b)?;
        }
        let stream = self.ctx.compute_stream;
        let schedule = self
            .offload_rt
            .as_ref()
            .map(|r| r.schedule)
            .unwrap_or(NcOffloadSchedule::ExactRouterLookahead);
        let lookahead = schedule == NcOffloadSchedule::ExactRouterLookahead;

        let tok_bytes = unsafe { core::slice::from_raw_parts(chunk.as_ptr().cast::<u8>(), b * 4) };
        // Resident speculative verify 2-parity CUDA Graph fast path (`2 <= B <= 4`, `pos0 + B <= 2048`):
        // replaces ~450 CPU kernel launches per verify step with ONE `cuGraphLaunch` (`0-ULP` exact!).
        if let Some(vmode) = verify_mode {
            let mode_idx = match vmode {
                NcRollbackMode::NaiveSnapshot => Some(0usize),
                NcRollbackMode::DualSlotReplay => Some(1usize),
                NcRollbackMode::ReadOnlyReplay => None,
            };
            if self.use_verify_graph
                && !self.is_offloaded()
                && nc_batch_use_verify_dedup_1387_ir(b as u64)
                && b <= NC_MTP_VERIFY_MAX_B_SSOT
                && !nc_dsa_use_topk_1387_ir((pos0 + b) as u64)
            {
                if let Some(mi) = mode_idx {
                    let bi_g = b - 2;
                    let par = self.ssm_parity & 1;
                    // Copy `tok_ids[0..b]` + `pos0` asynchronously on `compute_stream` (0 host sync!).
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.prefill_tok_ids_dev.ptr,
                                tok_bytes.as_ptr().cast(),
                                tok_bytes.len(),
                                stream,
                            ),
                            "HtoDAsync(verify tok_ids)",
                        )?;
                        let pos0_i32 = pos0 as i32;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                self.d_pos_dev.ptr,
                                (&pos0_i32 as *const i32).cast(),
                                4,
                                stream,
                            ),
                            "HtoDAsync(verify d_pos_dev)",
                        )?;
                    }
                    if self.verify_graphs[bi_g][mi][par].is_none() {
                        let ctx_clone = Arc::clone(&self.ctx);
                        let graph = CapturedGraphExec::capture(&ctx_clone, |s| {
                            self.record_batch_body(s, b, 0, true, Some(vmode), false)
                        })?;
                        self.verify_graphs[bi_g][mi][par] = Some(graph);
                    }
                    self.verify_graphs[bi_g][mi][par]
                        .as_ref()
                        .unwrap()
                        .replay()?;
                    let ckpt = self.verify_ckpt.as_mut().unwrap();
                    ckpt.last_pos0 = pos0;
                    ckpt.last_b = b;
                    ckpt.last_mode = vmode;
                    self.bump_gpu_state_gen();
                    self.pos = pos0 + b;
                    self.ctx.sync_compute()?;
                    let mut raw = vec![0u8; b * 4];
                    self.verify_ckpt
                        .as_ref()
                        .unwrap()
                        .out_toks_b
                        .copy_to_host_bytes(&mut raw)?;
                    let mut toks = Vec::with_capacity(b);
                    for ch in raw.chunks_exact(4) {
                        toks.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                    }
                    return Ok(toks);
                }
            }
        }

        self.prefill_tok_ids_dev.copy_from_host_at(0, tok_bytes)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync legacy after batch tok_ids H2D",
            )?;
        }

        self.record_batch_body(stream, b, pos0, false, verify_mode, lookahead)?;

        if let Some(vmode) = verify_mode {
            let ckpt = self.verify_ckpt.as_mut().unwrap();
            ckpt.last_pos0 = pos0;
            ckpt.last_b = b;
            ckpt.last_mode = vmode;
            self.bump_gpu_state_gen();
            self.pos = pos0 + b;
            self.ctx.sync_compute()?;
            self.logits_valid = false;
            let mut raw = vec![0u8; b * 4];
            self.verify_ckpt
                .as_ref()
                .unwrap()
                .out_toks_b
                .copy_to_host_bytes(&mut raw)?;
            let mut toks = Vec::with_capacity(b);
            for ch in raw.chunks_exact(4) {
                toks.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            return Ok(toks);
        }

        self.bump_gpu_state_gen();
        self.pos += b;
        if !compute_last_logits {
            self.logits_valid = false;
            return Ok(Vec::new());
        }

        // 3. LM Head on ONLY the last token row `b - 1` of `x_buf`!
        unsafe {
            let last_x_ptr = self.x_buf.ptr + ((b - 1) * NC_DIM * 2) as u64;
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                last_x_ptr,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                stream,
            )?;

            let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
            {
                let mut p_l = self.logits_f32.ptr;
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut pv = NC_VOCAB as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_l as *mut CUdeviceptr).cast(),
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut pv as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage1,
                    (n_blocks_arg, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            {
                let mut p_bv = self.argmax_vals.ptr;
                let mut p_bi = self.argmax_ids.ptr;
                let mut p_out = self.out_tok_dev.ptr;
                let mut p_dp = 0u64;
                let mut pn = n_blocks_arg as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_bv as *mut CUdeviceptr).cast(),
                    (&mut p_bi as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.argmax_stage2,
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        let mut out_bytes = [0u8; 4];
        self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
        Ok(vec![u32::from_le_bytes(out_bytes)])
    }

    pub(crate) fn record_batch_body(
        &mut self,
        stream: CUstream,
        b: usize,
        pos0: usize,
        use_dev_pos: bool,
        verify_mode: Option<NcRollbackMode>,
        lookahead: bool,
    ) -> Result<(), String> {
        let d_pos_ptr: CUdeviceptr = if use_dev_pos { self.d_pos_dev.ptr } else { 0 };
        unsafe {
            // 1. Batched Embedding -> Wide Residual streams [B, 3, 3072]
            {
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = self.prefill_tok_ids_dev.ptr;
                let mut p_str = self.streams_buf.ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.embed_wide_init_batch,
                    ((NC_DIM as u32).div_ceil(256), b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 1b. Block 0 initial read
            {
                let b0 = &self.blocks[0];
                let mut p_str = self.streams_buf.ptr;
                let mut rw0 = b0.attn_conn.read_w[0];
                let mut rw1 = b0.attn_conn.read_w[1];
                let mut rw2 = b0.attn_conn.read_w[2];
                let mut p_nw = b0.attn_norm_w.ptr;
                let mut p_o = self.x_buf.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 8] = [
                    (&mut p_str as *mut CUdeviceptr).cast(),
                    (&mut rw0 as *mut f32).cast(),
                    (&mut rw1 as *mut f32).cast(),
                    (&mut rw2 as *mut f32).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch(
                    self.fns.wide_read_rmsnorm,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }

            // 2. All 40 blocks in batched TC + register-resident GDP chunk / verify mode
            let n_blocks = self.blocks.len();
            let mut moe_ring_idx = 0usize;
            for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                // Arm B (`ExactRouterLookahead`): for offloaded MoE blocks, run exact router BEFORE mixer!
                let mut lookahead_fired = false;
                if lookahead {
                    if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                        if nc_offload_lookahead_active_1387_ir(
                            lookahead,
                            moe.experts.is_offloaded(),
                        ) {
                            self.launch_bf16_linear_batch(
                                moe.w_gate_down.ptr,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_rb = moe.router_biases.ptr;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10_batch,
                                    (b as u32, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if let Some(ref rt) = self.offload_rt {
                                rt.enqueue_router_dtoh_hybrid_async(
                                    self.moe_top_ids.ptr,
                                    self.moe_top_weights.ptr,
                                    self.moe_gate_down.ptr,
                                    b,
                                    stream,
                                )?;
                            }
                            lookahead_fired = true;
                        }
                    }
                }

                match &self.blocks[bi].mixer {
                    MixerGpu::Gdp(gdp) => {
                        self.launch_linear_batch(
                            gdp.w_in.as_ptr(),
                            self.x_buf.ptr,
                            self.gdp_in_buf.ptr,
                            NC_GDP_IN_ROWS as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        if let Some(vmode) = verify_mode {
                            let ckpt = self.verify_ckpt.as_ref().unwrap();
                            let gi = gdp.gdp_idx;
                            if vmode == NcRollbackMode::NaiveSnapshot {
                                // Arm A: pre-verify 30.2 MiB DtoD snapshot!
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ckpt.gdp_conv_alt[gi].ptr,
                                        self.gdp_conv_states[gi].ptr,
                                        self.gdp_conv_states[gi].byte_len,
                                        stream,
                                    ),
                                    "DtoD(naive snap gdp_conv)",
                                )?;
                                check_cu(
                                    (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                                        ckpt.gdp_states_alt[gi].ptr,
                                        self.gdp_states[gi].ptr,
                                        self.gdp_states[gi].byte_len,
                                        stream,
                                    ),
                                    "DtoD(naive snap gdp_state)",
                                )?;
                            }
                            let (conv_alt_ptr, state_alt_ptr) = match vmode {
                                NcRollbackMode::NaiveSnapshot => {
                                    (self.gdp_conv_states[gi].ptr, self.gdp_states[gi].ptr)
                                }
                                NcRollbackMode::DualSlotReplay => {
                                    (ckpt.gdp_conv_alt[gi].ptr, ckpt.gdp_states_alt[gi].ptr)
                                }
                                NcRollbackMode::ReadOnlyReplay => (0u64, 0u64),
                            };
                            {
                                let mut p_raw = self.gdp_in_buf.ptr;
                                let mut p_cw = gdp.conv_w.ptr;
                                let mut p_cs = self.gdp_conv_states[gi].ptr;
                                let mut p_calt = conv_alt_ptr;
                                let mut p_crep = ckpt.gdp_conv_replay[gi].ptr;
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_raw as *mut CUdeviceptr).cast(),
                                    (&mut p_cw as *mut CUdeviceptr).cast(),
                                    (&mut p_cs as *mut CUdeviceptr).cast(),
                                    (&mut p_calt as *mut CUdeviceptr).cast(),
                                    (&mut p_crep as *mut CUdeviceptr).cast(),
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_conv_silu_verify_b,
                                    ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut p_ri = self.gdp_in_buf.ptr;
                                let mut p_nea = gdp.neg_exp_a.ptr;
                                let mut p_dtb = gdp.dt_bias.ptr;
                                let mut p_onw = gdp.o_norm_w.ptr;
                                let mut p_st = self.gdp_states[gi].ptr;
                                let mut p_salt = state_alt_ptr;
                                let mut p_rb = ckpt.gdp_replay_bufs[gi].ptr;
                                let mut p_out = self.gdp_out_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 11] = [
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut p_ri as *mut CUdeviceptr).cast(),
                                    (&mut p_nea as *mut CUdeviceptr).cast(),
                                    (&mut p_dtb as *mut CUdeviceptr).cast(),
                                    (&mut p_onw as *mut CUdeviceptr).cast(),
                                    (&mut p_st as *mut CUdeviceptr).cast(),
                                    (&mut p_salt as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_out as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_householder3_verify_b,
                                    (NC_GDP_HEADS as u32, 1, 1),
                                    (512, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        } else {
                            {
                                let mut p_raw = self.gdp_in_buf.ptr;
                                let mut p_cw = gdp.conv_w.ptr;
                                let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_raw as *mut CUdeviceptr).cast(),
                                    (&mut p_cw as *mut CUdeviceptr).cast(),
                                    (&mut p_cs as *mut CUdeviceptr).cast(),
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_conv_silu_chunk,
                                    ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            {
                                let mut p_co = self.gdp_conv_out.ptr;
                                let mut p_ri = self.gdp_in_buf.ptr;
                                let mut p_nea = gdp.neg_exp_a.ptr;
                                let mut p_dtb = gdp.dt_bias.ptr;
                                let mut p_onw = gdp.o_norm_w.ptr;
                                let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                                let mut p_out = self.gdp_out_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 9] = [
                                    (&mut p_co as *mut CUdeviceptr).cast(),
                                    (&mut p_ri as *mut CUdeviceptr).cast(),
                                    (&mut p_nea as *mut CUdeviceptr).cast(),
                                    (&mut p_dtb as *mut CUdeviceptr).cast(),
                                    (&mut p_onw as *mut CUdeviceptr).cast(),
                                    (&mut p_st as *mut CUdeviceptr).cast(),
                                    (&mut p_out as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.gdp_householder3_chunk,
                                    (NC_GDP_HEADS as u32, 1, 1),
                                    (512, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        self.launch_linear_batch(
                            gdp.wo.as_ptr(),
                            self.gdp_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_GDP_V_TOTAL as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                    }
                    MixerGpu::Dsa(dsa) => {
                        self.launch_linear_batch(
                            dsa.w_qkv.as_ptr(),
                            self.x_buf.ptr,
                            self.dsa_qkv_buf.ptr,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        self.launch_bf16_linear_batch(
                            dsa.idx_wk.ptr,
                            self.x_buf.ptr,
                            self.idx_k_raw.ptr,
                            NC_DSA_IDX_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        self.launch_dsa_kv_store_raw(
                            &self.dsa_kv[dsa.dsa_idx],
                            dsa,
                            self.dsa_qkv_buf.ptr,
                            self.idx_k_raw.ptr,
                            d_pos_ptr,
                            pos0,
                            b,
                            stream,
                        )?;
                        if verify_mode.is_some() {
                            // Use exact `dsa_mqa_decode_split` (`n_splits = NC_DSA_SPLIT_KV`) for
                            // 0-ULP bitwise parity with `B=1` decode, AND support `> 2048` ctx via
                            // 0-host-sync GPU Radix Top-2048!
                            // Issue #1292: share INT8 Lightning Indexer Pass 1 across B<=4 verify rows
                            // using idle `macro_prefill` scratch (0 B extra VRAM, -75% key reads at B=4).
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let n_splits = NC_DSA_SPLIT_KV as i32;
                            let macro_sc = self.macro_prefill.as_ref();
                            let use_shared_idx = nc_dsa_verify_idx_share_eligible_1292_ir(
                                self.verify_idx_share,
                                true,
                                kv.is_int8(),
                                use_dev_pos,
                                macro_sc.is_some(),
                                pos0 as u64,
                                b as u64,
                                self.max_ctx as u64,
                                macro_sc.map_or(0, |sc| sc.max_ctx_alloc as u64),
                                NC_MACRO_IDX_SUB_B as u64,
                            );
                            if use_shared_idx {
                                self.launch_dsa_indexer_verify_batch_pass1_raw(
                                    kv,
                                    dsa,
                                    macro_sc.unwrap(),
                                    self.x_buf.ptr,
                                    pos0,
                                    b,
                                    stream,
                                )?;
                            }
                            let align_mask = (NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT - 1) as u64;
                            let use_mqa_batch = nc_dsa_verify_mqa_batch_eligible_1339_ir(
                                self.verify_mqa_batch,
                                use_shared_idx,
                                nc_dsa_mqa_use_prefetch_u4_1331_ir(
                                    self.mqa_prefetch_u4,
                                    n_splits.max(0) as u64,
                                ),
                                n_splits.max(0) as u64,
                                b as u64,
                                macro_sc.map_or(0, |sc| sc.wave_mid_bf16.byte_len as u64),
                                macro_sc.is_some_and(|sc| (sc.wave_mid_bf16.ptr & align_mask) == 0),
                                macro_sc.map_or(0, |sc| sc.idx_topk_sub.byte_len as u64),
                                macro_sc.is_some_and(|sc| (sc.idx_topk_sub.ptr & align_mask) == 0),
                            );
                            if use_mqa_batch {
                                let sc = macro_sc.unwrap();
                                if nc_dsa_verify_pass2_batch_eligible_1364_ir(
                                    self.verify_pass2_batch,
                                    use_mqa_batch,
                                    pos0 as u64,
                                    b as u64,
                                    sc.max_ctx_alloc as u64,
                                ) {
                                    self.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)?;
                                } else {
                                    for t in 0..b {
                                        let dst_topk = sc.idx_topk_sub.ptr
                                            + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(
                                                t as u64,
                                            );
                                        let _ = self.launch_dsa_indexer_pass2_row_to_raw(
                                            sc,
                                            pos0 + t,
                                            t,
                                            dst_topk,
                                            stream,
                                        )?;
                                    }
                                }
                                let split_o_ptr = sc.wave_mid_bf16.ptr;
                                let split_ml_ptr = sc.wave_mid_bf16.ptr
                                    + nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir(b as u64);
                                self.launch_dsa_mqa_decode_batch_raw(
                                    kv,
                                    self.dsa_qkv_buf.ptr,
                                    sc.idx_topk_sub.ptr,
                                    self.dsa_out_bf16.ptr,
                                    split_o_ptr,
                                    split_ml_ptr,
                                    NC_DSA_TOPK as i32,
                                    n_splits,
                                    b,
                                    stream,
                                )?;
                            } else {
                                for t in 0..b.min(NC_PREFILL_CHUNK_SSOT) {
                                    let seq_t = pos0 + t + 1;
                                    let (tk_ptr, n_att) = if use_shared_idx {
                                        self.launch_dsa_indexer_pass2_row_raw(
                                            macro_sc.unwrap(),
                                            pos0 + t,
                                            t,
                                            stream,
                                        )?
                                    } else if !use_dev_pos && nc_dsa_use_topk_1387_ir(seq_t as u64)
                                    {
                                        self.launch_dsa_indexer_single_raw(
                                            kv,
                                            dsa,
                                            self.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                            seq_t,
                                            stream,
                                        )?
                                    } else {
                                        (0u64, if use_dev_pos { t as i32 } else { seq_t as i32 })
                                    };
                                    self.launch_dsa_mqa_decode_raw(
                                        kv,
                                        self.dsa_qkv_buf.ptr
                                            + (t * (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) * 4)
                                                as u64,
                                        tk_ptr,
                                        self.dsa_out_bf16.ptr
                                            + (t * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2) as u64,
                                        if !nc_tekken_text_nonempty_1387_ir(tk_ptr) {
                                            d_pos_ptr
                                        } else {
                                            0
                                        },
                                        n_att,
                                        n_splits,
                                        stream,
                                    )?;
                                }
                            }
                        } else if self.dsa_kv[dsa.dsa_idx].is_int8() {
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = kv.k_cache.ptr;
                            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
                            let mut p_vc = kv.v_cache.ptr;
                            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
                            let mut p_tk: CUdeviceptr = 0;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 9] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_ks as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_vs as *mut CUdeviceptr).cast(),
                                (&mut p_tk as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_prefill_fused16_int8,
                                (b as u32, 1, 1),
                                (128, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let kv = &self.dsa_kv[dsa.dsa_idx];
                            let mut p_qkv = self.dsa_qkv_buf.ptr;
                            let mut p_kc = kv.k_cache.ptr;
                            let mut p_vc = kv.v_cache.ptr;
                            let mut p_o = self.dsa_out_bf16.ptr;
                            let mut p_pos0 = pos0 as i32;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 6] = [
                                (&mut p_qkv as *mut CUdeviceptr).cast(),
                                (&mut p_kc as *mut CUdeviceptr).cast(),
                                (&mut p_vc as *mut CUdeviceptr).cast(),
                                (&mut p_o as *mut CUdeviceptr).cast(),
                                (&mut p_pos0 as *mut i32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.dsa_mqa_prefill,
                                (NC_DSA_HEADS as u32, b as u32, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            dsa.wo.as_ptr(),
                            self.dsa_out_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                    }
                }

                let attn_conn = self.blocks[bi].attn_conn;
                let post_conn = match self.blocks[bi].ffn {
                    FfnGpu::None => attn_conn,
                    FfnGpu::Dense(ref dense) => {
                        let d_conn = dense.conn;
                        let nw = dense.norm_w.ptr;
                        let w1 = dense.w1.as_ptr();
                        let w2 = dense.w2.as_ptr();
                        self.launch_wide_write_and_read_batch(
                            attn_conn,
                            d_conn.read_w,
                            nw,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                        self.launch_linear_batch(
                            w1,
                            self.x_buf.ptr,
                            self.dense_mid_f32.ptr,
                            NC_HIDDEN_DIM as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        {
                            let mut p_src = self.dense_mid_f32.ptr;
                            let mut p_dst = self.dense_mid_bf16.ptr;
                            let mut pn = (b * NC_HIDDEN_DIM) as i32;
                            let mut args: [*mut c_void; 3] = [
                                (&mut p_src as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut pn as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.clamped_relu2_f32_to_bf16,
                                (((b * NC_HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            w2,
                            self.dense_mid_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_HIDDEN_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )?;
                        d_conn
                    }
                    FfnGpu::Moe(_) => {
                        let (
                            m_conn,
                            m_norm_w,
                            m_w_gd,
                            m_rb,
                            m_rnw,
                            m_rup,
                            m_sw1,
                            m_sw2,
                            m_ptrs,
                            m_is_off,
                        ) = if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                            (
                                moe.conn,
                                moe.norm_w.ptr,
                                moe.w_gate_down.ptr,
                                moe.router_biases.ptr,
                                moe.routed_norm_w.ptr,
                                moe.routed_up_proj.as_ptr(),
                                moe.shared_w1.as_ptr(),
                                moe.shared_w2.as_ptr(),
                                moe.experts.dev_ptrs(),
                                moe.experts.is_offloaded(),
                            )
                        } else {
                            unreachable!()
                        };

                        self.launch_wide_write_and_read_batch(
                            attn_conn,
                            m_conn.read_w,
                            m_norm_w,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;

                        if !lookahead_fired {
                            self.launch_bf16_linear_batch(
                                m_w_gd,
                                self.shortcut_buf.ptr,
                                self.moe_gate_down.ptr,
                                (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_rb = m_rb;
                                let mut p_ids = self.moe_top_ids.ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut pb = b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_rb as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_router_topk10_batch,
                                    (b as u32, 1, 1),
                                    (NC_MOE_EXPERTS as u32, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }

                        // Run Shared Expert first when lookahead is active so H2D DMA overlaps BOTH Mixer + Shared!
                        if lookahead_fired {
                            self.launch_linear_batch(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_f32.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_src = self.dense_mid_f32.ptr;
                                let mut p_dst = self.dense_mid_bf16.ptr;
                                let mut pn = (b * NC_MOE_HIDDEN) as i32;
                                let mut args: [*mut c_void; 3] = [
                                    (&mut p_src as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.clamped_relu2_f32_to_bf16,
                                    (((b * NC_MOE_HIDDEN) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_batch(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                        }

                        let ring_slot = moe_ring_idx;
                        moe_ring_idx += 1;
                        let mut plan = NcMoeResolvePlan {
                            had_blocking_dma: false,
                            gpu_uniq_cnt: b * NC_MOE_TOPK,
                            gpu_resident_cnt: 0,
                            gpu_promoted_cnt: b * NC_MOE_TOPK,
                            has_cpu_work: false,
                            cpu_accum_dev_ptr: 0,
                        };
                        let mut cpu_dedup_ready = false;
                        if m_is_off {
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    if !lookahead_fired {
                                        rt.enqueue_router_dtoh_hybrid_async(
                                            self.moe_top_ids.ptr,
                                            self.moe_top_weights.ptr,
                                            self.moe_gate_down.ptr,
                                            b,
                                            stream,
                                        )?;
                                    }
                                    if nc_batch_use_gemv_1387_ir(b as u64) {
                                        plan =
                                            rt.resolve_hybrid_or_h2d(off, b, ring_slot, stream)?;
                                        cpu_dedup_ready = true;
                                    } else {
                                        plan.had_blocking_dma =
                                            rt.resolve_and_enqueue_h2d(off, b, stream)?;
                                    }
                                    let defer_wait_for_split = cpu_dedup_ready
                                        && nc_small_batch_wshare_1387_ir(b as u64)
                                        && nc_dual_split_should_split_1319_ir(
                                            plan.had_blocking_dma,
                                            lookahead_fired,
                                            plan.gpu_resident_cnt as u64,
                                            plan.gpu_promoted_cnt as u64,
                                        );
                                    if nc_offload_wait_dma_before_moe_1387_ir(
                                        plan.had_blocking_dma,
                                        defer_wait_for_split,
                                    ) {
                                        if lookahead_fired {
                                            rt.wait_w1_on_compute(stream)?;
                                        } else {
                                            rt.wait_w2_on_compute(stream)?;
                                        }
                                    }
                                }
                            }
                        }

                        let ids_ptr = if m_is_off {
                            self.offload_rt
                                .as_ref()
                                .map(|r| r.d_slot_ids.ptr)
                                .unwrap_or(self.moe_top_ids.ptr)
                        } else {
                            self.moe_top_ids.ptr
                        };

                        if nc_small_batch_wshare_1387_ir(b as u64) {
                            // Deduplicated Multi-Token Verify MoE: loads each unique expert ONCE
                            // across all `B` speculative tokens (`~40-45%` less MoE GDDR7 traffic!).
                            // Offloaded layers reuse CPU-computed dedup table (`0.0 us` GPU dedup + exact `grid.y`!).
                            let (uid_ptr, umk_ptr, usl_ptr) = if cpu_dedup_ready {
                                let rt = self.offload_rt.as_ref().unwrap();
                                (
                                    rt.d_uniq_ids_ptr(),
                                    rt.d_uniq_mask_ptr(),
                                    rt.d_uniq_slots_ptr(),
                                )
                            } else {
                                {
                                    let mut p_ids = ids_ptr;
                                    let mut p_uid = self.moe_uniq_ids.ptr;
                                    let mut p_umk = self.moe_uniq_mask.ptr;
                                    let mut p_usl = self.moe_uniq_slots.ptr;
                                    let mut pb = b as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_ids as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_group_dedup_b,
                                        (1, 1, 1),
                                        (32, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                (
                                    self.moe_uniq_ids.ptr,
                                    self.moe_uniq_mask.ptr,
                                    self.moe_uniq_slots.ptr,
                                )
                            };
                            let split_resident_first = m_is_off
                                && cpu_dedup_ready
                                && nc_dual_split_should_split_1319_ir(
                                    plan.had_blocking_dma,
                                    lookahead_fired,
                                    plan.gpu_resident_cnt as u64,
                                    plan.gpu_promoted_cnt as u64,
                                );
                            if split_resident_first {
                                // `#1319`: Execute resident experts [0..H) W1->W2 while PCIe H2D transfers [H..H+D).
                                let h_cnt = plan.gpu_resident_cnt;
                                let d_cnt = plan.gpu_promoted_cnt;
                                let off_b =
                                    nc_dual_split_promoted_byte_offset_1319_ir(h_cnt as u64);
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, h_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, h_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w1_on_compute(stream)?;
                                }
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, d_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr + off_b;
                                    let mut p_umk = umk_ptr + off_b;
                                    let mut p_usl = usl_ptr + off_b;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, d_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            } else if nc_offload_has_gpu_work_1387_ir(plan.gpu_uniq_cnt as u64) {
                                {
                                    let mut p_w1 = m_ptrs.0;
                                    let mut p_s1 = m_ptrs.1;
                                    let mut p_s2 = m_ptrs.2;
                                    let mut p_gd = self.moe_gate_down.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut args: [*mut c_void; 8] = [
                                        (&mut p_w1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch(
                                        self.fns.moe_nvfp4_w1_dedup_b,
                                        ((NC_MOE_HIDDEN as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if nc_offload_dma_wait_lookahead_1387_ir(
                                    m_is_off,
                                    lookahead_fired,
                                    plan.had_blocking_dma,
                                ) {
                                    if let Some(ref rt) = self.offload_rt {
                                        rt.wait_w2_on_compute(stream)?;
                                    }
                                }
                                {
                                    let mut p_w2 = m_ptrs.3;
                                    let mut p_s1 = m_ptrs.4;
                                    let mut p_s2 = m_ptrs.5;
                                    let mut p_mid = self.moe_mid_f16.ptr;
                                    let mut p_uid = uid_ptr;
                                    let mut p_umk = umk_ptr;
                                    let mut p_usl = usl_ptr;
                                    let mut p_ws = self.moe_top_weights.ptr;
                                    let mut p_part = self.moe_w2_part_f32.ptr;
                                    let mut args: [*mut c_void; 9] = [
                                        (&mut p_w2 as *mut CUdeviceptr).cast(),
                                        (&mut p_s1 as *mut CUdeviceptr).cast(),
                                        (&mut p_s2 as *mut CUdeviceptr).cast(),
                                        (&mut p_mid as *mut CUdeviceptr).cast(),
                                        (&mut p_uid as *mut CUdeviceptr).cast(),
                                        (&mut p_umk as *mut CUdeviceptr).cast(),
                                        (&mut p_usl as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut p_part as *mut CUdeviceptr).cast(),
                                    ];
                                    self.launch_smem(
                                        self.fns.moe_nvfp4_w2_dedup_b,
                                        ((NC_MOE_LATENT as u32) / 8, plan.gpu_uniq_cnt as u32, 1),
                                        (256, 1, 1),
                                        (b as u32) * 8192,
                                        &mut args,
                                        stream,
                                    )?;
                                }
                            }
                        } else {
                            {
                                let mut p_w1 = m_ptrs.0;
                                let mut p_s1 = m_ptrs.1;
                                let mut p_s2 = m_ptrs.2;
                                let mut p_gd = self.moe_gate_down.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut args: [*mut c_void; 6] = [
                                    (&mut p_w1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_gd as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w1_clamped_relu2_batch,
                                    ((NC_MOE_HIDDEN as u32) / 8, NC_MOE_TOPK as u32, b as u32),
                                    (128, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            if nc_offload_dma_wait_lookahead_1387_ir(
                                m_is_off,
                                lookahead_fired,
                                plan.had_blocking_dma,
                            ) {
                                if let Some(ref rt) = self.offload_rt {
                                    rt.wait_w2_on_compute(stream)?;
                                }
                            }
                            {
                                let mut p_w2 = m_ptrs.3;
                                let mut p_s1 = m_ptrs.4;
                                let mut p_s2 = m_ptrs.5;
                                let mut p_mid = self.moe_mid_f16.ptr;
                                let mut p_ids = ids_ptr;
                                let mut p_ws = self.moe_top_weights.ptr;
                                let mut p_part = self.moe_w2_part_f32.ptr;
                                let mut args: [*mut c_void; 7] = [
                                    (&mut p_w2 as *mut CUdeviceptr).cast(),
                                    (&mut p_s1 as *mut CUdeviceptr).cast(),
                                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                                    (&mut p_mid as *mut CUdeviceptr).cast(),
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_part as *mut CUdeviceptr).cast(),
                                ];
                                self.launch(
                                    self.fns.moe_nvfp4_w2_part_batch,
                                    ((NC_MOE_LATENT as u32) / 8, NC_MOE_TOPK as u32, b as u32),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                        }
                        if m_is_off {
                            if let (Some(ref mut rt), FfnGpu::Moe(ref mut moe)) =
                                (&mut self.offload_rt, &mut self.blocks[bi].ffn)
                            {
                                if let NcExpertStorage::Offloaded(ref mut off) = moe.experts {
                                    rt.enqueue_bg_promote_after_moe(off, stream)?;
                                }
                                if plan.has_cpu_work {
                                    rt.join_cpu_cold_moe();
                                }
                            }
                        }
                        if plan.has_cpu_work {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_sids = ids_ptr;
                            let mut p_cpu = plan.cpu_accum_dev_ptr;
                            let mut p_nw = m_rnw;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 7] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_sids as *mut CUdeviceptr).cast(),
                                (&mut p_cpu as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768_hybrid_batch,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        } else {
                            let mut p_part = self.moe_w2_part_f32.ptr;
                            let mut p_nw = m_rnw;
                            let mut p_dst = self.moe_out_lat_bf16.ptr;
                            let mut eps = NC_EPS_RMS;
                            let mut pb = b as i32;
                            let mut args: [*mut c_void; 5] = [
                                (&mut p_part as *mut CUdeviceptr).cast(),
                                (&mut p_nw as *mut CUdeviceptr).cast(),
                                (&mut p_dst as *mut CUdeviceptr).cast(),
                                (&mut eps as *mut f32).cast(),
                                (&mut pb as *mut i32).cast(),
                            ];
                            self.launch(
                                self.fns.moe_w2_reduce_rmsnorm_768_batch,
                                (b as u32, 1, 1),
                                (256, 1, 1),
                                &mut args,
                                stream,
                            )?;
                        }
                        if !lookahead_fired {
                            self.launch_linear_batch(
                                m_sw1,
                                self.x_buf.ptr,
                                self.dense_mid_f32.ptr,
                                NC_MOE_HIDDEN as i32,
                                NC_DIM as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                            {
                                let mut p_src = self.dense_mid_f32.ptr;
                                let mut p_dst = self.dense_mid_bf16.ptr;
                                let mut pn = (b * NC_MOE_HIDDEN) as i32;
                                let mut args: [*mut c_void; 3] = [
                                    (&mut p_src as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch(
                                    self.fns.clamped_relu2_f32_to_bf16,
                                    (((b * NC_MOE_HIDDEN) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            self.launch_linear_batch(
                                m_sw2,
                                self.dense_mid_bf16.ptr,
                                self.update_buf.ptr,
                                NC_DIM as i32,
                                NC_MOE_HIDDEN as i32,
                                b as i32,
                                false,
                                stream,
                            )?;
                        }
                        self.launch_linear_batch(
                            m_rup,
                            self.moe_out_lat_bf16.ptr,
                            self.update_buf.ptr,
                            NC_DIM as i32,
                            NC_MOE_LATENT as i32,
                            b as i32,
                            true,
                            stream,
                        )?;
                        m_conn
                    }
                };

                if nc_block_has_next_1387_ir(bi as u64, n_blocks as u64) {
                    let next_blk = &self.blocks[bi + 1];
                    if let FfnGpu::Moe(ref next_moe) = next_blk.ffn {
                        self.launch_wide_write_and_read_dual_batch(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            next_moe.shortcut_read_w,
                            next_moe.shortcut_norm_w.ptr,
                            self.shortcut_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                    } else {
                        self.launch_wide_write_and_read_batch(
                            post_conn,
                            next_blk.attn_conn.read_w,
                            next_blk.attn_norm_w.ptr,
                            self.x_buf.ptr,
                            b as i32,
                            stream,
                        )?;
                    }
                } else if let Some(ckpt) =
                    self.verify_ckpt.as_ref().filter(|_| verify_mode.is_some())
                {
                    // Verify tail: emit BOTH `h_raw_batch[B, 3072]` (for MTP) AND `x_buf[B, 3072]`!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = ckpt.h_raw_batch.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.prefill_h_norm_bf16.ptr,
                            self.x_buf.ptr,
                            b * NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(verify prefill_h_norm_bf16)",
                    )?;
                } else {
                    // Prefill tail: emit BOTH `prefill_h_raw_f32[B, 3072]` AND `x_buf[B, 3072]`!
                    let mut p_str = self.streams_buf.ptr;
                    let mut p_upd = self.update_buf.ptr;
                    let mut r0 = post_conn.ret_w[0];
                    let mut r1 = post_conn.ret_w[1];
                    let mut r2 = post_conn.ret_w[2];
                    let mut w0 = post_conn.write_w[0];
                    let mut w1 = post_conn.write_w[1];
                    let mut w2 = post_conn.write_w[2];
                    let mut rw0 = self.final_read_w[0];
                    let mut rw1 = self.final_read_w[1];
                    let mut rw2 = self.final_read_w[2];
                    let mut p_nw = self.final_norm_w.ptr;
                    let mut p_hr = self.prefill_h_raw_f32.ptr;
                    let mut p_o = self.x_buf.ptr;
                    let mut eps = NC_EPS_RMS;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 16] = [
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut p_upd as *mut CUdeviceptr).cast(),
                        (&mut r0 as *mut f32).cast(),
                        (&mut r1 as *mut f32).cast(),
                        (&mut r2 as *mut f32).cast(),
                        (&mut w0 as *mut f32).cast(),
                        (&mut w1 as *mut f32).cast(),
                        (&mut w2 as *mut f32).cast(),
                        (&mut rw0 as *mut f32).cast(),
                        (&mut rw1 as *mut f32).cast(),
                        (&mut rw2 as *mut f32).cast(),
                        (&mut p_nw as *mut CUdeviceptr).cast(),
                        (&mut p_hr as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.wide_write_read_final_with_h,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                    // Copy `x_buf[0..b]` -> `prefill_h_norm_bf16` and last row -> `last_h_raw_f32`/`last_h_norm_bf16`
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.prefill_h_norm_bf16.ptr,
                            self.x_buf.ptr,
                            b * NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(prefill_h_norm_bf16)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.last_h_raw_f32.ptr,
                            self.prefill_h_raw_f32.ptr + ((b - 1) * NC_DIM * 4) as u64,
                            NC_DIM * 4,
                            stream,
                        ),
                        "DtoD(last_h_raw_f32)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.last_h_norm_bf16.ptr,
                            self.x_buf.ptr + ((b - 1) * NC_DIM * 2) as u64,
                            NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(last_h_norm_bf16)",
                    )?;
                }
            }

            if verify_mode.is_some() {
                let ckpt = self.verify_ckpt.as_ref().unwrap();
                let out_ptr = ckpt.out_toks_b.ptr;
                if nc_cert_head_wide_verify_eligible_1677_ir(self.cert_head_enabled, b as u64) {
                    if let Some(ref ch) = self.cert_head {
                        let mut row_off = 0usize;
                        while nc_cursor_has_more_1387_ir(row_off as u64, b as u64) {
                            let chunk_b =
                                nc_cert_head_verify_chunk_rows_1677_ir(row_off as u64, b as u64)
                                    as usize;
                            ch.enqueue_greedy(
                                self.x_buf.ptr + (row_off * NC_DIM * 2) as u64,
                                out_ptr + (row_off * 4) as u64,
                                0,
                                chunk_b,
                                0,
                                stream,
                            )?;
                            row_off += chunk_b;
                        }
                        return Ok(());
                    }
                }
                // Batched FP32 LM Head (`[B, 262144]` via `nc_bf16_gemv_batch_wshare`)
                let logits_ptr = ckpt.logits_batch_f32.ptr;
                let vals_ptr = ckpt.argmax_vals_b.ptr;
                let ids_ptr = ckpt.argmax_ids_b.ptr;
                self.launch_linear_batch(
                    self.output_weight.as_ptr(),
                    self.x_buf.ptr,
                    logits_ptr,
                    NC_VOCAB as i32,
                    NC_DIM as i32,
                    b as i32,
                    false,
                    stream,
                )?;
                let n_blocks_arg = (NC_VOCAB as u32).div_ceil(1024);
                {
                    let mut p_l = logits_ptr;
                    let mut p_bv = vals_ptr;
                    let mut p_bi = ids_ptr;
                    let mut pv = NC_VOCAB as i32;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_l as *mut CUdeviceptr).cast(),
                        (&mut p_bv as *mut CUdeviceptr).cast(),
                        (&mut p_bi as *mut CUdeviceptr).cast(),
                        (&mut pv as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.argmax_batch_stage1,
                        (n_blocks_arg, b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                {
                    let mut p_bv = vals_ptr;
                    let mut p_bi = ids_ptr;
                    let mut p_out = out_ptr;
                    let mut pn = n_blocks_arg as i32;
                    let mut pb = b as i32;
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_bv as *mut CUdeviceptr).cast(),
                        (&mut p_bi as *mut CUdeviceptr).cast(),
                        (&mut p_out as *mut CUdeviceptr).cast(),
                        (&mut pn as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch(
                        self.fns.argmax_batch_stage2,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn prefill_chunk_batched(
        &mut self,
        chunk: &[u32],
        compute_last_logits: bool,
    ) -> Result<Option<u32>, String> {
        let res = self.forward_batch_internal(chunk, None, compute_last_logits)?;
        Ok(res.into_iter().next())
    }

    /// Issue `#1421`: Enqueues target speculative verification for `b` tokens ALREADY resident in
    /// `self.prefill_tok_ids_dev[0..b]` on `compute_stream` (`0` candidate H2D, `0` legacy stream sync,
    /// `0` host stream sync). Caller MUST validate `nc_mtp_chain_eligible_1421_ir` beforehand.
    pub(crate) fn enqueue_verify_from_device_tok_ids(
        &mut self,
        b: usize,
        vmode: NcRollbackMode,
    ) -> Result<(), String> {
        let pos0 = self.pos;
        let stream = self.ctx.compute_stream;
        let uses_graph = self.use_verify_graph
            && !self.is_offloaded()
            && nc_batch_use_verify_dedup_1387_ir(b as u64)
            && b <= NC_MTP_VERIFY_MAX_B_SSOT
            && !nc_dsa_use_topk_1387_ir((pos0 + b) as u64);
        if uses_graph {
            let bi_g = b - 2;
            let par = self.ssm_parity & 1;
            if self.mtp_chain_pinned_in_flight {
                self.ctx.sync_compute()?;
                self.mtp_chain_pinned_in_flight = false;
            }
            {
                let pinned = self
                    .mtp_chain_pinned
                    .as_mut()
                    .ok_or("missing mtp_chain_pinned")?;
                let pos0_bytes = (pos0 as i32).to_le_bytes();
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        pos0_bytes.as_ptr(),
                        pinned
                            .host_ptr
                            .add(NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT),
                        4,
                    );
                }
            }
            self.mtp_chain_pinned_in_flight = true;
            let pinned_ref = self.mtp_chain_pinned.as_ref().unwrap();
            self.d_pos_dev.copy_from_pinned_compute_async(
                pinned_ref,
                NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT,
                4,
            )?;
            self.verify_graphs[bi_g][1][par]
                .as_ref()
                .ok_or("verify_graph not yet captured for #1421 fast path")?
                .replay()?;
        } else {
            self.record_batch_body(stream, b, pos0, false, Some(vmode), false)?;
        }
        let ckpt = self
            .verify_ckpt
            .as_mut()
            .ok_or("verify_ckpt not initialized for #1421 fast path")?;
        ckpt.last_pos0 = pos0;
        ckpt.last_b = b;
        ckpt.last_mode = vmode;
        self.bump_gpu_state_gen();
        self.pos = pos0 + b;
        self.logits_valid = false;
        Ok(())
    }

    /// Issue `#1421`: Enqueues `eff_depth ∈ {2, 3}` native MTP draft steps + `B = 1 + eff_depth`
    /// target verification + `2×` `4*B`-byte async pinned D2H readbacks on `compute_stream` and
    /// synchronizes ONCE. On any mid-enqueue error, drains `compute_stream` before returning `Err`
    /// without re-executing partially mutated state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp_gpu_chained_round_1421(
        &mut self,
        h_ptr: CUdeviceptr,
        h_is_bf16: bool,
        cur: u32,
        eff_depth: usize,
        mtp_kv_pos: usize,
        use_normed_h: bool,
        mode: NcRollbackMode,
    ) -> Result<(Vec<u32>, Vec<u32>), String> {
        let b = 1 + eff_depth;
        let copy_bytes = nc_mtp_chain_copy_bytes_1421_ir(b as u64) as usize;

        // Strata #10476 discipline: never touch pinned payload while a prior DMA is still in flight.
        if self.mtp_chain_pinned_in_flight {
            self.ctx.sync_compute()?;
            self.mtp_chain_pinned_in_flight = false;
        }
        if let Some(ref mut pinned) = self.mtp_chain_pinned {
            unsafe {
                core::ptr::write_bytes(pinned.host_ptr, 0xFF, 32);
            }
        }

        let enqueue_res: Result<(), String> = (|| {
            let mut draft_h = h_ptr;
            let mut draft_h_bf16 = h_is_bf16;
            for j in 0..eff_depth {
                self.enqueue_mtp_chain_draft_step(draft_h, draft_h_bf16, cur, j, mtp_kv_pos + j)?;
                if let Some((fault_slot, bad_id)) = self.mtp_chain_fault_inject {
                    if fault_slot == j + 1 && fault_slot < b {
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemsetD32Async)(
                                    self.prefill_tok_ids_dev.ptr + (fault_slot * 4) as u64,
                                    bad_id,
                                    1,
                                    self.ctx.compute_stream,
                                ),
                                "cuMemsetD32Async(mtp_chain_fault_inject)",
                            )?;
                        }
                    }
                }
                if use_normed_h {
                    draft_h = self.x_buf.ptr;
                    draft_h_bf16 = true;
                } else {
                    draft_h = self.mtp.as_ref().unwrap().x_f32.ptr;
                    draft_h_bf16 = false;
                }
            }

            self.enqueue_verify_from_device_tok_ids(b, mode)?;

            let mut pinned = self
                .mtp_chain_pinned
                .take()
                .ok_or("missing mtp_chain_pinned")?;
            let d2h_res = (|| {
                self.prefill_tok_ids_dev.copy_to_pinned_compute_async(
                    &mut pinned,
                    NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT,
                    copy_bytes,
                )?;
                self.verify_ckpt
                    .as_ref()
                    .ok_or("missing verify_ckpt")?
                    .out_toks_b
                    .copy_to_pinned_compute_async(
                        &mut pinned,
                        NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT,
                        copy_bytes,
                    )?;
                Ok(())
            })();
            self.mtp_chain_pinned = Some(pinned);
            self.mtp_chain_pinned_in_flight = true;
            d2h_res
        })();

        if let Err(e) = enqueue_res {
            let _ = self.ctx.sync_compute();
            self.mtp_chain_pinned_in_flight = false;
            return Err(e);
        }

        // Single compute_stream wait for the entire `d` MTP drafts + `B` target verify round!
        if let Err(e) = self.ctx.sync_compute() {
            self.mtp_chain_pinned_in_flight = false;
            return Err(e);
        }
        self.mtp_chain_pinned_in_flight = false;

        let pinned = self
            .mtp_chain_pinned
            .as_ref()
            .ok_or("missing mtp_chain_pinned after sync")?;
        let mut cands = Vec::with_capacity(b);
        let mut preds = Vec::with_capacity(b);
        for i in 0..b {
            let c_off = NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT + i * 4;
            let p_off = NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT + i * 4;
            let (cid, pid) = unsafe {
                let cb = core::slice::from_raw_parts(pinned.host_ptr.add(c_off), 4);
                let pb = core::slice::from_raw_parts(pinned.host_ptr.add(p_off), 4);
                (
                    u32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]),
                    u32::from_le_bytes([pb[0], pb[1], pb[2], pb[3]]),
                )
            };
            if !nc_mtp_chain_tok_id_valid_1421_ir(cid as u64, NC_VOCAB as u64) {
                return Err(format!(
                    "MTP GPU chain (#1421): out-of-range candidate token id {cid} at slot {i} (vocab {NC_VOCAB})"
                ));
            }
            if !nc_mtp_chain_tok_id_valid_1421_ir(pid as u64, NC_VOCAB as u64) {
                return Err(format!(
                    "MTP GPU chain (#1421): out-of-range target token id {pid} at slot {i} (vocab {NC_VOCAB})"
                ));
            }
            cands.push(cid);
            preds.push(pid);
        }
        Ok((cands, preds))
    }

    /// Runs a `1 <= B <= 4` speculative verification batch through all 40 blocks using the
    /// specified `NcRollbackMode` (`NaiveSnapshot`, `ReadOnlyReplay`, or `DualSlotReplay`).
    /// Returns the `B` target greedy next-token predictions (`0-ULP` identical to sequential `B=1`!).
    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        mode: NcRollbackMode,
    ) -> Result<Vec<u32>, String> {
        self.forward_batch_internal(tokens, Some(mode), false)
    }

    /// Issue `#1685`: Projects `self.prefill_h_norm_bf16[row]` (after `verify_tokens_batch` /
    /// GPU-chained MTP verify) through `self.output_weight` into `self.logits_f32` and reads it
    /// to host on demand when a `ScriptGuard` disallowed candidate hit requires reselection.
    pub fn compute_verify_row_logits_1685(&mut self, row: usize) -> Result<Vec<f32>, String> {
        let off = row * NC_DIM * 2;
        if off + NC_DIM * 2 > self.prefill_h_norm_bf16.byte_len {
            return Err(format!(
                "compute_verify_row_logits_1685 row {row} out of bounds"
            ));
        }
        unsafe {
            self.launch_linear_gemv(
                self.output_weight.as_ptr(),
                self.prefill_h_norm_bf16.ptr + off as u64,
                self.logits_f32.ptr,
                NC_VOCAB as i32,
                NC_DIM as i32,
                1,
                0,
                self.ctx.compute_stream,
            )?;
        }
        self.ctx.sync_compute()?;
        self.logits_valid = true;
        self.read_logits()
    }

    /// Native 3-Token MTP Speculative Decoding (`#1270`), verified `0-ULP` greedy-identical to
    /// `decode_streaming`! Uses `DualSlotReplaySSM` (or `NaiveSnapshot` / `ReadOnlyReplay` for ABBA).
    pub fn decode_mtp_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        mode: NcRollbackMode,
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<(usize, bool, NcMtpStats), String>
    where
        F: FnMut(u32),
    {
        self.decode_mtp_streaming_with_filter_1685(
            first_tok,
            max_tokens,
            stop_tokens,
            mode,
            cancel,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: Native MTP + Suffix speculative streaming decode with optional lazy single-row
    /// `ScriptGuard` validator (`0 B` D2H on unhit tokens; projects 1 row only on disallowed hits).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn decode_mtp_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        mode: NcRollbackMode,
        cancel: &AtomicBool,
        mut row_filter: Option<
            &mut dyn FnMut(&mut NemoChonkGpuEngine, Option<usize>, u32) -> Result<u32, String>,
        >,
        mut on_token: F,
    ) -> Result<(usize, bool, NcMtpStats), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false, NcMtpStats::default()));
        }
        if !self.has_native_mtp() {
            let (n, stop) = self.decode_streaming_with_filter_1685(
                first_tok,
                max_tokens,
                stop_tokens,
                cancel,
                row_filter,
                on_token,
            )?;
            return Ok((n, stop, NcMtpStats::default()));
        }

        let mut stats = NcMtpStats::default();
        let mut emitted = 0usize;
        let mut cur = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_tok)?
        } else {
            first_tok
        };

        // Emit the first token produced by prefill
        if stop_tokens.contains(&cur) {
            return Ok((0, true, stats));
        }
        on_token(cur);
        emitted += 1;
        if !nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
            return Ok((emitted, false, stats));
        }
        // Issue `#1568`: entering MTP verify loop mutates live GPU GDP/MTP state.
        self.bump_gpu_state_gen();

        let mut history: Vec<u32> = self.prompt_history.clone();
        history.push(cur);
        let mut suffix_drafter =
            if nc_wide_suffix_pre_eligible_1678_ir(self.wide_suffix_1678, 0, NC_MACRO_SUB_B as u64)
            {
                SuffixDrafter::with_history(&history)
            } else {
                SuffixDrafter::new()
            };
        let mut wide_sfx_cooldown: u64 = 0;
        let mut wide_sfx_backoff: u64 = 1;
        let mut wide_sfx_streak: u64 = 0;

        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let mut mtp_kv_pos: usize = self.mtp_kv_pos;
        let mut h_ptr = if use_normed_h {
            self.last_h_norm_bf16.ptr
        } else {
            self.last_h_raw_f32.ptr
        };
        let mut h_is_bf16 = use_normed_h;
        let mut commit_unsynced = false;

        while nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
            if cancel.load(Ordering::Relaxed) {
                if commit_unsynced {
                    self.ctx.sync_compute()?;
                }
                return Ok((emitted, false, stats));
            }
            // Issue #1303: Step-boundary-only live OS free-VRAM Elastic VMM check (`0-ULP` invariant).
            let _ = self.poll_elastic_vram_step_boundary()?;
            let rem = max_tokens - emitted;
            let target_rem_ctx = self.max_ctx.saturating_sub(self.pos);
            let can_mtp = nc_mtp_can_speculate(self.pos, self.max_ctx, self.kv_int8);
            // Fallback to single token immediately only at final token / max_ctx boundary
            // (`#1678`: when `wide_suffix_1678` is active, Stage-A zero-weight proposals may still
            // verify up to `self.max_ctx` past `pos >= 2048` even when 1-layer BF16 MTP KV stops at 2048!).
            let immediate_solo = if nc_wide_suffix_pre_eligible_1678_ir(
                self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) {
                !nc_wide_spec_step_can_try_1678_ir(rem as u64, target_rem_ctx as u64)
            } else {
                nc_mtp_step_fallback_solo_1387_ir(rem as u64, can_mtp)
            };
            if immediate_solo {
                commit_unsynced = false;
                let raw_next = self.forward_token_greedy_id_only(cur)?;
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    rf(self, None, raw_next)?
                } else {
                    raw_next
                };
                if stop_tokens.contains(&cur) {
                    return Ok((emitted, true, stats));
                }
                on_token(cur);
                history.push(cur);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(cur);
                }
                emitted += 1;
                h_ptr = if use_normed_h {
                    self.x_buf.ptr
                } else {
                    self.last_h_raw_f32.ptr
                };
                h_is_bf16 = use_normed_h;
                continue;
            }

            // 1. Stage A (`#1297` + `#1678`): Try zero-weight greedy pattern extrapolation,
            //    prompt+output `SuffixDrafter`, and gapped variable-slot template re-sync with wide
            //    verify window (`B <= 32` resident / `B <= 16` offload) BEFORE invoking native MTP!
            let rem_ctx = if nc_wide_suffix_pre_eligible_1678_ir(
                self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) || self.kv_int8
            {
                target_rem_ctx
            } else {
                target_rem_ctx.min(NC_DSA_TOPK.saturating_sub(self.pos))
            };
            let max_verify_w = self.pattern_verify_max_b();
            let max_draft = max_verify_w
                .saturating_sub(1)
                .min(rem.saturating_sub(1))
                .min(rem_ctx.saturating_sub(1));
            let mut cands = Vec::new();
            let mut chained_target_preds: Option<Vec<u32>> = None;
            let mut used_pattern = false;
            let mut probed_wide_suffix = false;
            if self.pattern_extrap
                && pattern_extrap_enabled_1297_ir(true, false, rem_ctx as u64)
                && nc_cursor_has_more_1387_ir(0, max_draft as u64)
            {
                if let Some(prop) = extrapolate_pattern_tokens(
                    &history,
                    &[],
                    max_draft,
                    NC_VOCAB,
                    true,
                    false,
                    rem_ctx,
                ) {
                    let win_len = pattern_verify_window_len_1297_ir(
                        prop.tokens.len() as u64,
                        rem as u64,
                        rem_ctx as u64,
                        max_verify_w as u64,
                    ) as usize;
                    let take = win_len.saturating_sub(1).min(prop.tokens.len());
                    if nc_cursor_has_more_1387_ir(0, take as u64) {
                        cands.reserve(1 + take);
                        cands.push(cur);
                        cands.extend_from_slice(&prop.tokens[..take]);
                        used_pattern = true;
                    }
                }
            }
            if nc_wide_suffix_pre_eligible_1678_ir(
                !used_pattern && self.wide_suffix_1678,
                wide_sfx_cooldown,
                max_draft as u64,
            ) {
                let min_direct = if nc_cursor_has_more_1387_ir(0, wide_sfx_streak) {
                    NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                } else {
                    NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                };
                // Step A1: 5-rule multi-occurrence structured template synthesizer + exact
                // unpredictable-slot truncator over the recent 2048-token window.
                if let Some((toks, eff_m)) = extrapolate_gapped_or_min_suffix_1678(
                    &history,
                    &[],
                    wide_sfx_streak,
                    min_direct,
                    max_draft,
                    NC_VOCAB,
                ) {
                    let cap = nc_wide_suffix_draft_cap_1678_ir(
                        wide_sfx_streak,
                        eff_m as u64,
                        max_draft as u64,
                    ) as usize;
                    let take = toks.len().min(cap);
                    if nc_wide_suffix_pre_admit_1678_ir(
                        false,
                        wide_sfx_streak,
                        eff_m as u64,
                        take as u64,
                    ) {
                        suffix_drafter.reset_cursor();
                        cands.reserve(1 + take);
                        cands.push(cur);
                        cands.extend_from_slice(&toks[..take]);
                        used_pattern = true;
                        probed_wide_suffix = true;
                    }
                }
                // Step A2: Full-context (`0..max_ctx`) O(1) SuffixDrafter fallback for long-range
                // verbatim prompt/code/RAG spans outside the 2048-token template window
                // (requires active cursor, confirmed streak, or long `>= 16` match via `draft_cap == max_draft`).
                if nc_wide_suffix_pre_eligible_1678_ir(
                    !used_pattern,
                    wide_sfx_cooldown,
                    max_draft as u64,
                ) {
                    let had_cursor = suffix_drafter.cursor().is_some();
                    if let Some((prop, anchor_pos)) =
                        suffix_drafter.propose_with_anchor(&[], max_draft)
                    {
                        let cap = nc_wide_suffix_draft_cap_1678_ir(
                            wide_sfx_streak,
                            prop.match_len as u64,
                            max_draft as u64,
                        ) as usize;
                        let long_or_warm = had_cursor
                            || nc_cursor_has_more_1387_ir(0, wide_sfx_streak)
                            || nc_prefill_is_last_chunk_1387_ir(cap as u64, max_draft as u64);
                        let take = prop.tokens.len().min(cap);
                        if nc_wide_suffix_pre_admit_1678_ir(
                            had_cursor,
                            wide_sfx_streak,
                            prop.match_len as u64,
                            take as u64,
                        ) && nc_wide_suffix_pre_eligible_1678_ir(
                            long_or_warm,
                            0,
                            NC_MACRO_SUB_B as u64,
                        ) {
                            suffix_drafter.arm_cursor(anchor_pos, prop.match_len);
                            cands.reserve(1 + take);
                            cands.push(cur);
                            cands.extend_from_slice(&prop.tokens[..take]);
                            used_pattern = true;
                            probed_wide_suffix = true;
                        }
                    }
                }
            }
            // When Stage A finds no zero-weight proposal and 1-layer native MTP cannot speculate
            // (e.g., BF16 KV at `pos >= 2045`), execute one solo greedy step and resume Stage A!
            if nc_mtp_step_fallback_solo_1387_ir(rem as u64, used_pattern || can_mtp) {
                wide_sfx_cooldown = nc_wide_suffix_next_cooldown_1678_ir(
                    false,
                    0,
                    0,
                    wide_sfx_cooldown,
                    wide_sfx_backoff,
                );
                commit_unsynced = false;
                cur = self.forward_token_greedy_id_only(cur)?;
                if stop_tokens.contains(&cur) {
                    return Ok((emitted, true, stats));
                }
                on_token(cur);
                history.push(cur);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(cur);
                }
                emitted += 1;
                h_ptr = if use_normed_h {
                    self.x_buf.ptr
                } else {
                    self.last_h_raw_f32.ptr
                };
                h_is_bf16 = use_normed_h;
                continue;
            }
            if nc_wide_suffix_pre_eligible_1678_ir(
                used_pattern && self.wide_suffix_1678,
                0,
                NC_MACRO_SUB_B as u64,
            ) {
                self.ensure_verify_macro_scratch_1678();
            }

            let t_dr = Instant::now();
            let defer_this_step = nc_mtp_should_defer_sync_1349_ir(
                used_pattern,
                self.mtp_defer_sync && self.macro_prefill.is_some(),
                self.pending_mtp_toks.len() as u64,
                NC_MACRO_SUB_B as u64,
            );
            let mtp_row_bytes = if h_is_bf16 { NC_DIM * 2 } else { NC_DIM * 4 };
            let max_sync_pos = if self.kv_int8 {
                self.max_ctx
            } else {
                self.max_ctx.min(NC_DSA_TOPK)
            };
            if used_pattern {
                if defer_this_step {
                    // Issue #1349: Queue 1-row hidden state on host (`6 KiB` BF16 / `0 B` GPU VRAM)
                    // instead of launching serial `B=1` `run_mtp_single_step`!
                    let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                    if nc_cursor_has_more_1387_ir(logical_pos as u64, max_sync_pos as u64) {
                        if !nc_tekken_text_nonempty_1387_ir(self.pending_mtp_toks.len() as u64) {
                            self.pending_mtp_h_is_bf16 = h_is_bf16;
                        }
                        if commit_unsynced {
                            self.ctx.sync_compute()?;
                        }
                        let off = self.pending_mtp_h.len();
                        self.pending_mtp_h.resize(off + mtp_row_bytes, 0);
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoH_v2)(
                                    self.pending_mtp_h[off..off + mtp_row_bytes]
                                        .as_mut_ptr()
                                        .cast(),
                                    h_ptr,
                                    mtp_row_bytes,
                                ),
                                "DtoH(defer_mtp_h0)",
                            )?;
                        }
                        self.pending_mtp_toks.push(cur);
                    }
                } else {
                    if nc_mtp_needs_flush_1349_ir(
                        false,
                        self.pending_mtp_toks.len() as u64,
                        NC_MACRO_SUB_B as u64,
                    ) {
                        let _ = self.flush_pending_mtp_kv()?;
                        mtp_kv_pos = self.mtp_kv_pos;
                    }
                    // Keep native MTP KV synced at `mtp_kv_pos` before `verify_tokens_batch` overwrites `h_ptr`
                    // (`compute_logits = false` skips the 262K LM head!).
                    if nc_cursor_has_more_1387_ir(mtp_kv_pos as u64, max_sync_pos as u64) {
                        let _ =
                            self.run_mtp_single_step(h_ptr, h_is_bf16, cur, mtp_kv_pos, false)?;
                    }
                }
            } else {
                // Issue #1349: Before native MTP drafts, catch up any deferred pattern rows in ONE batch!
                if nc_mtp_needs_flush_1349_ir(
                    false,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                }
                let eff_depth =
                    nc_mtp_chain_effective_depth_1421_ir(self.mtp_depth as u64, rem as u64)
                        as usize;
                let b_cand = 1 + eff_depth;
                let uses_graph = self.use_verify_graph
                    && !self.is_offloaded()
                    && nc_batch_use_verify_dedup_1387_ir(b_cand as u64)
                    && b_cand <= NC_MTP_VERIFY_MAX_B_SSOT
                    && !nc_dsa_use_topk_1387_ir((self.pos + b_cand) as u64);
                let graph_ready = !uses_graph
                    || ((2..=NC_MTP_VERIFY_MAX_B_SSOT).contains(&b_cand)
                        && self.verify_graphs[b_cand - 2][1][self.ssm_parity & 1].is_some());
                let mtp_all_resident = self
                    .mtp
                    .as_ref()
                    .is_some_and(|m| matches!(m.experts, NcExpertStorage::Resident { .. }));
                let mtp_kv_int8 = self.mtp.as_ref().is_some_and(|m| m.kv.is_int8());
                let ckpt_cap_b = self.verify_ckpt.as_ref().map_or(0u64, |c| c.cap_b as u64);
                let pinned_cap = self
                    .mtp_chain_pinned
                    .as_ref()
                    .map_or(0u64, |p| p.byte_len as u64);
                if nc_mtp_chain_eligible_1421_ir(
                    self.mtp_gpu_chain_mode == 1,
                    false,
                    !self.is_offloaded(),
                    mtp_all_resident,
                    matches!(self.dense_quant, NcDenseQuantMode::Nvfp4),
                    matches!(self.output_weight.as_ptr(), NcLinearPtr::Nvfp4 { .. }),
                    self.cert_head_active(),
                    self.kv_int8,
                    mtp_kv_int8,
                    mode == NcRollbackMode::DualSlotReplay,
                    self.mtp_adaptive_tau == 0.0,
                    nc_mtp_chain_tok_id_valid_1421_ir(cur as u64, NC_VOCAB as u64),
                    eff_depth as u64,
                    self.pos as u64,
                    mtp_kv_pos as u64,
                    self.max_ctx as u64,
                    max_sync_pos as u64,
                    ckpt_cap_b,
                    self.prefill_tok_ids_dev.byte_len as u64,
                    pinned_cap,
                    graph_ready,
                ) {
                    let (ch_cands, ch_preds) = self.run_mtp_gpu_chained_round_1421(
                        h_ptr,
                        h_is_bf16,
                        cur,
                        eff_depth,
                        mtp_kv_pos,
                        use_normed_h,
                        mode,
                    )?;
                    cands = ch_cands;
                    chained_target_preds = Some(ch_preds);
                } else {
                    // Fallback: draft up to `mtp_depth` (`1..=3`, cached at load time; Issue #1350) via native MTP!
                    let max_depth = self.mtp_depth;
                    let draft_n = max_depth.min(rem.saturating_sub(1));
                    cands.reserve(1 + draft_n);
                    cands.push(cur);
                    let mut draft_h = h_ptr;
                    let mut draft_h_bf16 = h_is_bf16;
                    let mut draft_tok = cur;
                    let adaptive_tau = self.mtp_adaptive_tau;
                    for d in 0..draft_n.min(NC_MTP_DEPTH) {
                        let (next_draft, margin) = self
                            .run_mtp_single_step(
                                draft_h,
                                draft_h_bf16,
                                draft_tok,
                                mtp_kv_pos + d,
                                true,
                            )?
                            .ok_or("missing mtp draft token")?;
                        cands.push(next_draft);
                        // Adaptive MTP early-stop when top1-top2 confidence margin < adaptive_tau!
                        if adaptive_tau > 0.0 && margin < adaptive_tau {
                            break;
                        }
                        // Chain post-`mtp_norm` BF16 hidden (`x_buf`) when `use_normed_h` is true!
                        if use_normed_h {
                            draft_h = self.x_buf.ptr;
                            draft_h_bf16 = true;
                        } else {
                            draft_h = self.mtp.as_ref().unwrap().x_f32.ptr;
                            draft_h_bf16 = false;
                        }
                        draft_tok = next_draft;
                    }
                    // Stage B (`#1678`): After `1..=3` native MTP draft tokens cross a variable
                    // field (`"id": 17,` / `"value": 119,`), extend `cands` up to `B <= 32` using
                    // 5-rule multi-occurrence template synthesis or long-range `SuffixDrafter`!
                    let cur_drafts = cands.len().saturating_sub(1);
                    if nc_wide_suffix_post_eligible_1678_ir(
                        self.wide_suffix_1678,
                        wide_sfx_cooldown,
                        cur_drafts as u64,
                        max_draft as u64,
                    ) {
                        let rem_budget = max_draft - cur_drafts;
                        let min_direct = if nc_cursor_has_more_1387_ir(0, wide_sfx_streak) {
                            NC_WIDE_SUFFIX_POST_MIN_MATCH_1678_SSOT
                        } else {
                            NC_WIDE_SUFFIX_PRE_MIN_MATCH_1678_SSOT
                        };
                        let mut extended_post = false;
                        if let Some((toks, eff_m)) = extrapolate_gapped_or_min_suffix_1678(
                            &history,
                            &cands[1..],
                            wide_sfx_streak,
                            min_direct,
                            rem_budget,
                            NC_VOCAB,
                        ) {
                            let total_cap = nc_wide_suffix_draft_cap_1678_ir(
                                wide_sfx_streak,
                                eff_m as u64,
                                max_draft as u64,
                            ) as usize;
                            let take = toks.len().min(total_cap.saturating_sub(cur_drafts));
                            if nc_wide_suffix_post_admit_1678_ir(
                                false,
                                wide_sfx_streak,
                                eff_m as u64,
                                take as u64,
                            ) {
                                suffix_drafter.reset_cursor();
                                cands.extend_from_slice(&toks[..take]);
                                probed_wide_suffix = true;
                                extended_post = true;
                            }
                        }
                        if nc_wide_suffix_post_eligible_1678_ir(
                            !extended_post,
                            wide_sfx_cooldown,
                            cur_drafts as u64,
                            max_draft as u64,
                        ) {
                            let had_cursor = suffix_drafter.cursor().is_some();
                            if let Some((prop, anchor_pos)) =
                                suffix_drafter.propose_with_anchor(&cands[1..], rem_budget)
                            {
                                let total_cap = nc_wide_suffix_draft_cap_1678_ir(
                                    wide_sfx_streak,
                                    prop.match_len as u64,
                                    max_draft as u64,
                                ) as usize;
                                let long_or_warm = had_cursor
                                    || nc_cursor_has_more_1387_ir(0, wide_sfx_streak)
                                    || nc_prefill_is_last_chunk_1387_ir(
                                        total_cap as u64,
                                        max_draft as u64,
                                    );
                                let take =
                                    prop.tokens.len().min(total_cap.saturating_sub(cur_drafts));
                                if nc_wide_suffix_post_admit_1678_ir(
                                    had_cursor,
                                    wide_sfx_streak,
                                    prop.match_len as u64,
                                    take as u64,
                                ) && nc_wide_suffix_pre_eligible_1678_ir(
                                    long_or_warm,
                                    0,
                                    NC_MACRO_SUB_B as u64,
                                ) {
                                    suffix_drafter.arm_cursor(anchor_pos, prop.match_len);
                                    cands.extend_from_slice(&prop.tokens[..take]);
                                    probed_wide_suffix = true;
                                    extended_post = true;
                                }
                            }
                        }
                        if nc_wide_suffix_pre_eligible_1678_ir(
                            extended_post,
                            0,
                            NC_MACRO_SUB_B as u64,
                        ) {
                            self.ensure_verify_macro_scratch_1678();
                        }
                    }
                }
            }
            let actual_draft_n = cands.len() - 1;
            let used_chained_round = chained_target_preds.is_some();
            let target_preds = if let Some(preds) = chained_target_preds {
                commit_unsynced = false;
                stats.verify_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
                preds
            } else {
                commit_unsynced = false;
                stats.draft_ms += t_dr.elapsed().as_secs_f64() * 1000.0;
                // 2. Verify all `B = 1 + actual_draft_n` (`<= 32` pattern / `<= 4` MTP) tokens in ONE batched target forward pass!
                let t_vf = Instant::now();
                let preds = self.verify_tokens_batch(&cands, mode)?;
                stats.verify_ms += t_vf.elapsed().as_secs_f64() * 1000.0;
                preds
            };
            stats.verify_steps += 1;
            stats.total_drafted += actual_draft_n as u64;

            // 3. Exact greedy verification (`0-ULP` identical to B=1 solo!)
            let mut target_preds = target_preds;
            let mut accepted_drafts = 0usize;
            let draft_limit = actual_draft_n.min(NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT);
            loop {
                if let Some(rf) = row_filter.as_deref_mut() {
                    target_preds[accepted_drafts] =
                        rf(self, Some(accepted_drafts), target_preds[accepted_drafts])?;
                }
                if accepted_drafts < draft_limit
                    && nc_prefill_is_last_chunk_1387_ir(
                        target_preds[accepted_drafts] as u64,
                        cands[accepted_drafts + 1] as u64,
                    )
                {
                    if nc_mtp_depth_idx_valid_1387_ir(accepted_drafts as u64) {
                        stats.depth_accepts[accepted_drafts] += 1;
                    }
                    accepted_drafts += 1;
                } else {
                    break;
                }
            }
            let accepted_row = accepted_drafts; // 0..=actual_draft_n
            let bonus_tok = target_preds[accepted_row];
            stats.total_accepted += accepted_drafts as u64;
            if used_pattern || probed_wide_suffix {
                stats.pattern_steps += 1;
                stats.pattern_accepted += accepted_drafts as u64;
            }
            if nc_wide_suffix_pre_eligible_1678_ir(self.wide_suffix_1678, 0, NC_MACRO_SUB_B as u64)
            {
                wide_sfx_cooldown = nc_wide_suffix_next_cooldown_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_cooldown,
                    wide_sfx_backoff,
                );
                wide_sfx_backoff = nc_wide_suffix_next_backoff_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_backoff,
                );
                wide_sfx_streak = nc_wide_suffix_next_streak_1678_ir(
                    probed_wide_suffix,
                    accepted_drafts as u64,
                    actual_draft_n as u64,
                    wide_sfx_streak,
                );
            }
            if nc_prefill_is_last_chunk_1387_ir(accepted_drafts as u64, actual_draft_n as u64) {
                stats.full_accepts += 1;
            } else {
                stats.partial_rejects += 1;
            }

            // 4. Commit / rollback GDP + conv + pos (`O(1)` DualSlot swap on full accept, 0 B restore on reject!)
            let t_cm = Instant::now();
            self.commit_or_rollback_verify(accepted_row, Some(&mut stats))?;
            if defer_this_step {
                // Issue #1349: Stage accepted rows `[0..accepted_drafts]` in ONE contiguous DtoH
                // (`0` serial GPU MTP launches!) and batch-flush only if queue hits `NC_MACRO_SUB_B`.
                let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                let cap = accepted_drafts.min(max_sync_pos.saturating_sub(logical_pos));
                if nc_cursor_has_more_1387_ir(0, cap as u64) {
                    let src_ptr = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    };
                    let bytes = cap * mtp_row_bytes;
                    let off = self.pending_mtp_h.len();
                    self.pending_mtp_h.resize(off + bytes, 0);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                self.pending_mtp_h[off..off + bytes].as_mut_ptr().cast(),
                                src_ptr,
                                bytes,
                            ),
                            "DtoH(defer_mtp_accepted)",
                        )?;
                    }
                    self.pending_mtp_toks.extend_from_slice(&cands[1..=cap]);
                }
                if nc_mtp_needs_flush_1349_ir(
                    true,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                } else {
                    self.ctx.sync_compute()?;
                }
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else if nc_wide_suffix_defer_post_mtp_sync_1678_ir(
                self.wide_suffix_1678 && self.mtp_defer_sync && self.macro_prefill.is_some(),
                accepted_drafts as u64,
            ) {
                // Issue #1678: Native MTP `d = 0` already synced `(h_ptr, cur)` into `mtp_kv_pos`;
                // advance `mtp_kv_pos` by 1 and stage wide accepted rows `0..accepted_drafts` into
                // `#1349` batched MTP KV sync (`0` serial `B = 1` MTP launches!).
                mtp_kv_pos = (mtp_kv_pos + 1).min(self.max_ctx.saturating_sub(NC_MTP_MAX_B));
                self.mtp_kv_pos = mtp_kv_pos;
                let logical_pos = self.mtp_kv_pos + self.pending_mtp_toks.len();
                let cap = accepted_drafts.min(max_sync_pos.saturating_sub(logical_pos));
                if nc_cursor_has_more_1387_ir(0, cap as u64) {
                    if !nc_tekken_text_nonempty_1387_ir(self.pending_mtp_toks.len() as u64) {
                        self.pending_mtp_h_is_bf16 = use_normed_h;
                    }
                    let row_bytes = if use_normed_h { NC_DIM * 2 } else { NC_DIM * 4 };
                    let src_ptr = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    };
                    let bytes = cap * row_bytes;
                    let off = self.pending_mtp_h.len();
                    self.pending_mtp_h.resize(off + bytes, 0);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                self.pending_mtp_h[off..off + bytes].as_mut_ptr().cast(),
                                src_ptr,
                                bytes,
                            ),
                            "DtoH(defer_post_mtp_accepted_1678)",
                        )?;
                    }
                    self.pending_mtp_toks.extend_from_slice(&cands[1..=cap]);
                }
                if nc_mtp_needs_flush_1349_ir(
                    true,
                    self.pending_mtp_toks.len() as u64,
                    NC_MACRO_SUB_B as u64,
                ) {
                    let _ = self.flush_pending_mtp_kv()?;
                    mtp_kv_pos = self.mtp_kv_pos;
                } else {
                    self.ctx.sync_compute()?;
                }
                commit_unsynced = false;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            } else {
                // Sync MTP KV cache for accepted drafts `1..=accepted_drafts` using exact target hidden states!
                for j in 0..accepted_drafts.min(NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT) {
                    let pos_j = mtp_kv_pos + 1 + j;
                    if !nc_cursor_has_more_1387_ir(pos_j as u64, max_sync_pos as u64) {
                        break;
                    }
                    let target_h = if use_normed_h {
                        self.prefill_h_norm_bf16.ptr + (j * NC_DIM * 2) as u64
                    } else {
                        self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr + (j * NC_DIM * 4) as u64
                    };
                    let _ = self.run_mtp_single_step(
                        target_h,
                        use_normed_h,
                        cands[j + 1],
                        pos_j,
                        false,
                    )?;
                }
                if used_chained_round {
                    // Issue #1421: keep each GPU-chained MTP round at strictly 1 stream sync!
                    // GDP replay + accepted-draft MTP KV sync stay ordered on `compute_stream`
                    // ahead of the next round (and drain cleanly on exit / null-stream D2H).
                    commit_unsynced = true;
                } else {
                    self.ctx.sync_compute()?;
                    commit_unsynced = false;
                }
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                mtp_kv_pos = (mtp_kv_pos + accepted_drafts + 1)
                    .min(self.max_ctx.saturating_sub(NC_MTP_MAX_B));
                self.mtp_kv_pos = mtp_kv_pos;
            }

            // 5. Emit all accepted draft tokens + bonus target token
            let mut hit_stop = false;
            for &t in &cands[1..=accepted_drafts] {
                if !nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
                    break;
                }
                if stop_tokens.contains(&t) {
                    hit_stop = true;
                    break;
                }
                on_token(t);
                history.push(t);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(t);
                }
                emitted += 1;
                stats.total_tokens_emitted += 1;
            }
            if hit_stop {
                if commit_unsynced {
                    self.ctx.sync_compute()?;
                }
                return Ok((emitted, true, stats));
            }
            if nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
                if stop_tokens.contains(&bonus_tok) {
                    if commit_unsynced {
                        self.ctx.sync_compute()?;
                    }
                    return Ok((emitted, true, stats));
                }
                on_token(bonus_tok);
                history.push(bonus_tok);
                if nc_wide_suffix_pre_eligible_1678_ir(
                    self.wide_suffix_1678,
                    0,
                    NC_MACRO_SUB_B as u64,
                ) {
                    suffix_drafter.push(bonus_tok);
                }
                emitted += 1;
                stats.total_tokens_emitted += 1;
            }
            cur = bonus_tok;
            // Point MTP hidden seed to the exact committed row `accepted_row`!
            h_ptr = if use_normed_h {
                self.prefill_h_norm_bf16.ptr + (accepted_row * NC_DIM * 2) as u64
            } else {
                self.verify_ckpt.as_ref().unwrap().h_raw_batch.ptr
                    + (accepted_row * NC_DIM * 4) as u64
            };
            h_is_bf16 = use_normed_h;
        }
        if commit_unsynced {
            self.ctx.sync_compute()?;
        }
        Ok((emitted, false, stats))
    }

    /// Prefills `prompt_ids` AND populates the native 1-layer MTP DSA KV cache across
    /// `0..prompt_ids.len() - 1` so MTP drafts with full prompt attention context!
    pub fn prefill_tokens_with_mtp(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        if !self.has_native_mtp() {
            return self.prefill_tokens(prompt_ids);
        }
        if !nc_tekken_text_nonempty_1387_ir(prompt_ids.len() as u64) {
            return Err("empty prompt".to_string());
        }
        // Issue #1282: skip all MTP history generation when the prompt length already
        // exceeds the Lean-proven speculation boundary (`ir_nc_mtp_bf16_past_2044_never_speculates_1282`).
        if !nc_mtp_can_speculate(prompt_ids.len(), self.max_ctx, self.kv_int8) {
            return self.prefill_tokens(prompt_ids);
        }
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            prompt_ids.len() as u64,
            prompt_ids.len() as u64,
        ) {
            return self.prefill_macro_chunked(prompt_ids, true);
        }
        self.reset()?;
        self.prompt_history.extend_from_slice(prompt_ids);
        let use_normed_h = self.mtp.as_ref().is_some_and(|m| m.use_normed_h);
        let total = prompt_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last = offset + take == total;
                let res =
                    self.prefill_chunk_batched(&prompt_ids[offset..offset + take], is_last)?;
                // Feed `(h[i], prompt[offset + i + 1])` into MTP DSA KV cache!
                for i in 0..take.min(NC_PREFILL_CHUNK_SSOT) {
                    let next_idx = offset + i + 1;
                    if nc_cursor_has_more_1387_ir(next_idx as u64, total as u64) {
                        let h_p = if use_normed_h {
                            self.prefill_h_norm_bf16.ptr + (i * NC_DIM * 2) as u64
                        } else {
                            self.prefill_h_raw_f32.ptr + (i * NC_DIM * 4) as u64
                        };
                        let _ = self.run_mtp_single_step(
                            h_p,
                            use_normed_h,
                            prompt_ids[next_idx],
                            offset + i,
                            false,
                        )?;
                        self.mtp_kv_pos = offset + i + 1;
                    }
                }
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing batched prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(prompt_ids[offset], is_last)?;
                if nc_cursor_has_more_1387_ir((offset + 1) as u64, total as u64) {
                    let h_p = if use_normed_h {
                        self.x_buf.ptr
                    } else {
                        self.last_h_raw_f32.ptr
                    };
                    let _ = self.run_mtp_single_step(
                        h_p,
                        use_normed_h,
                        prompt_ids[offset + 1],
                        offset,
                        false,
                    )?;
                    self.mtp_kv_pos = offset + 1;
                }
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    pub fn prefill_tokens(&mut self, prompt_ids: &[u32]) -> Result<u32, String> {
        if !nc_tekken_text_nonempty_1387_ir(prompt_ids.len() as u64) {
            return Err("empty prompt".to_string());
        }
        let force_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO").is_ok();
        let disable_macro = matches!(
            std::env::var("LEANSONIC_NC_PREFILL_MACRO").as_deref(),
            Ok("0") | Ok("false")
        );
        if nc_prefill_use_macro_1387_ir(
            disable_macro,
            force_macro,
            prompt_ids.len() as u64,
            prompt_ids.len() as u64,
        ) {
            return self.prefill_macro_chunked(prompt_ids, false);
        }
        self.reset()?;
        self.prompt_history.extend_from_slice(prompt_ids);
        let total = prompt_ids.len();
        let mut offset = 0usize;
        let chunk_cap = if self.is_offloaded() {
            (self.cache_slots_per_layer / NC_MOE_TOPK).clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK)
        } else {
            NC_PREFILL_CHUNK
        };
        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let rem = total - offset;
            // Use fast cuBLASLt BF16 Tensor Core + register-resident GDP chunked prefill while `pos + chunk <= 2048`.
            let max_fast = NC_DSA_TOPK_SSOT.saturating_sub(self.pos).min(chunk_cap);
            if nc_fast_prefill_chunk_eligible_1387_ir(rem as u64, max_fast as u64) {
                let take = rem.min(max_fast);
                let is_last =
                    nc_prefill_is_last_chunk_1387_ir((offset + take) as u64, total as u64);
                let res =
                    self.prefill_chunk_batched(&prompt_ids[offset..offset + take], is_last)?;
                offset += take;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing batched prefill first token".to_string());
                }
            } else {
                let is_last = nc_prefill_is_last_chunk_1387_ir((offset + 1) as u64, total as u64);
                let res = self.forward_token(prompt_ids[offset], is_last)?;
                offset += 1;
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    return res.ok_or_else(|| "missing prefill first token".to_string());
                }
            }
        }
        unreachable!()
    }

    pub fn decode_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        self.decode_streaming_with_filter_1685(
            first_tok,
            max_tokens,
            stop_tokens,
            cancel,
            None,
            on_token,
        )
    }

    /// Issue `#1685`: Solo CUDA Graph streaming decode with optional lazy single-row `ScriptGuard`
    /// validator (`0 B` D2H on unhit tokens; updates `out_tok_dev` only on disallowed hits).
    #[allow(clippy::type_complexity)]
    pub fn decode_streaming_with_filter_1685<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut row_filter: Option<
            &mut dyn FnMut(&mut NemoChonkGpuEngine, Option<usize>, u32) -> Result<u32, String>,
        >,
        mut on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false));
        }
        let first_tok = if let Some(rf) = row_filter.as_deref_mut() {
            rf(self, None, first_tok)?
        } else {
            first_tok
        };
        // Issue `#1568`: For `max_tokens == 1`, emit `first_tok` and exit cleanly BEFORE touching
        // `d_pos_dev`/`out_tok_dev` or launching any forward pass, keeping live GPU GDP intact.
        if !nc_cursor_has_more_1387_ir(1, max_tokens as u64) {
            if cancel.load(Ordering::Relaxed) {
                return Ok((0, false));
            }
            if stop_tokens.contains(&first_tok) {
                return Ok((0, true));
            }
            on_token(first_tok);
            return Ok((1, false));
        }
        // Seed device `d_pos_dev` and `out_tok_dev` ONCE before entering CUDA Graph decode loop.
        let mut graph_synced = false;
        if nc_decode_graph_eligible_1387_ir(self.use_graph, true, self.pos as u64) {
            self.d_pos_dev
                .copy_from_host_bytes_fenced(&(self.pos as i32).to_le_bytes())?;
            self.out_tok_dev
                .copy_from_host_bytes_fenced(&first_tok.to_le_bytes())?;
            if self.decode_graph.is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_single_token_on_stream(
                        stream,
                        true,
                        0,
                        0,
                        NcOutputProjMode::GreedyIdOnly,
                    )
                    .map(|_| ())
                })?;
                self.decode_graph = Some(graph);
            }
            graph_synced = true;
        }

        let mut cur = first_tok;
        let mut emitted = 0usize;
        for step in 0..max_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Ok((emitted, false));
            }
            if stop_tokens.contains(&cur) {
                return Ok((emitted, true));
            }
            on_token(cur);
            emitted += 1;
            if !nc_cursor_has_more_1387_ir((step + 1) as u64, max_tokens as u64) {
                break;
            }
            if nc_decode_graph_eligible_1387_ir(self.use_graph, graph_synced, self.pos as u64) {
                if !nc_decode_pos_valid_1387_ir(self.pos as u64, self.max_ctx as u64) {
                    return Err(format!(
                        "context length {} exceeded max_ctx {}",
                        self.pos, self.max_ctx
                    ));
                }
                self.bump_gpu_state_gen();
                self.decode_graph.as_ref().unwrap().replay()?;
                self.ctx.sync_compute()?;
                self.pos += 1;
                let graph_used_ch = nc_cert_head_single_token_eligible_1398_ir(
                    !self.is_offloaded(),
                    self.cert_head_enabled,
                    NcOutputProjMode::GreedyIdOnly.to_u64(),
                    true,
                    self.cert_head_non_graph_enabled,
                );
                self.logits_valid = nc_logits_valid_after_single_step_1398_ir(
                    NcOutputProjMode::GreedyIdOnly.to_u64(),
                    graph_used_ch,
                );
                if graph_used_ch {
                    self.diag_graph_cert_head_steps += 1;
                } else {
                    self.diag_full_vocab_steps += 1;
                }
                let mut out_bytes = [0u8; 4];
                self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
                let raw_cur = u32::from_le_bytes(out_bytes);
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    let chosen = rf(self, None, raw_cur)?;
                    if chosen != raw_cur {
                        self.out_tok_dev
                            .copy_from_host_bytes_fenced(&chosen.to_le_bytes())?;
                    }
                    chosen
                } else {
                    raw_cur
                };
            } else {
                // Issue #1303: Step-boundary-only live OS free-VRAM Elastic VMM check (`0-ULP` invariant).
                let _ = self.poll_elastic_vram_step_boundary()?;
                let raw_cur = self.forward_token_greedy_id_only(cur)?;
                cur = if let Some(rf) = row_filter.as_deref_mut() {
                    rf(self, None, raw_cur)?
                } else {
                    raw_cur
                };
            }
        }
        Ok((emitted, false))
    }
}
