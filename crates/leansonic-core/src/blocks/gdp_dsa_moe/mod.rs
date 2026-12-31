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
    NC_OUT_PROJ_NONE_1398_SSOT, NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT, NC_PREFILL_CHUNK_SSOT,
    NC_TOP_K_SSOT, NC_VERIFY_IDX_HIST_BINS_1292_SSOT, NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT,
    NC_VOCAB_SSOT, NC_WIDE_MAX_FORGET_SSOT, NC_WIDE_SUFFIX_LAZY_SCRATCH_MIN_FREE_BYTES_1678_SSOT,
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
    // Wave 2 (`#1702`, `#1715`, `#1716`, `#1724`)
    pub(crate) moe_group_dedup_b32_1716: CUfunction,
    pub(crate) moe_nvfp4_w1_dedup_b32_1716: CUfunction,
    pub(crate) moe_nvfp4_w2_dedup_b32_1716: CUfunction,
    pub(crate) moe_group_dedup_b16_5warp_1724: CUfunction,
    pub(crate) dsa_indexer_scores_hist_multislot_int8_1702: CUfunction,
    pub(crate) dsa_topk2048_select_multislot_1702: CUfunction,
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
            moe_group_dedup_b32_1716: get_fn("nc_moe_group_dedup_b32_1716")?,
            moe_nvfp4_w1_dedup_b32_1716: get_fn("nc_moe_nvfp4_w1_dedup_b32_1716")?,
            moe_nvfp4_w2_dedup_b32_1716: get_fn("nc_moe_nvfp4_w2_dedup_b32_1716")?,
            moe_group_dedup_b16_5warp_1724: get_fn("nc_moe_group_dedup_b16_5warp_1724")?,
            dsa_indexer_scores_hist_multislot_int8_1702: get_fn(
                "nc_dsa_indexer_scores_hist_multislot_int8_1702",
            )?,
            dsa_topk2048_select_multislot_1702: get_fn("nc_dsa_topk2048_select_multislot_1702")?,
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
    pub(crate) moe_uniq_ids_b32: DeviceBuf,    // [320] I32 (Issue #1716: B<=32 wide verify dedup)
    pub(crate) moe_uniq_packed_b32: DeviceBuf, // [320] U32 (Issue #1716: 9-bit MAX_GROUP_K=3 packed)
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
    // Wave 2 (`#1702`, `#1716`, `#1724`): load-time cached toggles
    pub(crate) wide_offload_1716: bool,
    pub(crate) dsa_ms_idx_mode_1702: u8,
    pub(crate) moe_dedup_5warp_1724: bool,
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
        let moe_uniq_ids_b32 = DeviceBuf::alloc_zeroed(
            &ctx,
            crate::generated_spec::NC_MOE_DEDUP_MAX_GROUPS_B32_1716_SSOT * 4,
        )?;
        let moe_uniq_packed_b32 = DeviceBuf::alloc_zeroed(
            &ctx,
            crate::generated_spec::NC_MOE_DEDUP_MAX_GROUPS_B32_1716_SSOT * 4,
        )?;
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
            let max_off_b = (max_elastic_slots / NC_MOE_TOPK)
                .max(crate::generated_spec::NC_CPU_MOE_WIDE_MAX_B_1715_SSOT)
                .clamp(NC_MTP_MAX_B, NC_PREFILL_CHUNK);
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
            moe_uniq_ids_b32,
            moe_uniq_packed_b32,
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
            wide_offload_1716: !matches!(
                std::env::var("LEANSONIC_NC_16GB_WIDE_1716").as_deref(),
                Ok("0") | Ok("false")
            ),
            dsa_ms_idx_mode_1702: match std::env::var("LEANSONIC_NC_DSA_MS_IDX_1702").as_deref() {
                Ok("0") | Ok("a") | Ok("A") => 0,
                Ok("1") | Ok("b0") | Ok("B0") => 1,
                _ => 2,
            },
            moe_dedup_5warp_1724: !matches!(
                std::env::var("LEANSONIC_NC_DEDUP_5WARP_1724").as_deref(),
                Ok("0") | Ok("false")
            ),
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
            } else {
                unsafe {
                    self.sync_mtp_kv_from_h_batch_inplace(
                        &self.pending_mtp_h[..avail * row_bytes],
                        self.pending_mtp_h_is_bf16,
                        &self.pending_mtp_toks[..avail],
                        self.mtp_kv_pos,
                        self.ctx.compute_stream,
                    )?;
                }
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
        let cpu_cold_moe = self.offload_rt.as_ref().is_some_and(|rt| rt.cpu_cold_moe);
        let hw_max = crate::generated_low_ir::nc_pattern_verify_hw_max_b_1716_ir(
            self.is_offloaded(),
            cpu_cold_moe,
            self.wide_offload_1716,
            self.cache_slots_per_layer as u64,
        ) as usize;
        self.pattern_max_b_override
            .map(|v| v.clamp(NC_MTP_MAX_B, hw_max))
            .unwrap_or(hw_max)
    }

    pub fn set_wide_offload_1716(&mut self, enable: bool) {
        self.wide_offload_1716 = enable;
    }

    /// Sets `#1702` multi-slot long-context DSA indexer mode (`0` = Arm A serial+DtoD,
    /// `1` = Arm B0 direct Top-K, `2` = Arm B1 row-parallel independent-KV Pass 1 + Pass 2).
    pub fn set_dsa_ms_idx_mode_1702(&mut self, mode: u8) {
        self.dsa_ms_idx_mode_1702 = mode.min(2);
    }

    pub fn dsa_ms_idx_mode_1702(&self) -> u8 {
        self.dsa_ms_idx_mode_1702
    }

    /// Toggles `#1724` 5-warp (`160`-thread) parallel MoE group dedup and invalidates
    /// multi-slot CUDA Graphs so no stale graph mixes dedup kernels across ABBA arms.
    pub fn set_moe_dedup_5warp_1724(&mut self, enable: bool) {
        if self.moe_dedup_5warp_1724 != enable {
            self.moe_dedup_5warp_1724 = enable;
            if let Some(ref mut pool) = self.multislot_pool {
                pool.decode_graphs.clear();
            }
        }
    }

    pub fn moe_dedup_5warp_1724(&self) -> bool {
        self.moe_dedup_5warp_1724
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
}

mod forward_batch_and_mtp;
mod forward_single;
mod prefix_and_argmax;
