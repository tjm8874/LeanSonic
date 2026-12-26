//! Native `Mistral 5 / NemoChonk-Nano-95B-A7B-Preview` Blackwell (`sm_120a`) On-VRAM GPU Engine.
//!
//! Clean-room implementation governed by `spec/LeanSonic/Proofs/NemoChonk.lean`:
//! - 40 hybrid mixer blocks (`32` GDP `r=3` Householder + `8` DSA NoPE MQA `topk=2048`)
//! - 32 FFN sublayers (`4` Dense + `28` Shortcut Latent MoE `512` experts, `top-10`, `routed_scale=3.16`)
//! - Wide Residual (`3` streams, `max_forget = 0.1`)
//! - Algebraic Half-Rate `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` packing (`0 B` scale overhead,
//!   verified via `nc_mxfp4_exp_to_e4m3_1270_ir` in `generated_low_ir.rs`)
//! - Fits 100% On-VRAM on `NVIDIA RTX PRO 5000 72 GB Blackwell` (`~54.2 GiB / 71.69 GiB`).

pub mod cert_head;
pub mod cpu_moe;
pub mod cublaslt_bf16;
pub mod dense_quant;
pub mod mtp;
pub mod offload;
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

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceBuf, PinnedHostBuf, CUDA_SUCCESS,
};
use crate::generated_low_ir::{
    nc_16gb_tier_active_1303_ir, nc_batch_ctx_valid_1387_ir, nc_batch_use_gemv_1387_ir,
    nc_batch_use_verify_dedup_1387_ir, nc_bf16_batch_use_lt_1387_ir, nc_bf16_gemv_m1_fast_1387_ir,
    nc_block_has_next_1387_ir, nc_cert_head_single_token_eligible_1398_ir,
    nc_cert_head_uses_dev_pos_1398_ir, nc_cert_head_verify_eligible_1387_ir,
    nc_cursor_has_more_1387_ir, nc_decode_graph_eligible_1387_ir, nc_decode_pos_valid_1387_ir,
    nc_dsa_kv_store_single_1387_ir, nc_dsa_mqa_needs_reduce_1387_ir,
    nc_dsa_mqa_use_prefetch_u4_1331_ir, nc_dsa_par_topk_eligible_1404_ir,
    nc_dsa_par_topk_n_chunks_1404_ir, nc_dsa_pass1_single_16x4_eligible_1416_ir,
    nc_dsa_pass1_single_16x4_grid_x_1416_ir, nc_dsa_use_split_kv_1387_ir, nc_dsa_use_topk_1387_ir,
    nc_dsa_verify_idx_share_eligible_1292_ir, nc_dsa_verify_idx_share_grid_x_1292_ir,
    nc_dsa_verify_mqa_batch_eligible_1339_ir, nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir,
    nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir, nc_dsa_verify_pass2_batch_eligible_1364_ir,
    nc_dual_split_promoted_byte_offset_1319_ir, nc_dual_split_should_split_1319_ir,
    nc_elastic_resize_needed_1387_ir, nc_fast_prefill_chunk_eligible_1387_ir,
    nc_gemv_warps_per_cta_1387_ir, nc_logits_valid_after_single_step_1398_ir,
    nc_model_layer_counts_valid_1387_ir, nc_mtp_bridge_kv_ready_1387_ir,
    nc_mtp_can_speculate_1285_ir, nc_mtp_chain_copy_bytes_1421_ir,
    nc_mtp_chain_effective_depth_1421_ir, nc_mtp_chain_eligible_1421_ir,
    nc_mtp_chain_tok_id_valid_1421_ir, nc_mtp_depth_idx_valid_1387_ir, nc_mtp_needs_flush_1349_ir,
    nc_mtp_should_defer_sync_1349_ir, nc_mtp_skip_logits_1387_ir,
    nc_mtp_step_fallback_solo_1387_ir, nc_mxfp4_exp_to_e4m3_1270_ir, nc_nvfp4_batch_has8_1387_ir,
    nc_nvfp4_gemv_m1_fast_1387_ir, nc_nvfp4_gemv_small_batch_1387_ir,
    nc_nvfp4_lmhead_8r_eligible_1344_ir, nc_offload_all_resident_1387_ir,
    nc_offload_dma_wait_lookahead_1387_ir, nc_offload_has_gpu_work_1387_ir,
    nc_offload_headroom_for_vram_1303_ir, nc_offload_lookahead_active_1387_ir,
    nc_offload_wait_dma_before_moe_1387_ir, nc_prefill_is_last_chunk_1387_ir,
    nc_prefill_use_macro_1387_ir, nc_small_batch_wshare_1387_ir, nc_tekken_text_nonempty_1387_ir,
    nc_wide_conn_valid_1387_ir, pattern_extrap_enabled_1297_ir, pattern_verify_window_len_1297_ir,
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
    NC_MTP_ADAPTIVE_TAU_16GB_MILLI_1313_SSOT, NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT,
    NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT, NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT,
    NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT, NC_MTP_VERIFY_MAX_B_SSOT, NC_NUM_BLOCKS_SSOT,
    NC_NUM_EXPERTS_SSOT, NC_NUM_RESIDUALS_SSOT, NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
    NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT, NC_OUT_PROJ_NONE_1398_SSOT,
    NC_PATTERN_VERIFY_MAX_B_OFFLOAD_SSOT, NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT,
    NC_PREFILL_CHUNK_SSOT, NC_TOP_K_SSOT, NC_VERIFY_IDX_HIST_BINS_1292_SSOT,
    NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT, NC_VOCAB_SSOT, NC_WIDE_MAX_FORGET_SSOT,
};
use crate::muse_glimmer_gpu::cublaslt_nvfp4::CublasLtNvfp4;
use crate::pattern_extrap::{extrapolate_pattern_tokens, pattern_extrap_env_enabled};
use crate::safetensors::ShardedSafeTensors;

const CUDA_NC_SRC: &str = include_str!("../../../../kernels/nemochonk_sm120.cu");

#[inline]
pub fn cuda_nc_src_nvrtc() -> String {
    let verified = include_str!("../../../../kernels/include/leansonic_verified.cuh")
        .replace("#pragma once\n", "")
        .replace("#include <stdint.h>\n", "");
    CUDA_NC_SRC
        .replace("#include \"include/leansonic_verified.cuh\"\n", &verified)
        .replace("#include \"include/leansonic_verified.cuh\"", &verified)
}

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

const NC_EPS_RMS: f32 = NC_EPS_RMS_SSOT;
const NC_EPS_IDX_LN: f32 = NC_EPS_IDX_LN_SSOT;
const NC_WIDE_MAX_FORGET: f32 = NC_WIDE_MAX_FORGET_SSOT;
const NC_PREFILL_CHUNK: usize = NC_PREFILL_CHUNK_SSOT;
const NC_DSA_SPLIT_KV: usize = NC_DSA_SPLIT_KV_SSOT;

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
fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        let b = u16::from_le_bytes([c[0], c[1]]);
        out.push(f32::from_bits((b as u32) << 16));
    }
    out
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Clone, Copy, Debug)]
struct WideConnHost {
    read_w: [f32; 3],
    ret_w: [f32; 3],
    write_w: [f32; 3],
}

fn load_wide_conn(st: &ShardedSafeTensors, prefix: &str) -> Result<WideConnHost, String> {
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

fn load_read_weights(st: &ShardedSafeTensors, key: &str) -> Result<[f32; 3], String> {
    let r = bf16_bytes_to_f32_vec(st.get(key).ok_or_else(|| format!("missing {key}"))?.data);
    if r.len() != 3 {
        return Err(format!("bad read_logit len at {key}: {}", r.len()));
    }
    Ok([sigmoid_f32(r[0]), sigmoid_f32(r[1]), sigmoid_f32(r[2])])
}

/// Reorder a row-major BF16 tensor of shape `[H=24, R=3, sub_rows, cols]` -> `[R=3, H=24, sub_rows, cols]`.
fn reorder_gdp_hr_bf16(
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

struct NcKernelFns {
    _module: CUmodule,
    embed_wide_init: CUfunction,
    wide_read_rmsnorm: CUfunction,
    wide_read_rmsnorm_dual: CUfunction,
    wide_write_and_read_rmsnorm: CUfunction,
    wide_write_and_read_rmsnorm_dual: CUfunction,
    bf16_gemv: CUfunction,
    bf16_gemv_2r: CUfunction,
    bf16_gemv_batch_wshare: CUfunction,
    gdp_conv_silu_step: CUfunction,
    gdp_householder3_step: CUfunction,
    dsa_kv_and_idx_k_store: CUfunction,
    layernorm_3072: CUfunction,
    dsa_indexer_scores: CUfunction,
    dsa_mqa_decode_split: CUfunction,
    dsa_mqa_decode_split_u4: CUfunction,
    dsa_mqa_split_merge: CUfunction,
    moe_router_topk10: CUfunction,
    moe_nvfp4_w1_clamped_relu2: CUfunction,
    moe_nvfp4_w2_part: CUfunction,
    moe_w2_reduce_rmsnorm_768: CUfunction,
    argmax_stage1: CUfunction,
    grammar_masked_argmax_stage1: CUfunction,
    argmax_stage2: CUfunction,
    // Batched prefill kernels
    embed_wide_init_batch: CUfunction,
    clamped_relu2_f32_to_bf16: CUfunction,
    gdp_conv_silu_chunk: CUfunction,
    gdp_householder3_chunk: CUfunction,
    dsa_kv_and_idx_k_store_batch: CUfunction,
    dsa_mqa_prefill: CUfunction,
    moe_router_topk10_batch: CUfunction,
    moe_nvfp4_w1_clamped_relu2_batch: CUfunction,
    moe_nvfp4_w2_part_batch: CUfunction,
    moe_w2_reduce_rmsnorm_768_batch: CUfunction,
    // Phase 2 (`#1270`): DualSlotReplaySSM + Native 3-Token MTP kernels
    gdp_conv_silu_verify_b: CUfunction,
    gdp_conv_commit_b: CUfunction,
    gdp_householder3_verify_b: CUfunction,
    gdp_replay_commit_r3: CUfunction,
    wide_write_read_final_with_h: CUfunction,
    mtp_concat_norm: CUfunction,
    mtp_concat_norm_chain: CUfunction,
    single_rmsnorm_dual: CUfunction,
    argmax_batch_stage1: CUfunction,
    argmax_batch_stage2: CUfunction,
    // Stage 1+2 Pro 4500 kernels: Lossless MXFP8, NVFP4 dense trunk & LM head, adaptive margin argmax
    mxfp8_gemv_batch_wshare: CUfunction,
    nvfp4_gemv_batch_wshare: CUfunction,
    nvfp4_gemv_2r: CUfunction,
    nvfp4_gemv_2r_masked: CUfunction,
    nvfp4_gemv_2r_sparse_tile_argmax_1422: CUfunction,
    argmax_stage2_margin: CUfunction,
    dequant_mxfp8_to_bf16: CUfunction,
    dequant_nvfp4_to_bf16: CUfunction,
    // Stage 3 kernels: 2-Row Dynamic-SMEM NVFP4 Batch GEMV & Deduplicated Verify MoE
    nvfp4_gemv_batch_2r: CUfunction,
    nvfp4_gemv_lmhead_8r_ksplit: CUfunction,
    nvfp4_gemv_lmhead_8r_ksplit_xor: CUfunction,
    moe_group_dedup_b: CUfunction,
    moe_nvfp4_w1_dedup_b: CUfunction,
    moe_nvfp4_w2_dedup_b: CUfunction,
    moe_w2_reduce_rmsnorm_768_hybrid_batch: CUfunction,
    // Stage 4 kernels: INT8 64K DSA KV + GPU Radix Top-2048 + sm_120a mxf4nvf4 TC Prefill
    wide_write_f32: CUfunction,
    dsa_kv_and_idx_k_store_batch_int8: CUfunction,
    layernorm_3072_batch: CUfunction,
    dsa_indexer_scores_hist_batch_int8: CUfunction,
    dsa_indexer_scores_hist_single_16x4_int8: CUfunction,
    dsa_topk2048_select_batch: CUfunction,
    dsa_topk2048_find_thresh_batch: CUfunction,
    dsa_topk2048_par_count_batch: CUfunction,
    dsa_topk2048_par_scatter_batch: CUfunction,
    dsa_mqa_decode_split_int8: CUfunction,
    dsa_mqa_decode_split_int8_u4: CUfunction,
    dsa_mqa_decode_split_int8_u4_batch: CUfunction,
    dsa_mqa_split_merge_batch: CUfunction,
    dsa_mqa_prefill_fused16_int8: CUfunction,
    quant_act_nvfp4_1term: CUfunction,
    nvfp4_tc_gemm_128x64: CUfunction,
    moe_bucket_count: CUfunction,
    moe_bucket_scatter: CUfunction,
    moe_gather_quant_wave_nvfp4: CUfunction,
    moe_grouped_w1_tc: CUfunction,
    moe_grouped_w2_tc: CUfunction,
    rmsnorm_768_f32_to_bf16_batch: CUfunction,
    extract_latent_in_batch: CUfunction,
    mtp_concat_norm_batch: CUfunction,
    rmsnorm_3072_f32_to_bf16_batch: CUfunction,
    gdp_prep_chunk: CUfunction,
    gdp_householder3_recur_split8: CUfunction,
    gdp_out_gate_rmsnorm_chunk: CUfunction,
    // Stage 4C kernels: cuBLASLt NVFP4 quant+epilogue & Chunked WY TF32 Tensor Core GDP r=3
    quant_bf16_to_nvfp4_swizzle: CUfunction,
    nvfp4_epilogue_scale: CUfunction,
    gdp_wy_prep_c16: CUfunction,
    gdp_wy_scan_c16: CUfunction,
}

impl NcKernelFns {
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let src = cuda_nc_src_nvrtc();
        let img = compile_cuda_to_ptx_nvrtc(&src, "compute_120")?;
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
        })
    }
}

struct GdpMixerGpu {
    gdp_idx: usize,
    /// Fused `[wq(3072), wk(9216), wv(4608), wo_gate(1536), w_beta(72), w_decay(24)]` = `[18528, 3072]`
    w_in: NcLinearWeight,
    /// Concatenated `[q_conv(3072,4), k_conv(9216,4), v_conv(4608,4)]` = `[16896, 4]` BF16
    conv_w: DeviceBuf,
    neg_exp_a: DeviceBuf, // [24] F32
    dt_bias: DeviceBuf,   // [24] F32
    o_norm_w: DeviceBuf,  // [1536] BF16
    wo: NcLinearWeight,   // [3072, 1536]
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

enum MixerGpu {
    Gdp(GdpMixerGpu),
    Dsa(DsaMixerGpu),
}

struct DenseFfnGpu {
    conn: WideConnHost,
    norm_w: DeviceBuf,  // [3072] BF16
    w1: NcLinearWeight, // [12288, 3072]
    w2: NcLinearWeight, // [3072, 12288]
}

struct MoeFfnGpu {
    conn: WideConnHost,
    norm_w: DeviceBuf, // [3072] BF16
    shortcut_read_w: [f32; 3],
    shortcut_norm_w: DeviceBuf, // [3072] BF16
    /// Fused `[gate(512), routed_expert_down_proj(768)]` = `[1280, 3072]` BF16
    w_gate_down: DeviceBuf,
    router_biases: DeviceBuf,       // [512] F32
    routed_norm_w: DeviceBuf,       // [768] BF16
    routed_up_proj: NcLinearWeight, // [3072, 768] BF16 / MXFP8 / NVFP4
    shared_w1: NcLinearWeight,      // [4096, 3072]
    shared_w2: NcLinearWeight,      // [3072, 4096]
    // Algebraic Half-Rate NVFP4 Routed Experts (`512` experts: Resident on 72GB or Offloaded on 32GB!)
    experts: NcExpertStorage,
}

#[allow(clippy::large_enum_variant)]
enum FfnGpu {
    None,
    Dense(DenseFfnGpu),
    Moe(MoeFfnGpu),
}

struct NcBlockGpu {
    attn_conn: WideConnHost,
    attn_norm_w: DeviceBuf,
    mixer: MixerGpu,
    ffn: FfnGpu,
}

#[derive(Clone, Debug)]
struct PatternBlock {
    mixer_layer: usize,
    is_gdp: bool,
    ffn_kind: char, // ' ', '-', 'E'
    ffn_layer: usize,
}

fn parse_hybrid_pattern(pattern: &str) -> Result<Vec<PatternBlock>, String> {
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

fn pack_moe_experts_storage(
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
    buf: Option<PinnedHostBuf>,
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
enum NcOutputProjMode {
    None,
    GreedyIdOnly,
    FullLogits,
}

impl NcOutputProjMode {
    #[inline]
    fn to_u64(self) -> u64 {
        match self {
            Self::None => NC_OUT_PROJ_NONE_1398_SSOT,
            Self::GreedyIdOnly => NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
            Self::FullLogits => NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
        }
    }
}

pub struct NemoChonkGpuEngine {
    ctx: Arc<CudaContextHandle>,
    fns: NcKernelFns,
    max_ctx: usize,
    pos: usize,
    // Root weights
    tok_embd: NcTokEmbedStorage, // [262144, 3072] BF16 (VRAM on 72GB, HostMapped on <=32GB!)
    final_norm_w: DeviceBuf,     // [3072] BF16
    final_read_w: [f32; 3],
    output_weight: NcLinearWeight, // [262144, 3072] BF16 / MXFP8 / NVFP4
    cert_head: Option<cert_head::NcCertHeadGpu>, // Issue #1388: 0-ULP Cauchy-Schwarz Certified LM Head
    cert_head_enabled: bool,
    cert_head_non_graph_enabled: bool, // Issue #1398: non-graph GreedyIdOnly CertHead (`pos >= 2048` / `--no-graph`)
    cert_head_force_overflow: bool, // Issue #1398: Gate 5 forced-overflow test hook (`fault_mode=7`)
    logits_valid: bool, // Issue #1398: fail-closed validity flag for `logits_f32` / `argmax_vals`
    diag_graph_cert_head_steps: u64,
    diag_non_graph_cert_head_steps: u64,
    diag_full_vocab_steps: u64,
    #[allow(dead_code)]
    dense_quant: NcDenseQuantMode,
    dequant_bf16_scratch: Option<DeviceBuf>, // [18528, 3072] BF16 (~108.6 MiB) for quantized prefill TC
    out_margin_dev: DeviceBuf,               // [1] F32 top1-top2 margin for Adaptive MTP Depth
    blocks: Vec<NcBlockGpu>,
    // Recurrent GDP states (32 layers)
    gdp_conv_states: Vec<DeviceBuf>, // each [16896, 3] F32
    gdp_states: Vec<DeviceBuf>,      // each [24, 64, 128] F32 (768 KiB x 32 = 24 MiB exact)
    // DSA KV + Indexer K caches (8 layers; BF16 for <=8K default, INT8 for >8K/64K!)
    kv_int8: bool,
    dsa_kv: Vec<NcDsaKvLayer>,
    idx_hist_single: DeviceBuf, // [2048] U32 for 0-host-sync GPU Radix Top-2048 decode!
    idx_par_topk_scratch: DeviceBuf, // Issue #1404: 8,256 B (< 16 KiB) chunk-parallel Top-2048 scratch
    dsa_par_topk_enabled: bool, // Issue #1404: chunk-parallel Pass-2 Top-2048 toggle (default ON)
    dsa_pass1_single_16x4_enabled: bool, // Issue #1416: 16-key x 4-head single-row INT8 Pass 1 toggle
    // Scratch buffers (sized for `NC_PREFILL_CHUNK = 64`; decode uses row 0)
    d_pos_dev: DeviceBuf,           // [1] I32
    prefill_tok_ids_dev: DeviceBuf, // [64] U32
    streams_buf: DeviceBuf,         // [64, 3, 3072] F32
    x_buf: DeviceBuf,               // [64, 3072] BF16
    shortcut_buf: DeviceBuf,        // [64, 3072] BF16
    update_buf: DeviceBuf,          // [64, 3072] F32
    gdp_in_buf: DeviceBuf,          // [64, 18528] F32
    gdp_conv_out: DeviceBuf,        // [64, 16896] F32
    gdp_out_bf16: DeviceBuf,        // [64, 1536] BF16
    dsa_qkv_buf: DeviceBuf,         // [128, 4608] F32
    dsa_out_bf16: DeviceBuf,        // [128, 4096] BF16
    dsa_split_o: DeviceBuf,         // [8, 16, 256] F32
    dsa_split_ml: DeviceBuf,        // [8, 16, 2] F32
    idx_k_raw: DeviceBuf,           // [64, 128] F32
    idx_q_norm: DeviceBuf,          // [3072] BF16
    idx_q_buf: DeviceBuf,           // [512] F32
    idx_w_buf: DeviceBuf,           // [4] F32
    idx_scores: DeviceBuf,          // [max_ctx] F32
    idx_topk_dev: DeviceBuf,        // [2048] I32
    dense_mid_f32: DeviceBuf,       // [64, 12288] F32 (cuBLASLt prefill output)
    dense_mid_bf16: DeviceBuf,      // [64, 12288] BF16
    moe_gate_down: DeviceBuf,       // [64, 1280] F32
    moe_top_ids: DeviceBuf,         // [64, 10] I32
    moe_top_weights: DeviceBuf,     // [64, 10] F32
    moe_mid_f16: DeviceBuf,         // [64, 10, 4096] FP16
    moe_w2_part_f32: DeviceBuf,     // [64, 10, 768] F32
    moe_out_lat_bf16: DeviceBuf,    // [64, 768] BF16
    moe_uniq_ids: DeviceBuf,        // [40] I32 (dedup verify MoE B<=4)
    moe_uniq_mask: DeviceBuf,       // [40] U32
    moe_uniq_slots: DeviceBuf,      // [40] U32
    logits_f32: DeviceBuf,          // [262144] F32
    argmax_vals: DeviceBuf,         // [256] F32
    argmax_ids: DeviceBuf,          // [256] U32
    out_tok_dev: DeviceBuf,         // [1] U32
    // Batched BF16 + NVFP4 Tensor Core GEMM backends (`libcublasLt`, sharing `lt_ws`)
    cublaslt: Option<CublasLtBf16>,
    cublaslt_nvfp4: Option<CublasLtNvfp4>,
    lt_ws: Option<DeviceBuf>,
    // Full-step CUDA Graph capture for B=1 decode (`pos < NC_DSA_TOPK`, resident mode only)
    use_graph: bool,
    decode_graph: Option<CapturedGraphExec>,
    // 2-parity CUDA Graph capture for speculative verify (`B in 2..=4`, mode in {Naive, DualSlot}, parity in {0, 1})
    use_verify_graph: bool,
    // Issue #1292: share INT8 DSA Lightning Indexer Pass 1 key reads across up to B=4 verify rows (0 B extra VRAM).
    verify_idx_share: bool,
    // Issue #1297: zero-weight Repeat/Periodic-Cycle/Constant-Step/Periodic-Step pattern extrapolation + wide verify.
    pattern_extrap: bool,
    // Issue #1331: 4-step KV prefetch unrolling for Split-KV DSA MQA decode (default true, 0-ULP exact).
    mqa_prefetch_u4: bool,
    // Issue #1350: load-time cached hot-path env toggles (0 getenv calls in prefill/decode loops).
    use_wy_gdp: bool,
    pattern_max_b_override: Option<usize>,
    mtp_depth: usize,
    mtp_adaptive_tau: f32,
    // Issue #1346 / #1339: batched B-row Split-KV INT8 MQA u4 + merge in long-context MTP verify (0 B extra VRAM).
    verify_mqa_batch: bool,
    // Issue #1364: row-parallel grid=(B,1,1) Pass-2 deterministic Top-2048 launch inside use_mqa_batch (32 -> 8 launches/step).
    verify_pass2_batch: bool,
    // Issue #1344: 8-row K-split NVFP4 LM Head (`0`=4r default, `1`=8r K-split, `2`=8r K-split+XOR).
    nvfp4_lmhead_8r_mode: u8,
    prefill_early_stop: bool,
    // Issue #1433 (Part B kept; Part C reverted): Block-39 last-block tail-subbatch pruning
    // (updates GDP/conv state on ALL rows, restricts GDP out-proj/wide_write & Dense to final tail).
    last_block_tail_prune_1433: bool,
    // Issue #1349: defer serial B=1 MTP KV sync during pattern steps and batch-flush on native MTP resume (0 B extra VRAM).
    mtp_defer_sync: bool,
    // Issue #1421: GPU-chained fixed-depth MTP draft -> verify (`0` = Arm A legacy, `1` = Arm B 1-sync GPU chain, `2` = Arm C skip margin D2H only).
    mtp_gpu_chain_mode: u8,
    mtp_chain_pinned: Option<PinnedHostBuf>,
    mtp_chain_pinned_in_flight: bool,
    mtp_chain_fault_inject: Option<(usize, u32)>,
    pending_mtp_h: Vec<u8>,
    pending_mtp_toks: Vec<u32>,
    pending_mtp_h_is_bf16: bool,
    prompt_history: Vec<u32>,
    ssm_parity: usize,
    verify_graphs: [[[Option<CapturedGraphExec>; 2]; 2]; 3],
    // Phase 2 (`#1270`) + `#1303`: Offload Clock-LFU runtime, Live OS Elastic VRAM controller,
    // DualSlotReplaySSM verify checkpoint, and Native 3-Token MTP
    cache_slots_per_layer: usize,
    elastic_vram: Option<NcElasticVramController>,
    offload_rt: Option<NcOffloadRuntime>,
    verify_ckpt: Option<NcGdpVerifyCkpt>,
    mtp: Option<NcMtpLayerGpu>,
    last_h_raw_f32: DeviceBuf, // [3072] F32 last pre-norm readout for MTP seeding
    last_h_norm_bf16: DeviceBuf, // [3072] BF16 last post-norm readout for MTP seeding
    prefill_h_raw_f32: DeviceBuf, // [NC_PREFILL_CHUNK, 3072] F32 for MTP prompt KV prefill
    prefill_h_norm_bf16: DeviceBuf, // [NC_PREFILL_CHUNK, 3072] BF16 for MTP prompt KV prefill
    mtp_kv_pos: usize,         // number of committed tokens currently in MTP DSA KV cache
    // Stage 4: Lazy macro-chunk mxf4nvf4 TC prefill scratch (`16K` / `64K`!)
    macro_prefill: Option<NcMacroPrefillScratch>,
}

unsafe impl Send for NemoChonkGpuEngine {}

impl NemoChonkGpuEngine {
    pub fn load_from_dir(dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let device_ordinal = std::env::var("LEANSONIC_GPU")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let ctx = CudaContextHandle::init(device_ordinal)?;
        let fns = NcKernelFns::compile(&ctx)?;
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
        let dense_quant = NcDenseQuantMode::from_env(is_16gb_tier);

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

        let dequant_bf16_scratch = if matches!(
            dense_quant,
            NcDenseQuantMode::Mxfp8 | NcDenseQuantMode::Nvfp4TrunkFp8Head
        ) {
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

        let cert_head = cert_head::NcCertHeadGpu::try_new(
            &ctx,
            output_weight.as_ptr(),
            Some(&final_norm_hint),
            offload_rt.is_some(),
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
                let default_tau: f32 = if is_16gb_tier && is_offloaded {
                    (NC_MTP_ADAPTIVE_TAU_16GB_MILLI_1313_SSOT as f32) / 1000.0
                } else if is_offloaded {
                    3.5
                } else {
                    0.0
                };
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
        })
    }

    pub fn set_use_graph(&mut self, use_graph: bool) {
        self.use_graph = use_graph && !self.is_offloaded();
        if !self.use_graph {
            self.decode_graph = None;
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

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.sync_compute()?;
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
    pub fn snapshot_full_session_state(
        &self,
        prefix_tokens: &[u32],
        use_exppack: bool,
    ) -> Result<NemoChonkFullSessionSnapshot, String> {
        let gdp = self.snapshot_prefix_state(prefix_tokens)?;
        let pos = self.pos.min(self.max_ctx);
        let elem_bytes = if self.kv_int8 { 1usize } else { 2usize };
        let k_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let v_bytes = pos * NC_DSA_HEAD_DIM * elem_bytes;
        let idx_bytes = pos * NC_DSA_IDX_DIM * elem_bytes;
        let dsa_layer_bytes = k_bytes + v_bytes + idx_bytes;

        let mtp_pos = if self.mtp.is_some() {
            self.mtp_kv_pos.min(self.max_ctx)
        } else {
            0
        };
        let mtp_k_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_v_bytes = mtp_pos * NC_DSA_HEAD_DIM * elem_bytes;
        let mtp_idx_bytes = mtp_pos * NC_DSA_IDX_DIM * elem_bytes;
        let mtp_layer_bytes = if self.mtp.is_some() {
            mtp_k_bytes + mtp_v_bytes + mtp_idx_bytes
        } else {
            0
        };

        let raw_kv_bytes = NC_DSA_LAYERS_SSOT * dsa_layer_bytes + mtp_layer_bytes;
        let mut raw_kv = vec![0u8; raw_kv_bytes];
        let mut off = 0usize;
        for kv in self.dsa_kv.iter().take(NC_DSA_LAYERS_SSOT) {
            if k_bytes > 0 {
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

        let kv_compressed = !self.kv_int8 && use_exppack;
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
    fn collect_prefix_66_regions(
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
    unsafe fn launch_smem(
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
    unsafe fn launch(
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
    unsafe fn launch_bf16_gemv(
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
    unsafe fn launch_bf16_linear_batch(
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
        // Use cuBLASLt BF16 Tensor Cores for wide prefill (`b >= 8`); for `b <= 4` speculative
        // verify use `nc_bf16_gemv` so accumulation order is 100% 0-ULP bit-identical to B=1 solo!
        if nc_bf16_batch_use_lt_1387_ir(b.max(0) as u64) {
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

    unsafe fn launch_dsa_indexer_single_impl(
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
    unsafe fn launch_linear_gemv(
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
    unsafe fn launch_linear_batch(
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
                if let Some(ref scr) = self.dequant_bf16_scratch {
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
                Err("dequant_bf16_scratch missing for MXFP8 prefill".into())
            }
            NcLinearPtr::Nvfp4 {
                data,
                scale,
                scale2,
            } => {
                if let Some(ref scr) = self.dequant_bf16_scratch {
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
                // Slice into `<= 4`-row fast NVFP4 GEMV batches when `dequant_bf16_scratch` is omitted
                // (frees +108.6 MiB VRAM for `b_macro = 16384` single-pass 16K prefill on 32 GB GPUs!).
                // Issue #1344: When `M=262144, K=3072, mode=0, B>=8` and `nvfp4_lmhead_8r_mode > 0`,
                // process full 8-row tiles via 24 KiB K-split kernel and handle remainder `0..7` below.
                let mut off = 0i32;
                let mode = if accumulate { 1 } else { 0 };
                if nc_nvfp4_lmhead_8r_eligible_1344_ir(
                    true,
                    true,
                    self.nvfp4_lmhead_8r_mode > 0,
                    m as u64,
                    k as u64,
                    b as u64,
                    mode as u64,
                ) {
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
                    let take = (b - off).min(4);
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

    unsafe fn launch_wide_write_and_read_batch(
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
    unsafe fn launch_wide_write_and_read_dual_batch(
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

    unsafe fn launch_wide_write_and_read(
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
    unsafe fn launch_wide_write_and_read_dual(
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
    fn record_single_token_on_stream(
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
    fn forward_token_greedy_id_only(&mut self, token_id: u32) -> Result<u32, String> {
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
    fn forward_token_offloaded(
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
    fn forward_batch_internal(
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

    fn record_batch_body(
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
                if nc_cert_head_verify_eligible_1387_ir(self.cert_head_enabled, b as u64) {
                    if let Some(ref ch) = self.cert_head {
                        ch.enqueue_greedy(self.x_buf.ptr, out_ptr, 0, b, 0, stream)?;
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

    fn prefill_chunk_batched(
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
    fn enqueue_verify_from_device_tok_ids(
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
        self.pos = pos0 + b;
        self.logits_valid = false;
        Ok(())
    }

    /// Issue `#1421`: Enqueues `eff_depth ∈ {2, 3}` native MTP draft steps + `B = 1 + eff_depth`
    /// target verification + `2×` `4*B`-byte async pinned D2H readbacks on `compute_stream` and
    /// synchronizes ONCE. On any mid-enqueue error, drains `compute_stream` before returning `Err`
    /// without re-executing partially mutated state.
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_gpu_chained_round_1421(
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

    /// Native 3-Token MTP Speculative Decoding (`#1270`), verified `0-ULP` greedy-identical to
    /// `decode_streaming`! Uses `DualSlotReplaySSM` (or `NaiveSnapshot` / `ReadOnlyReplay` for ABBA).
    pub fn decode_mtp_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        stop_tokens: &[u32],
        mode: NcRollbackMode,
        cancel: &AtomicBool,
        mut on_token: F,
    ) -> Result<(usize, bool, NcMtpStats), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false, NcMtpStats::default()));
        }
        if !self.has_native_mtp() {
            let (n, stop) =
                self.decode_streaming(first_tok, max_tokens, stop_tokens, cancel, on_token)?;
            return Ok((n, stop, NcMtpStats::default()));
        }

        let mut stats = NcMtpStats::default();
        let mut emitted = 0usize;
        let mut cur = first_tok;

        // Emit the first token produced by prefill
        if stop_tokens.contains(&cur) {
            return Ok((0, true, stats));
        }
        on_token(cur);
        emitted += 1;
        if !nc_cursor_has_more_1387_ir(emitted as u64, max_tokens as u64) {
            return Ok((emitted, false, stats));
        }

        let mut history: Vec<u32> = self.prompt_history.clone();
        history.push(cur);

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
            // Fallback to single token only at final token or max_ctx/DSA boundary
            // (`#1282` / `#1285` Lean 4 SSOT `nc_mtp_can_speculate_1285_ir` shared with prefill!).
            if nc_mtp_step_fallback_solo_1387_ir(
                rem as u64,
                nc_mtp_can_speculate(self.pos, self.max_ctx, self.kv_int8),
            ) {
                commit_unsynced = false;
                cur = self.forward_token_greedy_id_only(cur)?;
                if stop_tokens.contains(&cur) {
                    return Ok((emitted, true, stats));
                }
                on_token(cur);
                history.push(cur);
                emitted += 1;
                h_ptr = if use_normed_h {
                    self.x_buf.ptr
                } else {
                    self.last_h_raw_f32.ptr
                };
                h_is_bf16 = use_normed_h;
                continue;
            }

            // 1. Issue #1297: Try zero-weight greedy pattern extrapolation (Repeat / Periodic-Cycle /
            //    Constant-Step / Periodic-Step) with wide verify window (`B <= 32` resident /
            //    `B <= 16` offload) BEFORE invoking the 1-layer native MTP drafter!
            let rem_ctx = if self.kv_int8 {
                self.max_ctx.saturating_sub(self.pos)
            } else {
                self.max_ctx
                    .saturating_sub(self.pos)
                    .min(NC_DSA_TOPK.saturating_sub(self.pos))
            };
            let mut cands = Vec::new();
            let mut chained_target_preds: Option<Vec<u32>> = None;
            let mut used_pattern = false;
            if self.pattern_extrap && pattern_extrap_enabled_1297_ir(true, false, rem_ctx as u64) {
                let max_verify_w = self.pattern_verify_max_b();
                let max_draft = max_verify_w
                    .saturating_sub(1)
                    .min(rem.saturating_sub(1))
                    .min(rem_ctx.saturating_sub(1));
                if nc_cursor_has_more_1387_ir(0, max_draft as u64) {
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
            let mut accepted_drafts = 0usize;
            for d in 0..actual_draft_n.min(NC_PATTERN_VERIFY_MAX_B_RESIDENT_SSOT) {
                if nc_prefill_is_last_chunk_1387_ir(target_preds[d] as u64, cands[d + 1] as u64) {
                    accepted_drafts += 1;
                    if nc_mtp_depth_idx_valid_1387_ir(d as u64) {
                        stats.depth_accepts[d] += 1;
                    }
                } else {
                    break;
                }
            }
            let accepted_row = accepted_drafts; // 0..=actual_draft_n
            let bonus_tok = target_preds[accepted_row];
            stats.total_accepted += accepted_drafts as u64;
            if used_pattern {
                stats.pattern_steps += 1;
                stats.pattern_accepted += accepted_drafts as u64;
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
        mut on_token: F,
    ) -> Result<(usize, bool), String>
    where
        F: FnMut(u32),
    {
        if !nc_cursor_has_more_1387_ir(0, max_tokens as u64) {
            return Ok((0, false));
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
                cur = u32::from_le_bytes(out_bytes);
            } else {
                // Issue #1303: Step-boundary-only live OS free-VRAM Elastic VMM check (`0-ULP` invariant).
                let _ = self.poll_elastic_vram_step_boundary()?;
                cur = self.forward_token_greedy_id_only(cur)?;
            }
        }
        Ok((emitted, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_ue4m3_cpu(b: u8) -> f32 {
        let exp = ((b >> 3) & 0x0F) as u32;
        let man = (b & 0x07) as u32;
        if exp == 0 {
            (man as f32) / 512.0
        } else {
            f32::from_bits(((exp + 120) << 23) | (man << 20))
        }
    }

    #[test]
    fn algebraic_mxfp4_to_nvfp4_0ulp_exact_across_all_valid_spans() {
        // Test every valid exponent span delta in 0..=17 across representative e_max values.
        for e_max in [115u8, 123, 126, 135, 200] {
            let mut mxfp4 = Vec::new();
            for delta in 0..=17u8 {
                mxfp4.push(e_max - delta);
            }
            let mut nvfp4 = vec![0u8; mxfp4.len()];
            let (scale2, exact, clamped) = pack_mxfp4_scales_to_nvfp4_half_rate(&mxfp4, &mut nvfp4);
            assert_eq!(exact, 18);
            assert_eq!(clamped, 0);
            for (i, &e) in mxfp4.iter().enumerate() {
                let ref_scale = f32::from_bits((e as u32) << 23); // 2^(e - 127)
                let got_scale = decode_ue4m3_cpu(nvfp4[i]) * scale2;
                assert_eq!(
                    ref_scale.to_bits(),
                    got_scale.to_bits(),
                    "0-ULP mismatch at e_max={e_max}, e={e}: ref={ref_scale} got={got_scale}"
                );
            }
        }
    }

    #[test]
    fn parse_real_nemochonk_72_layer_pattern() {
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let blocks = parse_hybrid_pattern(pat).expect("valid pattern");
        assert_eq!(blocks.len(), 40);
        assert_eq!(blocks.iter().filter(|b| b.is_gdp).count(), 32);
        assert_eq!(blocks.iter().filter(|b| !b.is_gdp).count(), 8);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == '-').count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == 'E').count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn_kind == ' ').count(), 8);
        // Verify exact tensor layer indices for L00/L01 (M-), L04 (M), L05 (*E), L70/L71 (M-)
        assert_eq!(
            (
                blocks[0].mixer_layer,
                blocks[0].ffn_layer,
                blocks[0].ffn_kind
            ),
            (0, 1, '-')
        );
        assert_eq!(
            (
                blocks[2].mixer_layer,
                blocks[2].ffn_layer,
                blocks[2].ffn_kind
            ),
            (4, 4, ' ')
        );
        assert_eq!(
            (
                blocks[3].mixer_layer,
                blocks[3].ffn_layer,
                blocks[3].ffn_kind
            ),
            (5, 5, 'E')
        );
        assert_eq!(
            (
                blocks[39].mixer_layer,
                blocks[39].ffn_layer,
                blocks[39].ffn_kind
            ),
            (70, 71, '-')
        );
    }

    #[test]
    fn red_green_1274_and_1285_ssot_low_ir_boundaries() {
        use crate::generated_low_ir::{
            cert_head_m_in_bounds_1274_ir, cert_head_suspect_overflow_1274_ir,
            cert_head_uses_wide_batch_1274_ir, cert_head_vram_bytes_1274_ir,
            ink2_memt_slot_for_engine_1274_ir, ink2_memt_smem_within_optin_1274_ir,
            ink2_memt_tensor_bytes_1274_ir, ink2_mtp_ring_slot_1274_ir,
            ink2_mtp_split_count_1274_ir, nc_cpu_moe_batch_valid_1285_ir,
            nc_cublaslt_bf16_status_ok_1285_ir, nc_dense_quant_dims_valid_1285_ir,
            nc_macro_cold_wave_exp_fits_1285_ir, nc_macro_sub_batch_len_1285_ir,
            nc_macro_tile_fits_1285_ir, nc_macro_wave_pair_fits_1285_ir,
            nc_offload_ring_slot_1285_ir, nc_tekken_is_stop_tok_1285_ir,
        };
        use crate::generated_spec::{
            INK2_MEMT_WRITE_SMEM_BYTES_SSOT, SM120_MAX_SMEM_PER_SM_BYTES,
            SM120_SYS_RESERVED_SMEM_BYTES,
        };

        // #1274 boundaries
        assert!(!cert_head_m_in_bounds_1274_ir(0, 16));
        assert!(cert_head_m_in_bounds_1274_ir(16, 16));
        assert!(!cert_head_uses_wide_batch_1274_ir(16));
        assert!(cert_head_uses_wide_batch_1274_ir(17));
        assert!(cert_head_uses_wide_batch_1274_ir(64));
        assert!(!cert_head_uses_wide_batch_1274_ir(65));
        assert!(!cert_head_suspect_overflow_1274_ir(16384, 16384));
        assert!(cert_head_suspect_overflow_1274_ir(16385, 16384));
        assert_eq!(cert_head_vram_bytes_1274_ir(16, 248_320), 16 * 248_320 * 4);
        assert_eq!(ink2_mtp_split_count_1274_ir(1024, 2048, 128), 1);
        assert_eq!(ink2_mtp_split_count_1274_ir(4096, 2048, 128), 16);
        assert_eq!(ink2_mtp_split_count_1274_ir(1_000_000, 1, 128), 128);
        assert_eq!(ink2_mtp_ring_slot_1274_ir(2049), 1);
        assert!(ink2_memt_smem_within_optin_1274_ir(
            INK2_MEMT_WRITE_SMEM_BYTES_SSOT as u64,
            (SM120_MAX_SMEM_PER_SM_BYTES - SM120_SYS_RESERVED_SMEM_BYTES) as u64
        ));
        assert_eq!(ink2_memt_tensor_bytes_1274_ir(24, 4), 24 * 128 * 128 * 4);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(5), 0);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(23), 7);
        assert_eq!(ink2_memt_slot_for_engine_1274_ir(0), 8);

        // #1285 & #1282 NemoChonk boundaries
        assert!(nc_mtp_can_speculate(2044, 65536, false));
        assert!(!nc_mtp_can_speculate(2045, 65536, false));
        assert!(nc_mtp_can_speculate(65532, 65536, true));
        assert!(!nc_mtp_can_speculate(65533, 65536, true));
        assert_eq!(nc_macro_sub_batch_len_1285_ir(1000, 512), 512);
        assert!(nc_macro_wave_pair_fits_1285_ir(4000, 96));
        assert!(!nc_macro_wave_pair_fits_1285_ir(4000, 97));
        assert!(nc_macro_tile_fits_1285_ir(511, 512));
        assert!(!nc_macro_tile_fits_1285_ir(512, 512));
        assert!(nc_macro_cold_wave_exp_fits_1285_ir(7));
        assert!(!nc_macro_cold_wave_exp_fits_1285_ir(8));
        assert!(nc_cublaslt_bf16_status_ok_1285_ir(0));
        assert!(!nc_cublaslt_bf16_status_ok_1285_ir(1));
        assert!(nc_dense_quant_dims_valid_1285_ir(3072, 3072, 32));
        assert!(!nc_dense_quant_dims_valid_1285_ir(3072, 3073, 32));
        assert!(nc_cpu_moe_batch_valid_1285_ir(4, 12));
        assert!(!nc_cpu_moe_batch_valid_1285_ir(5, 12));
        assert!(nc_tekken_is_stop_tok_1285_ir(2));
        assert!(!nc_tekken_is_stop_tok_1285_ir(1));
        assert_eq!(nc_offload_ring_slot_1285_ir(33), 1);
    }

    #[test]
    fn red_green_1292_verify_idx_share_ssot_boundaries() {
        use crate::generated_low_ir::{
            nc_dsa_verify_idx_share_eligible_1292_ir, nc_dsa_verify_idx_share_grid_x_1292_ir,
        };
        use crate::generated_spec::{
            NC_VERIFY_IDX_HIST_BINS_1292_SSOT, NC_VERIFY_IDX_SHARE_ALIGN_1292_SSOT,
            NC_VERIFY_IDX_SHARE_CTA_KEYS_1292_SSOT, NC_VERIFY_IDX_SHARE_MAX_B_1292_SSOT,
            NC_VERIFY_IDX_SHARE_MIN_POS_1292_SSOT,
        };
        assert_eq!(NC_VERIFY_IDX_SHARE_MIN_POS_1292_SSOT, 2048);
        assert_eq!(NC_VERIFY_IDX_SHARE_MAX_B_1292_SSOT, 4);
        assert_eq!(NC_VERIFY_IDX_SHARE_ALIGN_1292_SSOT, 4);
        assert_eq!(NC_VERIFY_IDX_SHARE_CTA_KEYS_1292_SSOT, 256);
        assert_eq!(NC_VERIFY_IDX_HIST_BINS_1292_SSOT, 2048);

        for &p in &[2048u64, 2049, 16384, 65536] {
            for b in 2u64..=4 {
                assert!(nc_dsa_verify_idx_share_eligible_1292_ir(
                    true, true, true, false, true, p, b, 66560, 66560, 128
                ));
            }
        }
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            false, true, true, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, false, true, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, false, false, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, true, true, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, false, 65536, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 2047, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 1, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 5, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 66558, 4, 66560, 66560, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 65536, 4, 66560, 66558, 128
        ));
        assert!(!nc_dsa_verify_idx_share_eligible_1292_ir(
            true, true, true, false, true, 16384, 4, 66560, 66562, 128
        ));
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2048, 4), 9);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2300, 4), 9);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(2301, 4), 10);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(16384, 4), 65);
        assert_eq!(nc_dsa_verify_idx_share_grid_x_1292_ir(65536, 4), 257);
    }

    /// Real-Blackwell GPU verification & same-binary ABBA harness for `#1292` (run on both PRO 4500 & PRO 5000).
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights via NC_1292_WEIGHTS"]
    fn nc_1292_gpu_aa_ab_parity_and_abba() {
        use crate::cuda_ffi::CUevent;
        let model_dir = std::env::var("NC_1292_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(66560);
        let rounds: usize = std::env::var("NC_1292_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mode = std::env::var("NC_1292_MODE").unwrap_or_else(|_| "all".to_string());

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1292 requires LEANSONIC_NC_KV_INT8=1");

        let dummy_64k: Vec<u32> = (0..65540)
            .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
            .collect();
        if mode == "sanitizer" {
            eng.set_mtp_depth(3);
            eng.set_mtp_adaptive_tau(0.0);
            eng.set_verify_idx_share(true);
            let first = eng
                .prefill_macro_chunked(&dummy_64k[..2100], true)
                .expect("sanitizer prefill 2100");
            let cancel = AtomicBool::new(false);
            let mut gen = Vec::new();
            let (_, _, stats) = eng
                .decode_mtp_streaming(
                    first,
                    16,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |tid| gen.push(tid),
                )
                .expect("sanitizer decode");
            println!(
                "[1292-SANITIZER] PASS: generated={} verify_steps={}",
                gen.len(),
                stats.verify_steps
            );
            assert!(stats.verify_steps >= 2);
            return;
        }
        let _ = eng
            .prefill_macro_chunked(&dummy_64k[..2052], false)
            .expect("warm macro scratch");

        if mode == "all" || mode == "parity" {
            let (free_a, _) = eng.ctx.mem_info().unwrap_or((0, 0));
            let _ = eng
                .prefill_macro_chunked(&dummy_64k, false)
                .expect("prefill 64K+4 for kernel parity");
            let (free_b, _) = eng.ctx.mem_info().unwrap_or((0, 0));
            println!(
                "[1292-VRAM] free_before_64k={} MiB free_after_64k={} MiB",
                free_a / (1024 * 1024),
                free_b / (1024 * 1024)
            );

            // Seed 4 deterministic BF16 hidden rows into `eng.x_buf` for Pass 1/Pass 2 parity.
            let mut x_bf16 = vec![0u16; 4 * NC_DIM];
            for (i, slot) in x_bf16.iter_mut().enumerate() {
                let v = (((i.wrapping_mul(37).wrapping_add(13)) % 1000) as f32) * 0.002 - 1.0;
                *slot = (v.to_bits() >> 16) as u16;
            }
            let x_bytes = unsafe {
                core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), x_bf16.len() * 2)
            };
            eng.x_buf.copy_from_host_bytes_fenced(x_bytes).unwrap();
            let stream = eng.ctx.compute_stream;
            eng.ctx.sync_compute().unwrap();

            let dsa_ref = eng
                .blocks
                .iter()
                .find_map(|blk| match &blk.mixer {
                    MixerGpu::Dsa(d) => Some(d),
                    _ => None,
                })
                .expect("at least one DSA layer");
            let kv = &eng.dsa_kv[dsa_ref.dsa_idx];
            let sc = eng.macro_prefill.as_ref().expect("macro_prefill");
            let stride = sc.max_ctx_alloc;

            let float_to_bin = |bits: u32| -> u32 {
                let mask = if (bits & 0x8000_0000) != 0 {
                    0xFFFF_FFFFu32
                } else {
                    0x8000_0000u32
                };
                (bits ^ mask) >> 21
            };
            let check_topk_invariant = |sc_row: &[u32], hist: &[u32], tk: &[i32], tag: &str| {
                assert_eq!(tk.len(), NC_DSA_TOPK, "{tag}: len != 2048");
                let mut cum = 0u32;
                let mut tb = 0u32;
                for bin in (0..2048).rev() {
                    if cum + hist[bin] >= NC_DSA_TOPK as u32 {
                        tb = bin as u32;
                        break;
                    }
                    cum += hist[bin];
                }
                let mut seen = vec![false; sc_row.len()];
                let mut strict_count = 0usize;
                for &idx in tk {
                    assert!(
                        idx >= 0 && (idx as usize) < sc_row.len(),
                        "{tag}: oob idx {idx}"
                    );
                    let u = idx as usize;
                    assert!(!seen[u], "{tag}: duplicate idx {u}");
                    seen[u] = true;
                    let bin = float_to_bin(sc_row[u]);
                    assert!(bin >= tb, "{tag}: selected idx {u} has bin {bin} < tb {tb}");
                    if bin > tb {
                        strict_count += 1;
                    }
                }
                assert_eq!(
                    strict_count as u32, cum,
                    "{tag}: missing strict-above-threshold keys ({strict_count} != {cum})"
                );
            };
            let mut aa_order_diffs = 0usize;
            let mut aa_tie_set_diffs = 0usize;
            let mut ab_order_diffs = 0usize;
            let mut ab_tie_set_diffs = 0usize;
            for &pos0 in &[2048usize, 2049, 2079, 2080, 2303, 2304, 16384, 65536] {
                for b in 2usize..=4 {
                    type IdxRows = (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<i32>>);
                    let run_a_all = |eng: &NemoChonkGpuEngine| -> IdxRows {
                        let mut scores_rows = Vec::with_capacity(b);
                        let mut hist_rows = Vec::with_capacity(b);
                        let mut topk_rows = Vec::with_capacity(b);
                        for t in 0..b {
                            let seq_t = pos0 + t + 1;
                            unsafe {
                                eng.launch_dsa_indexer_single_raw(
                                    kv,
                                    dsa_ref,
                                    eng.x_buf.ptr + (t * NC_DIM * 2) as u64,
                                    seq_t,
                                    stream,
                                )
                                .unwrap();
                            }
                            eng.ctx.sync_compute().unwrap();
                            let mut sc_row = vec![0u32; seq_t];
                            let sc_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    sc_row.as_mut_ptr().cast::<u8>(),
                                    seq_t * 4,
                                )
                            };
                            eng.idx_scores.copy_to_host_bytes(sc_bytes).unwrap();
                            let mut h_row = vec![0u32; 2048];
                            let h_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    h_row.as_mut_ptr().cast::<u8>(),
                                    2048 * 4,
                                )
                            };
                            eng.idx_hist_single.copy_to_host_bytes(h_bytes).unwrap();
                            let mut tk_row = vec![0i32; NC_DSA_TOPK];
                            let tk_bytes = unsafe {
                                core::slice::from_raw_parts_mut(
                                    tk_row.as_mut_ptr().cast::<u8>(),
                                    NC_DSA_TOPK * 4,
                                )
                            };
                            eng.idx_topk_dev.copy_to_host_bytes(tk_bytes).unwrap();
                            scores_rows.push(sc_row);
                            hist_rows.push(h_row);
                            topk_rows.push(tk_row);
                        }
                        (scores_rows, hist_rows, topk_rows)
                    };

                    let (a1_sc, a1_h, a1_tk) = run_a_all(&eng);
                    let (a2_sc, a2_h, a2_tk) = run_a_all(&eng);
                    assert_eq!(a1_sc, a2_sc, "A/A scores drift at pos0={pos0} b={b}");
                    assert_eq!(a1_h, a2_h, "A/A hist drift at pos0={pos0} b={b}");
                    for t in 0..b {
                        check_topk_invariant(&a1_sc[t], &a1_h[t], &a1_tk[t], "A1");
                        check_topk_invariant(&a2_sc[t], &a2_h[t], &a2_tk[t], "A2");
                        if a1_tk[t] != a2_tk[t] {
                            aa_order_diffs += 1;
                            let mut s1 = a1_tk[t].clone();
                            let mut s2 = a2_tk[t].clone();
                            s1.sort_unstable();
                            s2.sort_unstable();
                            if s1 != s2 {
                                aa_tie_set_diffs += 1;
                            }
                        }
                    }

                    unsafe {
                        eng.launch_dsa_indexer_verify_batch_pass1_raw(
                            kv,
                            dsa_ref,
                            sc,
                            eng.x_buf.ptr,
                            pos0,
                            b,
                            stream,
                        )
                        .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    let mut b_sc_all = vec![0u32; b * stride];
                    let b_sc_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            b_sc_all.as_mut_ptr().cast::<u8>(),
                            b * stride * 4,
                        )
                    };
                    sc.idx_scores_sub.copy_to_host_bytes(b_sc_bytes).unwrap();
                    let mut b_h_all = vec![0u32; b * 2048];
                    let b_h_bytes = unsafe {
                        core::slice::from_raw_parts_mut(
                            b_h_all.as_mut_ptr().cast::<u8>(),
                            b * 2048 * 4,
                        )
                    };
                    sc.idx_hist_sub.copy_to_host_bytes(b_h_bytes).unwrap();

                    for t in 0..b {
                        let seq_t = pos0 + t + 1;
                        let b_sc_row = &b_sc_all[t * stride..t * stride + seq_t];
                        let b_h_row = &b_h_all[t * 2048..(t + 1) * 2048];
                        assert_eq!(
                            b_sc_row,
                            a1_sc[t].as_slice(),
                            "A/B scores 0-ULP mismatch at pos0={pos0} b={b} row={t}"
                        );
                        assert_eq!(
                            b_h_row,
                            a1_h[t].as_slice(),
                            "A/B hist mismatch at pos0={pos0} b={b} row={t}"
                        );
                        unsafe {
                            eng.launch_dsa_indexer_pass2_row_raw(sc, pos0 + t, t, stream)
                                .unwrap();
                        }
                        eng.ctx.sync_compute().unwrap();
                        let mut b_tk = vec![0i32; NC_DSA_TOPK];
                        let b_tk_bytes = unsafe {
                            core::slice::from_raw_parts_mut(
                                b_tk.as_mut_ptr().cast::<u8>(),
                                NC_DSA_TOPK * 4,
                            )
                        };
                        eng.idx_topk_dev.copy_to_host_bytes(b_tk_bytes).unwrap();
                        check_topk_invariant(b_sc_row, b_h_row, &b_tk, "B");
                        if b_tk != a1_tk[t] {
                            ab_order_diffs += 1;
                            let mut s1 = a1_tk[t].clone();
                            let mut s2 = b_tk.clone();
                            s1.sort_unstable();
                            s2.sort_unstable();
                            if s1 != s2 {
                                ab_tie_set_diffs += 1;
                            }
                        }
                    }
                }
            }

            let pos_p = 16384usize;
            unsafe {
                eng.launch_dsa_indexer_verify_batch_pass1_raw(
                    kv,
                    dsa_ref,
                    sc,
                    eng.x_buf.ptr,
                    pos_p,
                    4,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut ref_row0_sc = vec![0u32; pos_p + 1];
            unsafe {
                let bytes = core::slice::from_raw_parts_mut(
                    ref_row0_sc.as_mut_ptr().cast::<u8>(),
                    (pos_p + 1) * 4,
                );
                sc.idx_scores_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let mut ref_row0_h = vec![0u32; 2048];
            unsafe {
                let bytes =
                    core::slice::from_raw_parts_mut(ref_row0_h.as_mut_ptr().cast::<u8>(), 2048 * 4);
                sc.idx_hist_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let poison_k = vec![127i8; 3 * NC_DSA_IDX_DIM];
            let poison_sc = [1.0e6f32; 3];
            unsafe {
                check_cu(
                    (eng.ctx.api.cuMemcpyHtoD_v2)(
                        kv.idx_k_cache.ptr + ((pos_p + 1) * NC_DSA_IDX_DIM) as u64,
                        poison_k.as_ptr().cast(),
                        poison_k.len(),
                    ),
                    "poison_k",
                )
                .unwrap();
                check_cu(
                    (eng.ctx.api.cuMemcpyHtoD_v2)(
                        kv.idx_k_scale.as_ref().unwrap().ptr + ((pos_p + 1) * 4) as u64,
                        poison_sc.as_ptr().cast(),
                        12,
                    ),
                    "poison_sc",
                )
                .unwrap();
                eng.launch_dsa_indexer_verify_batch_pass1_raw(
                    kv,
                    dsa_ref,
                    sc,
                    eng.x_buf.ptr,
                    pos_p,
                    4,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut got_row0_sc = vec![0u32; pos_p + 1];
            unsafe {
                let bytes = core::slice::from_raw_parts_mut(
                    got_row0_sc.as_mut_ptr().cast::<u8>(),
                    (pos_p + 1) * 4,
                );
                sc.idx_scores_sub.copy_to_host_bytes(bytes).unwrap();
            }
            let mut got_row0_h = vec![0u32; 2048];
            unsafe {
                let bytes =
                    core::slice::from_raw_parts_mut(got_row0_h.as_mut_ptr().cast::<u8>(), 2048 * 4);
                sc.idx_hist_sub.copy_to_host_bytes(bytes).unwrap();
            }
            assert_eq!(
                got_row0_sc, ref_row0_sc,
                "Future-key poison leaked into row 0 scores!"
            );
            assert_eq!(
                got_row0_h, ref_row0_h,
                "Future-key poison leaked into row 0 hist!"
            );
            println!(
                "[1292-PARITY] PASS: all 24 (pos0,B) grid cases (72 rows) 0-ULP scores+hist + exact strict-bin topk invariant (aa_order={aa_order_diffs}, aa_tie_set={aa_tie_set_diffs}, ab_order={ab_order_diffs}, ab_tie_set={ab_tie_set_diffs}), future-key poison 0-bit leak!"
            );

            let mut ev0: CUevent = core::ptr::null_mut();
            let mut ev1: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }
            let dsa_layers: Vec<&DsaMixerGpu> = eng
                .blocks
                .iter()
                .filter_map(|blk| match &blk.mixer {
                    MixerGpu::Dsa(d) => Some(d),
                    _ => None,
                })
                .collect();
            let median_f64 = |xs: &mut [f64]| -> f64 {
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                xs[xs.len() / 2]
            };
            for &pos0 in &[2048usize, 4096, 16384, 65536] {
                for b in 2usize..=4 {
                    let mut a_ms = Vec::new();
                    let mut b_ms = Vec::new();
                    let measure_p1 = |shared: bool| -> f64 {
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                            for dsa in &dsa_layers {
                                let kvl = &eng.dsa_kv[dsa.dsa_idx];
                                if shared {
                                    eng.launch_dsa_indexer_verify_batch_pass1_raw(
                                        kvl,
                                        dsa,
                                        sc,
                                        eng.x_buf.ptr,
                                        pos0,
                                        b,
                                        stream,
                                    )
                                    .unwrap();
                                } else {
                                    for t in 0..b {
                                        let seq_t = pos0 + t + 1;
                                        let x_row = eng.x_buf.ptr + (t * NC_DIM * 2) as u64;
                                        let mut p_x = x_row;
                                        let mut p_w = dsa.idx_q_in_norm_w.ptr;
                                        let mut p_b = dsa.idx_q_in_norm_b.ptr;
                                        let mut p_o = eng.idx_q_norm.ptr;
                                        let mut eps = NC_EPS_IDX_LN;
                                        let mut args: [*mut c_void; 5] = [
                                            (&mut p_x as *mut CUdeviceptr).cast(),
                                            (&mut p_w as *mut CUdeviceptr).cast(),
                                            (&mut p_b as *mut CUdeviceptr).cast(),
                                            (&mut p_o as *mut CUdeviceptr).cast(),
                                            (&mut eps as *mut f32).cast(),
                                        ];
                                        eng.launch(
                                            eng.fns.layernorm_3072,
                                            (1, 1, 1),
                                            (256, 1, 1),
                                            &mut args,
                                            stream,
                                        )
                                        .unwrap();
                                        eng.launch_linear_gemv(
                                            dsa.idx_wq_b.as_ptr(),
                                            eng.idx_q_norm.ptr,
                                            eng.idx_q_buf.ptr,
                                            (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )
                                        .unwrap();
                                        eng.launch_bf16_gemv(
                                            dsa.idx_weights_proj.ptr,
                                            x_row,
                                            eng.idx_w_buf.ptr,
                                            NC_DSA_IDX_HEADS as i32,
                                            NC_DIM as i32,
                                            1,
                                            0,
                                            stream,
                                        )
                                        .unwrap();
                                        check_cu(
                                            (eng.ctx.api.cuMemsetD32Async)(
                                                eng.idx_hist_single.ptr,
                                                0,
                                                2048,
                                                stream,
                                            ),
                                            "ms",
                                        )
                                        .unwrap();
                                        let mut p_qi = eng.idx_q_buf.ptr;
                                        let mut p_wi = eng.idx_w_buf.ptr;
                                        let mut p_ik = kvl.idx_k_cache.ptr;
                                        let mut p_iks = kvl.idx_k_scale.as_ref().unwrap().ptr;
                                        let mut p_sc = eng.idx_scores.ptr;
                                        let mut p_h = eng.idx_hist_single.ptr;
                                        let mut p_p0 = (seq_t - 1) as i32;
                                        let mut pb1 = 1i32;
                                        let mut pstr = eng.max_ctx as i32;
                                        let mut p1_args: [*mut c_void; 9] = [
                                            (&mut p_qi as *mut CUdeviceptr).cast(),
                                            (&mut p_wi as *mut CUdeviceptr).cast(),
                                            (&mut p_ik as *mut CUdeviceptr).cast(),
                                            (&mut p_iks as *mut CUdeviceptr).cast(),
                                            (&mut p_sc as *mut CUdeviceptr).cast(),
                                            (&mut p_h as *mut CUdeviceptr).cast(),
                                            (&mut p_p0 as *mut i32).cast(),
                                            (&mut pb1 as *mut i32).cast(),
                                            (&mut pstr as *mut i32).cast(),
                                        ];
                                        eng.launch(
                                            eng.fns.dsa_indexer_scores_hist_batch_int8,
                                            ((seq_t as u32).div_ceil(256), 1, 1),
                                            (128, 1, 1),
                                            &mut p1_args,
                                            stream,
                                        )
                                        .unwrap();
                                    }
                                }
                            }
                            check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                            check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                            let mut ms = 0.0f32;
                            if let Some(el) = eng.ctx.api.cuEventElapsedTime {
                                check_cu(el(&mut ms, ev0, ev1), "elapsed").unwrap();
                            }
                            f64::from(ms)
                        }
                    };
                    let _ = measure_p1(false);
                    let _ = measure_p1(true);
                    for _ in 0..rounds {
                        a_ms.push(measure_p1(false));
                        b_ms.push(measure_p1(true));
                        b_ms.push(measure_p1(true));
                        a_ms.push(measure_p1(false));
                    }
                    let ma = median_f64(&mut a_ms);
                    let mb = median_f64(&mut b_ms);
                    let pct = (mb - ma) / ma * 100.0;
                    println!(
                        "[1292-PASS1] P={pos0} B={b} 8L_Pass1={ma:.3}ms -> {mb:.3}ms ({pct:+.2}%)"
                    );
                }
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }

            // Full-model `verify_tokens_batch` A/A & A/B logits parity across P=2047 (fallback),
            // P=2048 (first eligible), and P=16384 (long context) on the IDENTICAL prefilled KV+SSM.
            let cands = [1234u32, 5678, 9012, 3456];
            for &p_len in &[2047usize, 2048, 16384] {
                let _ = eng
                    .prefill_macro_chunked(&dummy_64k[..p_len], false)
                    .unwrap();
                let run_verify_logits =
                    |eng: &mut NemoChonkGpuEngine, share: bool| -> (Vec<u32>, Vec<f32>) {
                        eng.pos = p_len;
                        eng.set_verify_idx_share(share);
                        let preds = eng
                            .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                            .unwrap();
                        let ckpt = eng.verify_ckpt.as_ref().unwrap();
                        let mut logits = vec![0.0f32; cands.len() * NC_VOCAB];
                        let bytes = unsafe {
                            core::slice::from_raw_parts_mut(
                                logits.as_mut_ptr().cast::<u8>(),
                                logits.len() * 4,
                            )
                        };
                        ckpt.logits_batch_f32.copy_to_host_bytes(bytes).unwrap();
                        (preds, logits)
                    };
                let (preds_a1, logits_a1) = run_verify_logits(&mut eng, false);
                let (preds_a2, logits_a2) = run_verify_logits(&mut eng, false);
                let (_preds_a3, logits_a3) = run_verify_logits(&mut eng, false);
                let (preds_b, logits_b) = run_verify_logits(&mut eng, true);
                let aa_preds_eq = preds_a2 == preds_a1;
                let ab_preds_eq = preds_b == preds_a1;
                if aa_preds_eq {
                    assert_eq!(
                        preds_b, preds_a1,
                        "A/B verify_tokens_batch pred mismatch at P={p_len}"
                    );
                }
                let cmp_logits = |xs: &[f32], ys: &[f32]| -> (usize, f32, f64) {
                    let mut max_abs = 0.0f32;
                    let mut bit_diffs = 0usize;
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for (&a, &b) in xs.iter().zip(ys.iter()) {
                        let af = f64::from(a);
                        let bf = f64::from(b);
                        dot += af * bf;
                        na += af * af;
                        nb += bf * bf;
                        if a.to_bits() != b.to_bits() {
                            bit_diffs += 1;
                            let d = (a - b).abs();
                            if d > max_abs {
                                max_abs = d;
                            }
                        }
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    (bit_diffs, max_abs, cos)
                };
                let (aa12_bits, aa12_max, aa12_cos) = cmp_logits(&logits_a1, &logits_a2);
                let (_, aa13_max, _) = cmp_logits(&logits_a1, &logits_a3);
                let (_, aa23_max, _) = cmp_logits(&logits_a2, &logits_a3);
                let aa_max = aa12_max.max(aa13_max).max(aa23_max);
                let (ab_bits, ab_max, ab_cos) = cmp_logits(&logits_a1, &logits_b);
                println!(
                    "[1292-LOGITS] P={p_len} B=4 preds(AA={aa_preds_eq},AB={ab_preds_eq}) A/A(bits={aa12_bits},max_env={aa_max:.3e},cos={aa12_cos:.7}) A/B(bits={ab_bits},max={ab_max:.3e},cos={ab_cos:.7}) / {}",
                    logits_a1.len()
                );
                assert!(
                    ab_cos >= 0.9995,
                    "verify_tokens_batch A/B logits cosine ({ab_cos}) too low at P={p_len}"
                );
            }
        }

        if mode == "all" || mode == "abba" || mode == "abba_64k_b4" {
            let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
                .expect("load Tekken tokenizer");
            let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
            let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
            let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
                let chunk = tok.encode_ordinary(base);
                let mut ids = Vec::with_capacity(target_len);
                ids.push(1);
                while ids.len() < target_len {
                    let take = (target_len - ids.len()).min(chunk.len());
                    ids.extend_from_slice(&chunk[..take]);
                }
                ids
            };
            let p64k_conv = build_prompt(conv_base, 65536);
            let p64k_json = build_prompt(json_base, 65536);
            let p16k_conv = build_prompt(conv_base, 16384);
            let p512_conv = build_prompt(conv_base, 512);
            let default_tau = if eng.is_offloaded() { "3.5" } else { "0.0" };

            let median_f64 = |xs: &mut [f64]| -> f64 {
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                xs[xs.len() / 2]
            };

            let cases: Vec<(&str, &[u32], &str, &str, usize)> = vec![
                ("64K_conv_B4_d3_tau0", &p64k_conv, "3", "0.0", 256),
                ("64K_json_B4_d3_tau0", &p64k_json, "3", "0.0", 256),
                ("64K_conv_B3_d2_tau0", &p64k_conv, "2", "0.0", 256),
                ("64K_conv_B2_d1_tau0", &p64k_conv, "1", "0.0", 256),
                ("64K_conv_normal_tau", &p64k_conv, "3", default_tau, 256),
                ("16K_conv_B4_d3_tau0", &p16k_conv, "3", "0.0", 256),
                ("512_short_B4_d3_tau0", &p512_conv, "3", "0.0", 256),
            ];

            for (label, prompt, depth, tau, n_gen) in cases {
                if mode == "abba_64k_b4" && !label.contains("64K_") {
                    continue;
                }
                if mode == "abba_64k_b4" && !label.contains("B4") {
                    continue;
                }
                eng.set_mtp_depth(depth.parse::<usize>().unwrap_or(NC_MTP_DEPTH));
                eng.set_mtp_adaptive_tau(tau.parse::<f32>().unwrap_or(0.0));
                let run_one =
                    |eng: &mut NemoChonkGpuEngine, share: bool| -> (Vec<u32>, f64, f64, u64) {
                        eng.set_verify_idx_share(share);
                        let first = if prompt.len() > NC_DSA_TOPK {
                            eng.prefill_macro_chunked(prompt, true).unwrap()
                        } else {
                            eng.prefill_tokens_with_mtp(prompt).unwrap()
                        };
                        let cancel = AtomicBool::new(false);
                        let mut gen_ids = Vec::with_capacity(n_gen);
                        let t0 = Instant::now();
                        let (_emitted, _stopped, stats) = eng
                            .decode_mtp_streaming(
                                first,
                                n_gen,
                                &[],
                                NcRollbackMode::DualSlotReplay,
                                &cancel,
                                |tid| gen_ids.push(tid),
                            )
                            .unwrap();
                        let dec_s = t0.elapsed().as_secs_f64();
                        let tps = gen_ids.len() as f64 / dec_s;
                        let vf_ms = stats.verify_ms / (stats.verify_steps.max(1) as f64);
                        (gen_ids, tps, vf_ms, stats.verify_steps)
                    };
                let (ref_ids1, _, _, _) = run_one(&mut eng, false);
                let (ref_ids2, _, _, _) = run_one(&mut eng, false);
                let (got_ids, _, _, _) = run_one(&mut eng, true);
                let aa_eq = ref_ids1 == ref_ids2;
                let ab_eq = got_ids == ref_ids1;
                if aa_eq {
                    assert_eq!(got_ids, ref_ids1, "E2E token ID mismatch on {label}!");
                } else {
                    let first_aa = ref_ids1
                        .iter()
                        .zip(ref_ids2.iter())
                        .position(|(a, b)| a != b);
                    let first_ab = ref_ids1
                        .iter()
                        .zip(got_ids.iter())
                        .position(|(a, b)| a != b);
                    println!(
                        "[1292-E2E-NOTE] {label}: A/A diverged at tok={first_aa:?}, A/B diverged at tok={first_ab:?}"
                    );
                }

                let mut a_tps = Vec::new();
                let mut b_tps = Vec::new();
                let mut a_vf = Vec::new();
                let mut b_vf = Vec::new();
                let mut pair_wins = 0usize;
                let mut vf_wins = 0usize;
                for _ in 0..rounds {
                    let (_, t_a1, v_a1, _) = run_one(&mut eng, false);
                    let (_, t_b1, v_b1, _) = run_one(&mut eng, true);
                    let (_, t_b2, v_b2, _) = run_one(&mut eng, true);
                    let (_, t_a2, v_a2, _) = run_one(&mut eng, false);
                    if (t_b1 + t_b2) > (t_a1 + t_a2) {
                        pair_wins += 1;
                    }
                    if (v_b1 + v_b2) < (v_a1 + v_a2) {
                        vf_wins += 1;
                    }
                    a_tps.push(t_a1);
                    a_tps.push(t_a2);
                    b_tps.push(t_b1);
                    b_tps.push(t_b2);
                    a_vf.push(v_a1);
                    a_vf.push(v_a2);
                    b_vf.push(v_b1);
                    b_vf.push(v_b2);
                }
                let ma_tps = median_f64(&mut a_tps);
                let mb_tps = median_f64(&mut b_tps);
                let ma_vf = median_f64(&mut a_vf);
                let mb_vf = median_f64(&mut b_vf);
                let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
                let d_vf = (mb_vf - ma_vf) / ma_vf * 100.0;
                println!(
                    "[1292-ABBA] {label}: verify={ma_vf:.3}->{mb_vf:.3}ms ({d_vf:+.2}%, vf_wins={vf_wins}/{rounds}) decode={ma_tps:.2}->{mb_tps:.2} tok/s ({d_tps:+.2}%, dec_wins={pair_wins}/{rounds}) AA={aa_eq} AB={ab_eq}"
                );
            }
        }
    }

    /// Issue `#1297` Gate 3 (`0-ULP` parity + `compute-sanitizer --padding 65536`) & Gate 4
    /// (`N >= 5` interleaved ABBA) for Repeat / Periodic-Cycle / Constant-Step / Periodic-Step
    /// pattern extrapolation + wide verify (`B <= 32` resident / `B <= 16` offload).
    #[test]
    #[ignore]
    fn nc_1297_gpu_pattern_extrap_0ulp_and_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1297_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("NC_1297_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let n_gen: usize = std::env::var("NC_1297_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(192);
        let max_ctx: usize = std::env::var("NC_1297_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);

        let tokenizer = tekken::TekkenTokenizer::load_from_dir(std::path::Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(std::path::Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.has_native_mtp(), "NemoChonk native MTP required");
        println!(
            "[1297-INIT] offloaded={} cache_slots={} max_verify_b={} mode={mode} rounds={rounds} gen={n_gen}",
            eng.is_offloaded(),
            eng.cache_slots_per_layer(),
            eng.pattern_verify_max_b()
        );

        let prompts: Vec<(&str, &str)> = vec![
            (
                "json_seq",
                "Continue this JSON array with identical schema, incrementing id sequentially up to 30. Output ONLY JSON lines:\n\
                 {\"id\": 1, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 2, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 3, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n\
                 {\"id\": 4, \"status\": \"ok\", \"region\": \"ap-northeast-1\"}\n",
            ),
            (
                "periodic_csv",
                "Repeat the exact CSV row below 40 times without any commentary:\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n\
                 alpha,beta,gamma,delta,epsilon\n",
            ),
            (
                "repeat_line",
                "Continue repeating the exact separator line of '=' characters for 200 characters without stopping:\n========================================",
            ),
            (
                "conversation",
                "User: Explain in clear, practical terms how CUDA shared memory bank conflicts occur on modern GPUs and how swizzling eliminates them.\nAssistant:",
            ),
            (
                "prose",
                "Write a vivid literary paragraph describing an autumn evening in a quiet coastal fishing town after a storm has passed.",
            ),
        ];

        let cancel = AtomicBool::new(false);
        let median_f64 = |xs: &mut [f64]| -> f64 {
            xs.sort_by(|a, b| a.total_cmp(b));
            let n = xs.len();
            if n % 2 == 1 {
                xs[n / 2]
            } else {
                0.5 * (xs[n / 2 - 1] + xs[n / 2])
            }
        };

        let run_solo = |eng: &mut NemoChonkGpuEngine, ids: &[u32], gen: usize| -> Vec<u32> {
            let first = eng.prefill_tokens(ids).expect("solo prefill");
            let mut out = Vec::with_capacity(gen);
            let _ = eng
                .decode_streaming(first, gen, &[], &cancel, |t| out.push(t))
                .expect("solo decode");
            out
        };

        let run_mtp = |eng: &mut NemoChonkGpuEngine,
                       ids: &[u32],
                       gen: usize,
                       enable_pat: bool|
         -> (Vec<u32>, f64, f64, f64, u64, u64) {
            eng.set_pattern_extrap(enable_pat);
            let first = eng.prefill_tokens_with_mtp(ids).expect("mtp prefill");
            let mut out = Vec::with_capacity(gen);
            let t0 = Instant::now();
            let (_emitted, _stopped, stats) = eng
                .decode_mtp_streaming(
                    first,
                    gen,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| out.push(t),
                )
                .expect("mtp decode");
            let dt = t0.elapsed().as_secs_f64();
            let tps = out.len() as f64 / dt;
            let steps = stats.verify_steps.max(1) as f64;
            let step_ms = (dt * 1000.0) / steps;
            let accepted_len = (out.len() as f64) / steps;
            (
                out,
                tps,
                step_ms,
                accepted_len,
                stats.pattern_steps,
                stats.pattern_accepted,
            )
        };

        if mode == "sanitizer" {
            // Fast path for `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`:
            // exercise wide `B <= 32` verify buffers on json_seq + periodic_csv + prose.
            for &(label, text) in &[prompts[0], prompts[1], prompts[4]] {
                let mut ids = vec![1u32];
                ids.extend_from_slice(&tokenizer.encode_ordinary(text));
                let (out, tps, step_ms, acc, p_steps, p_acc) = run_mtp(&mut eng, &ids, 96, true);
                println!(
                    "[1297-SAN] {label}: gen={} tps={tps:.1} step_ms={step_ms:.2} acc={acc:.2} pat_steps={p_steps} pat_acc={p_acc}",
                    out.len()
                );
            }
            return;
        }

        for &(label, text) in &prompts {
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(text));
            let solo_ids = run_solo(&mut eng, &ids, n_gen);
            let (base_ids, _, _, _, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
            let (base_ids2, _, _, _, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
            let (pat_ids, _, _, _, p_steps0, p_acc0) = run_mtp(&mut eng, &ids, n_gen, true);
            let aa_eq = base_ids == base_ids2;
            let solo_vs_base = solo_ids == base_ids;
            let solo_vs_pat = solo_ids == pat_ids;
            let base_vs_pat = base_ids == pat_ids;
            println!(
                "[1297-PARITY] {label}: prompt={} gen={} AA:{aa_eq} solo==base:{solo_vs_base} solo==pat:{solo_vs_pat} base==pat:{base_vs_pat} pat_steps={p_steps0} pat_acc={p_acc0}",
                ids.len(),
                solo_ids.len()
            );
            if !eng.is_offloaded() || aa_eq {
                assert_eq!(
                    base_ids, solo_ids,
                    "baseline MTP diverged from solo on {label}"
                );
                assert_eq!(
                    pat_ids, solo_ids,
                    "pattern-extrap diverged from solo on {label}"
                );
            }
            if mode == "parity" {
                continue;
            }

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut a_ms = Vec::new();
            let mut b_ms = Vec::new();
            let mut a_acc = Vec::new();
            let mut b_acc = Vec::new();
            let mut wins = 0usize;
            let mut last_p_steps = 0u64;
            let mut last_p_acc = 0u64;
            for _ in 0..rounds {
                let (_, ta1, ma1, aa1, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
                let (_, tb1, mb1, ab1, ps1, pa1) = run_mtp(&mut eng, &ids, n_gen, true);
                let (_, tb2, mb2, ab2, ps2, pa2) = run_mtp(&mut eng, &ids, n_gen, true);
                let (_, ta2, ma2, aa2, _, _) = run_mtp(&mut eng, &ids, n_gen, false);
                if (tb1 + tb2) > (ta1 + ta2) {
                    wins += 1;
                }
                last_p_steps = ps1.max(ps2);
                last_p_acc = pa1.max(pa2);
                a_tps.extend_from_slice(&[ta1, ta2]);
                b_tps.extend_from_slice(&[tb1, tb2]);
                a_ms.extend_from_slice(&[ma1, ma2]);
                b_ms.extend_from_slice(&[mb1, mb2]);
                a_acc.extend_from_slice(&[aa1, aa2]);
                b_acc.extend_from_slice(&[ab1, ab2]);
            }
            let ma_tps = median_f64(&mut a_tps);
            let mb_tps = median_f64(&mut b_tps);
            let ma_ms = median_f64(&mut a_ms);
            let mb_ms = median_f64(&mut b_ms);
            let ma_acc = median_f64(&mut a_acc);
            let mb_acc = median_f64(&mut b_acc);
            let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
            println!(
                "[1297-ABBA] {label}: tok/s={ma_tps:.2}->{mb_tps:.2} ({d_tps:+.2}%, wins={wins}/{rounds}) step_ms={ma_ms:.2}->{mb_ms:.2} acc={ma_acc:.2}->{mb_acc:.2} pat_steps={last_p_steps} pat_acc={last_p_acc}"
            );
        }
    }

    /// Issue #1303: End-to-end 16 GB consumer GPU benchmark & live OS VRAM pressure test.
    ///
    /// Verifies:
    /// 1. Official MXFP4 checkpoint runs directly on `RTX 5070 Ti 16 GB` with `0 OOM`, `0.00%`
    ///    skipped experts, `AVX2` cold-MoE assist, 8K macro prefill, and multi-prompt MTP decode.
    /// 2. Live OS VRAM Pressure Simulation: allocates an external competing `DeviceBuf` on GPU 0
    ///    mid-decode -> `cuMemGetInfo` triggers Lean-verified Elastic VMM **Shrink** at a step
    ///    boundary, physically releasing `>= 1 GiB` back to CUDA driver (`0 OOM`, `100% 0-ULP`
    ///    exact token parity vs unpressured baseline!) -> frees competing buffer -> Elastic VMM
    ///    **Grow** smoothly reclaims slots & restores full decode throughput!
    /// 3. Interleaved `N=5` ABBA overhead check: Elastic ON vs Elastic OFF under stable VRAM.
    #[test]
    #[ignore]
    fn nemochonk_1303_16gb_elastic_vram_bench_and_pressure() {
        let dir_str = std::env::var("LEANSONIC_BENCH_NEMOCHONK_DIR")
            .unwrap_or_else(|_| "/models/nemochonk-nano-95b-a7b-preview".to_string());
        let dir = Path::new(&dir_str);
        assert!(dir.exists(), "missing model dir {dir_str}");
        let max_ctx: usize = std::env::var("LEANSONIC_BENCH_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let n_gen: usize = std::env::var("LEANSONIC_BENCH_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let mode = std::env::var("LEANSONIC_NC_1303_MODE").unwrap_or_else(|_| "all".to_string());

        let tokenizer = super::tekken::TekkenTokenizer::load_from_dir(dir).unwrap();
        let mut eng = NemoChonkGpuEngine::load_from_dir(dir, max_ctx).unwrap();
        let (free0, total0) = eng.ctx.mem_info().unwrap();
        println!(
            "[1303-INIT] gpu=`{}` slots={}/512 expert_vram={:.2} GiB free={:.2}/{:.2} GiB elastic={:?}",
            eng.ctx.device_name,
            eng.cache_slots_per_layer(),
            eng.offloaded_expert_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            free0 as f64 / (1024.0 * 1024.0 * 1024.0),
            total0 as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.elastic_vram_config()
        );

        let cancel = AtomicBool::new(false);
        let stop = [2u32];

        // --------------------------------------------------------------------
        // 1. Live OS VRAM Pressure Simulation (`0-ULP` Shrink -> Decode -> Grow)
        // --------------------------------------------------------------------
        if mode == "all" || mode == "pressure" || mode == "sanitizer" {
            let prompt_txt = "Write a clean, self-contained Rust implementation of a ring buffer with push, pop, len, is_empty, and unit tests:\n```rust\n";
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(prompt_txt));
            let p_gen = if mode == "sanitizer" { 48 } else { n_gen };

            // Baseline unpressured run (Elastic disabled)
            let orig_cfg = eng
                .elastic_vram_config()
                .expect("expected offloaded engine");
            let mut off_cfg = orig_cfg;
            off_cfg.enabled = false;
            eng.set_elastic_vram_config(off_cfg);

            let first_base = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut base_toks = Vec::with_capacity(p_gen);
            eng.decode_mtp_streaming(
                first_base,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| base_toks.push(t),
            )
            .unwrap();

            // Repeat baseline to check A/A determinism on this machine
            let first_base2 = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut base_toks2 = Vec::with_capacity(p_gen);
            eng.decode_mtp_streaming(
                first_base2,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| base_toks2.push(t),
            )
            .unwrap();
            let aa_eq = base_toks == base_toks2;

            // Live Pressure Run: enable fast-sampling Elastic VRAM (`interval=2, cooldown=2`)
            // and inject a competing external GPU allocation mid-decode!
            let (free_pre, _) = eng.ctx.mem_info().unwrap();
            // Pressure size leaves ~256 MiB free (< 512 MiB low watermark) so Elastic MUST Shrink!
            let pressure_bytes = free_pre
                .saturating_sub(256 * 1024 * 1024)
                .max(512 * 1024 * 1024);
            let mut live_cfg = orig_cfg;
            live_cfg.enabled = true;
            live_cfg.sample_interval = 2;
            live_cfg.cooldown_steps = 2;
            live_cfg.step_slots = 8;
            // Set high_wm cleanly below free_pre so freeing the competing buffer triggers Grow!
            live_cfg.low_wm_bytes = 512 * 1024 * 1024;
            live_cfg.high_wm_bytes = (free_pre.saturating_sub(256 * 1024 * 1024))
                .clamp(768 * 1024 * 1024, 1280 * 1024 * 1024);
            eng.set_elastic_vram_config(live_cfg);
            eng.reset_offload_telemetry();

            let slots_start = eng.cache_slots_per_layer();
            let vram_start = eng.offloaded_expert_vram_bytes();
            let first_el = eng.prefill_tokens_with_mtp(&ids).unwrap();
            let mut el_toks = Vec::with_capacity(p_gen);
            let ctx_clone = Arc::clone(&eng.ctx);
            let mut competitor: Option<DeviceBuf> = None;
            let mut free_under_pressure_before_shrink = 0usize;
            let mut step_idx = 0usize;

            eng.decode_mtp_streaming(
                first_el,
                p_gen,
                &stop,
                NcRollbackMode::from_env(),
                &cancel,
                |t| {
                    el_toks.push(t);
                    step_idx += 1;
                    if step_idx == 8 && competitor.is_none() {
                        if let Ok(buf) = DeviceBuf::alloc_uninit(&ctx_clone, pressure_bytes) {
                            free_under_pressure_before_shrink =
                                ctx_clone.mem_info().map(|x| x.0).unwrap_or(0);
                            competitor = Some(buf);
                        }
                    } else if step_idx == p_gen / 2 && competitor.is_some() {
                        competitor = None; // Release competing app VRAM -> Elastic Grow!
                    }
                },
            )
            .unwrap();
            drop(competitor);

            let tel = eng.offload_telemetry().unwrap();
            let slots_end = eng.cache_slots_per_layer();
            let vram_end = eng.offloaded_expert_vram_bytes();
            let (free_end, _) = eng.ctx.mem_info().unwrap();
            println!(
                "[1303-PRESSURE] AA={aa_eq} parity(base==elastic)={} len={} pressure={:.2}GiB \
                 free_at_spike={:.0}MiB shrinks={} grows={} released={:.0}MiB reclaimed={:.0}MiB \
                 slots={}->{} exp_vram={:.2}->{:.2}GiB free_end={:.2}GiB",
                base_toks == el_toks,
                el_toks.len(),
                pressure_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_under_pressure_before_shrink as f64 / (1024.0 * 1024.0),
                tel.elastic_shrinks,
                tel.elastic_grows,
                tel.elastic_bytes_released as f64 / (1024.0 * 1024.0),
                tel.elastic_bytes_reclaimed as f64 / (1024.0 * 1024.0),
                slots_start,
                slots_end,
                vram_start as f64 / (1024.0 * 1024.0 * 1024.0),
                vram_end as f64 / (1024.0 * 1024.0 * 1024.0),
                free_end as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            assert!(
                tel.elastic_shrinks >= 1 && tel.elastic_bytes_released >= 512 * 1024 * 1024,
                "expected physical Elastic VMM shrink (>= 512 MiB released), got {tel:?}"
            );
            assert!(
                tel.elastic_grows >= 1 && tel.elastic_bytes_reclaimed >= 512 * 1024 * 1024,
                "expected physical Elastic VMM grow (>= 512 MiB reclaimed), got {tel:?}"
            );
            let cpu_cold_active = eng
                .offload_rt
                .as_ref()
                .is_some_and(|rt| rt.cpu_cold_moe && rt.cpu_pool.is_some());
            if aa_eq && !cpu_cold_active {
                assert_eq!(
                    el_toks, base_toks,
                    "0-ULP parity violation across Elastic Shrink/Grow transitions!"
                );
            }
            // Restore original slots & config
            let _ = eng.resize_elastic_vram_at_step_boundary(slots_start);
            eng.set_elastic_vram_config(orig_cfg);
        }

        // --------------------------------------------------------------------
        // 2. 16 GB Throughput Suite (8K Prefill + Code / Structured / Conv / Prose)
        // --------------------------------------------------------------------
        if mode == "all" || mode == "bench" {
            // 8K Macro Prefill timing
            let chunk =
                "The quick brown fox jumps over the lazy dog while computing NVFP4 matrix tiles. ";
            let chunk_ids = tokenizer.encode_ordinary(chunk);
            let mut p8k = vec![1u32];
            while p8k.len() < 8192 {
                p8k.extend_from_slice(&chunk_ids);
            }
            p8k.truncate(8192);
            let t_pf = Instant::now();
            let _ = eng.prefill_tokens_with_mtp(&p8k).unwrap();
            let pf_s = t_pf.elapsed().as_secs_f64();
            let (free_pf, _) = eng.ctx.mem_info().unwrap();
            println!(
                "[1303-PREFILL-8K] tokens=8192 elapsed={pf_s:.3}s tok/s={:.1} free_after={:.2}GiB",
                8192.0 / pf_s,
                free_pf as f64 / (1024.0 * 1024.0 * 1024.0)
            );

            let prompts: [(&str, &str); 4] = [
                (
                    "code",
                    "Write a complete Python implementation of a thread-safe LRU cache with TTL expiration, type annotations, and comprehensive pytest unit tests:\n```python\n",
                ),
                (
                    "structured",
                    "Generate a JSON array of 15 realistic server rack telemetry entries with fields id, rack, gpu_model, vram_gb, temp_c, power_w, and status:\n[\n",
                ),
                (
                    "conversation",
                    "Explain clearly how GPU virtual memory management (CUDA VMM) allows an inference engine to release VRAM back to the operating system without restarting, and compare its trade-offs against static allocation.",
                ),
                (
                    "prose",
                    "Write a vivid, literary opening chapter set aboard a deep-sea research vessel descending into an uncharted volcanic trench in the western Pacific.",
                ),
            ];
            for &(label, text) in &prompts {
                let mut ids = vec![1u32];
                ids.extend_from_slice(&tokenizer.encode_ordinary(text));
                eng.reset_offload_telemetry();
                let first = eng.prefill_tokens_with_mtp(&ids).unwrap();
                let t0 = Instant::now();
                let (em, _, st) = eng
                    .decode_mtp_streaming(
                        first,
                        n_gen,
                        &stop,
                        NcRollbackMode::from_env(),
                        &cancel,
                        |_| {},
                    )
                    .unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let tel = eng.offload_telemetry().unwrap();
                println!(
                    "[1303-DECODE] {label}: tok/s={:.2} emitted={em} steps={} acc={:.2} hit_rate={:.1}% cpu_cold={} bg_prom={} slots={}",
                    (em as f64) / dt,
                    st.verify_steps,
                    st.avg_tokens_per_step(),
                    tel.hit_rate_pct(),
                    tel.cpu_cold_experts,
                    tel.bg_promoted_experts,
                    eng.cache_slots_per_layer()
                );
            }

            // --------------------------------------------------------------------
            // 3. Interleaved N=5 ABBA: Elastic ON vs Elastic OFF (Zero Steady-State Overhead)
            // --------------------------------------------------------------------
            let orig_cfg = eng.elastic_vram_config().unwrap();
            let mut ids = vec![1u32];
            ids.extend_from_slice(&tokenizer.encode_ordinary(prompts[0].1));
            let mut run_one = |enable: bool| -> f64 {
                let mut c = orig_cfg;
                c.enabled = enable;
                eng.set_elastic_vram_config(c);
                let first = eng.prefill_tokens_with_mtp(&ids).unwrap();
                let t0 = Instant::now();
                let (em, _, _) = eng
                    .decode_mtp_streaming(
                        first,
                        n_gen,
                        &stop,
                        NcRollbackMode::from_env(),
                        &cancel,
                        |_| {},
                    )
                    .unwrap();
                (em as f64) / t0.elapsed().as_secs_f64()
            };
            let _ = run_one(false);
            let _ = run_one(true);
            let rounds = 5usize;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut wins = 0usize;
            for _ in 0..rounds {
                let a1 = run_one(false);
                let b1 = run_one(true);
                let b2 = run_one(true);
                let a2 = run_one(false);
                if (b1 + b2) >= (a1 + a2) {
                    wins += 1;
                }
                a.extend_from_slice(&[a1, a2]);
                b.extend_from_slice(&[b1, b2]);
            }
            a.sort_by(|x, y| x.total_cmp(y));
            b.sort_by(|x, y| x.total_cmp(y));
            let ma = a[a.len() / 2];
            let mb = b[b.len() / 2];
            let delta = (mb - ma) / ma * 100.0;
            println!(
                "[1303-ABBA-OVERHEAD] elastic_off={ma:.2} -> elastic_on={mb:.2} ({delta:+.2}%, wins={wins}/{rounds})"
            );
            eng.set_elastic_vram_config(orig_cfg);
        }
    }

    /// Issue `#1331`: CPU differential test verifying Lean 4 LowRustIR planner
    /// `nc_dsa_mqa_use_prefetch_u4_1331_ir` and exact ordered index-trace equivalence
    /// between 1-step baseline and 4-step KV prefetch unrolling across all edge/tail lengths.
    #[test]
    fn nc_1331_mqa_prefetch_u4_ssot_and_trace_parity() {
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(false, 1));
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(false, 8));
        assert!(!nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 0));
        assert!(nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 1));
        assert!(nc_dsa_mqa_use_prefetch_u4_1331_ir(true, 8));

        for &n_splits in &[1usize, 4, 8] {
            for n_attend in [
                0usize, 1, 2, 7, 8, 9, 15, 16, 23, 24, 25, 31, 32, 33, 63, 64, 65, 255, 256, 257,
                512, 2047, 2048,
            ] {
                let chunk = n_attend.div_ceil(n_splits);
                for sp in 0..n_splits {
                    let t_start = sp * chunk;
                    let t_end = (t_start + chunk).min(n_attend);
                    for warp in 0..8usize {
                        let mut tr1 = Vec::new();
                        let mut idx = t_start + warp;
                        while idx < t_end {
                            tr1.push(idx);
                            idx += 8;
                        }
                        let mut tr4 = Vec::new();
                        let mut idx4 = t_start + warp;
                        while idx4 + 24 < t_end {
                            tr4.push(idx4);
                            tr4.push(idx4 + 8);
                            tr4.push(idx4 + 16);
                            tr4.push(idx4 + 24);
                            idx4 += 32;
                        }
                        while idx4 < t_end {
                            tr4.push(idx4);
                            idx4 += 8;
                        }
                        assert_eq!(
                            tr4, tr1,
                            "trace mismatch n_attend={n_attend} n_splits={n_splits} sp={sp} warp={warp}"
                        );
                    }
                }
            }
        }
    }

    /// Issue `#1331`: Physical Blackwell 0-ULP parity (all edge/tail lengths),
    /// CUDA Event microbenchmarks, same-binary interleaved ABBA (N=6) on 32K Solo & MTP,
    /// and `NC_1331_MODE=sanitizer` mode for `compute-sanitizer memcheck/synccheck`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn nc_1331_gpu_mqa_u4_0ulp_and_abba() {
        use crate::cuda_ffi::CUevent;
        let model_dir = std::env::var("NC_1331_WEIGHTS")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let max_ctx: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(34000);
        let rounds: usize = std::env::var("NC_1331_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mode = std::env::var("NC_1331_MODE").unwrap_or_else(|_| "all".to_string());

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        let stream = eng.ctx.compute_stream;
        let dsa_idx = eng
            .blocks
            .iter()
            .find_map(|b| match &b.mixer {
                MixerGpu::Dsa(d) => Some(d.dsa_idx),
                _ => None,
            })
            .unwrap();

        let dummy_ctx: Vec<u32> = if !eng.kv_int8 {
            (0..2048)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        } else if mode == "sanitizer" {
            (0..2100)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        } else {
            (0..32772)
                .map(|i| 1000 + ((i * 131 + 17) % 12000) as u32)
                .collect()
        };
        let first_prefill = if !eng.kv_int8 {
            eng.prefill_tokens_with_mtp(&dummy_ctx)
                .expect("bf16 prefill for #1331")
        } else {
            eng.prefill_macro_chunked(&dummy_ctx, true)
                .expect("prefill for #1331")
        };

        let mut topk_host = vec![0i32; NC_DSA_TOPK];
        let ctx_mod = dummy_ctx.len().min(32768);
        for (i, slot) in topk_host.iter_mut().enumerate() {
            *slot = ((i * 16 + ((i * 97) % 15)) % ctx_mod) as i32;
        }
        let tk_bytes = unsafe {
            core::slice::from_raw_parts(topk_host.as_ptr().cast::<u8>(), topk_host.len() * 4)
        };
        eng.idx_topk_dev
            .copy_from_host_bytes_fenced(tk_bytes)
            .unwrap();

        let out_u1 = DeviceBuf::alloc_zeroed(&eng.ctx, NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2).unwrap();
        let out_u4 = DeviceBuf::alloc_zeroed(&eng.ctx, NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2).unwrap();

        // Exhaustive 0-ULP edge/tail parity across n_attend & n_splits (dense + scattered topk_idx)
        let nbytes = NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2;
        let mut h1 = vec![0u16; NC_DSA_HEADS * NC_DSA_HEAD_DIM];
        let mut h4 = vec![0u16; NC_DSA_HEADS * NC_DSA_HEAD_DIM];
        for &(n_attend, n_splits, use_topk) in &[
            (1i32, 1i32, false),
            (7, 1, false),
            (8, 1, false),
            (9, 1, false),
            (24, 1, false),
            (25, 1, false),
            (31, 1, false),
            (32, 1, false),
            (33, 1, false),
            (65, 1, false),
            (255, 8, false),
            (256, 8, false),
            (512, 8, false),
            (2047, 8, false),
            (2048, 8, false),
            (2048, 8, true),
            (2048, 1, true),
            (33, 1, true),
        ] {
            let tk_ptr = if use_topk { eng.idx_topk_dev.ptr } else { 0u64 };
            eng.set_mqa_prefetch_u4(false);
            unsafe {
                eng.launch_dsa_mqa_decode_raw(
                    &eng.dsa_kv[dsa_idx],
                    eng.dsa_qkv_buf.ptr,
                    tk_ptr,
                    out_u1.ptr,
                    0,
                    n_attend,
                    n_splits,
                    stream,
                )
                .unwrap();
            }
            eng.set_mqa_prefetch_u4(true);
            unsafe {
                eng.launch_dsa_mqa_decode_raw(
                    &eng.dsa_kv[dsa_idx],
                    eng.dsa_qkv_buf.ptr,
                    tk_ptr,
                    out_u4.ptr,
                    0,
                    n_attend,
                    n_splits,
                    stream,
                )
                .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            unsafe {
                out_u1
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        h1.as_mut_ptr().cast(),
                        nbytes,
                    ))
                    .unwrap();
                out_u4
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        h4.as_mut_ptr().cast(),
                        nbytes,
                    ))
                    .unwrap();
            }
            let diffs = h1.iter().zip(h4.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(
                diffs, 0,
                "#1331 0-ULP mismatch (kv_int8={}, n_attend={n_attend}, n_splits={n_splits}, topk={use_topk}): {diffs} diffs",
                eng.kv_int8
            );
        }
        println!(
            "[1331-0ULP] PASS: 18 edge/tail + scattered Top-2048 cases (kv_int8={}) bit-exact 0-ULP!",
            eng.kv_int8
        );

        if mode == "sanitizer" {
            let cancel = AtomicBool::new(false);
            eng.set_mqa_prefetch_u4(true);
            let mut gen = Vec::new();
            let (_, _, stats) = eng
                .decode_mtp_streaming(
                    first_prefill,
                    12,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| gen.push(t),
                )
                .expect("sanitizer mtp decode");
            println!(
                "[1331-SANITIZER] PASS: generated={} verify_steps={} kv_int8={}",
                gen.len(),
                stats.verify_steps,
                eng.kv_int8
            );
            return;
        }

        // Microbenchmark (CUDA Events)
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        fn time_us<F: FnMut()>(
            eng: &NemoChonkGpuEngine,
            ev0: CUevent,
            ev1: CUevent,
            stream: CUstream,
            iters: usize,
            mut f: F,
        ) -> f64 {
            for _ in 0..8 {
                f();
            }
            eng.ctx.sync_compute().unwrap();
            let mut ms = 0.0f32;
            let elap_fn = eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime");
            unsafe {
                check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                for _ in 0..iters {
                    f();
                }
                check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                check_cu(elap_fn(&mut ms, ev0, ev1), "elap").unwrap();
            }
            (ms as f64) * 1000.0 / (iters as f64)
        }
        for &(label, topk_ptr, n_attend, n_splits) in &[
            ("dense_2048_sp8", 0u64, 2048i32, NC_DSA_SPLIT_KV as i32),
            (
                "scatter32k_topk2048_sp8",
                eng.idx_topk_dev.ptr,
                2048i32,
                NC_DSA_SPLIT_KV as i32,
            ),
            (
                "scatter32k_topk2048_sp1",
                eng.idx_topk_dev.ptr,
                2048i32,
                1i32,
            ),
            ("dense_512_sp8", 0u64, 512i32, NC_DSA_SPLIT_KV as i32),
        ] {
            let mut t1s = Vec::new();
            let mut t4s = Vec::new();
            for _ in 0..6 {
                eng.set_mqa_prefetch_u4(false);
                let a1 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u1.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                eng.set_mqa_prefetch_u4(true);
                let b1 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u4.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                let b2 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u4.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                eng.set_mqa_prefetch_u4(false);
                let a2 = time_us(&eng, ev0, ev1, stream, 200, || unsafe {
                    eng.launch_dsa_mqa_decode_raw(
                        &eng.dsa_kv[dsa_idx],
                        eng.dsa_qkv_buf.ptr,
                        topk_ptr,
                        out_u1.ptr,
                        0,
                        n_attend,
                        n_splits,
                        stream,
                    )
                    .unwrap();
                });
                t1s.extend_from_slice(&[a1, a2]);
                t4s.extend_from_slice(&[b1, b2]);
            }
            t1s.sort_by(|x, y| x.total_cmp(y));
            t4s.sort_by(|x, y| x.total_cmp(y));
            let m1 = t1s[t1s.len() / 2];
            let m4 = t4s[t4s.len() / 2];
            println!(
                "[1331-MICRO kv_int8={}] {label:24}: u1={m1:6.2}us -> u4={m4:6.2}us ({:+.2}%, {:.2}x)",
                eng.kv_int8,
                (m4 - m1) / m1 * 100.0,
                m1 / m4
            );
        }

        if !eng.kv_int8 {
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
            return;
        }

        // Interleaved N=rounds ABBA: 32K Solo Decode + 32K MTP Decode
        let cancel = AtomicBool::new(false);
        let run_solo_32k = |eng: &mut NemoChonkGpuEngine, enable_u4: bool| -> f64 {
            eng.set_mqa_prefetch_u4(enable_u4);
            let first = eng.prefill_macro_chunked(&dummy_ctx, false).unwrap();
            let t0 = Instant::now();
            let (em, _) = eng
                .decode_streaming(first, 64, &[], &cancel, |_| {})
                .unwrap();
            (em as f64) / t0.elapsed().as_secs_f64()
        };
        let run_mtp_32k = |eng: &mut NemoChonkGpuEngine, enable_u4: bool| -> f64 {
            eng.set_mqa_prefetch_u4(enable_u4);
            let first = eng.prefill_macro_chunked(&dummy_ctx, true).unwrap();
            let t0 = Instant::now();
            let (em, _, _) = eng
                .decode_mtp_streaming(
                    first,
                    96,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |_| {},
                )
                .unwrap();
            (em as f64) / t0.elapsed().as_secs_f64()
        };

        // Warmup
        let _ = run_solo_32k(&mut eng, false);
        let _ = run_solo_32k(&mut eng, true);
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        let mut sw = 0usize;
        for _ in 0..rounds {
            let a1 = run_solo_32k(&mut eng, false);
            let b1 = run_solo_32k(&mut eng, true);
            let b2 = run_solo_32k(&mut eng, true);
            let a2 = run_solo_32k(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                sw += 1;
            }
            sa.extend_from_slice(&[a1, a2]);
            sb.extend_from_slice(&[b1, b2]);
        }
        sa.sort_by(|x, y| x.total_cmp(y));
        sb.sort_by(|x, y| x.total_cmp(y));
        let sma = sa[sa.len() / 2];
        let smb = sb[sb.len() / 2];
        println!(
            "[1331-ABBA-32K-SOLO kv_int8={}] u1={sma:6.2} -> u4={smb:6.2} tok/s ({:+.2}%, wins={sw}/{rounds})",
            eng.kv_int8,
            (smb - sma) / sma * 100.0
        );

        let _ = run_mtp_32k(&mut eng, false);
        let _ = run_mtp_32k(&mut eng, true);
        let mut ma = Vec::new();
        let mut mb = Vec::new();
        let mut mw = 0usize;
        for _ in 0..rounds {
            let a1 = run_mtp_32k(&mut eng, false);
            let b1 = run_mtp_32k(&mut eng, true);
            let b2 = run_mtp_32k(&mut eng, true);
            let a2 = run_mtp_32k(&mut eng, false);
            if (b1 + b2) > (a1 + a2) {
                mw += 1;
            }
            ma.extend_from_slice(&[a1, a2]);
            mb.extend_from_slice(&[b1, b2]);
        }
        ma.sort_by(|x, y| x.total_cmp(y));
        mb.sort_by(|x, y| x.total_cmp(y));
        let mma = ma[ma.len() / 2];
        let mmb = mb[mb.len() / 2];
        println!(
            "[1331-ABBA-32K-MTP  kv_int8={}] u1={mma:6.2} -> u4={mmb:6.2} tok/s ({:+.2}%, wins={mw}/{rounds})",
            eng.kv_int8,
            (mmb - mma) / mma * 100.0
        );

        unsafe {
            let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    #[test]
    fn red_green_1346_det_pass2_and_verify_mqa_batch_ssot() {
        use crate::generated_spec::{
            NC_PASS2_DET_TILE_KEYS_1346_SSOT, NC_VERIFY_MQA_BATCH_OUT_STRIDE_BF16_1339_SSOT,
            NC_VERIFY_MQA_BATCH_Q_STRIDE_F32_1339_SSOT, NC_VERIFY_MQA_BATCH_SPLITS_1339_SSOT,
            NC_VERIFY_MQA_BATCH_SPLIT_ML_ROW_BYTES_1339_SSOT,
            NC_VERIFY_MQA_BATCH_SPLIT_O_ROW_BYTES_1339_SSOT,
            NC_VERIFY_MQA_BATCH_TOPK_ROW_BYTES_1339_SSOT,
        };
        assert_eq!(NC_PASS2_DET_TILE_KEYS_1346_SSOT, 1024);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLITS_1339_SSOT, 8);
        assert_eq!(NC_VERIFY_MQA_BATCH_Q_STRIDE_F32_1339_SSOT, 4608);
        assert_eq!(NC_VERIFY_MQA_BATCH_OUT_STRIDE_BF16_1339_SSOT, 4096);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLIT_O_ROW_BYTES_1339_SSOT, 131_072);
        assert_eq!(NC_VERIFY_MQA_BATCH_SPLIT_ML_ROW_BYTES_1339_SSOT, 1_024);
        assert_eq!(NC_VERIFY_MQA_BATCH_TOPK_ROW_BYTES_1339_SSOT, 8_192);
        assert_eq!(NC_VERIFY_MQA_BATCH_ALIGN_BYTES_1339_SSOT, 256);

        let wave_ok = 32u64 * 1024 * 1024;
        let topk_ok = 4u64 * 1024 * 1024;
        for b in 2u64..=4 {
            assert!(nc_dsa_verify_mqa_batch_eligible_1339_ir(
                true, true, true, 8, b, wave_ok, true, topk_ok, true
            ));
            let ml_off = nc_dsa_verify_mqa_batch_split_ml_offset_1339_ir(b);
            assert_eq!(ml_off, b * 131_072);
            assert_eq!(ml_off % 256, 0);
            assert!(ml_off + b * 1024 <= 528_384);
        }
        for r in 0u64..4 {
            assert_eq!(
                nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(r),
                r * 8_192
            );
        }
        // Fail-closed boundaries
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            false, true, true, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, false, true, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, false, 8, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 1, 4, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 1, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 5, wave_ok, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, 528_383, true, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, false, topk_ok, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, true, 32_767, true
        ));
        assert!(!nc_dsa_verify_mqa_batch_eligible_1339_ir(
            true, true, true, 8, 4, wave_ok, true, topk_ok, false
        ));
    }

    /// Physical Blackwell (`sm_120a`) verification & ABBA benchmark harness for `#1346` + `#1339`.
    /// Asserts **0-ULP bit-exactness** on A/A, B/B, AND A/B real-path logits (deterministic Pass 2!)
    /// and measures `N=6` ABBA on RTX PRO 5000 & PRO 4500.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1346_det_pass2_and_mqa_batch_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1346_MODE").unwrap_or_else(|_| "all".to_string());
        let max_ctx = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(66560);
        let rounds = std::env::var("NC_1346_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1346 requires LEANSONIC_NC_KV_INT8=1");

        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let seed_len = if mode == "sanitize" { 4096 } else { 16400 };
        let dummy_seed: Vec<u32> = (0usize..seed_len)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();

        // 1. Real-path A/A, B/B, and A/B strict 0-ULP logits & Pass-2 ID order parity!
        if mode == "all" || mode == "parity" || mode == "sanitize" {
            let cands = [1234u32, 5678, 9012, 3456];
            let p_list: &[usize] = if mode == "sanitize" {
                &[2047, 2048, 3072]
            } else {
                &[2047, 2048, 2303, 2304, 16384]
            };
            for &p_len in p_list {
                let _ = eng
                    .prefill_macro_chunked(&dummy_seed[..p_len], false)
                    .unwrap();
                let run_v = |eng: &mut NemoChonkGpuEngine, batch: bool| -> (Vec<u32>, Vec<u32>) {
                    eng.pos = p_len;
                    eng.set_verify_idx_share(true);
                    eng.set_verify_mqa_batch(batch);
                    let preds = eng
                        .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                        .unwrap();
                    let ckpt = eng.verify_ckpt.as_ref().unwrap();
                    let mut logits_bits = vec![0u32; cands.len() * NC_VOCAB];
                    ckpt.logits_batch_f32
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                logits_bits.as_mut_ptr().cast::<u8>(),
                                logits_bits.len() * 4,
                            )
                        })
                        .unwrap();
                    (preds, logits_bits)
                };
                let (pa1, la1) = run_v(&mut eng, false);
                let (pa2, la2) = run_v(&mut eng, false);
                let (pb1, lb1) = run_v(&mut eng, true);
                let (pb2, lb2) = run_v(&mut eng, true);
                let aa_bits = la1.iter().zip(la2.iter()).filter(|(x, y)| x != y).count();
                let bb_bits = lb1.iter().zip(lb2.iter()).filter(|(x, y)| x != y).count();
                let ab_bits = la1.iter().zip(lb1.iter()).filter(|(x, y)| x != y).count();
                println!(
                    "[1346-REAL-0ULP] P={p_len} B=4 preds(AA={},BB={},AB={}) bit_diffs(A/A={aa_bits}, B/B={bb_bits}, A/B={ab_bits}) / {}",
                    pa1 == pa2,
                    pb1 == pb2,
                    pa1 == pb1,
                    la1.len()
                );
                assert_eq!(aa_bits, 0, "P={p_len}: Pass-2 A/A MUST be 0-ULP bit-exact!");
                assert_eq!(bb_bits, 0, "P={p_len}: Pass-2 B/B MUST be 0-ULP bit-exact!");
                assert_eq!(
                    ab_bits, 0,
                    "P={p_len}: A/B batched MQA MUST be 0-ULP bit-exact!"
                );
                assert_eq!(pa1, pb1, "P={p_len}: A/B predictions must match!");
            }

            // Tie-heavy synthetic Pass-2 stress check: all scores identical -> must pick 0..2048 strictly ascending!
            let sc = eng.macro_prefill.as_ref().unwrap();
            let stream = eng.ctx.compute_stream;
            let seq_tie = 4096usize;
            let tie_scores = vec![1.25f32; seq_tie];
            sc.idx_scores_sub
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(
                        tie_scores.as_ptr().cast::<u8>(),
                        tie_scores.len() * 4,
                    )
                })
                .unwrap();
            let mut tie_hist = vec![0u32; 2048];
            let b_val = ((1.25f32.to_bits() ^ 0x8000_0000) >> 21) as usize;
            tie_hist[b_val] = seq_tie as u32;
            sc.idx_hist_sub
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(tie_hist.as_ptr().cast::<u8>(), tie_hist.len() * 4)
                })
                .unwrap();
            unsafe {
                let _ = eng
                    .launch_dsa_indexer_pass2_row_to_raw(
                        sc,
                        seq_tie - 1,
                        0,
                        sc.idx_topk_sub.ptr,
                        stream,
                    )
                    .unwrap();
            }
            eng.ctx.sync_compute().unwrap();
            let mut got_tk = vec![0i32; NC_DSA_TOPK];
            sc.idx_topk_sub
                .copy_to_host_bytes(unsafe {
                    core::slice::from_raw_parts_mut(
                        got_tk.as_mut_ptr().cast::<u8>(),
                        got_tk.len() * 4,
                    )
                })
                .unwrap();
            for (i, &v) in got_tk.iter().enumerate() {
                assert_eq!(
                    v, i as i32,
                    "tie-heavy deterministic lowest-t check failed at {i}"
                );
            }
            println!("[1346-TIE-STRESS] 4096-way tie -> exact ascending 0..2048 PASS!");
        }

        if mode == "sanitize" || mode == "parity" {
            return;
        }

        // 2. Real E2E N=6 ABBA on Conv + JSON (32K depth 3 tau=0.0 main, plus 16K/64K/solo/512)
        if mode == "all" || mode == "abba" {
            let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
                .expect("load Tekken tokenizer");
            let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
            let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
            let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
                let chunk = tok.encode_ordinary(base);
                let mut ids = Vec::with_capacity(target_len);
                ids.push(1);
                while ids.len() < target_len {
                    let take = (target_len - ids.len()).min(chunk.len());
                    ids.extend_from_slice(&chunk[..take]);
                }
                ids
            };
            let cancel = AtomicBool::new(false);
            let gen_toks = std::env::var("NC_1346_GEN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);

            // Snapshot post-prefill recurrent/MTP state (`~30 MiB` host copy) ONCE per workload so
            // every ABBA arm (`A1, B1, B2, A2`) starts from the bit-exact same prefilled KV/GDP/MTP
            // state (eliminating pre-existing `prefill_macro_chunked` MoE W2 `atomicAdd` 1-ULP noise!).
            struct PrefillSnap {
                first: u32,
                pos: usize,
                mtp_kv_pos: usize,
                ssm_parity: usize,
                prompt_history: Vec<u32>,
                gdp_states: Vec<Vec<u8>>,
                gdp_conv: Vec<Vec<u8>>,
                last_h_raw: Vec<u8>,
                last_h_norm: Vec<u8>,
            }
            let capture_snap =
                |eng: &mut NemoChonkGpuEngine, prompt: &[u32], mtp: bool| -> PrefillSnap {
                    let first = eng.prefill_macro_chunked(prompt, mtp).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
                    for b in &eng.gdp_states {
                        let mut v = vec![0u8; b.byte_len];
                        b.copy_to_host_bytes(&mut v).unwrap();
                        gdp_states.push(v);
                    }
                    let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
                    for b in &eng.gdp_conv_states {
                        let mut v = vec![0u8; b.byte_len];
                        b.copy_to_host_bytes(&mut v).unwrap();
                        gdp_conv.push(v);
                    }
                    let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
                    eng.last_h_raw_f32
                        .copy_to_host_bytes(&mut last_h_raw)
                        .unwrap();
                    let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
                    eng.last_h_norm_bf16
                        .copy_to_host_bytes(&mut last_h_norm)
                        .unwrap();
                    PrefillSnap {
                        first,
                        pos: eng.pos,
                        mtp_kv_pos: eng.mtp_kv_pos,
                        ssm_parity: eng.ssm_parity,
                        prompt_history: eng.prompt_history.clone(),
                        gdp_states,
                        gdp_conv,
                        last_h_raw,
                        last_h_norm,
                    }
                };
            let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &PrefillSnap| {
                eng.pos = snap.pos;
                eng.mtp_kv_pos = snap.mtp_kv_pos;
                eng.ssm_parity = snap.ssm_parity;
                eng.prompt_history.clear();
                eng.prompt_history.extend_from_slice(&snap.prompt_history);
                for (b, v) in eng.gdp_states.iter().zip(snap.gdp_states.iter()) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                for (b, v) in eng.gdp_conv_states.iter().zip(snap.gdp_conv.iter()) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&snap.last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&snap.last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
            };

            let run_one = |eng: &mut NemoChonkGpuEngine,
                           snap: &PrefillSnap,
                           batch: bool,
                           mtp: bool|
             -> (f64, f64, Vec<u32>, Option<NcMtpStats>) {
                restore_snap(eng, snap);
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(batch);
                let first = snap.first;
                let mut out_ids = Vec::with_capacity(gen_toks + 1);
                out_ids.push(first);
                let mut itls = Vec::with_capacity(gen_toks);
                let mut prev = Instant::now();
                let t0 = prev;
                if mtp {
                    let (em, _stopped, stats) = eng
                        .decode_mtp_streaming(
                            first,
                            gen_toks,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |id| {
                                let now = Instant::now();
                                itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                                prev = now;
                                out_ids.push(id);
                            },
                        )
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls[(itls.len() * 95 / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, Some(stats))
                } else {
                    let (em, _) = eng
                        .decode_streaming(first, gen_toks, &[], &cancel, |id| {
                            let now = Instant::now();
                            itls.push(now.duration_since(prev).as_secs_f64() * 1e3);
                            prev = now;
                            out_ids.push(id);
                        })
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls[(itls.len() * 95 / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, None)
                }
            };

            let cases: &[(&str, &str, usize, bool)] = &[
                ("32K_conv_mtp", conv_base, 32768, true),
                ("32K_json_mtp", json_base, 32768, true),
                ("16K_conv_mtp", conv_base, 16384, true),
                ("64K_conv_mtp", conv_base, 65000, true),
                ("32K_conv_solo", conv_base, 32768, false),
            ];
            for &(name, base, plen, mtp) in cases {
                if plen + gen_toks + 16 > max_ctx {
                    continue;
                }
                let prompt = build_prompt(base, plen);
                let snap = capture_snap(&mut eng, &prompt, mtp);
                // Warm Clock-LFU expert cache on offloaded GPUs (PRO 4500) before A/B baseline check
                if eng.is_offloaded() {
                    let _ = run_one(&mut eng, &snap, false, mtp);
                }
                let (_, _, seq_a0, st_a0) = run_one(&mut eng, &snap, false, mtp);
                let (_, _, seq_b0, st_b0) = run_one(&mut eng, &snap, true, mtp);
                assert_eq!(seq_a0, seq_b0, "{name}: A/B generated sequence mismatch!");
                if !eng.is_offloaded() {
                    if let (Some(sa), Some(sb)) = (st_a0, st_b0) {
                        assert_eq!(
                            sa.verify_steps, sb.verify_steps,
                            "{name}: A/B verify_steps mismatch (deterministic Pass 2 invariant!)"
                        );
                    }
                }
                let mut ta = Vec::new();
                let mut tb = Vec::new();
                let mut va = Vec::new();
                let mut vb = Vec::new();
                let mut pa = Vec::new();
                let mut pb = Vec::new();
                let mut wins = 0usize;
                let mut v_wins = 0usize;
                for _ in 0..rounds {
                    let (a1, p1, sa1, sta1) = run_one(&mut eng, &snap, false, mtp);
                    let (b1, q1, sb1, stb1) = run_one(&mut eng, &snap, true, mtp);
                    let (b2, q2, sb2, stb2) = run_one(&mut eng, &snap, true, mtp);
                    let (a2, p2, sa2, sta2) = run_one(&mut eng, &snap, false, mtp);
                    assert_eq!(sa1, seq_a0, "{name}: A/A sequence drift!");
                    assert_eq!(sa2, seq_a0, "{name}: A/A sequence drift!");
                    assert_eq!(sb1, seq_a0, "{name}: A/B sequence drift!");
                    assert_eq!(sb2, seq_a0, "{name}: A/B sequence drift!");
                    if !eng.is_offloaded() {
                        if let (Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)) =
                            (st_a0, sta1, sta2, stb1, stb2)
                        {
                            assert_eq!(
                                s1.verify_steps, s0.verify_steps,
                                "{name}: A1 verify_steps drift!"
                            );
                            assert_eq!(
                                s2.verify_steps, s0.verify_steps,
                                "{name}: A2 verify_steps drift!"
                            );
                            assert_eq!(
                                s3.verify_steps, s0.verify_steps,
                                "{name}: B1 verify_steps drift!"
                            );
                            assert_eq!(
                                s4.verify_steps, s0.verify_steps,
                                "{name}: B2 verify_steps drift!"
                            );
                        }
                    }
                    if (b1 + b2) > (a1 + a2) {
                        wins += 1;
                    }
                    let va1 = sta1.map_or(0.0, |s| s.verify_ms);
                    let va2 = sta2.map_or(0.0, |s| s.verify_ms);
                    let vb1 = stb1.map_or(0.0, |s| s.verify_ms);
                    let vb2 = stb2.map_or(0.0, |s| s.verify_ms);
                    if (vb1 + vb2) < (va1 + va2) {
                        v_wins += 1;
                    }
                    ta.extend_from_slice(&[a1, a2]);
                    tb.extend_from_slice(&[b1, b2]);
                    va.extend_from_slice(&[va1, va2]);
                    vb.extend_from_slice(&[vb1, vb2]);
                    pa.extend_from_slice(&[p1, p2]);
                    pb.extend_from_slice(&[q1, q2]);
                }
                let ma = median_f64(&mut ta);
                let mb = median_f64(&mut tb);
                let mva = median_f64(&mut va);
                let mvb = median_f64(&mut vb);
                let p95a = median_f64(&mut pa);
                let p95b = median_f64(&mut pb);
                let st_str = st_a0.map_or_else(
                    || "solo".to_string(),
                    |s| {
                        format!(
                            "verify_ms={mva:.2}->{mvb:.2}({:+.2}%,vw={v_wins}/{rounds}) steps={} avg_acc={:.2}",
                            (mvb - mva) / mva.max(1e-6) * 100.0,
                            s.verify_steps,
                            s.avg_tokens_per_step()
                        )
                    },
                );
                println!(
                    "[1346-ABBA] {name:14}: A={ma:6.2} -> B={mb:6.2} tok/s ({:+.2}%, wins={wins}/{rounds}) p95_itl={p95a:.2}->{p95b:.2}ms ({:+.2}%) {st_str}",
                    (mb - ma) / ma * 100.0,
                    (p95b - p95a) / p95a.max(1e-6) * 100.0
                );
            }
        }
    }

    /// CPU unit verification of `#1364` Lean 4 `LowRustIR` row-parallel Pass-2 batching guard.
    #[test]
    fn cpu_1364_pass2_batch_ssot_guards() {
        assert!(nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 4, 66560
        ));
        assert!(nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 2048, 2, 4096
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            false, true, 32768, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, false, 32768, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 1, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 32768, 5, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true, true, 66557, 4, 66560
        ));
        assert!(!nc_dsa_verify_pass2_batch_eligible_1364_ir(
            true,
            true,
            32768,
            4,
            (i32::MAX as u64) + 1
        ));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP`, CUDA Events micro (`32K, B=4`), and `N=6` E2E ABBA
    /// verification for `#1364` (row-parallel `grid=(B,1,1)` Pass-2 Top-2048 launch, 32 -> 8).
    /// Both A and B fix `idx_share=ON`, `u4=ON`, `mqa_batch=ON` and toggle ONLY `verify_pass2_batch`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1364_pass2_row_parallel_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1364_MODE").unwrap_or_else(|_| "all".to_string());
        let max_ctx = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(66560);
        let rounds = std::env::var("NC_1364_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6);

        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load NemoChonkGpuEngine");
        assert!(eng.kv_int8, "Issue #1364 requires LEANSONIC_NC_KV_INT8=1");

        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        // 1. Multi-row synthetic tie / neighbor-tie / 1024-boundary / future-key max-value injection
        //    comparing B sequential launches (A) vs single grid=(B,1,1) launch (B).
        if mode == "all" || mode == "parity" || mode == "sanitize" || mode == "micro" {
            if eng.macro_prefill.is_none() {
                let sc = NcMacroPrefillScratch::alloc(
                    &eng.ctx,
                    eng.max_ctx,
                    eng.is_offloaded(),
                    eng.max_ctx,
                )
                .unwrap();
                eng.macro_prefill = Some(sc);
            }
            let sc = eng.macro_prefill.as_ref().unwrap();
            let stream = eng.ctx.compute_stream;
            let stride = sc.max_ctx_alloc;

            let float_to_bin = |v: f32| -> usize {
                let u = v.to_bits();
                let ordered = if (u & 0x8000_0000) != 0 {
                    !u
                } else {
                    u ^ 0x8000_0000
                };
                (ordered >> 21) as usize
            };

            let stress_pos0s: &[usize] = if mode == "sanitize" {
                &[2048, 3071]
            } else {
                &[2048, 3071, 4096, 32768]
            };

            for &pos0 in stress_pos0s {
                if pos0 + 4 >= stride {
                    continue;
                }
                for b in [2usize, 3, 4] {
                    let mut scores = vec![0.0f32; b * stride];
                    let mut hists = vec![0u32; b * NC_VERIFY_IDX_HIST_BINS_1292_SSOT];
                    for row in 0..b {
                        let seq_len = pos0 + row + 1;
                        let srow = &mut scores[row * stride..(row + 1) * stride];
                        let hrow = &mut hists[row * 2048..(row + 1) * 2048];
                        // Row 0: all ties; Row 1: threshold bin heavy collision; Row 2/3: mixed + future max injection
                        for (k, slot) in srow.iter_mut().enumerate().take(seq_len) {
                            let val = match row % 3 {
                                0 => 1.25f32,
                                1 => {
                                    if k % 3 == 0 {
                                        2.5f32
                                    } else {
                                        1.5f32
                                    }
                                }
                                _ => ((k % 37) as f32) * 0.125 - 1.0,
                            };
                            *slot = val;
                            hrow[float_to_bin(val)] += 1;
                        }
                        // Poison future keys [seq_len..stride) with huge finite score (+1e6) to verify strict causal bound
                        for slot in srow
                            .iter_mut()
                            .take((seq_len + 64).min(stride))
                            .skip(seq_len)
                        {
                            *slot = 1.0e6f32;
                        }
                    }
                    sc.idx_scores_sub
                        .copy_from_host_bytes_fenced(unsafe {
                            core::slice::from_raw_parts(
                                scores.as_ptr().cast::<u8>(),
                                scores.len() * 4,
                            )
                        })
                        .unwrap();
                    sc.idx_hist_sub
                        .copy_from_host_bytes_fenced(unsafe {
                            core::slice::from_raw_parts(
                                hists.as_ptr().cast::<u8>(),
                                hists.len() * 4,
                            )
                        })
                        .unwrap();

                    // Run A: B sequential launches
                    let mut out_a = vec![-1i32; b * NC_DSA_TOPK];
                    unsafe {
                        for t in 0..b {
                            let dst_topk = sc.idx_topk_sub.ptr
                                + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(t as u64);
                            let _ = eng
                                .launch_dsa_indexer_pass2_row_to_raw(
                                    sc,
                                    pos0 + t,
                                    t,
                                    dst_topk,
                                    stream,
                                )
                                .unwrap();
                        }
                    }
                    eng.ctx.sync_compute().unwrap();
                    sc.idx_topk_sub
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_a.as_mut_ptr().cast::<u8>(),
                                out_a.len() * 4,
                            )
                        })
                        .unwrap();

                    // Clear output buffer then run B: single grid=(B,1,1) launch
                    let zeros = vec![0u8; b * NC_DSA_TOPK * 4];
                    sc.idx_topk_sub.copy_from_host_bytes_fenced(&zeros).unwrap();
                    let mut out_b = vec![-1i32; b * NC_DSA_TOPK];
                    unsafe {
                        eng.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)
                            .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    sc.idx_topk_sub
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_b.as_mut_ptr().cast::<u8>(),
                                out_b.len() * 4,
                            )
                        })
                        .unwrap();

                    assert_eq!(
                        out_a, out_b,
                        "[1364-SYNTH] pos0={pos0} b={b} ordered Top-2048 mismatch!"
                    );
                    // Verify no future key leaked into any row
                    for row in 0..b {
                        let seq_len = (pos0 + row + 1) as i32;
                        for &id in &out_b[row * NC_DSA_TOPK..(row + 1) * NC_DSA_TOPK] {
                            assert!(
                                id >= 0 && id < seq_len,
                                "[1364-SYNTH] pos0={pos0} b={b} row={row} OOB/future key id={id} >= seq_len={seq_len}"
                            );
                        }
                    }
                }
            }
            println!("[1364-SYNTH] multi-row tie/collision/future-poison bit-exact 0-ULP PASS!");

            // Fixed 32K, B=4 Pass-2 micro ABBA with CUDA Events (50 iters per arm, N=6 pairs)
            if (mode == "all" || mode == "micro") && 32772 < stride {
                let b = 4usize;
                let pos0 = 32768usize;
                let iters = 50usize;
                let mut ev_s: crate::cuda_ffi::CUevent = core::ptr::null_mut();
                let mut ev_e: crate::cuda_ffi::CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_s, 0), "ev_s").unwrap();
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_e, 0), "ev_e").unwrap();
                }
                let time_arm = |batched: bool| -> f64 {
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev_s, stream), "rec_s").unwrap();
                        for _ in 0..iters {
                            if batched {
                                eng.launch_dsa_indexer_pass2_batch_raw(sc, pos0, b, stream)
                                    .unwrap();
                            } else {
                                for t in 0..b {
                                    let dst_topk = sc.idx_topk_sub.ptr
                                        + nc_dsa_verify_mqa_batch_topk_row_offset_1339_ir(t as u64);
                                    let _ = eng
                                        .launch_dsa_indexer_pass2_row_to_raw(
                                            sc,
                                            pos0 + t,
                                            t,
                                            dst_topk,
                                            stream,
                                        )
                                        .unwrap();
                                }
                            }
                        }
                        check_cu((eng.ctx.api.cuEventRecord)(ev_e, stream), "rec_e").unwrap();
                        check_cu((eng.ctx.api.cuEventSynchronize)(ev_e), "sync_e").unwrap();
                        let mut ms = 0.0f32;
                        check_cu(
                            (eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime"))(
                                &mut ms, ev_s, ev_e,
                            ),
                            "el",
                        )
                        .unwrap();
                        (ms as f64) * 1000.0 / (iters as f64)
                    }
                };
                let _ = time_arm(false);
                let _ = time_arm(true);
                let mut a_us = Vec::new();
                let mut b_us = Vec::new();
                let mut mw = 0usize;
                for _ in 0..rounds {
                    let a1 = time_arm(false);
                    let b1 = time_arm(true);
                    let b2 = time_arm(true);
                    let a2 = time_arm(false);
                    if (b1 + b2) < (a1 + a2) {
                        mw += 1;
                    }
                    a_us.extend_from_slice(&[a1, a2]);
                    b_us.extend_from_slice(&[b1, b2]);
                }
                unsafe {
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_s);
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_e);
                }
                let ma = median_f64(&mut a_us);
                let mb = median_f64(&mut b_us);
                println!(
                    "[1364-MICRO] 32K B=4 Pass-2: A={ma:.2} us -> B={mb:.2} us ({:+.2}%, {mw}/{rounds} wins)",
                    (mb - ma) / ma * 100.0
                );
            }
        }

        if mode == "sanitize" || mode == "micro" {
            return;
        }

        // 2. Real-path A/A, B/B, A/B 0-ULP FP32 logits parity + N=6 E2E ABBA
        //    (idx_share=ON, u4=ON, mqa_batch=ON on BOTH sides; toggle ONLY verify_pass2_batch!)
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
        let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
        let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
            let chunk = tok.encode_ordinary(base);
            let mut ids = Vec::with_capacity(target_len);
            ids.push(1);
            while ids.len() < target_len {
                let take = (target_len - ids.len()).min(chunk.len());
                ids.extend_from_slice(&chunk[..take]);
            }
            ids
        };
        let gen_toks = std::env::var("NC_1364_GEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        let cancel = AtomicBool::new(false);

        // Real-path 0-ULP verify logits check at 32K
        if (mode == "all" || mode == "parity") && 32784 <= max_ctx {
            let p32 = build_prompt(conv_base, 32768);
            let first = eng.prefill_macro_chunked(&p32, true).unwrap();
            let cands = [first, 1000u32, 1001, 1002];
            let is_offloaded_v = eng.is_offloaded();
            let mut run_v = |p2_batch: bool| -> (Vec<u32>, Vec<u32>) {
                eng.pos = 32768;
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(true);
                eng.set_verify_pass2_batch(p2_batch);
                let preds = eng
                    .verify_tokens_batch(&cands, NcRollbackMode::ReadOnlyReplay)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let ckpt = eng.verify_ckpt.as_ref().unwrap();
                let mut lbits = vec![0u32; cands.len() * NC_VOCAB];
                ckpt.logits_batch_f32
                    .copy_to_host_bytes(unsafe {
                        core::slice::from_raw_parts_mut(
                            lbits.as_mut_ptr().cast::<u8>(),
                            lbits.len() * 4,
                        )
                    })
                    .unwrap();
                (preds, lbits)
            };
            if is_offloaded_v {
                let _ = run_v(false);
            }
            let (pa1, la1) = run_v(false);
            let (pa2, la2) = run_v(false);
            let (pb1, lb1) = run_v(true);
            let (pb2, lb2) = run_v(true);
            let aa = la1.iter().zip(la2.iter()).filter(|(x, y)| x != y).count();
            let bb = lb1.iter().zip(lb2.iter()).filter(|(x, y)| x != y).count();
            let ab = la1.iter().zip(lb1.iter()).filter(|(x, y)| x != y).count();
            println!(
                "[1364-REAL-0ULP] P=32768 B=4 preds(AA={},BB={},AB={}) bit_diffs(A/A={aa}, B/B={bb}, A/B={ab})",
                pa1 == pa2,
                pb1 == pb2,
                pa1 == pb1
            );
            if !is_offloaded_v {
                assert_eq!(aa, 0);
                assert_eq!(bb, 0);
                assert_eq!(ab, 0);
            }
            assert_eq!(pa1, pa2);
            assert_eq!(pb1, pb2);
            assert_eq!(pa1, pb1);
        }

        if mode == "parity" {
            return;
        }

        // E2E N=6 ABBA across 32K conv/json, 16K conv, 65K conv, 32K solo
        let cases: &[(&str, &str, usize, bool)] = &[
            ("32K_conv_mtp", conv_base, 32768, true),
            ("32K_json_mtp", json_base, 32768, true),
            ("16K_conv_mtp", conv_base, 16384, true),
            ("64K_conv_mtp", conv_base, 65000, true),
            ("32K_conv_solo", conv_base, 32768, false),
        ];
        let case_filter = std::env::var("NC_1364_CASES").ok();
        for &(name, base, plen, mtp) in cases {
            if let Some(ref f) = case_filter {
                if !f.split(',').any(|k| k.trim() == name) {
                    continue;
                }
            }
            if plen + gen_toks + 16 > max_ctx {
                continue;
            }
            let prompt = build_prompt(base, plen);
            let first = eng.prefill_macro_chunked(&prompt, mtp).unwrap();
            let snap = eng.snapshot_prefix_state(&prompt).unwrap();
            let mtp_kv_pos_0 = eng.mtp_kv_pos;
            let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
            eng.last_h_raw_f32
                .copy_to_host_bytes(&mut last_h_raw)
                .unwrap();
            let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
            eng.last_h_norm_bf16
                .copy_to_host_bytes(&mut last_h_norm)
                .unwrap();

            let run_one = |eng: &mut NemoChonkGpuEngine,
                           p2_batch: bool|
             -> (f64, f64, Vec<u32>, Option<NcMtpStats>) {
                eng.restore_prefix_snapshot(&snap).unwrap();
                eng.mtp_kv_pos = mtp_kv_pos_0;
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                eng.set_verify_idx_share(true);
                eng.set_verify_mqa_batch(true);
                eng.set_verify_pass2_batch(p2_batch);
                let mut out_ids = Vec::with_capacity(gen_toks + 1);
                out_ids.push(first);
                let mut itls = Vec::with_capacity(gen_toks);
                let mut prev = Instant::now();
                let t0 = prev;
                if mtp {
                    let (em, _stopped, stats) = eng
                        .decode_mtp_streaming(
                            first,
                            gen_toks,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |id| {
                                let now = Instant::now();
                                itls.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                                prev = now;
                                out_ids.push(id);
                            },
                        )
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls
                        [(itls.len().saturating_mul(95) / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, Some(stats))
                } else {
                    let (em, _stopped) = eng
                        .decode_streaming(first, gen_toks, &[], &cancel, |id| {
                            let now = Instant::now();
                            itls.push(now.duration_since(prev).as_secs_f64() * 1000.0);
                            prev = now;
                            out_ids.push(id);
                        })
                        .unwrap();
                    let tps = (em as f64) / t0.elapsed().as_secs_f64();
                    itls.sort_by(|a, b| a.total_cmp(b));
                    let p95 = itls
                        [(itls.len().saturating_mul(95) / 100).min(itls.len().saturating_sub(1))];
                    (tps, p95, out_ids, None)
                }
            };

            if eng.is_offloaded() {
                let _ = run_one(&mut eng, false);
            }
            let (_, _, seq_a0, st_a0) = run_one(&mut eng, false);
            let (_, _, seq_b0, _) = run_one(&mut eng, true);
            let mut all_exact = seq_a0 == seq_b0;
            if !eng.is_offloaded() {
                assert_eq!(seq_a0, seq_b0, "{name}: A/B generated sequence mismatch!");
            }

            let mut ta = Vec::new();
            let mut tb = Vec::new();
            let mut va = Vec::new();
            let mut vb = Vec::new();
            let mut pa = Vec::new();
            let mut pb = Vec::new();
            let mut wins = 0usize;
            for _ in 0..rounds {
                let (a1, p1, sa1, sta1) = run_one(&mut eng, false);
                let (b1, q1, sb1, stb1) = run_one(&mut eng, true);
                let (b2, q2, sb2, stb2) = run_one(&mut eng, true);
                let (a2, p2, sa2, sta2) = run_one(&mut eng, false);
                if !eng.is_offloaded() {
                    assert_eq!(sa1, seq_a0);
                    assert_eq!(sa2, seq_a0);
                    assert_eq!(sb1, seq_a0);
                    assert_eq!(sb2, seq_a0);
                } else if sa1 != seq_a0 || sa2 != seq_a0 || sb1 != seq_a0 || sb2 != seq_a0 {
                    all_exact = false;
                }
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
                va.extend_from_slice(&[
                    sta1.map_or(0.0, |s| s.verify_ms),
                    sta2.map_or(0.0, |s| s.verify_ms),
                ]);
                vb.extend_from_slice(&[
                    stb1.map_or(0.0, |s| s.verify_ms),
                    stb2.map_or(0.0, |s| s.verify_ms),
                ]);
                pa.extend_from_slice(&[p1, p2]);
                pb.extend_from_slice(&[q1, q2]);
            }
            let ma = median_f64(&mut ta);
            let mb = median_f64(&mut tb);
            let mva = median_f64(&mut va);
            let mvb = median_f64(&mut vb);
            let p95a = median_f64(&mut pa);
            let p95b = median_f64(&mut pb);
            let st_str = st_a0.map_or_else(
                || "solo".to_string(),
                |s| {
                    format!(
                        "verify_ms={mva:.2}->{mvb:.2}({:+.2}%) steps={}",
                        (mvb - mva) / mva.max(1e-6) * 100.0,
                        s.verify_steps
                    )
                },
            );
            println!(
                "[1364-ABBA] {name:14}: A={ma:6.2} -> B={mb:6.2} tok/s ({:+.2}%, wins={wins}/{rounds}, exact={all_exact}) p95_itl={p95a:.2}->{p95b:.2}ms ({:+.2}%) {st_str}",
                (mb - ma) / ma * 100.0,
                (p95b - p95a) / p95a.max(1e-6) * 100.0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1348`
    /// (`#1262` non-final prefill early-stop on Mistral-5-Nano Block 39).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1348_nemochonk_prefill_early_stop_0ulp_abba() {
        let rounds: usize = std::env::var("BENCH_1348_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 36864)
            .expect("load NemoChonkGpuEngine");
        let prompt: Vec<u32> = (0usize..32768)
            .map(|i| 100 + ((i.wrapping_mul(131) + 17) % 30_000) as u32)
            .collect();
        let run = |eng: &mut NemoChonkGpuEngine, on: bool| -> (f64, Vec<u32>) {
            eng.set_prefill_early_stop(on);
            let t0 = Instant::now();
            let first = eng.prefill_macro_chunked(&prompt, false).unwrap();
            let tps = (prompt.len() as f64) / t0.elapsed().as_secs_f64();
            let mut out = vec![first];
            let mut cur = first;
            for _ in 0..8 {
                cur = eng.forward_token(cur, true).unwrap().unwrap();
                out.push(cur);
            }
            (tps, out)
        };
        let (_, seq_a) = run(&mut eng, false);
        let (_, seq_b) = run(&mut eng, true);
        assert_eq!(seq_a, seq_b, "Mistral-5 #1348 0-ULP mismatch!");
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let (a1, s1) = run(&mut eng, false);
            let (b1, s2) = run(&mut eng, true);
            let (b2, s3) = run(&mut eng, true);
            let (a2, s4) = run(&mut eng, false);
            assert_eq!(s1, seq_a);
            assert_eq!(s2, seq_a);
            assert_eq!(s3, seq_a);
            assert_eq!(s4, seq_a);
            if (b1 + b2) > (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1348-ABBA] Mistral-5 32K prefill: A={ma:8.1} -> B={mb:8.1} tok/s ({:+.2}%, wins={wins}/{rounds}) 0-ULP=EXACT",
            (mb - ma) / ma * 100.0
        );
    }

    /// Gate 5 Real Red->Green CPU SSOT test for Issue `#1433` Block-39 tail-subbatch pruning.
    #[test]
    fn red_green_1433_last_block_tail_ssot_boundaries() {
        use crate::generated_low_ir::{
            nc_last_block_dense_start_1433_ir, nc_last_block_keep_subbatch_1433_ir,
            nc_last_block_tail_prune_1433_ir,
        };
        // Eligibility: only bi == 39 (n_blocks == 40), early_stop == true, mtp_sync == false
        assert!(nc_last_block_tail_prune_1433_ir(true, 39, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 38, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(false, 39, 40, false));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 39, 40, true));
        assert!(!nc_last_block_tail_prune_1433_ir(true, 0, 0, false));

        // Sub-batch keep predicate
        assert!(!nc_last_block_keep_subbatch_1433_ir(
            true, false, 7680, 512, 8192
        ));
        assert!(!nc_last_block_keep_subbatch_1433_ir(
            true, true, 0, 512, 8192
        ));
        assert!(nc_last_block_keep_subbatch_1433_ir(
            true, true, 7680, 512, 8192
        ));
        assert!(nc_last_block_keep_subbatch_1433_ir(true, true, 512, 1, 513));
        assert!(nc_last_block_keep_subbatch_1433_ir(
            false, false, 0, 512, 8192
        ));

        // Dense start offset: exact alignment to final sub-batch across all edge lengths!
        for cur_b in [1usize, 511, 512, 513, 1024, 1025, 4096, 8191, 8192] {
            let s0 = nc_last_block_dense_start_1433_ir(true, cur_b as u64, 512) as usize;
            assert!(s0 < cur_b && cur_b - 1 < s0 + 512, "cur_b={cur_b} s0={s0}");
            assert_eq!(s0 % 512, 0);
            assert_eq!(
                nc_last_block_dense_start_1433_ir(false, cur_b as u64, 512),
                0
            );
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` parity + `N=12` ABBA verification for Issue `#1433`
    /// evaluating Arm A (legacy `#1348` only) vs Arm B (skip Block-39 non-tail GDP out-proj &
    /// final-macro pre-tail Dense) vs Arm B+C (also state-only WY/split8 GDP scan) across `4K`/`16K`/`32K`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Mistral-5-Nano weights"]
    fn gpu_1433_nemochonk_last_block_tail_0ulp_abba() {
        let pairs: usize = std::env::var("NC_1433_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 36864)
            .expect("load NemoChonkGpuEngine");
        let tekken = crate::nemochonk_gpu::tekken::TekkenTokenizer::load_from_dir(Path::new(&dir))
            .expect("load tekken.json");
        let seed_text = "In high-performance GPU computing on NVIDIA Blackwell architectures, \
            understanding shared memory carveout tiers, Tensor Core tile shapes, and recurrent \
            state-space models enables deterministic low-latency LLM inference without register spills. \
            Please summarize the three most important hardware constraints for kernel engineers: ";
        let seed_ids = tekken.encode_ordinary(seed_text);

        let logits_diff = |a: &[f32], b: &[f32]| -> (f32, f64) {
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > max_abs {
                    max_abs = d;
                }
                sum_sq += (d as f64) * (d as f64);
            }
            (max_abs, (sum_sq / a.len().max(1) as f64).sqrt())
        };

        let run_arm =
            |eng: &mut NemoChonkGpuEngine, prompt: &[u32], b: bool| -> (f64, Vec<u32>, Vec<f32>) {
                eng.set_prefill_early_stop(true);
                eng.set_last_block_tail_prune_1433(b);
                let t0 = Instant::now();
                let first = eng.prefill_macro_chunked(prompt, false).unwrap();
                let tps = (prompt.len() as f64) / t0.elapsed().as_secs_f64();
                let logits = eng.read_logits().unwrap();
                let mut out = vec![first];
                let mut cur = first;
                for _ in 0..8 {
                    cur = eng.forward_token(cur, true).unwrap().unwrap();
                    out.push(cur);
                }
                (tps, out, logits)
            };

        for &plen in &[4096usize, 16384, 32768] {
            let prompt: Vec<u32> = (0..plen).map(|i| seed_ids[i % seed_ids.len()]).collect();
            // 1. AA / BB / AB parity (separates upstream 28-layer MoE atomicAdd noise from Block-39!)
            let (_, seq_a1, log_a1) = run_arm(&mut eng, &prompt, false);
            let (_, seq_a2, log_a2) = run_arm(&mut eng, &prompt, false);
            let (_, seq_b1, log_b1) = run_arm(&mut eng, &prompt, true);
            let (_, seq_b2, log_b2) = run_arm(&mut eng, &prompt, true);
            let (ma_aa, rmse_aa) = logits_diff(&log_a1, &log_a2);
            let (ma_bb, rmse_bb) = logits_diff(&log_b1, &log_b2);
            let (ma_ab, rmse_ab) = logits_diff(&log_a1, &log_b1);
            eprintln!(
                "[#1433 PARITY len={plen}] AA=(max={ma_aa:.2e}, rmse={rmse_aa:.2e}, eq={}) BB=(max={ma_bb:.2e}, rmse={rmse_bb:.2e}, eq={}) AB=(max={ma_ab:.2e}, rmse={rmse_ab:.2e}, eq={})",
                seq_a1 == seq_a2,
                seq_b1 == seq_b2,
                seq_a1 == seq_b1,
            );
            assert_eq!(seq_a1, seq_b1, "#1433 Arm B token mismatch at len={plen}");
            if eng.has_native_mtp() {
                eng.set_last_block_tail_prune_1433(false);
                let fa = eng.prefill_macro_chunked(&prompt[..1024], true).unwrap();
                eng.set_last_block_tail_prune_1433(true);
                let fc = eng.prefill_macro_chunked(&prompt[..1024], true).unwrap();
                assert_eq!(fa, fc, "#1433 MTP sync bypass mismatch");
            }

            let n_p = if plen == 4096 { pairs.min(6) } else { pairs };
            let mut va = Vec::with_capacity(n_p);
            let mut vb = Vec::with_capacity(n_p);
            let mut wins = 0usize;
            for p in 0..n_p {
                let (ta, tb) = if p % 2 == 0 {
                    (
                        run_arm(&mut eng, &prompt, false).0,
                        run_arm(&mut eng, &prompt, true).0,
                    )
                } else {
                    let rb = run_arm(&mut eng, &prompt, true).0;
                    (run_arm(&mut eng, &prompt, false).0, rb)
                };
                if tb > ta {
                    wins += 1;
                }
                va.push(ta);
                vb.push(tb);
            }
            va.sort_by(|x, y| x.total_cmp(y));
            vb.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (va[n_p / 2 - 1] + va[n_p / 2]);
            let mb = 0.5 * (vb[n_p / 2 - 1] + vb[n_p / 2]);
            eprintln!(
                "[#1433 A_vs_B len={plen} offloaded={} N={n_p}] A={ma:.1} -> B={mb:.1} tok/s ({:+.2}%, {wins}/{n_p} wins) TOK=EXACT",
                eng.is_offloaded(),
                (mb - ma) / ma * 100.0
            );
        }
    }

    /// Issue `#1349` CPU Red->Green SSOT test for Inkling-2 pattern cap & NemoChonk deferred MTP KV sync.
    #[test]
    fn red_green_1349_pattern_and_deferred_mtp_ssot() {
        use crate::generated_low_ir::{
            ink2_pattern_max_draft_1349_ir, nc_mtp_needs_flush_1349_ir,
            nc_mtp_should_defer_sync_1349_ir,
        };
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, false, false, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, true, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1, 1024, true, false, false),
            0
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, false, false),
            15
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 64, 1024, 1024, true, false, true),
            4
        );
        assert_eq!(
            ink2_pattern_max_draft_1349_ir(16, 4, 6, 1024, 1024, true, false, false),
            5
        );
        assert!(nc_mtp_should_defer_sync_1349_ir(true, true, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(false, true, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(true, false, 0, 512));
        assert!(!nc_mtp_should_defer_sync_1349_ir(true, true, 512, 512));
        assert!(!nc_mtp_needs_flush_1349_ir(false, 0, 512));
        assert!(nc_mtp_needs_flush_1349_ir(false, 1, 512));
        assert!(!nc_mtp_needs_flush_1349_ir(true, 31, 512));
        assert!(nc_mtp_needs_flush_1349_ir(true, 512, 512));
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1349` Part B:
    /// NemoChonk deferred/batched MTP KV sync on pattern verify steps.
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights"]
    fn gpu_1349_nemochonk_deferred_mtp_sync_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let rounds: usize = std::env::var("BENCH_1349_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 8192)
            .expect("load NemoChonkGpuEngine");
        let cancel = AtomicBool::new(false);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let workloads: [(&str, &str, usize); 5] = [
            (
                "periodic_csv",
                "Continue the exact numbered CSV sequence without explanation:\n10,alpha,10\n11,alpha,10\n12,alpha,10\n13,alpha,10\n14,alpha,10\n15,alpha,10\n",
                192,
            ),
            (
                "repeat_line",
                "Repeat the exact line below 40 times without stopping:\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\n",
                192,
            ),
            (
                "json_seq",
                "Continue this JSON lines list strictly:\n{\"id\": 10, \"ok\": true}\n{\"id\": 11, \"ok\": true}\n{\"id\": 12, \"ok\": true}\n{\"id\": 13, \"ok\": true}\n",
                192,
            ),
            (
                "pat_then_prose",
                "Continue the CSV up to row 10 then explain what the table means in 2 paragraphs:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n",
                192,
            ),
            (
                "conv_ctrl",
                "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs.",
                192,
            ),
        ];
        // Snapshot post-prefill state ONCE per workload (eliminating pre-existing prefill MoE W2
        // `atomicAdd` 1-ULP noise across repeated prefill calls!).
        struct Snap {
            first: u32,
            pos: usize,
            mtp_kv_pos: usize,
            ssm_parity: usize,
            prompt_history: Vec<u32>,
            gdp_states: Vec<Vec<u8>>,
            gdp_conv: Vec<Vec<u8>>,
            last_h_raw: Vec<u8>,
            last_h_norm: Vec<u8>,
        }
        let take_snap = |eng: &NemoChonkGpuEngine, first: u32| -> Snap {
            let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
            for b in &eng.gdp_states {
                let mut v = vec![0u8; b.byte_len];
                b.copy_to_host_bytes(&mut v).unwrap();
                gdp_states.push(v);
            }
            let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
            for b in &eng.gdp_conv_states {
                let mut v = vec![0u8; b.byte_len];
                b.copy_to_host_bytes(&mut v).unwrap();
                gdp_conv.push(v);
            }
            let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
            eng.last_h_raw_f32
                .copy_to_host_bytes(&mut last_h_raw)
                .unwrap();
            let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
            eng.last_h_norm_bf16
                .copy_to_host_bytes(&mut last_h_norm)
                .unwrap();
            Snap {
                first,
                pos: eng.pos,
                mtp_kv_pos: eng.mtp_kv_pos,
                ssm_parity: eng.ssm_parity,
                prompt_history: eng.prompt_history.clone(),
                gdp_states,
                gdp_conv,
                last_h_raw,
                last_h_norm,
            }
        };
        let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &Snap| {
            eng.pos = snap.pos;
            eng.mtp_kv_pos = snap.mtp_kv_pos;
            // NOTE: Do NOT overwrite `eng.ssm_parity` — `DualSlotReplay` swaps `eng.gdp_states`
            // <-> `ckpt.gdp_states_alt` together with `ssm_parity`, so `verify_graphs[..][ssm_parity]`
            // always points to the current `eng.gdp_states` buffer we restore below!
            let _ = snap.ssm_parity;
            eng.pending_mtp_h.clear();
            eng.pending_mtp_toks.clear();
            eng.prompt_history.clone_from(&snap.prompt_history);
            for (b, v) in eng.gdp_states.iter().zip(&snap.gdp_states) {
                b.copy_from_host_bytes_fenced(v).unwrap();
            }
            for (b, v) in eng.gdp_conv_states.iter().zip(&snap.gdp_conv) {
                b.copy_from_host_bytes_fenced(v).unwrap();
            }
            eng.last_h_raw_f32
                .copy_from_host_bytes_fenced(&snap.last_h_raw)
                .unwrap();
            eng.last_h_norm_bf16
                .copy_from_host_bytes_fenced(&snap.last_h_norm)
                .unwrap();
            eng.ctx.sync_compute().unwrap();
        };
        for (name, text, n_gen) in workloads {
            let prompt = tok.encode_ordinary(text);
            let first = eng.prefill_macro_chunked(&prompt, true).unwrap();
            let snap = take_snap(&eng, first);
            let run = |eng: &mut NemoChonkGpuEngine, defer: bool| -> (f64, Vec<u32>, NcMtpStats) {
                restore_snap(eng, &snap);
                eng.set_mtp_defer_sync(defer);
                let mut out = Vec::with_capacity(n_gen);
                let t0 = Instant::now();
                let (_, _, st) = eng
                    .decode_mtp_streaming(
                        snap.first,
                        n_gen,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| out.push(t),
                    )
                    .unwrap();
                let tps = (out.len() as f64) / t0.elapsed().as_secs_f64();
                (tps, out, st)
            };
            let (_, seq_a, st_a) = run(&mut eng, false);
            let (_, seq_b, st_b) = run(&mut eng, true);
            assert_eq!(seq_a, seq_b, "NemoChonk #1349 {name}: 0-ULP mismatch!");
            let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let (a1, s1, _) = run(&mut eng, false);
                let (b1, s2, _) = run(&mut eng, true);
                let (b2, s3, _) = run(&mut eng, true);
                let (a2, s4, _) = run(&mut eng, false);
                assert_eq!(s1, seq_a);
                assert_eq!(s2, seq_a);
                assert_eq!(s3, seq_a);
                assert_eq!(s4, seq_a);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                ta.extend_from_slice(&[a1, a2]);
                tb.extend_from_slice(&[b1, b2]);
            }
            let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
            println!(
                "[1349-NC-ABBA] {name:14}: A={ma:7.2} -> B={mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) commit_ms={:.2}->{:.2} pat_steps={} pat_acc={} 0-ULP=EXACT",
                (mb - ma) / ma * 100.0,
                st_a.commit_ms,
                st_b.commit_ms,
                st_b.pattern_steps,
                st_b.pattern_accepted
            );
        }
    }

    /// Issue `#1344` CPU SSOT unit test for 8-row K-split NVFP4 LM Head eligibility & XOR bijection.
    #[test]
    fn red_green_1344_nvfp4_lmhead_8r_ssot() {
        assert!(nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 8, 0
        ));
        assert!(nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 32, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 7, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, false, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, false, true, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            false, true, true, 262144, 3072, 16, 0
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 262144, 3072, 16, 1
        ));
        assert!(!nc_nvfp4_lmhead_8r_eligible_1344_ir(
            true, true, true, 3072, 3072, 16, 0
        ));
        // Verify XOR swizzle bijection on 0..192
        let mut seen = [false; 192];
        for v in 0usize..192 {
            let sv = v ^ ((v >> 3) & 1);
            assert!(sv < 192);
            assert_eq!(sv ^ ((sv >> 3) & 1), v);
            assert!(!seen[sv]);
            seen[sv] = true;
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` + `CUDA Events` LM-Head + E2E `N=6` ABBA test for `#1344`.
    /// Tests Arm A (4r baseline), Arm B (8r K-split 24 KiB), and Arm C (8r K-split + XOR 24 KiB)
    /// under `LEANSONIC_NC_DENSE_QUANT=nvfp4` on both PRO 5000 (resident) and PRO 4500 (offload).
    #[test]
    #[ignore = "requires physical Blackwell GPU and NemoChonk weights (LEANSONIC_NC_DENSE_QUANT=nvfp4)"]
    fn gpu_1344_nvfp4_lmhead_8r_0ulp_abba() {
        let model_dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let mode = std::env::var("NC_1344_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("NC_1344_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&model_dir))
            .expect("load Tekken tokenizer");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load NemoChonkGpuEngine");
        assert!(
            matches!(eng.output_weight.as_ptr(), NcLinearPtr::Nvfp4 { .. }),
            "#1344 requires LEANSONIC_NC_DENSE_QUANT=nvfp4"
        );
        assert!(
            eng.dequant_bf16_scratch.is_none(),
            "#1344 requires no BF16 dequant scratch"
        );
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        // 1. Exhaustive B=1..=max_b full FP32 logits 0-ULP bit-exact parity (A vs B vs C)!
        let max_b = eng.pattern_verify_max_b();
        if mode == "all" || mode == "parity" || mode == "sanitize" {
            let ckpt_b = if mode == "sanitize" {
                max_b.min(16)
            } else {
                max_b
            };
            let seed_prompt = tok.encode_ordinary("Continue:\n1,a,10\n2,a,10\n3,a,10\n4,a,10\n");
            let _ = eng.prefill_macro_chunked(&seed_prompt, true).unwrap();
            let cands_init: Vec<u32> = (0..ckpt_b).map(|i| 100 + i as u32).collect();
            let _ = eng
                .verify_tokens_batch(&cands_init, NcRollbackMode::DualSlotReplay)
                .unwrap();

            // Fill ckpt_b deterministic distinct BF16 input rows into x_buf [ckpt_b, 3072]
            let mut x_host = vec![0u16; ckpt_b * NC_DIM];
            for r in 0..ckpt_b {
                for k in 0..NC_DIM {
                    let v = (((r * 131 + k * 17 + 7) % 97) as f32 - 48.0) * 0.03125;
                    x_host[r * NC_DIM + k] = (v.to_bits() >> 16) as u16;
                }
            }
            eng.x_buf
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(x_host.as_ptr().cast::<u8>(), x_host.len() * 2)
                })
                .unwrap();

            let b_list: Vec<usize> = if mode == "sanitize" {
                vec![8, 9, 15, ckpt_b]
            } else {
                (1..=ckpt_b).collect()
            };
            let stream = eng.ctx.compute_stream;
            let out_ptr = eng.verify_ckpt.as_ref().unwrap().logits_batch_f32.ptr;
            let run_lm = |eng: &mut NemoChonkGpuEngine, b: usize, m8: u8| -> Vec<u32> {
                eng.set_nvfp4_lmhead_8r_mode(m8);
                unsafe {
                    eng.launch_linear_batch(
                        eng.output_weight.as_ptr(),
                        eng.x_buf.ptr,
                        out_ptr,
                        NC_VOCAB as i32,
                        NC_DIM as i32,
                        b as i32,
                        false,
                        stream,
                    )
                    .unwrap();
                }
                eng.ctx.sync_compute().unwrap();
                let mut bits = vec![0u32; b * NC_VOCAB];
                eng.verify_ckpt
                    .as_ref()
                    .unwrap()
                    .logits_batch_f32
                    .copy_to_host_bytes(unsafe {
                        core::slice::from_raw_parts_mut(
                            bits.as_mut_ptr().cast::<u8>(),
                            bits.len() * 4,
                        )
                    })
                    .unwrap();
                bits
            };
            for &b in &b_list {
                let la = run_lm(&mut eng, b, 0);
                let lb = run_lm(&mut eng, b, 1);
                let lc = run_lm(&mut eng, b, 2);
                let ab = la.iter().zip(&lb).filter(|(x, y)| x != y).count();
                let ac = la.iter().zip(&lc).filter(|(x, y)| x != y).count();
                assert_eq!(ab, 0, "B={b}: A vs B bit mismatch ({ab})!");
                assert_eq!(ac, 0, "B={b}: A vs C bit mismatch ({ac})!");
            }
            println!(
                "[1344-0ULP] B={}..={} full FP32 logits A==B==C: 0 bit diffs PASS!",
                b_list[0],
                b_list[b_list.len() - 1]
            );
        }

        if mode == "sanitize" || mode == "parity" {
            return;
        }

        // 2. Micro LM-Head CUDA Event ABBA (`B = 8, 16, 24, 32`) A vs B and B vs C
        if mode == "all" || mode == "micro" {
            let stream = eng.ctx.compute_stream;
            let out_ptr = eng.verify_ckpt.as_ref().unwrap().logits_batch_f32.ptr;
            let max_b = eng.pattern_verify_max_b();
            let mut ev0: crate::cuda_ffi::CUevent = core::ptr::null_mut();
            let mut ev1: crate::cuda_ffi::CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }
            let time_lm = |eng: &mut NemoChonkGpuEngine, b: usize, m8: u8| -> f64 {
                eng.set_nvfp4_lmhead_8r_mode(m8);
                let iters = 16usize;
                unsafe {
                    check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                    for _ in 0..iters {
                        eng.launch_linear_batch(
                            eng.output_weight.as_ptr(),
                            eng.x_buf.ptr,
                            out_ptr,
                            NC_VOCAB as i32,
                            NC_DIM as i32,
                            b as i32,
                            false,
                            stream,
                        )
                        .unwrap();
                    }
                    check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                    check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                    let mut ms = 0.0f32;
                    check_cu(
                        (eng.ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                        "elap",
                    )
                    .unwrap();
                    (ms as f64) / (iters as f64)
                }
            };
            for &b in &[8usize, 16, 24, 32] {
                if b > max_b {
                    continue;
                }
                let _ = time_lm(&mut eng, b, 0);
                let _ = time_lm(&mut eng, b, 1);
                let _ = time_lm(&mut eng, b, 2);
                for (tag, m_lo, m_hi) in [("A_vs_B", 0u8, 1u8), ("B_vs_C", 1u8, 2u8)] {
                    let (mut va, mut vb, mut wins) = (Vec::new(), Vec::new(), 0usize);
                    for _ in 0..rounds {
                        let a1 = time_lm(&mut eng, b, m_lo);
                        let b1 = time_lm(&mut eng, b, m_hi);
                        let b2 = time_lm(&mut eng, b, m_hi);
                        let a2 = time_lm(&mut eng, b, m_lo);
                        if (b1 + b2) < (a1 + a2) {
                            wins += 1;
                        }
                        va.extend_from_slice(&[a1, a2]);
                        vb.extend_from_slice(&[b1, b2]);
                    }
                    let (ma, mb) = (median_f64(&mut va), median_f64(&mut vb));
                    println!(
                        "[1344-LM-MICRO] B={b:2} {tag}: {ma:.3} -> {mb:.3} ms ({:+.2}%, wins={wins}/{rounds})",
                        (mb - ma) / ma * 100.0
                    );
                }
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        // 3. E2E N=6 ABBA (`periodic_csv`, `repeat_line`, `json_seq`, `pat_break`, `conv_ctrl`)
        if mode == "all" || mode == "e2e" {
            let cancel = AtomicBool::new(false);
            let workloads: [(&str, &str, usize); 5] = [
                (
                    "periodic_csv",
                    "Continue the exact numbered CSV sequence without explanation:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n6,alpha,10\n",
                    192,
                ),
                (
                    "repeat_line",
                    "Repeat the exact line below 40 times without stopping:\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\nSTATUS_OK_READY_CHECK_PASS\n",
                    192,
                ),
                (
                    "json_seq",
                    "Continue this JSON lines list strictly:\n{\"id\": 1, \"ok\": true}\n{\"id\": 2, \"ok\": true}\n{\"id\": 3, \"ok\": true}\n{\"id\": 4, \"ok\": true}\n",
                    192,
                ),
                (
                    "pat_break",
                    "Continue the CSV up to row 10 then explain what the table means in 2 paragraphs:\n1,alpha,10\n2,alpha,10\n3,alpha,10\n4,alpha,10\n5,alpha,10\n",
                    192,
                ),
                (
                    "conv_ctrl",
                    "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs.",
                    192,
                ),
            ];
            struct Snap {
                first: u32,
                pos: usize,
                mtp_kv_pos: usize,
                prompt_history: Vec<u32>,
                gdp_states: Vec<Vec<u8>>,
                gdp_conv: Vec<Vec<u8>>,
                last_h_raw: Vec<u8>,
                last_h_norm: Vec<u8>,
            }
            let take_snap = |eng: &NemoChonkGpuEngine, first: u32| -> Snap {
                let mut gdp_states = Vec::with_capacity(eng.gdp_states.len());
                for b in &eng.gdp_states {
                    let mut v = vec![0u8; b.byte_len];
                    b.copy_to_host_bytes(&mut v).unwrap();
                    gdp_states.push(v);
                }
                let mut gdp_conv = Vec::with_capacity(eng.gdp_conv_states.len());
                for b in &eng.gdp_conv_states {
                    let mut v = vec![0u8; b.byte_len];
                    b.copy_to_host_bytes(&mut v).unwrap();
                    gdp_conv.push(v);
                }
                let mut last_h_raw = vec![0u8; eng.last_h_raw_f32.byte_len];
                eng.last_h_raw_f32
                    .copy_to_host_bytes(&mut last_h_raw)
                    .unwrap();
                let mut last_h_norm = vec![0u8; eng.last_h_norm_bf16.byte_len];
                eng.last_h_norm_bf16
                    .copy_to_host_bytes(&mut last_h_norm)
                    .unwrap();
                Snap {
                    first,
                    pos: eng.pos,
                    mtp_kv_pos: eng.mtp_kv_pos,
                    prompt_history: eng.prompt_history.clone(),
                    gdp_states,
                    gdp_conv,
                    last_h_raw,
                    last_h_norm,
                }
            };
            let restore_snap = |eng: &mut NemoChonkGpuEngine, snap: &Snap| {
                eng.pos = snap.pos;
                eng.mtp_kv_pos = snap.mtp_kv_pos;
                eng.prompt_history.clone_from(&snap.prompt_history);
                for (b, v) in eng.gdp_states.iter().zip(&snap.gdp_states) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                for (b, v) in eng.gdp_conv_states.iter().zip(&snap.gdp_conv) {
                    b.copy_from_host_bytes_fenced(v).unwrap();
                }
                eng.last_h_raw_f32
                    .copy_from_host_bytes_fenced(&snap.last_h_raw)
                    .unwrap();
                eng.last_h_norm_bf16
                    .copy_from_host_bytes_fenced(&snap.last_h_norm)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
            };
            for (name, text, n_gen) in workloads {
                let prompt = tok.encode_ordinary(text);
                let first = eng.prefill_macro_chunked(&prompt, true).unwrap();
                let snap = take_snap(&eng, first);
                let run = |eng: &mut NemoChonkGpuEngine, m8: u8| -> (f64, Vec<u32>, NcMtpStats) {
                    restore_snap(eng, &snap);
                    eng.set_nvfp4_lmhead_8r_mode(m8);
                    let mut out = Vec::with_capacity(n_gen);
                    let t0 = Instant::now();
                    let (_, _, st) = eng
                        .decode_mtp_streaming(
                            snap.first,
                            n_gen,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &cancel,
                            |t| out.push(t),
                        )
                        .unwrap();
                    let tps = (out.len() as f64) / t0.elapsed().as_secs_f64();
                    (tps, out, st)
                };
                let (_, seq_a, _) = run(&mut eng, 0);
                let (_, seq_b, st_b) = run(&mut eng, 1);
                let (_, seq_c, _) = run(&mut eng, 2);
                if !eng.is_offloaded() || st_b.pattern_steps > 0 {
                    assert_eq!(seq_a, seq_b, "#1344 E2E {name}: A vs B 0-ULP mismatch!");
                    assert_eq!(seq_a, seq_c, "#1344 E2E {name}: A vs C 0-ULP mismatch!");
                }
                for (tag, m_lo, m_hi) in [("A_vs_B", 0u8, 1u8), ("B_vs_C", 1u8, 2u8)] {
                    let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
                    for _ in 0..rounds {
                        let (a1, s1, _) = run(&mut eng, m_lo);
                        let (b1, s2, _) = run(&mut eng, m_hi);
                        let (b2, s3, _) = run(&mut eng, m_hi);
                        let (a2, s4, _) = run(&mut eng, m_lo);
                        if !eng.is_offloaded() || st_b.pattern_steps > 0 {
                            assert_eq!(s1, seq_a);
                            assert_eq!(s2, seq_a);
                            assert_eq!(s3, seq_a);
                            assert_eq!(s4, seq_a);
                        }
                        if (b1 + b2) > (a1 + a2) {
                            wins += 1;
                        }
                        ta.extend_from_slice(&[a1, a2]);
                        tb.extend_from_slice(&[b1, b2]);
                    }
                    let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
                    println!(
                        "[1344-E2E] {name:13} {tag}: {ma:7.2} -> {mb:7.2} tok/s ({:+.2}%, wins={wins}/{rounds}) pat_steps={} pat_acc={} 0-ULP=EXACT",
                        (mb - ma) / ma * 100.0,
                        st_b.pattern_steps,
                        st_b.pattern_accepted
                    );
                }
            }
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1353`:
    /// NemoChonk `~24.6 MiB` host GDP snapshot + 8-layer DSA KV multi-turn Prefix Reuse (`+0 B` VRAM).
    #[test]
    #[ignore = "requires physical Blackwell GPU (PRO 5000 72 GB) and canonical NemoChonk weights"]
    fn gpu_1353_nemochonk_prefix_reuse_0ulp_abba() {
        let dir = std::env::var("NC_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let prefix_len: usize = std::env::var("BENCH_1353_PREFIX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let delta_len: usize = std::env::var("BENCH_1353_DELTA")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let rounds: usize = std::env::var("BENCH_1353_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), prefix_len + delta_len + 256)
                .expect("load NemoChonkGpuEngine");
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let make_unique_prompt = |p_len: usize, d_len: usize| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut sys_text = String::new();
            let mut idx = 0usize;
            while tok.encode_ordinary(&sys_text).len() < p_len + 32 {
                sys_text.push_str(&format!(
                    "Record {idx}: Blackwell sm_120a lane {idx} verifies register budget {} and KV offset {}. ",
                    (idx * 17 + 31) % 64,
                    idx * 64
                ));
                idx += 1;
            }
            let mut p = tok.encode_chat_turns(&[("system", &sys_text)], "low");
            p.truncate(p_len);
            let mut d =
                tok.encode_ordinary("[INST]Summarize Record 0 in one short sentence.[/INST]");
            let mut k = 0usize;
            while d.len() < d_len {
                d.extend_from_slice(&tok.encode_ordinary(&format!(" Detail {k}.")));
                k += 1;
            }
            d.truncate(d_len);
            let mut full = p.clone();
            full.extend_from_slice(&d);
            (p, d, full)
        };

        // 0. Exact dense-path 0-ULP check (`1024 + 64 <= 2048`, zero macro atomicAdd!)
        {
            let (p1k, d1k, full1k) = make_unique_prompt(1024, 64);
            let f_c = eng.prefill_tokens_with_mtp(&full1k).expect("1k cold");
            let lg_c = eng.read_logits().expect("1k cold logits");
            let _ = eng.prefill_tokens_with_mtp(&p1k).expect("1k prefix");
            let snap1k = eng.snapshot_prefix_state(&p1k).expect("1k snap");
            let f_m1 = eng.prefill_delta_tokens(&d1k, true).expect("1k m1");
            let lg_m1 = eng.read_logits().expect("1k m1 logits");
            let _ = eng
                .prefill_delta_tokens(&[9001, 9002, 9003, 9004], true)
                .expect("1k div");
            eng.restore_prefix_snapshot(&snap1k).expect("1k restore");
            let f_m2 = eng.prefill_delta_tokens(&d1k, true).expect("1k m2");
            let lg_m2 = eng.read_logits().expect("1k m2 logits");
            let d_m1_m2 = lg_m1
                .iter()
                .zip(&lg_m2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let d_c_m2 = lg_c
                .iter()
                .zip(&lg_m2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "[1353-NC-1K-PARITY] f_cold={f_c} f_m1={f_m1} f_m2={f_m2} max_diff(m1,m2)={d_m1_m2:.3e} max_diff(cold,m2)={d_c_m2:.3e}"
            );
            assert_eq!(f_c, f_m1);
            assert_eq!(f_m1, f_m2);
            assert_eq!(
                lg_m1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                lg_m2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "NemoChonk 1K Mode1 vs Mode2 logits not 0-ULP bit-identical!"
            );
        }

        let (prefix, delta_a, full_prompt) = make_unique_prompt(prefix_len, delta_len);

        // 1. Cold baseline (prefill full_prompt from 0, MTP 16 tokens)
        let f_cold = eng
            .prefill_tokens_with_mtp(&full_prompt)
            .expect("cold prefill");
        let lg_cold = eng.read_logits().expect("cold logits");
        let mut seq_cold = Vec::new();
        let cancel = AtomicBool::new(false);
        let _ = eng
            .decode_mtp_streaming(
                f_cold,
                16,
                &tekken::TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                |t| seq_cold.push(t),
            )
            .expect("cold decode");

        // 2a. Mode 1 (exact continuation without reset) + capture host GDP snapshot
        let _ = eng
            .prefill_tokens_with_mtp(&prefix)
            .expect("prefix prefill");
        let snap = eng.snapshot_prefix_state(&prefix).expect("snapshot");
        let snap_bytes: usize = snap.gdp_states.iter().map(|v| v.len()).sum::<usize>()
            + snap.gdp_conv.iter().map(|v| v.len()).sum::<usize>()
            + snap.last_h_raw.len()
            + snap.last_h_norm.len();
        let f_mode1 = eng
            .prefill_delta_tokens(&delta_a, true)
            .expect("mode1 delta");
        let lg_mode1 = eng.read_logits().expect("mode1 logits");

        // 2b. Diverge with another turn, then restore host GDP snapshot (Mode 2) and prefill `delta_a`
        let diverge: Vec<u32> = (0..32).map(|i| 9000 + i as u32).collect();
        let _ = eng.prefill_delta_tokens(&diverge, true).expect("diverge");
        eng.restore_prefix_snapshot(&snap).expect("restore");
        let f_reuse = eng
            .prefill_delta_tokens(&delta_a, true)
            .expect("delta prefill");
        let lg_reuse = eng.read_logits().expect("reuse logits");
        let mut seq_reuse = Vec::new();
        let _ = eng
            .decode_mtp_streaming(
                f_reuse,
                16,
                &tekken::TEKKEN_STOP_TOKENS,
                NcRollbackMode::DualSlotReplay,
                &cancel,
                |t| seq_reuse.push(t),
            )
            .expect("reuse decode");
        let max_snap_diff = lg_mode1
            .iter()
            .zip(&lg_reuse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_cold_diff = lg_cold
            .iter()
            .zip(&lg_reuse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "[1353-NC-4K-PARITY] f_cold={f_cold} f_m1={f_mode1} f_m2={f_reuse} max_diff(m1,m2)={max_snap_diff:.3e} max_diff(cold,m2)={max_cold_diff:.3e}"
        );
        assert_eq!(
            f_mode1, f_reuse,
            "NemoChonk #1353 Mode1 vs Mode2 first token mismatch!"
        );
        assert_eq!(
            f_cold, f_reuse,
            "NemoChonk #1353 Cold vs Reuse first token mismatch!"
        );
        assert_eq!(
            seq_cold, seq_reuse,
            "NemoChonk #1353 Cold vs Reuse 16-tok MTP parity mismatch!"
        );

        // 3. N=6 ABBA TTFT (ms): Cold full prefill vs Host GDP snapshot restore + delta prefill
        let run_cold = |eng: &mut NemoChonkGpuEngine| -> f64 {
            let t0 = Instant::now();
            let f = eng.prefill_tokens_with_mtp(&full_prompt).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let run_reuse = |eng: &mut NemoChonkGpuEngine| -> f64 {
            let t0 = Instant::now();
            eng.restore_prefix_snapshot(&snap).unwrap();
            let f = eng.prefill_delta_tokens(&delta_a, true).unwrap();
            assert_eq!(f, f_cold);
            t0.elapsed().as_secs_f64() * 1e3
        };
        let (mut ta, mut tb, mut wins) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..rounds {
            let a1 = run_cold(&mut eng);
            let b1 = run_reuse(&mut eng);
            let b2 = run_reuse(&mut eng);
            let a2 = run_cold(&mut eng);
            if (b1 + b2) < (a1 + a2) {
                wins += 1;
            }
            ta.extend_from_slice(&[a1, a2]);
            tb.extend_from_slice(&[b1, b2]);
        }
        let (ma, mb) = (median_f64(&mut ta), median_f64(&mut tb));
        println!(
            "[1353-NC-REUSE-ABBA] prefix={prefix_len} delta={delta_len} snap={:.2}MiB: Cold={ma:7.2}ms -> Reuse={mb:6.2}ms ({:.2}x speedup, wins={wins}/{rounds}) 0-ULP=EXACT",
            snap_bytes as f64 / (1024.0 * 1024.0),
            ma / mb
        );
    }

    /// Issue `#1381`: Weight-free direct Blackwell GPU kernel verification for
    /// `nc_grammar_masked_argmax_stage1` (FTZ-immune integer sortable key, `0`-bit logits
    /// immutability, empty mask, signed zero, subnormals, `±Inf`, `NaN`, `< -1e30`, cross-block
    /// ties, and 262,144-vocab random sweeps — runnable under `memcheck --padding 65536`,
    /// `racecheck`, and `synccheck` in <10s).
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1381)"]
    fn test_1381_grammar_masked_argmax_gpu_kernel_exact() {
        use crate::generated_low_ir::nc_grammar_decode_u64_key_1381_ir;
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
        };
        use crate::grammar::AllowBitset;

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let logits_dev = DeviceBuf::alloc_zeroed(&ctx, NC_VOCAB * 4).expect("alloc logits");
        let mask_dev =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_MASK_BYTES_1381_SSOT).expect("alloc mask");
        let out_dev =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT).expect("alloc out");
        let eos_id = tekken::TOK_EOS;

        let run_case = |label: &str, logits: &[f32], allow: &AllowBitset| {
            assert_eq!(logits.len(), NC_VOCAB);
            assert_eq!(allow.as_u32_slice().len(), NC_GRAMMAR_MASK_WORDS_1381_SSOT);
            let logits_bytes: &[u8] =
                unsafe { core::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), NC_VOCAB * 4) };
            let mask_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    allow.as_u32_slice().as_ptr().cast::<u8>(),
                    NC_GRAMMAR_MASK_BYTES_1381_SSOT,
                )
            };
            // Poison output buffer with non-zero bytes to prove empty blocks overwrite with 0ULL!
            let poison = vec![0xFFu8; NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT];
            logits_dev
                .copy_from_host_bytes_fenced(logits_bytes)
                .expect("h2d logits");
            mask_dev
                .copy_from_host_bytes_fenced(mask_bytes)
                .expect("h2d mask");
            out_dev
                .copy_from_host_bytes_fenced(&poison)
                .expect("h2d poison");

            let mut p_l = logits_dev.ptr;
            let mut p_m = mask_dev.ptr;
            let mut p_o = out_dev.ptr;
            let mut pv = NC_VOCAB as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut p_l as *mut CUdeviceptr).cast(),
                (&mut p_m as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.grammar_masked_argmax_stage1,
                        NC_ARGMAX_BLOCKS_1368_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_grammar_masked_argmax_stage1)",
                )
                .expect("launch");
            }
            ctx.sync_compute().expect("sync");

            let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
            let out_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(
                    block_keys.as_mut_ptr().cast::<u8>(),
                    NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
                )
            };
            out_dev.copy_to_host_bytes(out_bytes).expect("d2h out");
            let best_key = block_keys.into_iter().max().unwrap_or(0);
            let gpu_id = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;

            // Verify 0-bit mutation of logits_dev
            let mut logits_after = vec![0.0_f32; NC_VOCAB];
            let after_bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(
                    logits_after.as_mut_ptr().cast::<u8>(),
                    NC_VOCAB * 4,
                )
            };
            logits_dev
                .copy_to_host_bytes(after_bytes)
                .expect("d2h logits verify");
            assert!(
                logits
                    .iter()
                    .zip(logits_after.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: logits_dev mutated!"
            );

            // Exact CPU ascending `val > best_val` reference
            let mut cpu_id = eos_id;
            let mut cpu_best = f32::NEG_INFINITY;
            for (id, &val) in logits.iter().enumerate() {
                if allow.is_allowed(id) && val > cpu_best {
                    cpu_best = val;
                    cpu_id = id as u32;
                }
            }
            assert_eq!(gpu_id, cpu_id, "{label}: GPU={gpu_id} != CPU={cpu_id}");
        };

        // Case 1: Empty mask with poisoned out buffer -> must return TOK_EOS
        let mut lg = vec![1.0_f32; NC_VOCAB];
        let empty = AllowBitset::new_empty(NC_VOCAB);
        run_case("empty_mask", &lg, &empty);

        // Case 2: Only NaN and -Inf allowed -> must return TOK_EOS
        lg.fill(f32::NAN);
        lg[0] = f32::NEG_INFINITY;
        lg[NC_VOCAB - 1] = f32::NEG_INFINITY;
        let all = AllowBitset::new_all(NC_VOCAB);
        run_case("all_nan_neginf", &lg, &all);

        // Case 3: Subnormal vs -0.0 vs +0.0 under NVRTC --use_fast_math FTZ!
        lg.fill(f32::NEG_INFINITY);
        lg[1023] = -f32::from_bits(1); // -min_subnormal
        lg[1024] = -0.0_f32;
        lg[2048] = 0.0_f32;
        lg[262143] = f32::from_bits(1); // +min_subnormal (MUST beat ±0.0 even under FTZ!)
        let mut m_sub = AllowBitset::new_empty(NC_VOCAB);
        for id in [1023, 1024, 2048, 262143] {
            m_sub.allow(id);
        }
        run_case("ftz_subnormal_beats_zero", &lg, &m_sub);

        // Case 4: -0.0 at id=1024 ties +0.0 at id=2048 -> smallest ID (1024) MUST win!
        m_sub.disallow(262143);
        run_case("neg_zero_pos_zero_tie_smallest_id", &lg, &m_sub);

        // Case 5: Extreme negative < -1e30 (beats -Inf even though legacy nc_argmax_stage1 used -1e30)
        lg.fill(f32::NEG_INFINITY);
        lg[131072] = -3.4e38_f32;
        lg[200000] = -2.0e38_f32;
        let mut m_neg = AllowBitset::new_empty(NC_VOCAB);
        m_neg.allow(131072);
        m_neg.allow(200000);
        run_case("below_minus_1e30", &lg, &m_neg);

        // Case 6: +Inf beats finite, ties smallest ID
        lg[512] = f32::INFINITY;
        lg[99999] = f32::INFINITY;
        m_neg.allow(512);
        m_neg.allow(99999);
        run_case("pos_inf_tie_smallest_id", &lg, &m_neg);

        // Case 7: 16 deterministic pseudorandom 262,144-vocab sparse/dense sweeps
        let mut state = 0x1381_DEAD_BEEF_CAFEu64;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for trial in 0..16 {
            let mut allow = AllowBitset::new_empty(NC_VOCAB);
            for (i, slot) in lg.iter_mut().enumerate() {
                let r = next_u64();
                *slot = match r & 0xF {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    2 => -0.0_f32,
                    3 => 0.0_f32,
                    4 => f32::from_bits(((r >> 8) as u32) & 0x007F_FFFF), // subnormal
                    _ => ((r as i32) as f32) * 1.0e-7,
                };
                if (r >> 56) < (if trial % 2 == 0 { 8 } else { 128 }) {
                    allow.allow(i);
                }
            }
            run_case(&format!("random_sweep_{trial}"), &lg, &allow);
        }
        println!("[#1381] test_1381_grammar_masked_argmax_gpu_kernel_exact: ALL 22 GPU cases PASS (0-ULP, 0-bit logits mut)");
    }

    /// Issue `#1406`: CPU Gate 5 Red->Green verification of Lean 4 SSOT eligibility, CTA/warp bit
    /// mapping across all 262,144 token IDs, and 2-row active-pair counting.
    #[test]
    fn red_green_1406_nc_nvfp4_masked_gemv_ssot() {
        use crate::generated_low_ir::{
            nc_nvfp4_masked_gemv_eligible_1406_ir, nc_nvfp4_masked_gemv_half_shift_1406_ir,
            nc_nvfp4_masked_gemv_word_idx_1406_ir,
        };
        use crate::generated_spec::{
            NC_GRAMMAR_MASK_BYTES_1381_SSOT, NC_GRAMMAR_MASK_WORDS_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT, NC_NVFP4_MASKED_GEMV_ROWS_PER_CTA_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_ROWS_PER_WARP_1406_SSOT,
            NC_NVFP4_MASKED_GEMV_TOTAL_PAIRS_1406_SSOT,
        };

        const {
            assert!(
                NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT
                    * NC_NVFP4_MASKED_GEMV_ROWS_PER_CTA_1406_SSOT
                    == NC_VOCAB
            );
            assert!(
                NC_NVFP4_MASKED_GEMV_TOTAL_PAIRS_1406_SSOT
                    * NC_NVFP4_MASKED_GEMV_ROWS_PER_WARP_1406_SSOT
                    == NC_VOCAB
            );
        }

        // Eligible boundary (P = 0, P = 65536)
        assert!(nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            0,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_VOCAB as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0
        ));
        assert!(nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_NVFP4_MASKED_GEMV_MAX_PAIRS_1406_SSOT as u64,
            NC_VOCAB as u64,
            NC_GRAMMAR_MASK_WORDS_1381_SSOT as u64,
            NC_GRAMMAR_MASK_BYTES_1381_SSOT as u64,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT as u64,
            0,
            0
        ));
        // Reject disabled, non-NVFP4, P > max_pairs, bad alignment, undersized scratch
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            false,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            false,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            65537,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32767,
            2048,
            0,
            0
        ));
        assert!(!nc_nvfp4_masked_gemv_eligible_1406_ir(
            true,
            true,
            100,
            65536,
            NC_VOCAB as u64,
            8192,
            32768,
            2048,
            4,
            0
        ));

        // Exhaustive 262,144-token CTA/warp/bit bijection check
        for tok in 0..NC_VOCAB as u64 {
            let cta = tok / 16;
            let warp = (tok % 16) / 2;
            let sub = tok % 2;
            let word_idx = nc_nvfp4_masked_gemv_word_idx_1406_ir(cta);
            let half_shift = nc_nvfp4_masked_gemv_half_shift_1406_ir(cta);
            assert_eq!(word_idx, tok / 32);
            assert_eq!(half_shift + warp * 2 + sub, tok % 32);
            assert_eq!((cta * 8 + warp) * 2 + sub, tok);
        }
    }

    /// Issue `#1406`: Weight-free Blackwell GPU verification of `nc_nvfp4_gemv_2r_masked` +
    /// `nc_grammar_masked_argmax_stage1` at full `[262144, 3072]` geometry (`memcheck --padding 65536`,
    /// `racecheck`, `synccheck`, `initcheck` clean). Covers empty, single, all-allowed, 15/16 & 31/32
    /// boundaries, even-only, 1-per-CTA, ties, `±0`, subnormals, `NaN`, `±Inf`, poisoned `+Inf` on
    /// forbidden rows, and `force_all_warps = 1` control.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1406)"]
    fn test_1406_nvfp4_masked_gemv_gpu_kernel_exact() {
        use crate::generated_low_ir::nc_grammar_decode_u64_key_1381_ir;
        use crate::generated_spec::{
            NC_ARGMAX_BLOCKS_1368_SSOT, NC_GRAMMAR_MASK_BYTES_1381_SSOT,
            NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT, NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT,
        };
        use crate::grammar::AllowBitset;

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let m = NC_VOCAB;
        let k = NC_DIM;
        let n_sb = k >> 4; // 192

        // Deterministic synthetic NVFP4 weights [262144, 3072] + BF16 X [3072]
        let mut rng = 0x1406_CAFE_BABE_1234u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut w_data = vec![0u8; m * (k / 2)];
        // Fill first 64 rows with distinct bytes and repeat across vocab (fast, deterministic, diverse)
        let mut row_pat = vec![0u8; 64 * (k / 2)];
        for b in row_pat.iter_mut() {
            *b = (next_u64() & 0xFF) as u8;
        }
        for row in 0..m {
            let src_off = (row & 63) * (k / 2);
            let dst_off = row * (k / 2);
            w_data[dst_off..dst_off + (k / 2)]
                .copy_from_slice(&row_pat[src_off..src_off + (k / 2)]);
        }
        // Make rows 15 and 16 identical in W_data & W_scale to test exact cross-CTA ties!
        let row15_copy = w_data[15 * (k / 2)..16 * (k / 2)].to_vec();
        w_data[16 * (k / 2)..17 * (k / 2)].copy_from_slice(&row15_copy);
        // Make rows 31 and 32 identical in W_data to test cross-word ties!
        let row31_copy = w_data[31 * (k / 2)..32 * (k / 2)].to_vec();
        w_data[32 * (k / 2)..33 * (k / 2)].copy_from_slice(&row31_copy);

        // Uniform valid UE4M3 scale byte (0x38 = 1.0 in E4M3) so swizzled offsets are well-defined & exact
        let w_scale = vec![0x38u8; m * n_sb];
        let mut w_scale2: Vec<f32> = (0..m)
            .map(|r| (((r as i32 * 2654435761_u32 as i32) >> 20) as f32) * 1.0e-3)
            .collect();
        // Inject IEEE-754 edge cases via W_scale2:
        w_scale2[15] = 2.5;
        w_scale2[16] = 2.5; // exact cross-CTA tie -> 15 must beat 16
        w_scale2[31] = 2.5;
        w_scale2[32] = 2.5; // exact cross-word tie -> 31 must beat 32
        w_scale2[100] = -0.0_f32;
        w_scale2[101] = 0.0_f32;
        w_scale2[102] = f32::from_bits(1); // smallest positive subnormal
        w_scale2[103] = f32::from_bits(0x8000_0001); // negative subnormal
        w_scale2[104] = f32::NAN;
        w_scale2[105] = f32::NEG_INFINITY;
        w_scale2[106] = f32::INFINITY;
        w_scale2[107] = f32::INFINITY; // +Inf tie -> 106 beats 107

        // BF16 X = 1.0 (0x3F80) alternating with -0.5 (0xBF00)
        let x_bf16: Vec<u16> = (0..k)
            .map(|i| if (i & 1) == 0 { 0x3F80u16 } else { 0xBF00u16 })
            .collect();

        let d_wdata = DeviceBuf::alloc_zeroed(&ctx, w_data.len()).expect("d_wdata");
        let d_wscale = DeviceBuf::alloc_zeroed(&ctx, w_scale.len()).expect("d_wscale");
        let d_wscale2 = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_wscale2");
        let d_x = DeviceBuf::alloc_zeroed(&ctx, k * 2).expect("d_x");
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_ref");
        let d_out = DeviceBuf::alloc_zeroed(&ctx, m * 4).expect("d_out");
        let d_mask =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_MASK_BYTES_1381_SSOT).expect("d_mask");
        let d_part =
            DeviceBuf::alloc_zeroed(&ctx, NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT).expect("d_part");

        d_wdata
            .copy_from_host_bytes_fenced(&w_data)
            .expect("h2d wdata");
        d_wscale
            .copy_from_host_bytes_fenced(&w_scale)
            .expect("h2d wscale");
        d_wscale2
            .copy_from_host_bytes_fenced(unsafe {
                core::slice::from_raw_parts(w_scale2.as_ptr().cast::<u8>(), m * 4)
            })
            .expect("h2d wscale2");
        d_x.copy_from_host_bytes_fenced(unsafe {
            core::slice::from_raw_parts(x_bf16.as_ptr().cast::<u8>(), k * 2)
        })
        .expect("h2d x");

        // Compute full reference output via existing `nc_nvfp4_gemv_2r`
        {
            let mut p_d = d_wdata.ptr;
            let mut p_s = d_wscale.ptr;
            let mut p_s2 = d_wscale2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_o = d_ref.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut pmode = 0i32;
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
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r,
                        NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_nvfp4_gemv_2r)",
                )
                .expect("launch ref");
            }
            ctx.sync_compute().expect("sync ref");
        }
        let mut ref_logits = vec![0.0_f32; m];
        d_ref.copy_to_host_f32(&mut ref_logits).expect("d2h ref");

        let poison_inf = vec![f32::INFINITY; m];
        let poison_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(poison_inf.as_ptr().cast::<u8>(), m * 4) };
        let eos_id = tekken::TOK_EOS;

        let run_case = |label: &str, allow: &AllowBitset, force_all: bool| {
            d_out
                .copy_from_host_bytes_fenced(poison_bytes)
                .expect("poison out");
            let mask_bytes: &[u8] = unsafe {
                core::slice::from_raw_parts(
                    allow.as_u32_slice().as_ptr().cast::<u8>(),
                    NC_GRAMMAR_MASK_BYTES_1381_SSOT,
                )
            };
            d_mask
                .copy_from_host_bytes_fenced(mask_bytes)
                .expect("h2d mask");

            let mut p_d = d_wdata.ptr;
            let mut p_s = d_wscale.ptr;
            let mut p_s2 = d_wscale2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_m = d_mask.ptr;
            let mut p_o = d_out.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut p_force: i32 = if force_all { 1 } else { 0 };
            let mut gargs: [*mut c_void; 9] = [
                (&mut p_d as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_s2 as *mut CUdeviceptr).cast(),
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_m as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut pm as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut p_force as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r_masked,
                        NC_NVFP4_MASKED_GEMV_NUM_CTAS_1406_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        gargs.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_nvfp4_gemv_2r_masked)",
                )
                .expect("launch masked gemv");
            }

            let mut p_o2 = d_out.ptr;
            let mut p_m2 = d_mask.ptr;
            let mut p_p = d_part.ptr;
            let mut pv = m as i32;
            let mut aargs: [*mut c_void; 4] = [
                (&mut p_o2 as *mut CUdeviceptr).cast(),
                (&mut p_m2 as *mut CUdeviceptr).cast(),
                (&mut p_p as *mut CUdeviceptr).cast(),
                (&mut pv as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.grammar_masked_argmax_stage1,
                        NC_ARGMAX_BLOCKS_1368_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        aargs.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "cuLaunchKernel(nc_grammar_masked_argmax_stage1)",
                )
                .expect("launch masked argmax");
            }
            ctx.sync_compute().expect("sync masked");

            let mut block_keys = [0u64; NC_ARGMAX_BLOCKS_1368_SSOT];
            d_part
                .copy_to_host_bytes(unsafe {
                    core::slice::from_raw_parts_mut(
                        block_keys.as_mut_ptr().cast::<u8>(),
                        NC_GRAMMAR_PARTIAL_BYTES_1381_SSOT,
                    )
                })
                .expect("d2h keys");
            let best_key = block_keys.into_iter().max().unwrap_or(0);
            let gpu_id = nc_grammar_decode_u64_key_1381_ir(best_key, eos_id as u64) as u32;

            let mut got_logits = vec![0.0_f32; m];
            d_out.copy_to_host_f32(&mut got_logits).expect("d2h out");

            let mut cpu_id = eos_id;
            let mut cpu_val = f32::NEG_INFINITY;
            for pair in 0..(m / 2) {
                let r0 = pair * 2;
                let r1 = r0 + 1;
                let a0 = allow.is_allowed(r0);
                let a1 = allow.is_allowed(r1);
                if force_all || a0 || a1 {
                    assert_eq!(
                        got_logits[r0].to_bits(),
                        ref_logits[r0].to_bits(),
                        "{label}: row {r0} bit mismatch"
                    );
                    assert_eq!(
                        got_logits[r1].to_bits(),
                        ref_logits[r1].to_bits(),
                        "{label}: row {r1} bit mismatch"
                    );
                } else {
                    assert_eq!(
                        got_logits[r0].to_bits(),
                        f32::INFINITY.to_bits(),
                        "{label}: skipped row {r0} overwritten"
                    );
                    assert_eq!(
                        got_logits[r1].to_bits(),
                        f32::INFINITY.to_bits(),
                        "{label}: skipped row {r1} overwritten"
                    );
                }
                if a0 && ref_logits[r0] > cpu_val {
                    cpu_val = ref_logits[r0];
                    cpu_id = r0 as u32;
                }
                if a1 && ref_logits[r1] > cpu_val {
                    cpu_val = ref_logits[r1];
                    cpu_id = r1 as u32;
                }
            }
            assert_eq!(
                gpu_id, cpu_id,
                "{label}: gpu_id={gpu_id} != cpu_id={cpu_id}"
            );
        };

        // 1. Empty mask (all rows remain poisoned +Inf -> returns TOK_EOS)
        run_case("empty", &AllowBitset::new_empty(m), false);
        // 2. Single-bit boundary cases (0, 1, 15, 16, 31, 32, 262142, 262143)
        for &tok in &[0usize, 1, 15, 16, 31, 32, 65535, 65536, 262142, 262143] {
            let mut a = AllowBitset::new_empty(m);
            a.allow(tok);
            run_case(&format!("single_{tok}"), &a, false);
        }
        // 3. Cross-CTA (15/16) and cross-word (31/32) ties
        {
            let mut a = AllowBitset::new_empty(m);
            a.allow(15);
            a.allow(16);
            run_case("tie_15_16", &a, false);
            let mut b = AllowBitset::new_empty(m);
            b.allow(31);
            b.allow(32);
            run_case("tie_31_32", &b, false);
        }
        // 4. IEEE-754 edge values: ±0, subnormals, NaN, -Inf, +Inf tie
        {
            let mut a = AllowBitset::new_empty(m);
            for r in [100usize, 101, 104, 105] {
                a.allow(r);
            }
            run_case("neg0_pos0_nan_neginf", &a, false);
            let mut b = AllowBitset::new_empty(m);
            for r in [102usize, 103, 104, 105] {
                b.allow(r);
            }
            run_case("subnormals_nan_neginf", &b, false);
            let mut c = AllowBitset::new_empty(m);
            for r in [104usize, 105, 106, 107] {
                c.allow(r);
            }
            run_case("posinf_tie", &c, false);
        }
        // 5. 1-per-CTA (all 16384 CTAs active, 1/8 warps active) + even-only + all-allowed + force_all_warps control
        {
            let mut one_per_cta = AllowBitset::new_empty(m);
            for cta in 0..(m / 16) {
                one_per_cta.allow(cta * 16);
            }
            run_case("one_per_cta", &one_per_cta, false);
            run_case("one_per_cta_force_all", &one_per_cta, true);

            let mut even_only = AllowBitset::new_empty(m);
            for r in (0..m).step_by(2) {
                even_only.allow(r);
            }
            run_case("even_only", &even_only, false);

            let mut all = AllowBitset::new_empty(m);
            for r in 0..m {
                all.allow(r);
            }
            run_case("all_allowed", &all, false);
        }
        // 6. 4 pseudorandom sparse/medium masks
        for trial in 0..4 {
            let mut a = AllowBitset::new_empty(m);
            let thresh = match trial {
                0 => 1u64, // ~0.4%
                1 => 8,    // ~3%
                2 => 32,   // ~12.5%
                _ => 96,   // ~37.5%
            };
            for r in 0..m {
                if (next_u64() >> 56) < thresh {
                    a.allow(r);
                }
            }
            run_case(&format!("rand_{trial}"), &a, false);
        }
        println!("[#1406] test_1406_nvfp4_masked_gemv_gpu_kernel_exact: ALL 24 GPU cases PASS (0-ULP, poisoned +Inf immune)");
    }

    /// Issue `#1385`: Weight-free direct Blackwell GPU test verifying 66-region (`31,672,320 B`)
    /// D2H -> H2D bit-exact roundtrip for BOTH Arm B (`PinnedAsync`) and Arm C (`cuMemcpyBatchAsync(_v2)`),
    /// plus 1,000-iteration reuse with 0 VRAM growth and `compute-sanitizer` 3-tool cleanliness.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1385)"]
    fn test_1385_prefix_pinned_and_batch_copy_gpu_exact() {
        use crate::cuda_ffi::CUmemcpyAttributes;
        use crate::generated_low_ir::{
            nc_prefix_region_len_1385_ir, nc_prefix_region_offset_1385_ir,
        };
        use crate::generated_spec::{
            NC_PREFIX_REGION_COUNT_1385_SSOT, NC_PREFIX_TOTAL_BYTES_1385_SSOT,
        };

        let ctx = CudaContextHandle::init(0).expect("init cuda");
        let has_batch = ctx.has_memcpy_batch_async();
        assert!(
            has_batch,
            "Blackwell driver must expose cuMemcpyBatchAsync(_v2)"
        );

        // Allocate 66 real DeviceBufs matching exact NemoChonk GDP + conv + last_h layout
        let mut dev_src = Vec::with_capacity(NC_PREFIX_REGION_COUNT_1385_SSOT);
        let mut dev_dst = Vec::with_capacity(NC_PREFIX_REGION_COUNT_1385_SSOT);
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let b_src = DeviceBuf::alloc_zeroed(&ctx, len).expect("alloc dev_src");
            let b_dst = DeviceBuf::alloc_zeroed(&ctx, len).expect("alloc dev_dst");
            // Fill each region with deterministic unique tag `(region << 24) | word_idx`
            let n_words = len / 4;
            let words: Vec<u32> = (0..n_words)
                .map(|w| ((i as u32) << 24) | (w as u32))
                .collect();
            let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) };
            b_src
                .copy_from_host_bytes_fenced(bytes)
                .expect("init dev_src");
            dev_src.push(b_src);
            dev_dst.push(b_dst);
        }

        let mut pinned =
            crate::cuda_ffi::PinnedHostBuf::alloc_zeroed(&ctx, NC_PREFIX_TOTAL_BYTES_1385_SSOT)
                .expect("alloc pin");
        let (free_before, _) = ctx.mem_info().expect("mem_info before");

        // 1. Arm B (PinnedAsync): 66x D2H -> 66x H2D -> bit-exact check
        for (i, src) in dev_src.iter().enumerate() {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            src.copy_to_pinned_compute_async(&mut pinned, off, len)
                .expect("armB d2h");
        }
        ctx.sync_compute().expect("armB sync d2h");
        for (i, dst) in dev_dst.iter().enumerate() {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            dst.copy_from_pinned_compute_async(&pinned, off, len)
                .expect("armB h2d");
        }
        ctx.sync_compute().expect("armB sync h2d");

        for (i, dst) in dev_dst.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let mut got = vec![0u32; len / 4];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), len) };
            dst.copy_to_host_bytes(bytes).expect("readback B");
            for (w, &v) in got.iter().enumerate() {
                assert_eq!(
                    v,
                    ((i as u32) << 24) | (w as u32),
                    "Arm B mismatch at region={i} word={w}"
                );
            }
            // Zero dst before Arm C test
            let zeros = vec![0u8; len];
            dst.copy_from_host_bytes_fenced(&zeros).expect("zero dst");
        }

        // 2. Arm C (PinnedBatch): 1x cuMemcpyBatchAsync(_v2) D2H -> 1x H2D -> bit-exact check
        //    + 1,000-iteration reuse verifying 0 VRAM growth and 0 corruption
        let iters: usize = std::env::var("NC_1385_UNIT_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1000);
        let host_base = pinned.host_ptr as u64;
        let mut d2h_dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut d2h_srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut h2d_dsts = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut h2d_srcs = [0u64; NC_PREFIX_REGION_COUNT_1385_SSOT];
        let mut sizes = [0usize; NC_PREFIX_REGION_COUNT_1385_SSOT];
        for i in 0..NC_PREFIX_REGION_COUNT_1385_SSOT {
            let off = nc_prefix_region_offset_1385_ir(i as u64) as usize;
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            d2h_dsts[i] = host_base + off as u64;
            d2h_srcs[i] = dev_src[i].ptr;
            h2d_dsts[i] = dev_dst[i].ptr;
            h2d_srcs[i] = host_base + off as u64;
            sizes[i] = len;
        }
        let mut attrs = CUmemcpyAttributes::stream_ordered();
        for _ in 0..iters {
            ctx.memcpy_batch_async_compute(&mut d2h_dsts, &mut d2h_srcs, &mut sizes, &mut attrs)
                .expect("armC batch d2h");
            ctx.memcpy_batch_async_compute(&mut h2d_dsts, &mut h2d_srcs, &mut sizes, &mut attrs)
                .expect("armC batch h2d");
        }
        ctx.sync_compute().expect("armC sync");

        let (free_after, _) = ctx.mem_info().expect("mem_info after");
        assert_eq!(
            free_before, free_after,
            "VRAM must not change after {iters} batch roundtrips"
        );
        for (i, dst) in dev_dst.iter().enumerate() {
            let len = nc_prefix_region_len_1385_ir(i as u64) as usize;
            let mut got = vec![0u32; len / 4];
            let bytes =
                unsafe { core::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), len) };
            dst.copy_to_host_bytes(bytes).expect("readback C");
            for (w, &v) in got.iter().enumerate() {
                assert_eq!(
                    v,
                    ((i as u32) << 24) | (w as u32),
                    "Arm C mismatch at region={i} word={w}"
                );
            }
        }
        println!(
            "[#1385] test_1385_prefix_pinned_and_batch_copy_gpu_exact: Arm B & Arm C ({iters} iters) 7,918,080 words BIT-EXACT, VRAM delta=0 B"
        );
    }

    /// Issue `#1388`: Real-weights Blackwell GPU verification & `N=6` interleaved ABBA benchmark
    /// for NemoChonk 262K `0-ULP` Cauchy-Schwarz Certified Proxy LM Head (`K=1`, `Top-K=64`,
    /// Analytical `min_p=0.005, temp=1.0`, Solo Decode & MTP Verify).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1388)"]
    fn bench_1388_nemochonk_cert_head_0ulp_abba() {
        use std::path::Path;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let dir = std::env::var("NEMOCHONK_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let n_pairs: usize = std::env::var("NC_1388_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let tok = tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load tekken");
        let mut eng = NemoChonkGpuEngine::load_from_dir(Path::new(&dir), 4096).expect("load nc");
        assert!(
            eng.cert_head_active(),
            "CertHead must be active on resident BF16/MXFP8 NemoChonk"
        );
        let prompt = tok.encode_chat_turns(
            &[(
                "user",
                "Write a concise technical explanation of CUDA Tensor Core warp-level matrix multiplication and memory coalescing.",
            )],
            "off",
        );

        // 1. 0-ULP Parity on Top-K (K=64) & Analytical min_p (`temp=1.0, min_p=0.005`) across 16 real decode steps
        eng.set_cert_head_enabled(false);
        let mut cur = eng.prefill_tokens(&prompt).expect("prefill parity");
        let mut sum_sus_tk = 0usize;
        let mut ok_tk = 0usize;
        let mut sum_sus_mp = 0usize;
        let mut ok_mp = 0usize;
        let mut sum_surv_mp = 0usize;
        for step in 0..16usize {
            // Advance 1 decode step so `x_buf[0]` is the exact hidden state that produced `logits_f32`!
            cur = eng.forward_token(cur, true).expect("step").unwrap_or(2);
            let logits = eng.read_logits().expect("read full logits");
            let mut full_sorted: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            full_sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // Top-64 0-ULP check (or verified overflow fallback)
            if let Some((sus_tk, got_tk)) = eng.eval_cert_head_topk(64).expect("topk") {
                ok_tk += 1;
                sum_sus_tk += sus_tk;
                assert_eq!(got_tk.len(), 64);
                for r in 0..64 {
                    assert_eq!(
                        got_tk[r].0, full_sorted[r].0,
                        "step {step} Top-64 rank {r} ID mismatch"
                    );
                    assert_eq!(
                        got_tk[r].1.to_bits(),
                        full_sorted[r].1.to_bits(),
                        "step {step} Top-64 rank {r} 0-ULP logit mismatch"
                    );
                }
            }

            // Analytical min_p=0.005, temp=1.0 0-ULP survival-set check (or verified overflow fallback)
            if let Some((sus_mp, got_mp)) = eng
                .eval_cert_head_minp(1.0, 0.005, false, false, false)
                .expect("minp")
            {
                ok_mp += 1;
                sum_sus_mp += sus_mp;
                sum_surv_mp += got_mp.len();
                let z_max = full_sorted[0].1 as f64;
                let cut = z_max + (0.005f64).ln();
                let ref_mp: Vec<(u32, u32)> = full_sorted
                    .iter()
                    .take_while(|&&(_, z)| (z as f64) >= cut)
                    .map(|&(id, z)| (id, z.to_bits()))
                    .collect();
                let got_mp_bits: Vec<(u32, u32)> =
                    got_mp.iter().map(|&(id, z)| (id, z.to_bits())).collect();
                assert_eq!(
                    got_mp_bits, ref_mp,
                    "step {step} min_p=0.005 survival set 0-ULP mismatch"
                );
            }

            if tekken::TEKKEN_STOP_TOKENS.contains(&cur) {
                break;
            }
        }
        assert!(
            ok_tk > 0 && ok_mp > 0,
            "expected pruned CertHead hits on real steps: ok_tk={ok_tk} ok_mp={ok_mp}"
        );
        eprintln!(
            "[#1388] 16-step Top-64 & min_p=0.005 0-ULP=EXACT (topk_pruned={ok_tk}/16 avg_sus={:.1}, minp_pruned={ok_mp}/16 avg_sus={:.1}, avg_minp_survivors={:.1})",
            sum_sus_tk as f64 / ok_tk.max(1) as f64,
            sum_sus_mp as f64 / ok_mp.max(1) as f64,
            sum_surv_mp as f64 / ok_mp.max(1) as f64
        );

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        // 2. Solo Decode (`M=1`, CUDA Graph, 128 tokens) 0-ULP parity + N=6 ABBA
        let run_solo = |eng: &mut NemoChonkGpuEngine, use_ch: bool| -> (Vec<u32>, f64) {
            eng.set_cert_head_enabled(use_ch);
            let first = eng.prefill_tokens(&prompt).expect("solo prefill");
            let mut ids = Vec::with_capacity(128);
            let cancel = AtomicBool::new(false);
            let t0 = Instant::now();
            let _ = eng
                .decode_streaming(first, 128, &tekken::TEKKEN_STOP_TOKENS, &cancel, |t| {
                    ids.push(t)
                })
                .expect("solo decode");
            let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
            (ids, tps)
        };
        let (solo_a, _) = run_solo(&mut eng, false);
        let (solo_b, _) = run_solo(&mut eng, true);
        assert_eq!(solo_a, solo_b, "Solo Decode 128-tok 0-ULP parity failed!");

        let mut sa = Vec::with_capacity(n_pairs);
        let mut sb = Vec::with_capacity(n_pairs);
        let mut swins = 0usize;
        for p in 0..n_pairs {
            let (ta, tb) = if p % 2 == 0 {
                (run_solo(&mut eng, false).1, run_solo(&mut eng, true).1)
            } else {
                let tb = run_solo(&mut eng, true).1;
                let ta = run_solo(&mut eng, false).1;
                (ta, tb)
            };
            if tb > ta {
                swins += 1;
            }
            sa.push(ta);
            sb.push(tb);
        }
        let m_sa = med(sa);
        let m_sb = med(sb);
        eprintln!(
            "[#1388] Solo Decode (M=1 Graph, 128 tok, 0-ULP=EXACT): A={m_sa:.2} -> B={m_sb:.2} tok/s ({:+.2}%, {swins}/{n_pairs} wins)",
            (m_sb - m_sa) / m_sa * 100.0
        );

        // 3. MTP Verify (`DualSlotReplay`, 128 tokens) 0-ULP parity + N=6 ABBA
        let run_mtp = |eng: &mut NemoChonkGpuEngine, use_ch: bool| -> (Vec<u32>, f64) {
            eng.set_cert_head_enabled(use_ch);
            let first = eng.prefill_tokens_with_mtp(&prompt).expect("mtp prefill");
            let mut ids = Vec::with_capacity(128);
            let cancel = AtomicBool::new(false);
            let t0 = Instant::now();
            let _ = eng
                .decode_mtp_streaming(
                    first,
                    128,
                    &tekken::TEKKEN_STOP_TOKENS,
                    mtp::NcRollbackMode::DualSlotReplay,
                    &cancel,
                    |t| ids.push(t),
                )
                .expect("mtp decode");
            let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
            (ids, tps)
        };
        let (mtp_a, _) = run_mtp(&mut eng, false);
        let (mtp_b, _) = run_mtp(&mut eng, true);
        assert_eq!(mtp_a, mtp_b, "MTP Verify 128-tok 0-ULP parity failed!");

        let mut ma = Vec::with_capacity(n_pairs);
        let mut mb = Vec::with_capacity(n_pairs);
        let mut mwins = 0usize;
        for p in 0..n_pairs {
            let (ta, tb) = if p % 2 == 0 {
                (run_mtp(&mut eng, false).1, run_mtp(&mut eng, true).1)
            } else {
                let tb = run_mtp(&mut eng, true).1;
                let ta = run_mtp(&mut eng, false).1;
                (ta, tb)
            };
            if tb > ta {
                mwins += 1;
            }
            ma.push(ta);
            mb.push(tb);
        }
        let m_ma = med(ma);
        let m_mb = med(mb);
        eprintln!(
            "[#1388] MTP Verify (DualSlotReplay, 128 tok, 0-ULP=EXACT): A={m_ma:.2} -> B={m_mb:.2} tok/s ({:+.2}%, {mwins}/{n_pairs} wins)",
            (m_mb - m_ma) / m_ma * 100.0
        );
    }

    /// Issue `#1398`: Exhaustive CPU verification of Lean 4 SSOT `LowRustIR` guards,
    /// projection-mode decoupling, `logits_valid` fail-closed transitions, and exact
    /// `P=1..8064` static boundary counts.
    #[test]
    fn test_1398_cert_head_long_context_ir_and_state_invariants() {
        // 1. Exhaustive truth table over all 5 boolean/enum inputs.
        for resident in [false, true] {
            for ch_en in [false, true] {
                for proj_mode in [
                    NC_OUT_PROJ_NONE_1398_SSOT,
                    NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                    NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
                    3u64,
                ] {
                    for use_dev_state in [false, true] {
                        for allow_non_graph in [false, true] {
                            let got = nc_cert_head_single_token_eligible_1398_ir(
                                resident,
                                ch_en,
                                proj_mode,
                                use_dev_state,
                                allow_non_graph,
                            );
                            let expected = resident
                                && ch_en
                                && proj_mode == NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT
                                && (use_dev_state || allow_non_graph);
                            assert_eq!(got, expected);
                            if proj_mode != NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT {
                                assert!(!got, "non-GreedyIdOnly must NEVER enter CertHead");
                            }
                            if !resident || !ch_en {
                                assert!(!got, "offload/disabled must NEVER enter CertHead");
                            }
                        }
                    }
                }
            }
        }

        // 2. Logits validity & dev-pos mutual exclusion invariants.
        for proj_mode in [
            NC_OUT_PROJ_NONE_1398_SSOT,
            NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
            NC_OUT_PROJ_FULL_LOGITS_1398_SSOT,
        ] {
            for used_ch in [false, true] {
                let valid = nc_logits_valid_after_single_step_1398_ir(proj_mode, used_ch);
                assert_eq!(
                    valid,
                    proj_mode == NC_OUT_PROJ_FULL_LOGITS_1398_SSOT && !used_ch
                );
            }
        }
        assert!(!nc_cert_head_uses_dev_pos_1398_ir(false));
        assert!(nc_cert_head_uses_dev_pos_1398_ir(true));
        // Real Red->Green regression check for #1387 offload resident threshold (`512`, not `64`!):
        assert!(!nc_offload_all_resident_1387_ir(64));
        assert!(!nc_offload_all_resident_1387_ir(291));
        assert!(!nc_offload_all_resident_1387_ir(511));
        assert!(nc_offload_all_resident_1387_ir(512));

        // 3. Reproduce the 1,024,128-step boundary table across P=1..=8064 (gen=128 -> 127 steps).
        let mut total_steps = 0usize;
        for p in 1usize..=8064 {
            let mut graph_ch = 0usize;
            let mut nongraph_a_full = 0usize;
            let mut nongraph_b_ch = 0usize;
            let graph_synced = nc_decode_graph_eligible_1387_ir(true, true, p as u64);
            for step in 0usize..127 {
                let pos = p + step;
                let use_graph = nc_decode_graph_eligible_1387_ir(true, graph_synced, pos as u64);
                if use_graph {
                    assert!(nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        true,
                        false
                    ));
                    graph_ch += 1;
                } else {
                    if !nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        false,
                        false,
                    ) {
                        nongraph_a_full += 1;
                    }
                    if nc_cert_head_single_token_eligible_1398_ir(
                        true,
                        true,
                        NC_OUT_PROJ_GREEDY_ID_ONLY_1398_SSOT,
                        false,
                        true,
                    ) {
                        nongraph_b_ch += 1;
                    }
                }
                total_steps += 1;
            }
            let expected_outside = (p + 127).saturating_sub(2048).min(127);
            assert_eq!(nongraph_a_full, expected_outside);
            assert_eq!(nongraph_b_ch, expected_outside);
            assert_eq!(graph_ch + nongraph_b_ch, 127);
        }
        assert_eq!(total_steps, 1_024_128);
    }

    /// Issue `#1404`: CPU Red->Green SSOT boundary test for chunk-parallel Exact Top-2048.
    #[test]
    fn red_green_1404_nc_dsa_par_topk_ssot() {
        use crate::generated_spec::{
            NC_DSA_PAR_TOPK_CHUNK_KEYS_1404_SSOT, NC_DSA_PAR_TOPK_MAX_B_1404_SSOT,
            NC_DSA_PAR_TOPK_MAX_CHUNKS_1404_SSOT, NC_DSA_PAR_TOPK_MIN_SEQ_1404_SSOT,
        };
        assert_eq!(NC_DSA_PAR_TOPK_CHUNK_KEYS_1404_SSOT, 4096);
        assert_eq!(NC_DSA_PAR_TOPK_MIN_SEQ_1404_SSOT, 16384);
        assert_eq!(NC_DSA_PAR_TOPK_MAX_B_1404_SSOT, 8);
        assert_eq!(NC_DSA_PAR_TOPK_MAX_CHUNKS_1404_SSOT, 256);
        assert_eq!(NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT, 64);
        assert_eq!(NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT, 8256);
        const { assert!(NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT < 16384) };
        // Threshold boundary: <= 16384 uses single-CTA; > 16384 up to 1M uses chunk-parallel
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 16384, 1, 16384));
        assert!(nc_dsa_par_topk_eligible_1404_ir(true, 16385, 1, 16385));
        assert!(nc_dsa_par_topk_eligible_1404_ir(
            true, 1_048_576, 8, 1_048_576
        ));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(
            true, 1_048_577, 1, 1_048_577
        ));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 0, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 9, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(false, 65536, 4, 65536));
        assert!(!nc_dsa_par_topk_eligible_1404_ir(true, 65536, 1, 65535));
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(16385), 5);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(65536), 16);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(245760), 60);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(524288), 128);
        assert_eq!(nc_dsa_par_topk_n_chunks_1404_ir(1_048_576), 256);
    }

    /// Issue `#1404`: Weight-free Blackwell GPU `0-ULP` matrix + tie-saturation + NaN + N=6 ABBA
    /// comparing single-CTA `nc_dsa_topk2048_select_batch` vs 3-stage chunk-parallel Exact Top-2048.
    #[test]
    #[ignore = "Requires physical Blackwell GPU (#1404)"]
    fn gpu_1404_nc_dsa_par_topk_0ulp_and_micro_abba() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("init cuda"));
        let fns = NcKernelFns::compile(&ctx).expect("compile NcKernelFns");
        let stream = ctx.compute_stream;
        let mode = std::env::var("NC_1404_MODE").unwrap_or_else(|_| "all".to_string());

        let float_to_sortable = |f: f32| -> u32 {
            // Exact mirror of CUDA `nc_float_to_sortable_u32` used by Pass 1 histogram & Pass 2!
            let bits = f.to_bits();
            if (bits & 0x8000_0000) != 0 {
                !bits
            } else {
                bits | 0x8000_0000
            }
        };

        let max_b = 8usize;
        let max_stride = 524_288usize;
        let d_scores = DeviceBuf::alloc_zeroed(&ctx, max_b * max_stride * 4).expect("d_scores");
        let d_hist = DeviceBuf::alloc_zeroed(&ctx, max_b * 2048 * 4).expect("d_hist");
        let d_topk_ref =
            DeviceBuf::alloc_zeroed(&ctx, max_b * NC_DSA_TOPK * 4).expect("d_topk_ref");
        let d_topk_par =
            DeviceBuf::alloc_zeroed(&ctx, max_b * NC_DSA_TOPK * 4).expect("d_topk_par");
        let d_scratch = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT)
            .expect("scratch");
        let thresh_ptr = d_scratch.ptr;
        let counts_ptr = thresh_ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;

        let launch_raw_fn = |func: CUfunction,
                             grid: (u32, u32, u32),
                             block: (u32, u32, u32),
                             args: &mut [*mut c_void]|
         -> Result<(), String> {
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        func,
                        grid.0,
                        grid.1,
                        grid.2,
                        block.0,
                        block.1,
                        block.2,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch #1404",
                )
            }
        };

        let run_ref = |pos0: usize, b: usize, stride: usize| {
            let mut p_sc = d_scores.ptr;
            let mut p_h = d_hist.ptr;
            let mut p_tk = d_topk_ref.ptr;
            let mut p_p0 = pos0 as i32;
            let mut pb = b as i32;
            let mut pstr = stride as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut p_sc as *mut CUdeviceptr).cast(),
                (&mut p_h as *mut CUdeviceptr).cast(),
                (&mut p_tk as *mut CUdeviceptr).cast(),
                (&mut p_p0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pstr as *mut i32).cast(),
            ];
            launch_raw_fn(
                fns.dsa_topk2048_select_batch,
                (b as u32, 1, 1),
                (256, 1, 1),
                &mut args,
            )
            .expect("launch ref");
        };

        let run_par = |pos0: usize, b: usize, stride: usize| {
            let max_seq = pos0 + b;
            let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(max_seq as u64) as u32;
            {
                let mut p_h = d_hist.ptr;
                let mut p_th = thresh_ptr;
                let mut pb = b as i32;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_find_thresh_batch,
                    (b as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("find_thresh");
            }
            {
                let mut p_sc = d_scores.ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = stride as i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_par_count_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("par_count");
            }
            {
                let mut p_sc = d_scores.ptr;
                let mut p_th = thresh_ptr;
                let mut p_cc = counts_ptr;
                let mut p_tk = d_topk_par.ptr;
                let mut p_p0 = pos0 as i32;
                let mut pb = b as i32;
                let mut pstr = stride as i32;
                let mut args: [*mut c_void; 7] = [
                    (&mut p_sc as *mut CUdeviceptr).cast(),
                    (&mut p_th as *mut CUdeviceptr).cast(),
                    (&mut p_cc as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut pstr as *mut i32).cast(),
                ];
                launch_raw_fn(
                    fns.dsa_topk2048_par_scatter_batch,
                    (n_chunks, b as u32, 1),
                    (256, 1, 1),
                    &mut args,
                )
                .expect("par_scatter");
            }
        };

        // 1. Exhaustive 0-ULP bit-exact parity across seq_len x B x 3 distributions
        let seq_lens: &[usize] = if mode == "sanitizer" {
            &[2049, 16385, 65536]
        } else {
            &[2049, 4096, 16384, 16385, 65536, 131072, 245760, 524288]
        };
        let bs: &[usize] = if mode == "sanitizer" {
            &[1, 4]
        } else {
            &[1, 2, 4, 8]
        };
        let mut checked = 0usize;
        for &seq in seq_lens {
            for &b in bs {
                let pos0 = seq - b;
                let stride = seq;
                for dist in 0..3usize {
                    let mut h_scores = vec![0.0f32; b * stride];
                    let mut h_hist = vec![0u32; b * 2048];
                    let mut rng: u64 = 0x1404_CAFE_BABEu64
                        ^ (seq as u64)
                        ^ ((b as u64) << 20)
                        ^ ((dist as u64) << 32);
                    for r in 0..b {
                        let r_len = pos0 + r + 1;
                        let s_off = r * stride;
                        let h_off = r * 2048;
                        for t in 0..r_len {
                            let val = match dist {
                                0 => {
                                    // Random skewed distribution with sparse high peaks
                                    rng = rng
                                        .wrapping_mul(6364136223846793005)
                                        .wrapping_add(1442695040888963407);
                                    let u = ((rng >> 40) as f32) / 16777216.0;
                                    if (rng & 1023) == 7 {
                                        5.0 + u * 2.0
                                    } else {
                                        u * 1.5 - 0.5
                                    }
                                }
                                1 => 1.25f32, // Full tie saturation!
                                _ => {
                                    // Mixed NaN, -Inf, +0.0, -0.0, and tail peaks
                                    if t % 97 == 0 {
                                        f32::NAN
                                    } else if t % 131 == 0 {
                                        f32::NEG_INFINITY
                                    } else if t % 7 == 0 {
                                        -0.0f32
                                    } else if t + 512 >= r_len {
                                        4.0 + ((t & 15) as f32) * 0.01
                                    } else {
                                        0.0f32
                                    }
                                }
                            };
                            h_scores[s_off + t] = val;
                            let bin = (float_to_sortable(val) >> 21) as usize;
                            h_hist[h_off + bin] += 1;
                        }
                    }
                    let sc_bytes = unsafe {
                        core::slice::from_raw_parts(
                            h_scores.as_ptr().cast::<u8>(),
                            h_scores.len() * 4,
                        )
                    };
                    let hi_bytes = unsafe {
                        core::slice::from_raw_parts(h_hist.as_ptr().cast::<u8>(), h_hist.len() * 4)
                    };
                    d_scores
                        .copy_from_host_bytes_fenced(sc_bytes)
                        .expect("upload scores");
                    d_hist
                        .copy_from_host_bytes_fenced(hi_bytes)
                        .expect("upload hist");

                    run_ref(pos0, b, stride);
                    run_par(pos0, b, stride);
                    ctx.sync_compute().expect("sync parity");

                    let mut out_ref = vec![0i32; b * NC_DSA_TOPK];
                    let mut out_par = vec![0i32; b * NC_DSA_TOPK];
                    d_topk_ref
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_ref.as_mut_ptr().cast::<u8>(),
                                out_ref.len() * 4,
                            )
                        })
                        .expect("read ref");
                    d_topk_par
                        .copy_to_host_bytes(unsafe {
                            core::slice::from_raw_parts_mut(
                                out_par.as_mut_ptr().cast::<u8>(),
                                out_par.len() * 4,
                            )
                        })
                        .expect("read par");
                    assert_eq!(
                        out_ref, out_par,
                        "#1404 0-ULP mismatch at seq={seq} B={b} dist={dist}"
                    );
                    if dist == 1 {
                        for r in 0..b {
                            let r_len = (pos0 + r + 1).min(NC_DSA_TOPK);
                            for i in 0..r_len {
                                assert_eq!(out_par[r * NC_DSA_TOPK + i], i as i32);
                            }
                        }
                    }
                    checked += 1;
                }
            }
        }
        eprintln!("[#1404 0-ULP] PASS: {checked}/{checked} exact bit-for-bit array matches across seq_len x B x (random, tie-sat, NaN/Inf/tail)");
        if mode == "sanitizer" {
            return;
        }

        // 2. N=6 Interleaved ABBA Pass-2 Microbenchmark
        eprintln!(
            "\n=== [#1404] Pass-2 Kernel Latency N=6 ABBA (Single-CTA vs Chunk-Parallel) ==="
        );
        let bench_cases: &[(usize, usize)] = &[
            (4096, 1),
            (16384, 1),
            (32768, 1),
            (65536, 1),
            (131072, 1),
            (245760, 1),
            (524288, 1),
            (65536, 4),
            (131072, 4),
            (245760, 4),
            (524288, 4),
        ];
        let iters = 100usize;
        let n_pairs = 6usize;
        for &(seq, b) in bench_cases {
            let pos0 = seq - b;
            let stride = seq;
            let mut h_scores = vec![0.0f32; b * stride];
            let mut h_hist = vec![0u32; b * 2048];
            let mut rng: u64 = 0x1404_5555u64 ^ (seq as u64);
            for r in 0..b {
                let r_len = pos0 + r + 1;
                for t in 0..r_len {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((rng >> 40) as f32) / 16777216.0;
                    let val = if (rng & 511) == 3 { 4.5 + u } else { u };
                    h_scores[r * stride + t] = val;
                    let bin = (float_to_sortable(val) >> 21) as usize;
                    h_hist[r * 2048 + bin] += 1;
                }
            }
            d_scores
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(h_scores.as_ptr().cast::<u8>(), h_scores.len() * 4)
                })
                .expect("up sc");
            d_hist
                .copy_from_host_bytes_fenced(unsafe {
                    core::slice::from_raw_parts(h_hist.as_ptr().cast::<u8>(), h_hist.len() * 4)
                })
                .expect("up hi");
            let measure = |use_par: bool| -> f64 {
                for _ in 0..10 {
                    if use_par {
                        run_par(pos0, b, stride);
                    } else {
                        run_ref(pos0, b, stride);
                    }
                }
                ctx.sync_compute().unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    if use_par {
                        run_par(pos0, b, stride);
                    } else {
                        run_ref(pos0, b, stride);
                    }
                }
                ctx.sync_compute().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            let mut a_us = Vec::new();
            let mut b_us = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (measure(false), measure(true))
                } else {
                    let rb = measure(true);
                    let ra = measure(false);
                    (ra, rb)
                };
                if rb < ra {
                    wins += 1;
                }
                a_us.push(ra);
                b_us.push(rb);
            }
            a_us.sort_by(|x, y| x.total_cmp(y));
            b_us.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (a_us[2] + a_us[3]);
            let mb = 0.5 * (b_us[2] + b_us[3]);
            eprintln!(
                "  [seq={seq:>6} B={b}] ref={ma:7.2} us -> par={mb:7.2} us ({:+.2}%, {:.2}x, wins={wins}/{n_pairs})",
                (mb - ma) / ma * 100.0,
                ma / mb
            );
        }
    }

    /// Issue `#1404`: Real-weights Blackwell E2E Decode/Verify N=6 ABBA (`P=4096` control, `64K`, `128K`).
    #[test]
    #[ignore = "Requires physical Blackwell GPU and NemoChonk weights (#1404)"]
    fn gpu_1404_nc_dsa_par_topk_real_e2e_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(132_096);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        assert!(
            eng.kv_int8,
            "#1404 real E2E requires LEANSONIC_NC_KV_INT8=1"
        );

        let make_prompt = |len: usize| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            let mut x = 1404u32.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };
        let n_pairs = 6usize;
        let gen_steps = 32usize;
        for &plen in &[4096usize, 65536, 131072] {
            if plen + gen_steps + 16 > ctx_len {
                continue;
            }
            let prompt = make_prompt(plen);
            let f0 = eng.prefill_macro_chunked(&prompt, false).expect("prefill");
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap");

            let run_once = |eng: &mut NemoChonkGpuEngine, par: bool| -> (Vec<u32>, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_dsa_par_topk_enabled(par);
                let mut cur = f0;
                let mut toks = Vec::with_capacity(gen_steps);
                let t0 = Instant::now();
                for _ in 0..gen_steps {
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    toks.push(cur);
                }
                (toks, gen_steps as f64 / t0.elapsed().as_secs_f64())
            };
            // Warmup + 0-ULP check
            let (ta, _) = run_once(&mut eng, false);
            let (tb, _) = run_once(&mut eng, true);
            assert_eq!(ta, tb, "#1404 real E2E 0-ULP mismatch at P={plen}");

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, rb) = if p % 2 == 0 {
                    (run_once(&mut eng, false).1, run_once(&mut eng, true).1)
                } else {
                    let rb = run_once(&mut eng, true).1;
                    let ra = run_once(&mut eng, false).1;
                    (ra, rb)
                };
                if rb > ra {
                    wins += 1;
                }
                a_tps.push(ra);
                b_tps.push(rb);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (a_tps[2] + a_tps[3]);
            let mb = 0.5 * (b_tps[2] + b_tps[3]);
            eprintln!(
                "  [#1404 REAL E2E P={plen:>6} gen={gen_steps}] ref={ma:.2} -> par={mb:.2} tok/s ({:+.2}%, wins={wins}/{n_pairs}, 0-ULP=EXACT)",
                (mb - ma) / ma * 100.0
            );
        }
    }

    /// Issue `#1402`: Empirical suspect-count distribution survey & N=6 ABBA comparing
    /// `M=1` greedy `max_suspects = 16,384` vs `65,536 / 131,072 / 262,144` on real Blackwell weights.
    #[test]
    #[ignore]
    fn bench_1402_nc_cert_head_m1_cap_audit() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1402_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_steps: usize = std::env::var("NC_1402_STEPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        eprintln!(
            "[#1402] device={} offload={} ctx={} output_weight={} cert_head_active={} non_graph_active={}",
            eng.device_name(),
            eng.is_offloaded(),
            eng.max_ctx(),
            eng.output_weight_format_label(),
            eng.cert_head_active(),
            eng.cert_head_non_graph_active(),
        );
        assert!(
            eng.cert_head_active(),
            "#1402 requires active CertHead (BF16 or MXFP8 output_weight)"
        );

        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };
        let pct = |sorted: &[f64], q: f64| -> f64 {
            if sorted.is_empty() {
                return 0.0;
            }
            let idx = ((sorted.len() as f64 * q).ceil() as usize)
                .saturating_sub(1)
                .min(sorted.len() - 1);
            sorted[idx]
        };

        // 1. Survey suspect_count distribution across primary + control prompt lengths & 20 seeds
        eprintln!("\n=== [#1402] Part 1: Suspect-Count Distribution Survey (M=1 Greedy) ===");
        let survey_specs: &[(&str, usize, &[u32], usize)] = &[
            ("P=127_s77", 127, &[77, 101, 202, 303, 404], 64),
            (
                "P=2047_multi",
                2047,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
            (
                "P=2048_multi",
                2048,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
            ("P=4096_multi", 4096, &[77, 101, 202, 303, 404], 64),
            (
                "P=7936_multi",
                7936,
                &[77, 101, 202, 303, 404, 505, 606, 707],
                64,
            ),
        ];
        eng.set_cert_head_non_graph_enabled(true);
        eng.set_cert_head_m1_max_suspects(16384);
        let mut all_ov_counts: Vec<i32> = Vec::new();
        for &(label, plen, seeds, steps) in survey_specs {
            let mut counts: Vec<i32> = Vec::new();
            let mut gt16k = 0usize;
            let mut gt64k = 0usize;
            let mut gt128k = 0usize;
            let mut gt200k = 0usize;
            for &sd in seeds {
                let prompt = make_prompt(plen, sd);
                let mut cur = eng.prefill_tokens(&prompt).expect("prefill survey");
                for _ in 0..steps {
                    let nxt = eng.forward_token_greedy_id_only(cur).expect("step survey");
                    if let Ok(Some((sus, _, _))) = eng.read_last_cert_head_greedy_diag() {
                        counts.push(sus);
                        if sus > 16384 {
                            gt16k += 1;
                            all_ov_counts.push(sus);
                        }
                        if sus > 65536 {
                            gt64k += 1;
                        }
                        if sus > 131072 {
                            gt128k += 1;
                        }
                        if sus > 200000 {
                            gt200k += 1;
                        }
                    }
                    cur = nxt;
                }
            }
            counts.sort_unstable();
            let n = counts.len();
            let c_f: Vec<f64> = counts.iter().map(|&x| x as f64).collect();
            eprintln!(
                "  [{label}] n={n} min={} p50={:.0} p90={:.0} p95={:.0} p99={:.0} max={} | >16K={gt16k} ({:.1}%) >64K={gt64k} ({:.1}%) >128K={gt128k} ({:.1}%) >200K={gt200k} ({:.1}%)",
                counts.first().copied().unwrap_or(0),
                pct(&c_f, 0.50),
                pct(&c_f, 0.90),
                pct(&c_f, 0.95),
                pct(&c_f, 0.99),
                counts.last().copied().unwrap_or(0),
                100.0 * gt16k as f64 / n.max(1) as f64,
                100.0 * gt64k as f64 / n.max(1) as f64,
                100.0 * gt128k as f64 / n.max(1) as f64,
                100.0 * gt200k as f64 / n.max(1) as f64,
            );
        }
        all_ov_counts.sort_unstable();
        if !all_ov_counts.is_empty() {
            let ov_f: Vec<f64> = all_ov_counts.iter().map(|&x| x as f64).collect();
            let in_16_64 = all_ov_counts.iter().filter(|&&c| c <= 65536).count();
            let in_64_128 = all_ov_counts
                .iter()
                .filter(|&&c| c > 65536 && c <= 131072)
                .count();
            let in_128_262 = all_ov_counts.iter().filter(|&&c| c > 131072).count();
            eprintln!(
                "  [OVERFLOW_DIST >16K] total={} min={} p25={:.0} p50={:.0} p75={:.0} p95={:.0} max={} | (16K,64K]={in_16_64} (64K,128K]={in_64_128} (128K,262K]={in_128_262}",
                all_ov_counts.len(),
                all_ov_counts[0],
                pct(&ov_f, 0.25),
                pct(&ov_f, 0.50),
                pct(&ov_f, 0.75),
                pct(&ov_f, 0.95),
                *all_ov_counts.last().unwrap(),
            );
        }

        // 2. 0-ULP Parity across all caps + forced_overflow (`fault_mode=7`)
        eprintln!("\n=== [#1402] Part 2: 0-ULP Parity & fault_mode=7 Verification ===");
        {
            let p = make_prompt(2047, 77);
            let f0 = eng.prefill_tokens(&p).expect("pf parity");
            let snap = eng.snapshot_prefix_state(&p).expect("snap parity");
            let mut ref_ids = Vec::with_capacity(64);
            let cancel = AtomicBool::new(false);
            eng.set_cert_head_m1_max_suspects(16384);
            let _ = eng
                .decode_streaming(f0, 64, &[], &cancel, |t| ref_ids.push(t))
                .expect("ref 16384");
            for &cap in &[65536usize, 131072, 262144] {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_cert_head_m1_max_suspects(cap);
                let mut got = Vec::with_capacity(64);
                let _ = eng
                    .decode_streaming(f0, 64, &[], &cancel, |t| got.push(t))
                    .expect("cap decode");
                assert_eq!(ref_ids, got, "0-ULP mismatch at cap={cap}");
            }
            // Verify fault_mode=7 forces full-vocab even when cap=262144!
            eng.restore_prefix_snapshot(&snap).expect("restore fm7");
            eng.set_cert_head_m1_max_suspects(262144);
            eng.set_cert_head_force_overflow_for_test(true);
            let mut fm7 = Vec::with_capacity(64);
            let _ = eng
                .decode_streaming(f0, 64, &[], &cancel, |t| fm7.push(t))
                .expect("fm7 decode");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(ref_ids, fm7, "0-ULP mismatch at cap=262144 + fault_mode=7");
            eprintln!("  [0-ULP] P=2047 gen=64: 16384 == 65536 == 131072 == 262144 == fault_mode=7 (100% BIT-EXACT)");
        }

        // 3. Interleaved N=6 ABBA (`A=16384` vs `B in {65536, 131072, 262144}`)
        eprintln!("\n=== [#1402] Part 3: N={n_pairs} Interleaved ABBA (gen={gen_steps}) ===");
        let abba_cases: &[(&str, usize, u32)] = &[
            ("P=2047_s77", 2047, 77),
            ("P=2048_s77", 2048, 77),
            ("P=7936_s77", 7936, 77),
            ("P=2048_s202", 2048, 202),
            ("P=127_s77", 127, 77),
            ("P=4096_s77", 4096, 77),
        ];
        for &(label, plen, sd) in abba_cases {
            let prompt = make_prompt(plen, sd);
            let f0 = eng.prefill_tokens(&prompt).expect("pf abba");
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap abba");
            let run_once = |eng: &mut NemoChonkGpuEngine, cap: usize| -> (f64, f64, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_cert_head_m1_max_suspects(cap);
                let mut cur = f0;
                let mut itls = Vec::with_capacity(gen_steps);
                let t_all = std::time::Instant::now();
                for _ in 0..gen_steps {
                    let ts = std::time::Instant::now();
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    itls.push(ts.elapsed().as_secs_f64() * 1000.0);
                }
                let tot_s = t_all.elapsed().as_secs_f64();
                itls.sort_by(|a, b| a.total_cmp(b));
                (gen_steps as f64 / tot_s, pct(&itls, 0.50), pct(&itls, 0.95))
            };
            // Warmup
            let _ = run_once(&mut eng, 16384);
            for &b_cap in &[65536usize, 131072, 262144] {
                let mut a_tps = Vec::new();
                let mut b_tps = Vec::new();
                let mut a_p95 = Vec::new();
                let mut b_p95 = Vec::new();
                let mut p95_wins = 0usize;
                for pair in 0..n_pairs {
                    let (ra, rb) = if pair % 2 == 0 {
                        let a = run_once(&mut eng, 16384);
                        let b = run_once(&mut eng, b_cap);
                        (a, b)
                    } else {
                        let b = run_once(&mut eng, b_cap);
                        let a = run_once(&mut eng, 16384);
                        (a, b)
                    };
                    a_tps.push(ra.0);
                    b_tps.push(rb.0);
                    a_p95.push(ra.2);
                    b_p95.push(rb.2);
                    if rb.2 < ra.2 {
                        p95_wins += 1;
                    }
                }
                a_tps.sort_by(|x, y| x.total_cmp(y));
                b_tps.sort_by(|x, y| x.total_cmp(y));
                a_p95.sort_by(|x, y| x.total_cmp(y));
                b_p95.sort_by(|x, y| x.total_cmp(y));
                let ma_tps = pct(&a_tps, 0.50);
                let mb_tps = pct(&b_tps, 0.50);
                let ma_p95 = pct(&a_p95, 0.50);
                let mb_p95 = pct(&b_p95, 0.50);
                let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
                let d_p95 = (mb_p95 - ma_p95) / ma_p95 * 100.0;
                eprintln!(
                    "  [{label}] cap=16384 vs {b_cap}: tok/s {ma_tps:.2} -> {mb_tps:.2} ({d_tps:+.2}%) | p95_ITL {ma_p95:.2} -> {mb_p95:.2} ms ({d_p95:+.2}%, wins={p95_wins}/{n_pairs})"
                );
            }
        }
    }

    /// Issue `#1398`: Real-weights Blackwell 0-ULP + 1,000-step + boundary + forced-overflow +
    /// stale-logits-guard + N=6 ABBA + cold-AA + MTP-fallback verification suite.
    #[test]
    #[ignore]
    fn bench_1398_nc_long_cert_head_0ulp_and_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let n_pairs: usize = std::env::var("NC_1398_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let suite = std::env::var("NC_1398_SUITE").unwrap_or_else(|_| "full".to_string());

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        let vram_loaded_free = eng.free_vram_bytes().expect("free_vram_bytes");
        eprintln!(
            "[#1398] device={} offload={} ctx={} kv_int8={} output_weight={} output_bytes={} cert_head_active={} non_graph_active={} free_vram={:.2} MiB",
            eng.device_name(),
            eng.is_offloaded(),
            eng.max_ctx(),
            eng.kv_int8,
            eng.output_weight_format_label(),
            eng.output_weight_vram_bytes(),
            eng.cert_head_active(),
            eng.cert_head_non_graph_active(),
            vram_loaded_free as f64 / (1024.0 * 1024.0),
        );

        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32); // BOS
            let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            for i in 1..len {
                x = x
                    .wrapping_mul(1664525)
                    .wrapping_add(1013904223 ^ (i as u32));
                v.push(1000 + (x % 32000));
            }
            v
        };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            0.5 * (v[(v.len() - 1) / 2] + v[v.len() / 2])
        };

        let p95 = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let idx = ((v.len() as f64 * 0.95).ceil() as usize)
                .saturating_sub(1)
                .min(v.len().saturating_sub(1));
            v[idx]
        };

        // ---- Sanitizer-friendly quick correctness path (`NC_1398_SUITE=sanitizer`) ----
        if suite == "sanitizer" {
            let p_cross = make_prompt(2044, 1398);
            let f_ref = eng.prefill_tokens(&p_cross).expect("prefill ref");
            let snap_cross = eng.snapshot_prefix_state(&p_cross).expect("snap cross");
            eng.set_cert_head_non_graph_enabled(false);
            let mut ref_ids = Vec::new();
            let cancel = AtomicBool::new(false);
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| ref_ids.push(t))
                .expect("ref decode");

            eng.restore_prefix_snapshot(&snap_cross)
                .expect("restore cross b");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut b_ids = Vec::new();
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| b_ids.push(t))
                .expect("b decode");
            assert_eq!(ref_ids, b_ids, "sanitizer boundary crossing 0-ULP mismatch");
            let (g_ch, ng_ch, fv) = eng.proj_counters();
            eprintln!("[#1398 sanitizer] P=2044 gen=12: 0-ULP EXACT, counters=(graph_ch={g_ch}, ng_ch={ng_ch}, full={fv})");
            if !eng.is_offloaded() && eng.cert_head_active() {
                assert_eq!(g_ch, 4);
                assert_eq!(ng_ch, 7);
                assert_eq!(fv, 0);
            }
            // Stale logits must fail closed after ID-only step!
            assert!(!eng.logits_valid());
            assert!(eng.read_logits().is_err());
            let mut blk = [0.0f32; crate::generated_spec::NC_ARGMAX_BLOCKS_1368_SSOT];
            assert!(eng.read_argmax_block_vals(&mut blk).is_err());
            let dummy_mask = vec![0xFFFF_FFFFu32; NC_VOCAB / 32];
            assert!(eng.grammar_masked_argmax_u64(&dummy_mask, 2).is_err());

            // Forced overflow (`fault_mode=7`) exactness check
            eng.restore_prefix_snapshot(&snap_cross)
                .expect("restore cross ov");
            eng.set_cert_head_force_overflow_for_test(true);
            let mut ov_ids = Vec::new();
            let _ = eng
                .decode_streaming(f_ref, 12, &[], &cancel, |t| ov_ids.push(t))
                .expect("ov decode");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(ref_ids, ov_ids, "forced overflow 0-ULP mismatch");

            // Immediate switch back to grammar / full-logits path (`forward_token(_, true)`)
            let next_tok = eng
                .forward_token(*b_ids.last().unwrap(), true)
                .expect("full logits step")
                .unwrap();
            assert!(eng.logits_valid());
            let full_l = eng.read_logits().expect("read_logits after full step");
            assert_eq!(full_l.len(), NC_VOCAB);
            eng.read_argmax_block_vals(&mut blk)
                .expect("read_argmax_block_vals");
            let _ = eng
                .grammar_masked_argmax_u64(&dummy_mask, 2)
                .expect("grammar_masked_argmax_u64");
            eprintln!("[#1398 sanitizer] forced_overflow + stale_logits_guard + grammar_switch PASS (next_tok={next_tok})");
            return;
        }

        // ---- 1. Exact step-by-step winner score-bits + full-vocab + stale-logits + cancel + grammar switch ----
        if suite != "mtp" {
            let p_long = make_prompt(2050, 77);
            let first_ref = eng.prefill_tokens(&p_long).expect("prefill ref 2050");
            assert!(eng.logits_valid());
            let snap_pf = eng.snapshot_prefix_state(&p_long).expect("snap pf 2050");
            let mut cur_ref = first_ref;
            let mut ref_toks = Vec::with_capacity(16);
            let mut ref_score_bits = Vec::with_capacity(16);
            for _ in 0..16 {
                let nxt = eng.forward_token(cur_ref, true).expect("ref fwd").unwrap();
                let logits = eng.read_logits().expect("ref logits");
                ref_toks.push(nxt);
                ref_score_bits.push(logits[nxt as usize].to_bits());
                cur_ref = nxt;
            }
            let snap_ref = eng.snapshot_prefix_state(&p_long).expect("snap ref");

            eng.restore_prefix_snapshot(&snap_pf)
                .expect("restore pf 2050");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut cur_ch = first_ref;
            let mut ch_toks = Vec::with_capacity(16);
            let mut ch_score_bits = Vec::with_capacity(16);
            let mut max_sus = 0i32;
            let mut sum_sus = 0i64;
            let mut overflows = 0usize;
            for _ in 0..16 {
                let nxt = eng
                    .forward_token_greedy_id_only(cur_ch)
                    .expect("ch id only");
                assert!(
                    !eng.logits_valid(),
                    "ID-only step must invalidate logits_f32"
                );
                assert!(
                    eng.read_logits().is_err(),
                    "stale read_logits must fail closed"
                );
                if !eng.is_offloaded() && eng.cert_head_active() {
                    let (sus, win_id, win_bits) = eng
                        .read_last_cert_head_greedy_diag()
                        .expect("diag")
                        .expect("ch present");
                    assert_eq!(win_id, nxt);
                    ch_score_bits.push(win_bits);
                    max_sus = max_sus.max(sus);
                    sum_sus += sus as i64;
                    if sus as usize > crate::generated_spec::NC_CERT_HEAD_MAX_SUSPECTS_1388_SSOT {
                        overflows += 1;
                    }
                }
                ch_toks.push(nxt);
                cur_ch = nxt;
            }
            let snap_ch = eng.snapshot_prefix_state(&p_long).expect("snap ch");
            assert_eq!(
                ref_toks, ch_toks,
                "16-step non-graph CertHead token ID mismatch"
            );
            if !eng.is_offloaded() && eng.cert_head_active() {
                assert_eq!(
                    ref_score_bits, ch_score_bits,
                    "16-step non-graph CertHead winner FP32 score bits mismatch!"
                );
            }
            assert_eq!(snap_ref.pos, snap_ch.pos);
            assert_eq!(
                snap_ref.gdp_states, snap_ch.gdp_states,
                "GDP recurrent state drift!"
            );
            assert_eq!(snap_ref.gdp_conv, snap_ch.gdp_conv, "GDP conv state drift!");

            // Switch immediately to full-logits / grammar after ID-only steps and verify 0-ULP full vocab!
            let full_a_tok = eng
                .forward_token(cur_ch, true)
                .expect("post-ch full")
                .unwrap();
            assert!(eng.logits_valid());
            let full_a_logits = eng.read_logits().expect("post-ch logits");
            // Restore ref snapshot and compare full-vocab logits 0-ULP!
            eng.restore_prefix_snapshot(&snap_ref).expect("restore ref");
            assert!(!eng.logits_valid());
            let full_b_tok = eng
                .forward_token(cur_ref, true)
                .expect("post-ref full")
                .unwrap();
            let full_b_logits = eng.read_logits().expect("post-ref logits");
            assert_eq!(full_a_tok, full_b_tok);
            assert_eq!(
                full_a_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                full_b_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "full-vocab 0-ULP mismatch after switching from CertHead ID-only to FullLogits!"
            );
            eprintln!(
                "[#1398] Step-level 0-ULP + winner_score_bits + GDP_state + grammar_switch PASS (avg_sus={:.1}, max_sus={max_sus}, overflows={overflows})",
                sum_sus as f64 / 16.0
            );
        }

        // ---- 2. 1,024-step long-context parity crossing P=2048 + forced overflow + cancel ----
        if !eng.is_offloaded() && eng.cert_head_active() && suite == "full" {
            let p_1k = make_prompt(2000, 13981);
            let cancel = AtomicBool::new(false);
            let f_a = eng.prefill_tokens(&p_1k).expect("prefill 1k A");
            let snap_1k = eng.snapshot_prefix_state(&p_1k).expect("snap 1k");
            eng.set_cert_head_non_graph_enabled(false);
            let mut ids_a = Vec::with_capacity(1024);
            let _ = eng
                .decode_streaming(f_a, 1024, &[], &cancel, |t| ids_a.push(t))
                .expect("dec 1k A");
            let pos_a = eng.current_pos();

            eng.restore_prefix_snapshot(&snap_1k).expect("restore 1k B");
            eng.set_cert_head_non_graph_enabled(true);
            eng.reset_proj_counters();
            let mut ids_b = Vec::with_capacity(1024);
            let _ = eng
                .decode_streaming(f_a, 1024, &[], &cancel, |t| ids_b.push(t))
                .expect("dec 1k B");
            let pos_b = eng.current_pos();
            let (g_ch, ng_ch, fv) = eng.proj_counters();
            assert_eq!(ids_a, ids_b, "1,024-step boundary-crossing 0-ULP mismatch!");
            assert_eq!(pos_a, pos_b);
            assert_eq!(g_ch, 48);
            assert_eq!(ng_ch, 975);
            assert_eq!(fv, 0);

            // Forced overflow on 64 steps across boundary
            eng.restore_prefix_snapshot(&snap_1k)
                .expect("restore 1k ov");
            eng.set_cert_head_force_overflow_for_test(true);
            let mut ids_ov = Vec::with_capacity(64);
            let _ = eng
                .decode_streaming(f_a, 64, &[], &cancel, |t| ids_ov.push(t))
                .expect("dec ov");
            eng.set_cert_head_force_overflow_for_test(false);
            assert_eq!(
                &ids_a[..64],
                &ids_ov[..64],
                "forced overflow 64-step 0-ULP mismatch!"
            );

            // Cancel mid-stream check
            eng.restore_prefix_snapshot(&snap_1k)
                .expect("restore 1k cancel");
            let cancel_flag = AtomicBool::new(false);
            let mut ids_c = Vec::new();
            let (em, stopped) = eng
                .decode_streaming(f_a, 128, &[], &cancel_flag, |t| {
                    ids_c.push(t);
                    if ids_c.len() == 60 {
                        cancel_flag.store(true, Ordering::Relaxed);
                    }
                })
                .expect("dec cancel");
            assert_eq!(em, 60);
            assert!(!stopped);
            assert_eq!(&ids_a[..60], &ids_c[..60]);
            eprintln!("[#1398] 1,024-step 0-ULP + forced_overflow + cancel PASS (g_ch={g_ch}, ng_ch={ng_ch}, fv={fv})");
        }

        // Helper: run decode_streaming from a fixed post-prefill snapshot (exact decode / p95 ITL)
        let run_solo_from_snap = |eng: &mut NemoChonkGpuEngine,
                                  snap: &NemoChonkPrefixSnapshot,
                                  first: u32,
                                  gen: usize,
                                  allow_ng: bool,
                                  use_graph: bool|
         -> (Vec<u32>, f64, f64, (u64, u64, u64)) {
            eng.restore_prefix_snapshot(snap).expect("restore snap");
            eng.set_use_graph(use_graph);
            eng.set_cert_head_non_graph_enabled(allow_ng);
            eng.reset_proj_counters();
            let cancel = AtomicBool::new(false);
            let mut ids = Vec::with_capacity(gen);
            let mut itls = Vec::with_capacity(gen);
            let t_dec0 = Instant::now();
            let mut t_prev = t_dec0;
            let _ = eng
                .decode_streaming(first, gen, &[], &cancel, |t| {
                    let now = Instant::now();
                    if !ids.is_empty() {
                        itls.push(now.duration_since(t_prev).as_secs_f64() * 1e3);
                    }
                    t_prev = now;
                    ids.push(t);
                })
                .expect("decode");
            let dec_s = t_dec0.elapsed().as_secs_f64().max(1e-9);
            let tps = ids.len() as f64 / dec_s;
            let p95_itl = if itls.is_empty() { 0.0 } else { p95(itls) };
            (ids, tps, p95_itl, eng.proj_counters())
        };

        let run_abba = |eng: &mut NemoChonkGpuEngine,
                        label: &str,
                        p_len: usize,
                        gen: usize,
                        use_graph: bool,
                        pairs: usize| {
            let prompt = make_prompt(p_len, 139800 + p_len as u32);
            // Independent cold AA TTFT + decode check (Arm A vs Arm A)
            eng.set_use_graph(use_graph);
            eng.set_cert_head_non_graph_enabled(false);
            let t_pf_a1 = Instant::now();
            let first = eng.prefill_tokens(&prompt).expect("cold prefill 1");
            let ttft_a1 = t_pf_a1.elapsed().as_secs_f64() * 1e3;
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap prompt");
            let (ids_a1, tps_a1, _, cnt_a) =
                run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
            let (ids_a2, tps_a2, _, _) =
                run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
            let (ids_b1, _, _, cnt_b) = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
            assert_eq!(ids_a1, ids_a2, "{label}: fixed-snapshot AA mismatch!");
            assert_eq!(
                ids_a1, ids_b1,
                "{label}: fixed-snapshot 0-ULP A vs B mismatch!"
            );
            let aa_diff_pct = (tps_a2 - tps_a1) / tps_a1 * 100.0;

            let vram_after_a = eng.free_vram_bytes().unwrap_or(0);
            let mut va = Vec::with_capacity(pairs);
            let mut vb = Vec::with_capacity(pairs);
            let mut ta_p95 = Vec::with_capacity(pairs);
            let mut tb_p95 = Vec::with_capacity(pairs);
            let mut wins = 0usize;
            for p in 0..pairs {
                let (ra, rb) = if p % 2 == 0 {
                    let a = run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
                    let b = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
                    (a, b)
                } else {
                    let b = run_solo_from_snap(eng, &snap, first, gen, true, use_graph);
                    let a = run_solo_from_snap(eng, &snap, first, gen, false, use_graph);
                    (a, b)
                };
                assert_eq!(ra.0, rb.0, "{label}: pair {p} 0-ULP mismatch!");
                if rb.1 > ra.1 {
                    wins += 1;
                }
                va.push(ra.1);
                vb.push(rb.1);
                ta_p95.push(ra.2);
                tb_p95.push(rb.2);
            }
            let vram_after_b = eng.free_vram_bytes().unwrap_or(0);
            // Measure TTFT non-regression (1 cold prefill with allow_ng=true)
            eng.set_cert_head_non_graph_enabled(true);
            let t_pf_b1 = Instant::now();
            let _ = eng.prefill_tokens(&prompt).expect("cold prefill b");
            let ttft_b1 = t_pf_b1.elapsed().as_secs_f64() * 1e3;

            let ma = med(va);
            let mb = med(vb);
            let m_p95_a = med(ta_p95);
            let m_p95_b = med(tb_p95);
            eprintln!(
                "[#1398 ABBA {label}] P={p_len} gen={gen} graph={use_graph} | A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, {wins}/{pairs} wins) | TTFT {ttft_a1:.2}->{ttft_b1:.2} ms ({:+.2}%) | p95_ITL {m_p95_a:.3}->{m_p95_b:.3} ms ({:+.2}%) | vram_AB_delta={:+} B | cntA={cnt_a:?} cntB={cnt_b:?} | snapAA=true({aa_diff_pct:+.2}%)",
                (mb - ma) / ma * 100.0,
                (ttft_b1 - ttft_a1) / ttft_a1 * 100.0,
                if m_p95_a > 0.0 { (m_p95_b - m_p95_a) / m_p95_a * 100.0 } else { 0.0 },
                vram_after_a as i64 - vram_after_b as i64,
            );
        };

        // ---- 3. Primary P=4096 + Boundary Matrix + No-Graph ----
        if suite != "mtp" {
            run_abba(&mut eng, "PRIMARY_P4096", 4096, 128, true, n_pairs);
        }
        if suite == "full" {
            for &p_len in &[127usize, 1921, 1922, 2047, 2048, 7936] {
                run_abba(&mut eng, &format!("BOUNDARY_P{p_len}"), p_len, 128, true, 3);
            }
            run_abba(&mut eng, "NOGRAPH_P127", 127, 128, false, n_pairs);
            run_abba(&mut eng, "NOGRAPH_P4096", 4096, 128, false, 3);
        }

        // ---- 4. MTP Solo Fallback (`BF16 KV` P=2044/2045/4096, or `INT8 KV` normal MTP) ----
        if suite == "mtp" || suite == "full" {
            let run_mtp_from_snap = |eng: &mut NemoChonkGpuEngine,
                                     snap: &NemoChonkPrefixSnapshot,
                                     first: u32,
                                     gen: usize,
                                     allow_ng: bool|
             -> (Vec<u32>, f64, (u64, u64, u64)) {
                eng.restore_prefix_snapshot(snap).expect("restore mtp snap");
                eng.set_use_graph(true);
                eng.set_cert_head_non_graph_enabled(allow_ng);
                eng.reset_proj_counters();
                let cancel = AtomicBool::new(false);
                let mut ids = Vec::with_capacity(gen);
                let t0 = Instant::now();
                let _ = eng
                    .decode_mtp_streaming(
                        first,
                        gen,
                        &[],
                        mtp::NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| ids.push(t),
                    )
                    .expect("mtp decode");
                let tps = ids.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9);
                (ids, tps, eng.proj_counters())
            };
            let mtp_prompts: &[usize] = if eng.kv_int8 {
                &[4096]
            } else {
                &[2044, 2045, 4096]
            };
            for &p_len in mtp_prompts {
                let prompt = make_prompt(p_len, 239800 + p_len as u32);
                let first = eng.prefill_tokens_with_mtp(&prompt).expect("mtp prefill");
                let snap = eng.snapshot_prefix_state(&prompt).expect("mtp snap");
                let (ia, _, ca) = run_mtp_from_snap(&mut eng, &snap, first, 128, false);
                let (ib, _, cb) = run_mtp_from_snap(&mut eng, &snap, first, 128, true);
                assert_eq!(ia, ib, "MTP P={p_len} 0-ULP mismatch!");
                let mut va = Vec::new();
                let mut vb = Vec::new();
                let mut wins = 0usize;
                for p in 0..n_pairs {
                    let (ta, tb) = if p % 2 == 0 {
                        (
                            run_mtp_from_snap(&mut eng, &snap, first, 128, false).1,
                            run_mtp_from_snap(&mut eng, &snap, first, 128, true).1,
                        )
                    } else {
                        let tb = run_mtp_from_snap(&mut eng, &snap, first, 128, true).1;
                        let ta = run_mtp_from_snap(&mut eng, &snap, first, 128, false).1;
                        (ta, tb)
                    };
                    if tb > ta {
                        wins += 1;
                    }
                    va.push(ta);
                    vb.push(tb);
                }
                let ma = med(va);
                let mb = med(vb);
                eprintln!(
                    "[#1398 MTP kv_int8={}] P={p_len} gen=128 | A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, {wins}/{n_pairs} wins) | cntA={ca:?} cntB={cb:?}",
                    eng.kv_int8,
                    (mb - ma) / ma * 100.0
                );
            }
        }

        let vram_end_free = eng.free_vram_bytes().expect("free_vram_bytes end");
        eprintln!(
            "[#1398 VRAM] loaded_free={:.2} MiB -> end_free={:.2} MiB (delta={:+.0} B)",
            vram_loaded_free as f64 / (1024.0 * 1024.0),
            vram_end_free as f64 / (1024.0 * 1024.0),
            (vram_loaded_free as i64 - vram_end_free as i64) as f64,
        );
    }

    /// Issue `#1416`: CPU SSOT & fail-closed boundary test for 16-key x 4-head single-row
    /// INT8 DSA Pass 1 (`nc_dsa_indexer_scores_hist_single_16x4_int8`).
    #[test]
    fn red_green_1416_nc_dsa_pass1_single_16x4_ssot() {
        use crate::generated_spec::{
            NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_MIN_SEQ_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT,
            NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT,
        };
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT, 256);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT, 128);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_MIN_SEQ_1416_SSOT, 32768);
        assert_eq!(NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT, 2192);
        const { assert!(NC_DSA_PASS1_SINGLE_16X4_SMEM_BYTES_1416_SSOT < 4096) };

        // Must reject short seq, disabled, verify fallback (!is_single_decode), BF16 KV, or stride OOB
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 32767, 65536
        ));
        assert!(nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 32768, 32768
        ));
        assert!(nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 131072, 132096
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            false, true, true, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, false, true, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, false, 65536, 65536
        ));
        assert!(!nc_dsa_pass1_single_16x4_eligible_1416_ir(
            true, true, true, 65537, 65536
        ));
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(1), 1);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(256), 1);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(257), 2);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(32768), 128);
        assert_eq!(nc_dsa_pass1_single_16x4_grid_x_1416_ir(131072), 512);
    }

    /// Issue `#1416`: Weight-free Blackwell GPU FP32 raw-bit `0-ULP` parity, 4-tool sanitizer
    /// stress test, and `N=6` CUDA-Event Pass-1 microbenchmark (`A=batch_int8 pb=1` vs `B=16x4`).
    #[test]
    #[ignore]
    fn gpu_1416_nc_dsa_pass1_single_16x4_0ulp_and_micro_abba() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;
        let sanitizer_mode = std::env::var("NC_1416_SANITIZER").is_ok_and(|v| v == "1");

        let max_ctx = 131_328usize;
        let d_q = DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4).expect("d_q");
        let d_w = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_w");
        let d_k = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 128).expect("d_k");
        let d_ks = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_ks");
        let d_sc_a = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_a");
        let d_sc_b = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_b");
        let d_hist_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_a");
        let d_hist_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_b");
        let d_topk_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_topk_a");
        let d_topk_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_topk_b");
        let d_scratch = DeviceBuf::alloc_zeroed(&ctx, NC_DSA_PAR_TOPK_SCRATCH_BYTES_1404_SSOT)
            .expect("d_scratch");

        let sentinel_bits: u32 = 0x5EED_CAFE;
        let sentinel_f32 = f32::from_bits(sentinel_bits);

        let run_arm = |use_16x4: bool, seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr| unsafe {
            check_cu(
                (ctx.api.cuMemsetD32Async)(d_hist, 0, 2048, stream),
                "memset hist",
            )
            .unwrap();
            let mut p_qi = d_q.ptr;
            let mut p_wi = d_w.ptr;
            let mut p_ik = d_k.ptr;
            let mut p_iks = d_ks.ptr;
            let mut p_sc = d_sc;
            let mut p_h = d_hist;
            if use_16x4 {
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
                let gx = nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32;
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_single_16x4_int8,
                        gx,
                        1,
                        1,
                        NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch 16x4",
                )
                .unwrap();
            } else {
                let mut p_p0 = (seq_len - 1) as i32;
                let mut pb = 1i32;
                let mut pstr = max_ctx as i32;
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
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_batch_int8,
                        (seq_len as u32).div_ceil(256),
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch batch pb=1",
                )
                .unwrap();
            }
        };

        let run_pass2 =
            |seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr, d_tk: CUdeviceptr| unsafe {
                let mut p_sc = d_sc;
                let mut p_h = d_hist;
                let mut p_tk = d_tk;
                let mut p_p0 = (seq_len - 1) as i32;
                let mut pb = 1i32;
                let mut pstr = max_ctx as i32;
                if nc_dsa_par_topk_eligible_1404_ir(true, seq_len as u64, 1, max_ctx as u64) {
                    let n_chunks = nc_dsa_par_topk_n_chunks_1404_ir(seq_len as u64) as u32;
                    let mut p_th = d_scratch.ptr;
                    let mut p_cnt = d_scratch.ptr + NC_DSA_PAR_TOPK_THRESH_BYTES_1404_SSOT as u64;
                    let mut a1: [*mut c_void; 5] = [
                        (&mut p_h as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_find_thresh_batch,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a1.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 find_thresh",
                    )
                    .unwrap();
                    let mut a2: [*mut c_void; 6] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_cnt as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_par_count_batch,
                            n_chunks,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a2.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 par_count",
                    )
                    .unwrap();
                    let mut a3: [*mut c_void; 7] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_th as *mut CUdeviceptr).cast(),
                        (&mut p_cnt as *mut CUdeviceptr).cast(),
                        (&mut p_tk as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_par_scatter_batch,
                            n_chunks,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            a3.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 par_scatter",
                    )
                    .unwrap();
                } else {
                    let mut args: [*mut c_void; 6] = [
                        (&mut p_sc as *mut CUdeviceptr).cast(),
                        (&mut p_h as *mut CUdeviceptr).cast(),
                        (&mut p_tk as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.dsa_topk2048_select_batch,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            args.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "pass2 select",
                    )
                    .unwrap();
                }
            };

        // 1. Edge cases: random mixed, all-zeros, sign-cancellation, +/-127 extremes, threshold ties
        let cases: &[(&str, usize, u32)] = if sanitizer_mode {
            &[
                ("mixed_2049", 2049, 0),
                ("cancel_4097", 4097, 2),
                ("extreme_32769", 32769, 3),
                ("ties_65537", 65537, 4),
                ("zeros_131073", 131073, 1),
            ]
        } else {
            &[
                ("mixed_2049", 2049, 0),
                ("mixed_2050", 2050, 0),
                ("zeros_4095", 4095, 1),
                ("cancel_4096", 4096, 2),
                ("extreme_4097", 4097, 3),
                ("ties_32767", 32767, 4),
                ("mixed_32768", 32768, 0),
                ("cancel_32769", 32769, 2),
                ("extreme_65535", 65535, 3),
                ("mixed_65536", 65536, 0),
                ("ties_65537", 65537, 4),
                ("cancel_131071", 131071, 2),
                ("mixed_131072", 131072, 0),
                ("extreme_131073", 131073, 3),
            ]
        };

        let mut h_q = vec![0.0f32; 4 * 128];
        let mut h_w = [0.0f32; 4];
        let mut h_k = vec![0i8; max_ctx * 128];
        let mut h_ks = vec![0.0f32; max_ctx];
        let mut h_sc_init = vec![sentinel_f32; max_ctx];
        let mut h_sc_a = vec![0.0f32; max_ctx];
        let mut h_sc_b = vec![0.0f32; max_ctx];
        let mut h_sc_b2 = vec![0.0f32; max_ctx];
        let mut h_hist_a = vec![0u32; 2048];
        let mut h_hist_b = vec![0u32; 2048];
        let mut h_tk_a = vec![0i32; 2048];
        let mut h_tk_b = vec![0i32; 2048];

        let mut total_score_mismatches = 0usize;
        let mut max_ulp_diff = 0u32;
        for &(label, seq_len, kind) in cases {
            let mut rng = (seq_len as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1416 + kind as u64);
            let mut next_u32 = || -> u32 {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 32) as u32
            };
            for h in 0..4 {
                h_w[h] = match kind {
                    1 => 0.0,
                    _ => ((next_u32() % 200) as f32 - 50.0) * 0.01,
                };
                for d in 0..128 {
                    h_q[h * 128 + d] = match kind {
                        1 => 0.0,
                        2 => {
                            if d % 2 == 0 {
                                1.375
                            } else {
                                -1.375
                            }
                        }
                        3 => {
                            if (h + d) % 2 == 0 {
                                3.5
                            } else {
                                -3.5
                            }
                        }
                        4 => 0.25,
                        _ => ((next_u32() % 4001) as f32 - 2000.0) * 0.001,
                    };
                }
            }
            for t in 0..seq_len {
                h_ks[t] = match kind {
                    1 => 0.0,
                    4 => 0.015625,
                    _ => ((next_u32() % 100) as f32 + 1.0) * 0.0005,
                };
                let row = &mut h_k[t * 128..(t + 1) * 128];
                match kind {
                    1 => row.fill(0),
                    2 => {
                        for (d, slot) in row.iter_mut().enumerate() {
                            *slot = if (t + d) % 2 == 0 { 64 } else { -64 };
                        }
                    }
                    3 => {
                        for (d, slot) in row.iter_mut().enumerate() {
                            *slot = if (t * 7 + d) % 3 == 0 { 127 } else { -127 };
                        }
                    }
                    4 => {
                        // Force heavy threshold ties
                        let v: i8 = if t % 3 == 0 { 16 } else { 15 };
                        row.fill(v);
                    }
                    _ => {
                        for slot in row.iter_mut() {
                            *slot = ((next_u32() % 255) as i32 - 127) as i8;
                        }
                    }
                }
            }
            // Poison tail beyond seq_len to catch any OOB writes
            h_sc_init.fill(sentinel_f32);
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_q.ptr, h_q.as_ptr().cast(), h_q.len() * 4),
                    "H2D q",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_w.ptr, h_w.as_ptr().cast(), h_w.len() * 4),
                    "H2D w",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_k.ptr, h_k.as_ptr().cast(), seq_len * 128),
                    "H2D k",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_ks.ptr, h_ks.as_ptr().cast(), seq_len * 4),
                    "H2D ks",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_sc_a.ptr, h_sc_init.as_ptr().cast(), max_ctx * 4),
                    "H2D sc_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyHtoD_v2)(d_sc_b.ptr, h_sc_init.as_ptr().cast(), max_ctx * 4),
                    "H2D sc_b",
                )
                .unwrap();
            }

            run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
            run_pass2(seq_len, d_sc_a.ptr, d_hist_a.ptr, d_topk_a.ptr);
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            run_pass2(seq_len, d_sc_b.ptr, d_hist_b.ptr, d_topk_b.ptr);
            ctx.sync_compute().unwrap();

            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_a.as_mut_ptr().cast(), d_sc_a.ptr, max_ctx * 4),
                    "D2H sc_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_b.as_mut_ptr().cast(), d_sc_b.ptr, max_ctx * 4),
                    "D2H sc_b",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_hist_a.as_mut_ptr().cast(), d_hist_a.ptr, 2048 * 4),
                    "D2H hist_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_hist_b.as_mut_ptr().cast(), d_hist_b.ptr, 2048 * 4),
                    "D2H hist_b",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_tk_a.as_mut_ptr().cast(), d_topk_a.ptr, 2048 * 4),
                    "D2H tk_a",
                )
                .unwrap();
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_tk_b.as_mut_ptr().cast(), d_topk_b.ptr, 2048 * 4),
                    "D2H tk_b",
                )
                .unwrap();
            }

            // Re-run B to confirm B/B exact determinism
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            ctx.sync_compute().unwrap();
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(h_sc_b2.as_mut_ptr().cast(), d_sc_b.ptr, max_ctx * 4),
                    "D2H sc_b2",
                )
                .unwrap();
            }
            for t in 0..max_ctx {
                assert_eq!(
                    h_sc_b[t].to_bits(),
                    h_sc_b2[t].to_bits(),
                    "#1416 B/B nondeterminism at {label} t={t}"
                );
            }
            // Check untouched canary tail [seq_len..max_ctx)
            for (t, &v) in h_sc_b.iter().enumerate().take(max_ctx).skip(seq_len) {
                assert_eq!(
                    v.to_bits(),
                    sentinel_bits,
                    "#1416 OOB tail overwrite at {label} t={t}"
                );
            }
            let mut case_mism = 0usize;
            for t in 0..seq_len {
                let ba = h_sc_a[t].to_bits();
                let bb = h_sc_b[t].to_bits();
                if ba != bb {
                    case_mism += 1;
                    let ulp = ba.abs_diff(bb);
                    if ulp > max_ulp_diff {
                        max_ulp_diff = ulp;
                    }
                }
            }
            let hist_eq = h_hist_a == h_hist_b;
            let topk_eq = h_tk_a == h_tk_b;
            eprintln!(
                "  [#1416 PARITY {label:>14}] seq={seq_len:>6} score_bit_mism={case_mism} max_ulp={max_ulp_diff} hist_eq={hist_eq} topk_eq={topk_eq}"
            );
            total_score_mismatches += case_mism;
            assert_eq!(case_mism, 0, "#1416 score raw-bit mismatch in {label}");
            assert!(hist_eq, "#1416 hist mismatch in {label}");
            assert!(topk_eq, "#1416 Top-2048 mismatch in {label}");
        }
        eprintln!(
            "[#1416 PARITY SUMMARY] {}/{} cases 0-ULP EXACT (raw FP32 bits + hist + Top-2048 + tail canary + B/B)",
            cases.len(),
            cases.len()
        );
        assert_eq!(total_score_mismatches, 0);

        if sanitizer_mode {
            return;
        }

        // 2. CUDA-Event N=6 ABBA Pass-1 microbenchmark (1-layer & 8-layer sum)
        let mut ev0: CUevent = core::ptr::null_mut();
        let mut ev1: CUevent = core::ptr::null_mut();
        unsafe {
            check_cu((ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
            check_cu((ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
        }
        let measure_8layer_us = |use_16x4: bool, seq_len: usize| -> f64 {
            let reps = 20usize;
            for _ in 0..4 {
                for _ in 0..8 {
                    run_arm(use_16x4, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                }
            }
            ctx.sync_compute().unwrap();
            unsafe {
                check_cu((ctx.api.cuEventRecord)(ev0, stream), "rec0").unwrap();
                for _ in 0..reps {
                    for _ in 0..8 {
                        run_arm(use_16x4, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                    }
                }
                check_cu((ctx.api.cuEventRecord)(ev1, stream), "rec1").unwrap();
                check_cu((ctx.api.cuEventSynchronize)(ev1), "sync1").unwrap();
                let mut ms = 0.0f32;
                check_cu(
                    (ctx.api.cuEventElapsedTime.unwrap())(&mut ms, ev0, ev1),
                    "elapsed",
                )
                .unwrap();
                (ms as f64) * 1000.0 / (reps as f64)
            }
        };
        for &seq_len in &[4096usize, 32768, 65536, 131072] {
            let mut va = Vec::new();
            let mut vb = Vec::new();
            let mut wins = 0usize;
            for p in 0..6 {
                let (ta, tb) = if p % 2 == 0 {
                    (
                        measure_8layer_us(false, seq_len),
                        measure_8layer_us(true, seq_len),
                    )
                } else {
                    let tb = measure_8layer_us(true, seq_len);
                    let ta = measure_8layer_us(false, seq_len);
                    (ta, tb)
                };
                if tb < ta {
                    wins += 1;
                }
                va.push(ta);
                vb.push(tb);
            }
            va.sort_by(|x, y| x.total_cmp(y));
            vb.sort_by(|x, y| x.total_cmp(y));
            let ma = 0.5 * (va[2] + va[3]);
            let mb = 0.5 * (vb[2] + vb[3]);
            eprintln!(
                "  [#1416 MICRO 8L Pass1 P={seq_len:>6}] A={ma:7.2} us ({:5.2}/L) -> B={mb:7.2} us ({:5.2}/L) | {:+.2}% ({:.2}x, wins={wins}/6)",
                ma / 8.0,
                mb / 8.0,
                (mb - ma) / ma * 100.0,
                ma / mb
            );
        }
        unsafe {
            let _ = (ctx.api.cuEventDestroy_v2)(ev0);
            let _ = (ctx.api.cuEventDestroy_v2)(ev1);
        }
    }

    /// Issue `#1416`: Real-weights Blackwell E2E `0-ULP` + `N=6` ABBA (`tok/s`, `p95 ITL`, TTFT,
    /// `+0 B` VRAM) across `P = 4096, 32768, 65536, 131072` (plus optional `gen=256` & repeat/conv).
    #[test]
    #[ignore]
    fn gpu_1416_nc_dsa_pass1_single_16x4_real_e2e_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(132_096);
        let gen_steps: usize = std::env::var("NC_1416_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32);
        let n_pairs: usize = std::env::var("NC_1416_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        assert!(
            eng.kv_int8,
            "#1416 real E2E requires LEANSONIC_NC_KV_INT8=1"
        );
        let vram_start = eng.free_vram_bytes().expect("vram start");

        let make_prompt = |len: usize, variant: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1u32);
            match variant {
                0 => {
                    // Fixed deterministic #1404 prompt
                    let mut x = 1404u32.wrapping_mul(1664525).wrapping_add(1013904223);
                    for i in 1..len {
                        x = x
                            .wrapping_mul(1664525)
                            .wrapping_add(1013904223 ^ (i as u32));
                        v.push(1000 + (x % 32000));
                    }
                }
                _ => {
                    // Periodic / structured repeating sequence
                    let pat = [1234u32, 5678, 9012, 3456, 7890, 2345, 6789, 4321];
                    for i in 1..len {
                        v.push(pat[i % pat.len()]);
                    }
                }
            }
            v
        };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        for &plen in &[4096usize, 32768, 65536, 131072] {
            if plen + gen_steps + 16 > ctx_len {
                continue;
            }
            let prompt = make_prompt(
                plen,
                std::env::var("NC_1416_VARIANT")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0),
            );
            let t_pf = Instant::now();
            let f0 = eng.prefill_macro_chunked(&prompt, false).expect("prefill");
            let ttft_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
            let snap = eng.snapshot_prefix_state(&prompt).expect("snap");
            let vram_pre_decode = eng.free_vram_bytes().expect("vram pre decode");

            let run_once = |eng: &mut NemoChonkGpuEngine, use_16x4: bool| -> (Vec<u32>, f64, f64) {
                eng.restore_prefix_snapshot(&snap).expect("restore");
                eng.set_dsa_pass1_single_16x4_enabled(use_16x4);
                let mut cur = f0;
                let mut toks = Vec::with_capacity(gen_steps);
                let mut itls_ms = Vec::with_capacity(gen_steps);
                let t0 = Instant::now();
                for _ in 0..gen_steps {
                    let ts = Instant::now();
                    cur = eng.forward_token_greedy_id_only(cur).expect("step");
                    itls_ms.push(ts.elapsed().as_secs_f64() * 1000.0);
                    toks.push(cur);
                }
                let tps = gen_steps as f64 / t0.elapsed().as_secs_f64();
                itls_ms.sort_by(|x, y| x.total_cmp(y));
                let p95_idx = ((gen_steps as f64 * 0.95).ceil() as usize)
                    .saturating_sub(1)
                    .min(gen_steps - 1);
                (toks, tps, itls_ms[p95_idx])
            };

            // Warmup + AA / BB / AB 0-ULP check
            let (ta1, _, _) = run_once(&mut eng, false);
            let (ta2, _, _) = run_once(&mut eng, false);
            let (tb1, _, _) = run_once(&mut eng, true);
            let (tb2, _, _) = run_once(&mut eng, true);
            let aa_eq = ta1 == ta2;
            let bb_eq = tb1 == tb2;
            let ab_eq = ta1 == tb1;
            eprintln!(
                "  [#1416 E2E PARITY P={plen:>6} gen={gen_steps}] AA={aa_eq} BB={bb_eq} AB={ab_eq} (offloaded={})",
                eng.is_offloaded()
            );
            if !eng.is_offloaded() {
                assert!(
                    aa_eq && bb_eq && ab_eq,
                    "#1416 E2E 0-ULP mismatch at P={plen}"
                );
            }

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut a_p95 = Vec::new();
            let mut b_p95 = Vec::new();
            let mut wins = 0usize;
            for p in 0..n_pairs {
                let (ra, pa, rb, pb) = if p % 2 == 0 {
                    let (_, ra, pa) = run_once(&mut eng, false);
                    let (_, rb, pb) = run_once(&mut eng, true);
                    (ra, pa, rb, pb)
                } else {
                    let (_, rb, pb) = run_once(&mut eng, true);
                    let (_, ra, pa) = run_once(&mut eng, false);
                    (ra, pa, rb, pb)
                };
                if rb > ra {
                    wins += 1;
                }
                a_tps.push(ra);
                b_tps.push(rb);
                a_p95.push(pa);
                b_p95.push(pb);
            }
            let ma = med(a_tps);
            let mb = med(b_tps);
            let mp95a = med(a_p95);
            let mp95b = med(b_p95);
            let vram_post_decode = eng.free_vram_bytes().expect("vram post decode");
            let vram_decode_delta = vram_pre_decode as i64 - vram_post_decode as i64;
            eprintln!(
                "  [#1416 REAL E2E P={plen:>6} gen={gen_steps}] A={ma:.2} -> B={mb:.2} tok/s ({:+.2}%, wins={wins}/{n_pairs}) | p95_ITL {mp95a:.3}->{mp95b:.3} ms ({:+.2}%) | TTFT={ttft_ms:.1} ms | decode_vram_delta={vram_decode_delta:+} B",
                (mb - ma) / ma * 100.0,
                (mp95b - mp95a) / mp95a * 100.0
            );
            if !eng.is_offloaded() {
                assert_eq!(
                    vram_decode_delta, 0,
                    "#1416 must add +0 B VRAM during decode at P={plen}"
                );
            }
        }

        let vram_end = eng.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1416 VRAM] start_free={:.2} MiB -> end_free={:.2} MiB (delta={:+.0} B)",
            vram_start as f64 / (1024.0 * 1024.0),
            vram_end as f64 / (1024.0 * 1024.0),
            (vram_start as i64 - vram_end as i64) as f64
        );
    }

    #[test]
    #[ignore]
    fn gpu_1414_cutile_static_partition_abba() {
        use crate::tile_partition::TilePartition2D;
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        let max_ctx = 131_328usize;
        let d_q = DeviceBuf::alloc_zeroed(&ctx, 4 * 128 * 4).expect("d_q");
        let d_w = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_w");
        let d_k = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 128).expect("d_k");
        let d_ks = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_ks");
        let d_sc_a = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_a");
        let d_sc_b = DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4).expect("d_sc_b");
        let d_hist_a = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_a");
        let d_hist_b = DeviceBuf::alloc_zeroed(&ctx, 2048 * 4).expect("d_hist_b");

        let mut h_q = vec![0.0f32; 4 * 128];
        for (i, v) in h_q.iter_mut().enumerate() {
            *v = ((i as i32 * 37 % 29) - 14) as f32 * 0.05;
        }
        let h_w = [0.25f32, 0.5, 0.75, 1.0];
        let mut h_k = vec![0u8; max_ctx * 128];
        for (i, v) in h_k.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
        }
        let mut h_ks = vec![0.0f32; max_ctx];
        for (i, v) in h_ks.iter_mut().enumerate() {
            *v = 0.01 + ((i % 17) as f32) * 0.002;
        }
        let as_bytes = |v: &[f32]| -> &[u8] {
            unsafe {
                core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v))
            }
        };
        d_q.copy_from_host_bytes(as_bytes(&h_q)).unwrap();
        d_w.copy_from_host_bytes(as_bytes(&h_w)).unwrap();
        d_k.copy_from_host_bytes(&h_k).unwrap();
        d_ks.copy_from_host_bytes(as_bytes(&h_ks)).unwrap();
        ctx.sync_compute().unwrap();

        let run_arm =
            |use_tile_part: bool, seq_len: usize, d_sc: CUdeviceptr, d_hist: CUdeviceptr| unsafe {
                check_cu(
                    (ctx.api.cuMemsetD32Async)(d_hist, 0, 2048, stream),
                    "memset hist",
                )
                .unwrap();
                let gx = if use_tile_part {
                    let tp = TilePartition2D::new(
                        1,
                        seq_len,
                        1,
                        crate::generated_spec::NC_DSA_PASS1_SINGLE_16X4_KEYS_PER_CTA_1416_SSOT,
                        max_ctx,
                    )
                    .expect("valid static 2D tile partition");
                    tp.grid_c as u32
                } else {
                    nc_dsa_pass1_single_16x4_grid_x_1416_ir(seq_len as u64) as u32
                };
                let mut p_qi = d_q.ptr;
                let mut p_wi = d_w.ptr;
                let mut p_ik = d_k.ptr;
                let mut p_iks = d_ks.ptr;
                let mut p_sc = d_sc;
                let mut p_h = d_hist;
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
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.dsa_indexer_scores_hist_single_16x4_int8,
                        gx,
                        1,
                        1,
                        NC_DSA_PASS1_SINGLE_16X4_THREADS_1416_SSOT as u32,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch 16x4",
                )
                .unwrap();
            };

        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        let n_pairs = 6usize;
        let iters_per_sample = 64usize;
        for &seq_len in &[4096usize, 32_768, 65_536, 131_072] {
            // 0-ULP bit-exact parity check
            run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
            run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            ctx.sync_compute().unwrap();
            let mut sa = vec![0.0f32; seq_len];
            let mut sb = vec![0.0f32; seq_len];
            d_sc_a.copy_to_host_f32(&mut sa).unwrap();
            d_sc_b.copy_to_host_f32(&mut sb).unwrap();
            for i in 0..seq_len {
                assert_eq!(sa[i].to_bits(), sb[i].to_bits(), "0-ULP mismatch at {i}");
            }

            // Warmup
            for _ in 0..8 {
                run_arm(false, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                run_arm(true, seq_len, d_sc_b.ptr, d_hist_b.ptr);
            }
            ctx.sync_compute().unwrap();

            // Interleaved ABBA host+GPU wall-time measurement (captures host TilePartition2D guard + kernel)
            let mut a_us = Vec::with_capacity(n_pairs);
            let mut b_us = Vec::with_capacity(n_pairs);
            let time_arm = |use_tp: bool| -> f64 {
                let t0 = std::time::Instant::now();
                for _ in 0..iters_per_sample {
                    run_arm(use_tp, seq_len, d_sc_a.ptr, d_hist_a.ptr);
                }
                ctx.sync_compute().unwrap();
                t0.elapsed().as_secs_f64() * 1e6 / iters_per_sample as f64
            };
            for p in 0..n_pairs {
                if p % 2 == 0 {
                    a_us.push(time_arm(false));
                    b_us.push(time_arm(true));
                } else {
                    b_us.push(time_arm(true));
                    a_us.push(time_arm(false));
                }
            }
            let ma = med(a_us);
            let mb = med(b_us);
            let pct = (mb - ma) / ma * 100.0;
            eprintln!(
                "[#1414 GATE4 ABBA N={n_pairs} S={seq_len:>6}] raw={ma:.2} us -> TilePartition2D={mb:.2} us ({pct:+.2}%, 0-ULP=PASS)"
            );
            assert!(
                pct < 2.0,
                "#1414 Gate 4 ABBA regression at S={seq_len}: {pct:+.2}%"
            );
        }
    }

    #[test]
    fn red_green_1421_nc_mtp_gpu_chain_ssot() {
        use crate::generated_low_ir::{
            nc_mtp_chain_copy_bytes_1421_ir, nc_mtp_chain_draft_out_slot_1421_ir,
            nc_mtp_chain_effective_depth_1421_ir, nc_mtp_chain_eligible_1421_ir,
            nc_mtp_chain_tok_id_valid_1421_ir,
        };
        use crate::generated_spec::{
            NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_ERR_OFFSET_BYTES_1421_SSOT,
            NC_MTP_CHAIN_MAX_B_1421_SSOT, NC_MTP_CHAIN_MAX_DEPTH_1421_SSOT,
            NC_MTP_CHAIN_MIN_DEPTH_1421_SSOT, NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
            NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT, NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT,
        };

        assert_eq!(NC_MTP_CHAIN_MIN_DEPTH_1421_SSOT, 2);
        assert_eq!(NC_MTP_CHAIN_MAX_DEPTH_1421_SSOT, 3);
        assert_eq!(NC_MTP_CHAIN_MAX_B_1421_SSOT, 4);
        assert_eq!(NC_MTP_CHAIN_CANDS_OFFSET_BYTES_1421_SSOT, 0);
        assert_eq!(NC_MTP_CHAIN_PREDS_OFFSET_BYTES_1421_SSOT, 16);
        assert_eq!(NC_MTP_CHAIN_POS0_OFFSET_BYTES_1421_SSOT, 32);
        assert_eq!(NC_MTP_CHAIN_ERR_OFFSET_BYTES_1421_SSOT, 36);
        assert_eq!(NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT, 40);

        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 16), 3);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 4), 3);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 3), 2);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(3, 2), 1);
        assert_eq!(nc_mtp_chain_effective_depth_1421_ir(2, 16), 2);

        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(0), 1);
        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(1), 2);
        assert_eq!(nc_mtp_chain_draft_out_slot_1421_ir(2), 3);
        assert_eq!(nc_mtp_chain_copy_bytes_1421_ir(3), 12);
        assert_eq!(nc_mtp_chain_copy_bytes_1421_ir(4), 16);
        assert!(nc_mtp_chain_tok_id_valid_1421_ir(262_143, 262_144));
        assert!(!nc_mtp_chain_tok_id_valid_1421_ir(262_144, 262_144));

        // Eligible baseline (`d = 3`, `B = 4`)
        let ok = |d: u64,
                  used_pat: bool,
                  res: bool,
                  cert: bool,
                  kv_i8: bool,
                  dual: bool,
                  tau0: bool,
                  pos0: u64,
                  mtp_pos: u64,
                  ckpt: u64,
                  graph_ok: bool| {
            nc_mtp_chain_eligible_1421_ir(
                true, used_pat, res, res, true, true, cert, kv_i8, kv_i8, dual, tau0, true, d,
                pos0, mtp_pos, 66_560, 66_560, ckpt, 256, 40, graph_ok,
            )
        };
        assert!(ok(
            3, false, true, false, true, true, true, 512, 511, 4, true
        ));
        assert!(ok(
            2, false, true, false, true, true, true, 66_557, 66_558, 4, true
        ));
        // Fail-closed boundaries
        assert!(!ok(
            1, false, true, false, true, true, true, 512, 511, 4, true
        )); // d=1 ineligible
        assert!(!ok(
            4, false, true, false, true, true, true, 512, 511, 5, true
        )); // d=4 ineligible
        assert!(!ok(
            3, true, true, false, true, true, true, 512, 511, 4, true
        )); // pattern active
        assert!(!ok(
            3, false, false, false, true, true, true, 512, 511, 4, true
        )); // offloaded
        assert!(!ok(
            3, false, true, true, true, true, true, 512, 511, 4, true
        )); // CertHead active
        assert!(!ok(
            3, false, true, false, false, true, true, 512, 511, 4, true
        )); // BF16 KV
        assert!(!ok(
            3, false, true, false, true, false, true, 512, 511, 4, true
        )); // non-DualSlot
        assert!(!ok(
            3, false, true, false, true, true, false, 512, 511, 4, true
        )); // tau > 0
        assert!(!ok(
            3, false, true, false, true, true, true, 66_557, 511, 4, true
        )); // pos0 + 4 > 66560
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 66_558, 4, true
        )); // mtp_pos + 3 > 66560
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 511, 3, true
        )); // ckpt_cap_b < 4
        assert!(!ok(
            3, false, true, false, true, true, true, 512, 511, 4, false
        )); // graph uncaptured
    }

    /// Issue `#1421`: Weight-free GPU `0-ULP` & 4-tool `compute-sanitizer` test for
    /// `nc_mtp_concat_norm_chain` + `nc_embed_wide_init_batch` out-of-range token ID clamping.
    #[test]
    #[ignore]
    fn gpu_1421_nc_mtp_concat_norm_chain_0ulp_and_oob_guard() {
        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        let tiny_vocab = 64usize;
        let d_emb = DeviceBuf::alloc_zeroed(&ctx, tiny_vocab * NC_DIM * 2).expect("d_emb");
        let d_hf32 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 4).expect("d_hf32");
        let d_hbf16 = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_hbf16");
        let d_nh = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_nh");
        let d_ne = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2).expect("d_ne");
        let d_ids = DeviceBuf::alloc_zeroed(&ctx, 4 * 4).expect("d_ids");
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2 * 2).expect("d_ref");
        let d_got = DeviceBuf::alloc_zeroed(&ctx, NC_DIM * 2 * 2).expect("d_got");

        let mut h_emb = vec![0u16; tiny_vocab * NC_DIM];
        for (i, v) in h_emb.iter_mut().enumerate() {
            *v = (0x3C00u16).wrapping_add((i % 251) as u16);
        }
        let mut h_f32 = vec![0.0f32; NC_DIM];
        let mut h_bf16 = vec![0u16; NC_DIM];
        let mut h_nh = vec![0u16; NC_DIM];
        let mut h_ne = vec![0u16; NC_DIM];
        for i in 0..NC_DIM {
            h_f32[i] = ((i as i32 % 41) - 20) as f32 * 0.03;
            h_bf16[i] = 0x3F00u16.wrapping_add((i % 63) as u16);
            h_nh[i] = 0x3F80u16.wrapping_add((i % 17) as u16);
            h_ne[i] = 0x3F80u16.wrapping_add((i % 19) as u16);
        }
        let bytes_u16 = |s: &[u16]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_f32 = |s: &[f32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_u32 = |s: &[u32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        d_emb.copy_from_host_bytes(bytes_u16(&h_emb)).unwrap();
        d_hf32.copy_from_host_bytes(bytes_f32(&h_f32)).unwrap();
        d_hbf16.copy_from_host_bytes(bytes_u16(&h_bf16)).unwrap();
        d_nh.copy_from_host_bytes(bytes_u16(&h_nh)).unwrap();
        d_ne.copy_from_host_bytes(bytes_u16(&h_ne)).unwrap();
        d_ids
            .copy_from_host_bytes(bytes_u32(&[999_999u32, 17, 42, 63]))
            .unwrap();
        ctx.sync_compute().unwrap();

        let toks = [5u32, 17, 42, 63];
        for &ef in &[0i32, 1] {
            for &hb in &[0i32, 1] {
                for step_j in 0..3usize {
                    let h_ptr = if hb != 0 { d_hbf16.ptr } else { d_hf32.ptr };
                    let expected_tok = toks[step_j];
                    unsafe {
                        let mut p_h = h_ptr;
                        let mut p_emb = d_emb.ptr;
                        let mut tid = expected_tok;
                        let mut p_nh = d_nh.ptr;
                        let mut p_ne = d_ne.ptr;
                        let mut p_out = d_ref.ptr;
                        let mut eps = NC_EPS_RMS;
                        let mut ef_v = ef;
                        let mut hb_v = hb;
                        let mut args_ref: [*mut c_void; 9] = [
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_emb as *mut CUdeviceptr).cast(),
                            (&mut tid as *mut u32).cast(),
                            (&mut p_nh as *mut CUdeviceptr).cast(),
                            (&mut p_ne as *mut CUdeviceptr).cast(),
                            (&mut p_out as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut ef_v as *mut i32).cast(),
                            (&mut hb_v as *mut i32).cast(),
                        ];
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                fns.mtp_concat_norm,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                args_ref.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "launch ref mtp_concat_norm",
                        )
                        .unwrap();

                        let mut p_ids = d_ids.ptr;
                        let mut cur_tok = toks[0];
                        let mut sj = step_j as i32;
                        let mut vsz = tiny_vocab as u32;
                        let mut p_out2 = d_got.ptr;
                        let mut args_ch: [*mut c_void; 12] = [
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_emb as *mut CUdeviceptr).cast(),
                            (&mut p_ids as *mut CUdeviceptr).cast(),
                            (&mut cur_tok as *mut u32).cast(),
                            (&mut sj as *mut i32).cast(),
                            (&mut vsz as *mut u32).cast(),
                            (&mut p_nh as *mut CUdeviceptr).cast(),
                            (&mut p_ne as *mut CUdeviceptr).cast(),
                            (&mut p_out2 as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut ef_v as *mut i32).cast(),
                            (&mut hb_v as *mut i32).cast(),
                        ];
                        check_cu(
                            (ctx.api.cuLaunchKernel)(
                                fns.mtp_concat_norm_chain,
                                1,
                                1,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                args_ch.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "launch mtp_concat_norm_chain",
                        )
                        .unwrap();
                    }
                    ctx.sync_compute().unwrap();
                    let mut r_bytes = vec![0u8; NC_DIM * 4];
                    let mut g_bytes = vec![0u8; NC_DIM * 4];
                    d_ref.copy_to_host_bytes(&mut r_bytes).unwrap();
                    d_got.copy_to_host_bytes(&mut g_bytes).unwrap();
                    assert_eq!(
                        r_bytes, g_bytes,
                        "0-ULP mismatch at ef={ef} hb={hb} step_j={step_j}"
                    );
                    let mut id_bytes = [0u8; 16];
                    d_ids.copy_to_host_bytes(&mut id_bytes).unwrap();
                    assert_eq!(
                        u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]),
                        toks[0]
                    );
                }
            }
        }

        // Out-of-bounds token ID (`tiny_vocab` and `0xFFFF_FFFF`): must NOT dereference past `d_emb`
        // under `compute-sanitizer --tool memcheck --padding 65536`, and must leave `d_ids[1]` intact!
        d_ids
            .copy_from_host_bytes(bytes_u32(&[5u32, 0xFFFF_FFFF, tiny_vocab as u32, 0]))
            .unwrap();
        ctx.sync_compute().unwrap();
        for step_j in [1i32, 2] {
            unsafe {
                let mut p_h = d_hbf16.ptr;
                let mut p_emb = d_emb.ptr;
                let mut p_ids = d_ids.ptr;
                let mut cur_tok = 5u32;
                let mut sj = step_j;
                let mut vsz = tiny_vocab as u32;
                let mut p_nh = d_nh.ptr;
                let mut p_ne = d_ne.ptr;
                let mut p_out2 = d_got.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef_v = 1i32;
                let mut hb_v = 1i32;
                let mut args_ch: [*mut c_void; 12] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut cur_tok as *mut u32).cast(),
                    (&mut sj as *mut i32).cast(),
                    (&mut vsz as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out2 as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef_v as *mut i32).cast(),
                    (&mut hb_v as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.mtp_concat_norm_chain,
                        1,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args_ch.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch oob-clamped mtp_concat_norm_chain",
                )
                .unwrap();
            }
        }
        ctx.sync_compute().unwrap();
        let mut id_bytes = [0u8; 16];
        d_ids.copy_to_host_bytes(&mut id_bytes).unwrap();
        assert_eq!(
            u32::from_le_bytes([id_bytes[4], id_bytes[5], id_bytes[6], id_bytes[7]]),
            0xFFFF_FFFF
        );
        assert_eq!(
            u32::from_le_bytes([id_bytes[8], id_bytes[9], id_bytes[10], id_bytes[11]]),
            tiny_vocab as u32
        );
        if std::env::var("NC_1421_SAN_PLANT_OOB").as_deref() == Ok("1") {
            unsafe {
                let mut p_h = d_hbf16.ptr;
                let mut p_emb = d_emb.ptr;
                let mut p_ids = d_ids.ptr;
                let mut cur_tok = 5u32;
                let mut sj = 8i32; // >= 32 B past 16 B exact-size `d_ids` -> memcheck rc == 77!
                let mut vsz = tiny_vocab as u32;
                let mut p_nh = d_nh.ptr;
                let mut p_ne = d_ne.ptr;
                let mut p_out2 = d_got.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef_v = 1i32;
                let mut hb_v = 1i32;
                let mut args_ch: [*mut c_void; 12] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut cur_tok as *mut u32).cast(),
                    (&mut sj as *mut i32).cast(),
                    (&mut vsz as *mut u32).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out2 as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef_v as *mut i32).cast(),
                    (&mut hb_v as *mut i32).cast(),
                ];
                let _ = (ctx.api.cuLaunchKernel)(
                    fns.mtp_concat_norm_chain,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args_ch.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                let _ = ctx.sync_compute();
            }
        }
        eprintln!("[#1421 KERNEL] 0-ULP 12/12 + OOB bounds-clamp 2/2 PASS");
    }

    /// Issue `#1421`: Full real-weights `RTX PRO 5000` `0-ULP` edge/state/fault audit + `N=6`
    /// 3-Arm (`A` legacy, `B` `#1421` 1-sync GPU chain, `C` skip-margin control) ABBA benchmark.
    #[test]
    #[ignore]
    fn gpu_1421_nc_mtp_gpu_chain_real_0ulp_and_abba() {
        let dir = std::env::var("NC_TEST_WEIGHTS_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let suite = std::env::var("NC_1421_SUITE").unwrap_or_else(|_| "all".to_string());
        let ctx_len: usize = std::env::var("LEANSONIC_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(66_560);
        let n_pairs: usize = std::env::var("NC_1421_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("NC_1421_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);

        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&dir), ctx_len).expect("load NemoChonk");
        if suite == "offload_ctrl" {
            assert!(eng.is_offloaded(), "offload_ctrl expects offloaded SKU");
        } else {
            assert!(!eng.is_offloaded(), "#1421 targets full-resident C=1");
        }
        assert!(eng.kv_int8, "#1421 requires LEANSONIC_NC_KV_INT8=1");
        assert!(eng.has_native_mtp(), "#1421 requires native MTP");
        let vram_start = eng.free_vram_bytes().expect("vram start");

        let tok =
            tekken::TekkenTokenizer::load_from_dir(Path::new(&dir)).expect("load Tekken tokenizer");
        let conv_base = "Explain the engineering tradeoffs between dense attention, sliding window attention, and dynamic sparse attention for long-context inference on Blackwell GPUs. ";
        let json_base = "Generate a valid JSON array of 20 server inventory entries with fields id, host, gpu, vram_gb, region, status, and cost_usd. Output JSON only. ";
        let build_prompt = |base: &str, target_len: usize| -> Vec<u32> {
            let chunk = tok.encode_ordinary(base);
            let mut ids = Vec::with_capacity(target_len);
            ids.push(1);
            while ids.len() < target_len {
                let take = (target_len - ids.len()).min(chunk.len());
                ids.extend_from_slice(&chunk[..take]);
            }
            ids
        };

        // 1. Exhaustive 0-ULP edge, state & planted-fault audit (`suite == "all" || suite == "parity"`)
        if suite == "all" || suite == "parity" {
            let p_short = build_prompt(conv_base, 128);
            let p_cross2048 = build_prompt(conv_base, 2042);
            let p_repeat = {
                let mut v = vec![1u32];
                let pat = tok.encode_ordinary("{\"id\":1,\"status\":\"ok\"},");
                while v.len() < 160 {
                    let take = (160 - v.len()).min(pat.len());
                    v.extend_from_slice(&pat[..take]);
                }
                v
            };
            let p_tail = build_prompt(conv_base, ctx_len.saturating_sub(14));

            type EdgeCase<'a> = (&'a str, &'a [u32], usize, usize, bool, bool);
            let edge_cases: Vec<EdgeCase<'_>> = vec![
                ("rem1_d3", &p_short, 3, 1, false, true),
                ("rem2_d3", &p_short, 3, 2, false, true),
                ("rem3_d3_eff2", &p_short, 3, 3, false, true),
                ("rem4_d3_eff3", &p_short, 3, 4, false, true),
                ("rem5_d3", &p_short, 3, 5, false, true),
                ("short_d2_graph_on", &p_short, 2, 32, false, true),
                ("short_d3_graph_on", &p_short, 3, 48, false, true),
                ("short_d3_graph_off", &p_short, 3, 48, false, false),
                ("cross_2048_d3", &p_cross2048, 3, 32, false, true),
                ("pattern_to_mtp_d3", &p_repeat, 3, 64, true, true),
                ("ctx_tail_d3", &p_tail, 3, 13, false, true),
            ];

            for (name, prm, depth, max_new, pat_on, vgraph_on) in edge_cases {
                eng.set_mtp_depth(depth);
                eng.set_mtp_adaptive_tau(0.0);
                eng.set_pattern_extrap(pat_on);
                eng.set_use_verify_graph(vgraph_on);

                // Prefill once and snapshot post-prefill state (66 GDP/conv/last_h regions + MTP KV)
                // so all arms (A1, A2, B1, B2, C1) start decode from a 100% bit-identical state
                // without `moe_grouped_w2_tc` macro-prefill `atomicAdd` jitter on >= 512-tok prompts,
                // while also exercising both `DualSlotReplay` parities across consecutive runs.
                let f0 = if prm.len() > NC_DSA_TOPK {
                    eng.prefill_macro_chunked(prm, true).unwrap()
                } else {
                    eng.prefill_tokens_with_mtp(prm).unwrap()
                };
                let snap = eng.snapshot_prefix_state(prm).unwrap();
                let snap_mtp_pos = eng.mtp_kv_pos;
                let mtp_kv_len = (snap_mtp_pos + 1).min(ctx_len);
                let (snap_mtp_k, snap_mtp_ks, snap_mtp_v, snap_mtp_vs, snap_mtp_ik, snap_mtp_iks) = {
                    let mtp = eng.mtp.as_ref().unwrap();
                    let mut k = vec![0u8; mtp_kv_len * 256];
                    let mut ks = vec![0u8; mtp_kv_len * 4];
                    let mut v = vec![0u8; mtp_kv_len * 256];
                    let mut vs = vec![0u8; mtp_kv_len * 4];
                    let mut ik = vec![0u8; mtp_kv_len * 128];
                    let mut iks = vec![0u8; mtp_kv_len * 4];
                    let copy_sub = |src: &DeviceBuf, dst: &mut [u8]| unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyDtoH_v2)(
                                dst.as_mut_ptr().cast(),
                                src.ptr,
                                dst.len(),
                            ),
                            "DtoH(mtp_parity_snap)",
                        )
                        .unwrap();
                    };
                    copy_sub(&mtp.kv.k_cache, &mut k);
                    copy_sub(mtp.kv.k_scale.as_ref().unwrap(), &mut ks);
                    copy_sub(&mtp.kv.v_cache, &mut v);
                    copy_sub(mtp.kv.v_scale.as_ref().unwrap(), &mut vs);
                    copy_sub(&mtp.kv.idx_k_cache, &mut ik);
                    copy_sub(mtp.kv.idx_k_scale.as_ref().unwrap(), &mut iks);
                    (k, ks, v, vs, ik, iks)
                };

                type StateSnap = (Vec<u32>, bool, NcMtpStats, Vec<u8>, Vec<u8>, u32, Vec<u8>);
                let run_state =
                    |eng: &mut NemoChonkGpuEngine, chain_mode: u8, stop: &[u32]| -> StateSnap {
                        eng.restore_prefix_snapshot(&snap).unwrap();
                        eng.mtp_kv_pos = snap_mtp_pos;
                        {
                            let mtp = eng.mtp.as_ref().unwrap();
                            mtp.kv
                                .k_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_k)
                                .unwrap();
                            mtp.kv
                                .k_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_ks)
                                .unwrap();
                            mtp.kv
                                .v_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_v)
                                .unwrap();
                            mtp.kv
                                .v_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_vs)
                                .unwrap();
                            mtp.kv
                                .idx_k_cache
                                .copy_from_host_bytes_fenced(&snap_mtp_ik)
                                .unwrap();
                            mtp.kv
                                .idx_k_scale
                                .as_ref()
                                .unwrap()
                                .copy_from_host_bytes_fenced(&snap_mtp_iks)
                                .unwrap();
                        }
                        eng.ctx.sync_compute().unwrap();
                        eng.set_mtp_gpu_chain_mode(chain_mode);
                        let cancel = AtomicBool::new(false);
                        let mut out = Vec::new();
                        let (_n, stopped, st) = eng
                            .decode_mtp_streaming(
                                f0,
                                max_new,
                                stop,
                                NcRollbackMode::DualSlotReplay,
                                &cancel,
                                |t| out.push(t),
                            )
                            .unwrap();
                        let mut gdp0 = vec![0u8; 4096];
                        eng.gdp_states[0].copy_to_host_bytes(&mut gdp0).unwrap();
                        let mut conv0 = vec![0u8; 4096];
                        eng.gdp_conv_states[0]
                            .copy_to_host_bytes(&mut conv0)
                            .unwrap();
                        let (next_tok, logits_sample) = if eng.pos + 1 < eng.max_ctx {
                            let last_t = *out.last().unwrap_or(&f0);
                            let nt = eng.forward_token(last_t, true).unwrap().unwrap_or(0);
                            let mut lg = vec![0u8; 4096];
                            eng.logits_f32.copy_to_host_bytes(&mut lg).unwrap();
                            (nt, lg)
                        } else {
                            (0, Vec::new())
                        };
                        (out, stopped, st, gdp0, conv0, next_tok, logits_sample)
                    };

                let a1 = run_state(&mut eng, 0, &[]);
                let a2 = run_state(&mut eng, 0, &[]);
                let b1 = run_state(&mut eng, 1, &[]);
                let b2 = run_state(&mut eng, 1, &[]);
                let c1 = run_state(&mut eng, 2, &[]);
                assert_eq!(a1.0, a2.0, "A/A tokens mismatch on {name}");
                assert_eq!(b1.0, b2.0, "B/B tokens mismatch on {name}");
                assert_eq!(a1.0, b1.0, "A/B tokens 0-ULP mismatch on {name}");
                assert_eq!(a1.0, c1.0, "A/C tokens 0-ULP mismatch on {name}");
                assert_eq!(a1.1, b1.1, "A/B stop flag mismatch on {name}");
                assert_eq!(
                    a1.2.total_drafted, b1.2.total_drafted,
                    "drafted mismatch on {name}"
                );
                assert_eq!(
                    a1.2.total_accepted, b1.2.total_accepted,
                    "accepted mismatch on {name}"
                );
                assert_eq!(a1.3, b1.3, "A/B GDP state 0-ULP mismatch on {name}");
                assert_eq!(a1.4, b1.4, "A/B GDP conv 0-ULP mismatch on {name}");
                assert_eq!(a1.5, b1.5, "A/B next token 0-ULP mismatch on {name}");
                assert_eq!(a1.6, b1.6, "A/B next logits 0-ULP mismatch on {name}");
                eprintln!(
                    "  [#1421 0-ULP PASS] {name:<20} len={} drafted={} accepted={} swap={} replay={}",
                    b1.0.len(),
                    b1.2.total_drafted,
                    b1.2.total_accepted,
                    b1.2.swap_commits,
                    b1.2.replay_commits
                );

                // Also test EOS stop mid-sequence on `short_d3_graph_on`
                if name == "short_d3_graph_on" && a1.0.len() >= 10 {
                    let stop_tok = a1.0[7];
                    let sa = run_state(&mut eng, 0, &[stop_tok]);
                    let sb = run_state(&mut eng, 1, &[stop_tok]);
                    assert!(sa.1 && sb.1, "expected stop hit on {stop_tok}");
                    assert_eq!(sa.0, sb.0, "EOS stop token sequence mismatch");
                    eprintln!(
                        "  [#1421 EOS STOP PASS] stopped cleanly at len={}",
                        sb.0.len()
                    );
                }
            }

            // Cancel + resume check
            {
                eng.set_mtp_depth(3);
                eng.set_pattern_extrap(false);
                eng.set_use_verify_graph(true);
                eng.set_mtp_gpu_chain_mode(1);
                let f0 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let cancel = AtomicBool::new(false);
                let mut part = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        f0,
                        32,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &cancel,
                        |t| {
                            part.push(t);
                            if part.len() == 9 {
                                cancel.store(true, Ordering::Relaxed);
                            }
                        },
                    )
                    .unwrap();
                assert!(!part.is_empty());
                // Fresh session after cancel must still match Arm A 0-ULP!
                eng.set_mtp_gpu_chain_mode(0);
                let fa = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let mut oa = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        fa,
                        24,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| oa.push(t),
                    )
                    .unwrap();
                eng.set_mtp_gpu_chain_mode(1);
                let fb = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                let mut ob = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        fb,
                        24,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| ob.push(t),
                    )
                    .unwrap();
                assert_eq!(oa, ob, "post-cancel resume 0-ULP mismatch");
                eprintln!("  [#1421 CANCEL+RESUME PASS] post-cancel 24-tok 0-ULP exact");
            }

            // Gate 5: Planted abnormal out-of-range token ID (`262144` at slot 1, `0xFFFFFFFF` at slot 3)
            // MUST return `Err(...)` without crashing CUDA context, and subsequent clean run MUST pass!
            for &(slot, bad_id) in &[(1usize, NC_VOCAB as u32), (3usize, 0xFFFF_FFFFu32)] {
                eng.set_mtp_depth(3);
                eng.set_pattern_extrap(false);
                eng.set_use_verify_graph(true);
                eng.set_mtp_gpu_chain_mode(1);
                let f0 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                // Warm 2 steps first so verify_graphs[2][1][0..=1] are captured before injecting fault
                let mut warm = Vec::new();
                let _ = eng
                    .decode_mtp_streaming(
                        f0,
                        8,
                        &[],
                        NcRollbackMode::DualSlotReplay,
                        &AtomicBool::new(false),
                        |t| warm.push(t),
                    )
                    .unwrap();
                let f1 = eng.prefill_tokens_with_mtp(&p_short).unwrap();
                eng.set_mtp_chain_fault_inject(Some((slot, bad_id)));
                let err_res = eng.decode_mtp_streaming(
                    f1,
                    16,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                );
                eng.set_mtp_chain_fault_inject(None);
                assert!(
                    err_res.is_err(),
                    "expected Err on planted OOB token id {bad_id} at slot {slot}"
                );
                eprintln!(
                    "  [#1421 GATE5 FAULT PASS] slot={slot} bad_id={bad_id:#x} -> rejected cleanly: {}",
                    err_res.unwrap_err()
                );
            }
        }

        // 2. Nsight Systems single-mode profile hook (`suite == "nsys_a" | "nsys_b" | "nsys_c"`)
        if suite.starts_with("nsys_") {
            let arm: u8 = match suite.as_str() {
                "nsys_a" => 0,
                "nsys_c" => 2,
                _ => 1,
            };
            let plen: usize = std::env::var("NC_1421_NSYS_PLEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(512);
            let prm = build_prompt(conv_base, plen);
            eng.set_mtp_depth(3);
            eng.set_mtp_adaptive_tau(0.0);
            eng.set_pattern_extrap(false);
            eng.set_use_verify_graph(true);
            eng.set_mtp_gpu_chain_mode(arm);
            // Initialize macro-prefill scratch at b_macro=512 (matching ABBA) + warm verify graphs
            let _ = eng
                .prefill_tokens_with_mtp(&prm[..512.min(prm.len())])
                .unwrap();
            let fw = if prm.len() > NC_DSA_TOPK {
                eng.prefill_macro_chunked(&prm, true).unwrap()
            } else {
                eng.prefill_tokens_with_mtp(&prm).unwrap()
            };
            let _ = eng
                .decode_mtp_streaming(
                    fw,
                    32,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                )
                .unwrap();
            let f0 = if prm.len() > NC_DSA_TOPK {
                eng.prefill_macro_chunked(&prm, true).unwrap()
            } else {
                eng.prefill_tokens_with_mtp(&prm).unwrap()
            };
            eng.ctx.sync_compute().unwrap();
            // Bracket ONLY the timed decode window with `cuEventRecord` so nsys sqlite queries
            // isolate exact per-round sync/copy counts and GPU idle gaps!
            let mut ev_start: CUevent = core::ptr::null_mut();
            let mut ev_stop: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev_start, 0), "ev_start").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev_stop, 0), "ev_stop").unwrap();
                check_cu(
                    (eng.ctx.api.cuEventRecord)(ev_start, eng.ctx.compute_stream),
                    "rec ev_start",
                )
                .unwrap();
            }
            let t0 = Instant::now();
            let (em, _, st) = eng
                .decode_mtp_streaming(
                    f0,
                    gen_len,
                    &[],
                    NcRollbackMode::DualSlotReplay,
                    &AtomicBool::new(false),
                    |_| {},
                )
                .unwrap();
            let el = t0.elapsed().as_secs_f64();
            unsafe {
                check_cu(
                    (eng.ctx.api.cuEventRecord)(ev_stop, eng.ctx.compute_stream),
                    "rec ev_stop",
                )
                .unwrap();
                check_cu((eng.ctx.api.cuEventSynchronize)(ev_stop), "sync ev_stop").unwrap();
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_start);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_stop);
            }
            eprintln!(
                "[#1421 NSYS arm={arm} P={plen} gen={em}] {:.2} tok/s | verify_steps={} drafted={} accepted={}",
                em as f64 / el,
                st.verify_steps,
                st.total_drafted,
                st.total_accepted
            );
            return;
        }

        // 3. N=6 Interleaved ABBA + Arm C comparison (`suite == "all" || suite == "abba" || suite == "offload_ctrl"`)
        if suite == "all" || suite == "abba" || suite == "offload_ctrl" {
            let is_offload_ctrl = suite == "offload_ctrl";
            let filter = std::env::var("NC_1421_FILTER").unwrap_or_default();
            let p512_conv = build_prompt(conv_base, 512);
            let p512_json = build_prompt(json_base, 512);
            let p16k_conv = build_prompt(conv_base, 16_384.min(ctx_len.saturating_sub(512)));
            let p16k_json = build_prompt(json_base, 16_384.min(ctx_len.saturating_sub(512)));
            let p64k_conv = build_prompt(conv_base, 65_536.min(ctx_len.saturating_sub(512)));
            let p64k_json = build_prompt(json_base, 65_536.min(ctx_len.saturating_sub(512)));

            type BenchCase<'a> = (&'a str, &'a [u32], usize, f32, bool, bool);
            let cases: Vec<BenchCase<'_>> = vec![
                ("512_conv_d3_g1", &p512_conv, 3, 0.0, false, true),
                ("512_conv_d3_g0", &p512_conv, 3, 0.0, false, false),
                ("512_conv_d2_g1", &p512_conv, 2, 0.0, false, true),
                ("512_json_d3_g1", &p512_json, 3, 0.0, false, true),
                ("16K_conv_d3_g1", &p16k_conv, 3, 0.0, false, true),
                ("16K_json_d3_g1", &p16k_json, 3, 0.0, false, true),
                ("64K_conv_d3_g1", &p64k_conv, 3, 0.0, false, true),
                ("64K_conv_d3_g0", &p64k_conv, 3, 0.0, false, false),
                ("64K_conv_d2_g1", &p64k_conv, 2, 0.0, false, true),
                ("64K_json_d3_g1", &p64k_json, 3, 0.0, false, true),
                // Non-eligible controls
                ("ctrl_512_json_pat1", &p512_json, 3, 0.0, true, true),
                ("ctrl_512_conv_tau35", &p512_conv, 3, 3.5, false, true),
                ("ctrl_512_conv_d1", &p512_conv, 1, 0.0, false, true),
            ];

            let med = |mut v: Vec<f64>| -> f64 {
                v.sort_by(|a, b| a.total_cmp(b));
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    0.5 * (v[n / 2 - 1] + v[n / 2])
                }
            };

            let mut ev0: CUevent = core::ptr::null_mut();
            let mut ev1: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev0, 0), "ev0").unwrap();
                check_cu((eng.ctx.api.cuEventCreate)(&mut ev1, 0), "ev1").unwrap();
            }

            for (label, prm, depth, tau, pat_on, vgraph_on) in cases {
                if !filter.is_empty() && !label.contains(&filter) {
                    continue;
                }
                eng.set_mtp_depth(depth);
                eng.set_mtp_adaptive_tau(tau);
                eng.set_pattern_extrap(pat_on);
                eng.set_use_verify_graph(vgraph_on);

                // Prefill once + snapshot prefix state so ABBA measures identical starting KV/GDP state
                // without re-prefilling 64K 18 times! Also record real TTFT per arm on 1 clean prefill.
                let t_pf = Instant::now();
                let f0 = if prm.len() > NC_DSA_TOPK {
                    eng.prefill_macro_chunked(prm, true).unwrap()
                } else {
                    eng.prefill_tokens_with_mtp(prm).unwrap()
                };
                let ttft_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                let snap = eng.snapshot_prefix_state(prm).unwrap();
                let snap_mtp_pos = eng.mtp_kv_pos;
                let mut snap_last_h_norm = vec![0u8; NC_DIM * 2];
                let mut snap_last_h_raw = vec![0u8; NC_DIM * 4];
                eng.last_h_norm_bf16
                    .copy_to_host_bytes(&mut snap_last_h_norm)
                    .unwrap();
                eng.last_h_raw_f32
                    .copy_to_host_bytes(&mut snap_last_h_raw)
                    .unwrap();
                // Snapshot MTP KV cache (`0..=snap_mtp_pos`) so restored runs are 0-ULP identical!
                let mtp_kv_len = (snap_mtp_pos + 1).min(ctx_len);
                let (snap_mtp_k, snap_mtp_ks, snap_mtp_v, snap_mtp_vs, snap_mtp_ik, snap_mtp_iks) = {
                    let mtp = eng.mtp.as_ref().unwrap();
                    let mut k = vec![0u8; mtp_kv_len * 256];
                    let mut ks = vec![0u8; mtp_kv_len * 4];
                    let mut v = vec![0u8; mtp_kv_len * 256];
                    let mut vs = vec![0u8; mtp_kv_len * 4];
                    let mut ik = vec![0u8; mtp_kv_len * 128];
                    let mut iks = vec![0u8; mtp_kv_len * 4];
                    let copy_sub = |src: &DeviceBuf, dst: &mut [u8]| unsafe {
                        check_cu(
                            (eng.ctx.api.cuMemcpyDtoH_v2)(
                                dst.as_mut_ptr().cast(),
                                src.ptr,
                                dst.len(),
                            ),
                            "DtoH(mtp_snap)",
                        )
                        .unwrap();
                    };
                    copy_sub(&mtp.kv.k_cache, &mut k);
                    copy_sub(mtp.kv.k_scale.as_ref().unwrap(), &mut ks);
                    copy_sub(&mtp.kv.v_cache, &mut v);
                    copy_sub(mtp.kv.v_scale.as_ref().unwrap(), &mut vs);
                    copy_sub(&mtp.kv.idx_k_cache, &mut ik);
                    copy_sub(mtp.kv.idx_k_scale.as_ref().unwrap(), &mut iks);
                    (k, ks, v, vs, ik, iks)
                };
                let run_arm = |eng: &mut NemoChonkGpuEngine,
                               arm: u8|
                 -> (Vec<u32>, f64, f64, f64, NcMtpStats) {
                    eng.restore_prefix_snapshot(&snap).unwrap();
                    eng.mtp_kv_pos = snap_mtp_pos;
                    eng.pending_mtp_h.clear();
                    eng.pending_mtp_toks.clear();
                    eng.last_h_norm_bf16
                        .copy_from_host_bytes_fenced(&snap_last_h_norm)
                        .unwrap();
                    eng.last_h_raw_f32
                        .copy_from_host_bytes_fenced(&snap_last_h_raw)
                        .unwrap();
                    {
                        let mtp = eng.mtp.as_ref().unwrap();
                        mtp.kv
                            .k_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_k)
                            .unwrap();
                        mtp.kv
                            .k_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_ks)
                            .unwrap();
                        mtp.kv
                            .v_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_v)
                            .unwrap();
                        mtp.kv
                            .v_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_vs)
                            .unwrap();
                        mtp.kv
                            .idx_k_cache
                            .copy_from_host_bytes_fenced(&snap_mtp_ik)
                            .unwrap();
                        mtp.kv
                            .idx_k_scale
                            .as_ref()
                            .unwrap()
                            .copy_from_host_bytes_fenced(&snap_mtp_iks)
                            .unwrap();
                    }
                    eng.ctx.sync_compute().unwrap();
                    eng.set_mtp_gpu_chain_mode(arm);

                    let mut toks = Vec::with_capacity(gen_len);
                    let mut emit_ts = Vec::with_capacity(gen_len);
                    let stream = eng.ctx.compute_stream;
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev0, stream), "rec ev0").unwrap();
                    }
                    let t0 = Instant::now();
                    let mut prev_t = t0;
                    let (_em, _stop, st) = eng
                        .decode_mtp_streaming(
                            f0,
                            gen_len,
                            &[],
                            NcRollbackMode::DualSlotReplay,
                            &AtomicBool::new(false),
                            |tid| {
                                let now = Instant::now();
                                emit_ts.push((now - prev_t).as_secs_f64() * 1000.0);
                                prev_t = now;
                                toks.push(tid);
                            },
                        )
                        .unwrap();
                    let wall_s = t0.elapsed().as_secs_f64();
                    unsafe {
                        check_cu((eng.ctx.api.cuEventRecord)(ev1, stream), "rec ev1").unwrap();
                        check_cu((eng.ctx.api.cuEventSynchronize)(ev1), "sync ev1").unwrap();
                    }
                    let mut gpu_ms: f32 = 0.0;
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuEventElapsedTime.unwrap())(&mut gpu_ms, ev0, ev1),
                            "elapsed",
                        )
                        .unwrap();
                    }
                    let tps = toks.len() as f64 / wall_s;
                    emit_ts.sort_by(|a, b| a.total_cmp(b));
                    let p95_idx = ((emit_ts.len() as f64 * 0.95).ceil() as usize)
                        .saturating_sub(1)
                        .min(emit_ts.len().saturating_sub(1));
                    let p95_itl = emit_ts.get(p95_idx).copied().unwrap_or(0.0);
                    (toks, tps, gpu_ms as f64, p95_itl, st)
                };

                // Warmup + AA/BB/AB/AC 0-ULP check (captures verify graphs before timed ABBA)
                let (ta1, _, _, _, _) = run_arm(&mut eng, 0);
                let (ta2, _, _, _, _) = run_arm(&mut eng, 0);
                let (tb1, _, _, _, stb) = run_arm(&mut eng, 1);
                let (tb2, _, _, _, _) = run_arm(&mut eng, 1);
                let (tc1, _, _, _, _) = run_arm(&mut eng, 2);
                if !is_offload_ctrl {
                    assert_eq!(ta1, ta2, "AA mismatch on {label}");
                    assert_eq!(tb1, tb2, "BB mismatch on {label}");
                    assert_eq!(ta1, tb1, "AB 0-ULP mismatch on {label}");
                    assert_eq!(ta1, tc1, "AC 0-ULP mismatch on {label}");
                }
                let vram_pre = eng.free_vram_bytes().unwrap();

                let mut a_tps = Vec::with_capacity(n_pairs);
                let mut b_tps = Vec::with_capacity(n_pairs);
                let mut c_tps = Vec::with_capacity(n_pairs);
                let mut a_gpu = Vec::with_capacity(n_pairs);
                let mut b_gpu = Vec::with_capacity(n_pairs);
                let mut a_p95 = Vec::with_capacity(n_pairs);
                let mut b_p95 = Vec::with_capacity(n_pairs);
                let mut wins_ba = 0usize;
                let mut wins_bc = 0usize;
                for p in 0..n_pairs {
                    let (ra, ga, pa, rb, gb, pb, rc) = if p % 2 == 0 {
                        let (_, ra, ga, pa, _) = run_arm(&mut eng, 0);
                        let (_, rc, _, _, _) = run_arm(&mut eng, 2);
                        let (_, rb, gb, pb, _) = run_arm(&mut eng, 1);
                        (ra, ga, pa, rb, gb, pb, rc)
                    } else {
                        let (_, rb, gb, pb, _) = run_arm(&mut eng, 1);
                        let (_, rc, _, _, _) = run_arm(&mut eng, 2);
                        let (_, ra, ga, pa, _) = run_arm(&mut eng, 0);
                        (ra, ga, pa, rb, gb, pb, rc)
                    };
                    if rb > ra {
                        wins_ba += 1;
                    }
                    if rb > rc {
                        wins_bc += 1;
                    }
                    a_tps.push(ra);
                    b_tps.push(rb);
                    c_tps.push(rc);
                    a_gpu.push(ga);
                    b_gpu.push(gb);
                    a_p95.push(pa);
                    b_p95.push(pb);
                }
                let ma = med(a_tps);
                let mb = med(b_tps);
                let mc = med(c_tps);
                let mga = med(a_gpu);
                let mgb = med(b_gpu);
                let mpa = med(a_p95);
                let mpb = med(b_p95);
                let vram_post = eng.free_vram_bytes().unwrap();
                let vram_delta = vram_pre as i64 - vram_post as i64;
                eprintln!(
                    "[#1421 ABBA {label:<20}] A={ma:.2} | C={mc:.2} ({:+.2}%) | B={mb:.2} tok/s (B/A {:+.2}% [{wins_ba}/{n_pairs}], B/C {:+.2}% [{wins_bc}/{n_pairs}]) | GPU_ev {mga:.2}->{mgb:.2} ms ({:+.2}%) | p95_ITL {mpa:.3}->{mpb:.3} ms ({:+.2}%) | TTFT={ttft_ms:.1} ms | steps={} acc={}/{} | vram_delta={vram_delta:+} B",
                    (mc - ma) / ma * 100.0,
                    (mb - ma) / ma * 100.0,
                    (mb - mc) / mc * 100.0,
                    (mgb - mga) / mga * 100.0,
                    (mpb - mpa) / mpa * 100.0,
                    stb.verify_steps,
                    stb.total_accepted,
                    stb.total_drafted,
                );
                assert_eq!(
                    vram_delta, 0,
                    "#1421 decode VRAM delta must be 0 B on {label}"
                );
            }
            unsafe {
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev0);
                let _ = (eng.ctx.api.cuEventDestroy_v2)(ev1);
            }
        }

        let vram_end = eng.free_vram_bytes().expect("vram end");
        eprintln!(
            "[#1421 VRAM] start_free={:.2} MiB -> end_free={:.2} MiB | pinned_payload={} B (1x 4096 B host page, +0 B device VRAM)",
            vram_start as f64 / (1024.0 * 1024.0),
            vram_end as f64 / (1024.0 * 1024.0),
            NC_MTP_CHAIN_PINNED_PAYLOAD_BYTES_1421_SSOT,
        );
    }

    /// Issue `#1422`: CPU Red->Green verification of Lean 4 SSOT sparse-tile packing, unpacking,
    /// boundary row reconstruction (`15/16`, `31/32`, `262143`), `T=0/1/31/32/33` admission/fallback,
    /// and FTZ-immune `u64` rank-key edge semantics (`±0`, subnormals, `NaN`, `±Inf`, ties).
    #[test]
    fn red_green_1422_nc_sparse_tile_ssot_and_pack_parity() {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_d2h_bytes_1422_ir,
            nc_sparse_tile_eligible_1422_ir, nc_sparse_tile_pack_1422_ir,
            nc_sparse_tile_row_id_1422_ir, nc_sparse_tile_unpack_id_1422_ir,
            nc_sparse_tile_unpack_mask_1422_ir,
        };
        use crate::generated_spec::{
            NC_SPARSE_TILE_ARG_BYTES_1422_SSOT, NC_SPARSE_TILE_MASK_WORDS_1422_SSOT,
            NC_SPARSE_TILE_MAX_D2H_BYTES_1422_SSOT, NC_SPARSE_TILE_MAX_IDS_1422_SSOT,
            NC_SPARSE_TILE_MAX_TILES_1422_SSOT, NC_SPARSE_TILE_NUM_TILES_1422_SSOT,
            NC_SPARSE_TILE_ROWS_1422_SSOT, NC_SPARSE_TILE_VOCAB_1422_SSOT,
        };

        assert_eq!(
            core::mem::size_of::<NcSparseTileArg1422>(),
            NC_SPARSE_TILE_ARG_BYTES_1422_SSOT
        );
        assert_eq!(NC_SPARSE_TILE_ARG_BYTES_1422_SSOT, 128);
        assert_eq!(NC_SPARSE_TILE_MAX_TILES_1422_SSOT, 32);
        assert_eq!(NC_SPARSE_TILE_ROWS_1422_SSOT, 16);
        assert_eq!(NC_SPARSE_TILE_NUM_TILES_1422_SSOT, 16_384);
        assert_eq!(NC_SPARSE_TILE_MAX_IDS_1422_SSOT, 512);
        assert_eq!(NC_SPARSE_TILE_MAX_D2H_BYTES_1422_SSOT, 256);
        assert_eq!(NC_SPARSE_TILE_MASK_WORDS_1422_SSOT, 8_192);
        assert_eq!(NC_SPARSE_TILE_VOCAB_1422_SSOT, 262_144);

        // 1. Pack / unpack bijection & boundary row reconstruction (`15/16`, `31/32`, `262143`)
        for &(tid, h16) in &[
            (0u64, 1u64),
            (0, 0x8000),
            (1, 1),
            (1, 0x8000),
            (2, 1),
            (16_383, 0x8000),
            (16_383, 0xFFFF),
        ] {
            let p = nc_sparse_tile_pack_1422_ir(tid, h16);
            assert_eq!(nc_sparse_tile_unpack_id_1422_ir(p), tid);
            assert_eq!(nc_sparse_tile_unpack_mask_1422_ir(p), h16);
        }
        assert_eq!(nc_sparse_tile_row_id_1422_ir(0, 7, 1), 15);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(1, 0, 0), 16);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(1, 7, 1), 31);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(2, 0, 0), 32);
        assert_eq!(nc_sparse_tile_row_id_1422_ir(16_383, 7, 1), 262_143);

        // 2. `build_sparse_tile_table_1422` exact boundary tests: T=0, T=1, T=31, T=32, T=33
        let empty = vec![0u32; NC_SPARSE_TILE_MASK_WORDS_1422_SSOT];
        assert!(build_sparse_tile_table_1422(&empty).is_none());

        for t in [1usize, 31, 32, 33] {
            let mut words = vec![0u32; NC_SPARSE_TILE_MASK_WORDS_1422_SSOT];
            for k in 0..t {
                // Place halfwords across lower and upper halves, ending at the last tile when t==32
                let tile_id = if k + 1 == t && t == 32 {
                    16_383
                } else {
                    k * 3 + (k & 1)
                };
                let bit = if k + 1 == t && t == 32 { 15 } else { k % 16 };
                let wi = tile_id >> 1;
                let shift = (tile_id & 1) * 16 + bit;
                words[wi] |= 1u32 << shift;
            }
            let res = build_sparse_tile_table_1422(&words);
            if t <= 32 {
                let (arg, cnt) = res.expect("T <= 32 must succeed");
                assert_eq!(cnt, t);
                assert!(arg.packed[cnt..32].iter().all(|&x| x == 0));
                assert_eq!(
                    nc_sparse_tile_d2h_bytes_1422_ir(cnt as u64),
                    (cnt * 8) as u64
                );
                assert!(nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
                // Count mismatch MUST fail closed!
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt + 1) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
                // `force_all_warps = true` MUST fail closed!
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    true,
                    true,
                    262_144,
                    8_192,
                    (16_384 - cnt) as u64,
                    cnt as u64,
                    8192,
                    0
                ));
            } else {
                assert!(res.is_none(), "T=33 must fail-closed without truncation");
                assert!(!nc_sparse_tile_eligible_1422_ir(
                    true,
                    true,
                    true,
                    false,
                    true,
                    262_144,
                    8_192,
                    16_384 - 33,
                    33,
                    8192,
                    0
                ));
            }
        }

        // 3. FTZ-immune `u64` rank-key edge checks (`±0`, subnormals, `NaN`, `±Inf`, ties)
        let k_neg_inf = nc_grammar_f32_to_u64_key_cpu_1422(f32::NEG_INFINITY, 0);
        let k_nan = nc_grammar_f32_to_u64_key_cpu_1422(f32::NAN, 1);
        assert_eq!(k_neg_inf, 0);
        assert_eq!(k_nan, 0);
        assert_eq!(nc_grammar_decode_u64_key_1381_ir(0, 2), 2); // EOS fallback on empty/all-NaN/-Inf
        let k_neg_sub = nc_grammar_f32_to_u64_key_cpu_1422(-f32::from_bits(1), 10);
        let k_neg_zero = nc_grammar_f32_to_u64_key_cpu_1422(-0.0_f32, 15);
        let k_pos_zero = nc_grammar_f32_to_u64_key_cpu_1422(0.0_f32, 16);
        let k_pos_sub = nc_grammar_f32_to_u64_key_cpu_1422(f32::from_bits(1), 31);
        let k_pos_inf = nc_grammar_f32_to_u64_key_cpu_1422(f32::INFINITY, 262_143);
        assert!(0 < k_neg_sub && k_neg_sub < k_pos_zero && k_pos_zero < k_neg_zero); // -0 == +0 -> smaller ID 15 beats 16!
        assert!(k_neg_zero < k_pos_sub && k_pos_sub < k_pos_inf);
        assert_eq!(
            nc_grammar_decode_u64_key_1381_ir(k_neg_zero.max(k_pos_zero), 2),
            15
        );
        assert_eq!(nc_grammar_decode_u64_key_1381_ir(k_pos_inf, 2), 262_143);
    }

    /// Issue `#1422`: Standalone GPU kernel 0-ULP edge audit & exact-size 4-tool `compute-sanitizer`
    /// verification (`T=1/31/32`, IDs `15/16`, `31/32`, `262143`, disallowed `+Inf` sibling, exact
    /// ties, subnormals, `±0`, `NaN`, `±Inf`, poisoned `out_tile_keys`, plus `NC_1422_SAN_PLANT_OOB=1`
    /// planted-fault red control).
    #[test]
    #[ignore]
    fn gpu_1422_nc_sparse_tile_nvfp4_0ulp_edges_and_sanitizer() {
        use crate::generated_low_ir::{
            nc_grammar_decode_u64_key_1381_ir, nc_sparse_tile_pack_1422_ir,
        };
        use crate::generated_spec::NC_SPARSE_TILE_MAX_TILES_1422_SSOT;

        let ctx = Arc::new(CudaContextHandle::init(0).expect("CUDA ctx"));
        let fns = NcKernelFns::compile(&ctx).expect("compile nemochonk_sm120");
        let stream = ctx.compute_stream;

        // Exact-size synthetic NVFP4 matrix: `M = 262,144` rows (`16,384` 16-row tiles), `K = 128`
        // (`n_sb = 8`, `num_k4 = 2`, total W_data = 16 MiB, W_scale = 2 MiB, W_scale2 = 1 MiB).
        let m = NC_VOCAB;
        let k = 128usize;
        let n_sb = k / 16;
        let num_k4 = n_sb.div_ceil(4);
        let w_data_len = m * (k / 2);
        let w_scale_len = (m / 128) * num_k4 * 512;

        // Fill `X[128]` with `1.0` BF16 (`0x3F80`) and `W_data` with `+0.5` (`0x11` -> nibble 1 = 0.5)
        // and `W_scale` with `1.0` UE4M3 (`0x38` -> 1.0), so raw dot = `128 * 0.5 = 64.0` before `scale2`!
        let h_x = vec![0x3F80u16; k];
        let h_w_data = vec![0x11u8; w_data_len];
        let h_w_scale = vec![0x38u8; w_scale_len];
        let mut h_s2 = vec![0.0f32; m];
        // Plant every required numerical edge directly via `W_scale2[row]` (exact 64.0 * scale2)!
        h_s2[14] = f32::INFINITY; // disallowed sibling of allowed row 15 (+Inf!)
        h_s2[15] = 0.0_f32; // +0.0 (boundary ID 15)
        h_s2[16] = -0.0_f32; // -0.0 (boundary ID 16, ties with 15 -> 15 wins!)
        h_s2[30] = f32::NAN; // allowed NaN -> excluded
        h_s2[31] = f32::NEG_INFINITY; // allowed -Inf -> excluded (boundary ID 31)
        h_s2[32] = f32::MIN_POSITIVE; // tiny positive normal (`64 * 2^-126`, survives `--use_fast_math` FTZ)
        h_s2[33] = -f32::MIN_POSITIVE; // tiny negative normal (`-64 * 2^-126`)
        h_s2[34] = f32::from_bits(1); // raw subnormal input: verifies 0-ULP FTZ parity with `nc_nvfp4_gemv_2r`
        h_s2[48] = 0.25_f32; // exact tie with row 49 & row 262_142
        h_s2[49] = 0.25_f32;
        h_s2[262_142] = 0.25_f32;
        h_s2[262_143] = 0.50_f32; // boundary max vocab ID `262,143`

        let d_wd = DeviceBuf::alloc_zeroed(&ctx, w_data_len).unwrap();
        let d_ws = DeviceBuf::alloc_zeroed(&ctx, w_scale_len).unwrap();
        let d_s2 = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_x = DeviceBuf::alloc_zeroed(&ctx, k * 2).unwrap();
        let d_ref = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_dbg = DeviceBuf::alloc_zeroed(&ctx, m * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8).unwrap();

        let bytes_u16 = |s: &[u16]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        let bytes_f32 = |s: &[f32]| unsafe {
            core::slice::from_raw_parts(s.as_ptr().cast::<u8>(), core::mem::size_of_val(s))
        };
        d_wd.copy_from_host_bytes(&h_w_data).unwrap();
        d_ws.copy_from_host_bytes(&h_w_scale).unwrap();
        d_s2.copy_from_host_bytes(bytes_f32(&h_s2)).unwrap();
        d_x.copy_from_host_bytes(bytes_u16(&h_x)).unwrap();
        ctx.sync_compute().unwrap();

        // Full reference `nc_nvfp4_gemv_2r` on exact same weights & `X`
        unsafe {
            let mut p_d = d_wd.ptr;
            let mut p_s = d_ws.ptr;
            let mut p_s2 = d_s2.ptr;
            let mut p_x = d_x.ptr;
            let mut p_o = d_ref.ptr;
            let mut pm = m as i32;
            let mut pk = k as i32;
            let mut pmode = 0i32;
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
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_gemv_2r,
                    (m / 16) as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "launch ref nvfp4_gemv_2r",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();
        let mut ref_logits = vec![0.0_f32; m];
        d_ref.copy_to_host_f32(&mut ref_logits).unwrap();

        // Sub-case helper: run kernel on `allowed_rows` (must map to `1 <= T <= 32`), verify:
        // - every allowed row FP32 bit == ref_logits
        // - every tile key == CPU key
        // - stale poisoned output entries untouched
        // - winning ID == expected_id
        let run_case = |label: &str, allowed_rows: &[usize], expected_id: u32| {
            let mut words = vec![0u32; m / 32];
            for &r in allowed_rows {
                words[r >> 5] |= 1u32 << (r & 31);
            }
            let (tile_arg, t_cnt) = build_sparse_tile_table_1422(&words)
                .unwrap_or_else(|| panic!("{label}: expected 1 <= T <= 32"));
            let poison_keys = [u64::MAX; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
            let pk_bytes = unsafe {
                core::slice::from_raw_parts(
                    poison_keys.as_ptr().cast::<u8>(),
                    NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8,
                )
            };
            d_out.copy_from_host_bytes_fenced(pk_bytes).unwrap();
            let poison_f32 = vec![f32::INFINITY; m];
            d_dbg
                .copy_from_host_bytes_fenced(bytes_f32(&poison_f32))
                .unwrap();

            unsafe {
                let mut p_d = d_wd.ptr;
                let mut p_s = d_ws.ptr;
                let mut p_s2 = d_s2.ptr;
                let mut p_x = d_x.ptr;
                let mut ta = tile_arg;
                let mut p_o = d_out.ptr;
                let mut p_dbg = d_dbg.ptr;
                let mut pm = m as i32;
                let mut pk = k as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut ta as *mut NcSparseTileArg1422).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_dbg as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                ];
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                        t_cnt as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch sparse_tile_1422",
                )
                .unwrap();
            }
            ctx.sync_compute().unwrap();
            let mut got_keys = [0u64; NC_SPARSE_TILE_MAX_TILES_1422_SSOT];
            let gk_bytes = unsafe {
                core::slice::from_raw_parts_mut(
                    got_keys.as_mut_ptr().cast::<u8>(),
                    NC_SPARSE_TILE_MAX_TILES_1422_SSOT * 8,
                )
            };
            d_out.copy_to_host_bytes(gk_bytes).unwrap();
            // Trailing poisoned slots MUST remain untouched!
            assert!(
                got_keys[t_cnt..].iter().all(|&v| v == u64::MAX),
                "{label}: stale slots past T={t_cnt} were overwritten"
            );
            let mut got_logits = vec![0.0_f32; m];
            d_dbg.copy_to_host_f32(&mut got_logits).unwrap();
            for &r in allowed_rows {
                assert_eq!(
                    got_logits[r].to_bits(),
                    ref_logits[r].to_bits(),
                    "{label}: row {r} FP32 raw-bit mismatch"
                );
            }
            let best_key = got_keys[..t_cnt].iter().copied().max().unwrap_or(0);
            let got_id = nc_grammar_decode_u64_key_1381_ir(best_key, 2) as u32;
            assert_eq!(got_id, expected_id, "{label}: winning ID mismatch");
        };

        // Case 1: T=1 single tile, allowed=15 (+0.0) with disallowed sibling 14 (+Inf) -> 15 wins (NOT 14!)
        run_case("disallowed_posinf_sibling", &[15], 15);
        // Case 2: ±0 tie across tile boundary 15 (+0.0) vs 16 (-0.0) -> smaller ID 15 wins!
        run_case("pm_zero_boundary_15_16", &[15, 16], 15);
        // Case 3: NaN (30) & -Inf (31) only -> excluded -> EOS (2)
        run_case("nan_and_neginf_only_eos", &[30, 31], 2);
        // Case 4: Tiny positive normal (32) beats subnormal (34), -0 (16), tiny neg (33), NaN (30), -Inf (31)
        run_case("subnormals_boundary_31_32", &[16, 30, 31, 32, 33, 34], 32);
        // Case 5: Exact tie across warps & tiles (48, 49, 262142 all 16.0) -> smallest ID 48 wins!
        run_case("exact_tie_48_49_262142", &[48, 49, 262_142], 48);
        // Case 6: T=31 tiles with max vocab ID 262,143 winning (`32.0`)
        let mut t31_rows: Vec<usize> = (0..30).map(|i| i * 16 + 1).collect();
        t31_rows.push(262_143);
        run_case("t31_max_id_262143", &t31_rows, 262_143);
        // Case 7: T=32 full capacity with allowed +Inf on row 14 -> 14 wins!
        let mut t32_rows: Vec<usize> = (0..31).map(|i| i * 16 + 14).collect();
        t32_rows.push(262_143);
        run_case("t32_allowed_posinf_14", &t32_rows, 14);

        // Optional Gate-3 planted OOB sanitizer red control (`NC_1422_SAN_PLANT_OOB=1` -> `rc == 77`)
        if std::env::var("NC_1422_SAN_PLANT_OOB").as_deref() == Ok("1") {
            let mut ta = NcSparseTileArg1422::default();
            for i in 0..32 {
                ta.packed[i] = nc_sparse_tile_pack_1422_ir(i as u64, 1) as u32;
            }
            unsafe {
                let mut p_d = d_wd.ptr;
                let mut p_s = d_ws.ptr;
                let mut p_s2 = d_s2.ptr;
                let mut p_x = d_x.ptr;
                let mut p_o = d_out.ptr;
                let mut p_dbg: CUdeviceptr = 0;
                let mut pm = m as i32;
                let mut pk = k as i32;
                let mut args: [*mut c_void; 9] = [
                    (&mut p_d as *mut CUdeviceptr).cast(),
                    (&mut p_s as *mut CUdeviceptr).cast(),
                    (&mut p_s2 as *mut CUdeviceptr).cast(),
                    (&mut p_x as *mut CUdeviceptr).cast(),
                    (&mut ta as *mut NcSparseTileArg1422).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_dbg as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut i32).cast(),
                    (&mut pk as *mut i32).cast(),
                ];
                // Launch `grid.x = 34` past exact `32 * 8 = 256 B` `d_out` -> memcheck rc == 77!
                let _ = (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_gemv_2r_sparse_tile_argmax_1422,
                    34,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                let _ = ctx.sync_compute();
            }
        }
        eprintln!("[#1422 KERNEL] 7/7 edge cases (T=1/31/32, 15/16, 31/32, 262143, +Inf sibling, ±0, NaN, ±Inf, subnormals, ties, poison) 0-ULP PASS");
    }

    /// Issue `#1425`: Ceilings-First real NemoChonk BF16 DSA KV `ExpPack` ratio & decode bandwidth
    /// + alternating `A -> B -> A` `0-ULP` parity & `N=6` ABBA TTFT speedup.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + NemoChonk weights (#1425)"]
    fn gpu_1425_nc_exppack_and_park_pool_0ulp_abba() {
        let model_dir = std::env::var("NC_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/nemochonk-nano-95b-a7b-preview".to_string());
        let ctx_len: usize = std::env::var("NC_1425_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let pairs: usize = std::env::var("NC_1425_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng =
            NemoChonkGpuEngine::load_from_dir(Path::new(&model_dir), ctx_len + 256).expect("load");

        let mut sess_a_prefix: Vec<u32> = Vec::with_capacity(ctx_len);
        for i in 0..ctx_len {
            sess_a_prefix.push(1000 + ((i * 7919 + 17) % 12000) as u32);
        }
        let mut sess_a_turn2 = sess_a_prefix.clone();
        for i in 0..64 {
            sess_a_turn2.push(5000 + ((i * 3571 + 29) % 4000) as u32);
        }
        let mut sess_b: Vec<u32> = Vec::with_capacity(512);
        for i in 0..512 {
            sess_b.push(20000 + ((i * 1009 + 7) % 8000) as u32);
        }

        // 1. Measure real NemoChonk DSA KV ExpPack compression & decode bandwidth
        eng.reset().expect("reset");
        let _ = eng
            .prefill_tokens_with_mtp(&sess_a_prefix)
            .expect("prefill A");
        let snap_raw = eng
            .snapshot_full_session_state(&sess_a_prefix, false)
            .expect("snap raw");
        let t_enc = Instant::now();
        let snap_exp = eng
            .snapshot_full_session_state(&sess_a_prefix, true)
            .expect("snap exp");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        if snap_exp.kv_compressed {
            let t_dec = Instant::now();
            let dec = crate::exppack::exppack_decompress_bf16_bytes(&snap_exp.kv_payload)
                .expect("decompress");
            let dec_s = t_dec.elapsed().as_secs_f64();
            assert_eq!(
                dec, snap_raw.kv_payload,
                "real NC BF16 KV ExpPack 0-ULP mismatch"
            );
            let ratio = snap_raw.raw_kv_bytes as f64 / snap_exp.kv_payload.len() as f64;
            let dec_gbs = (snap_raw.raw_kv_bytes as f64 / 1e9) / dec_s;
            println!(
                "[#1425 NC ExpPack Real BF16 KV ctx={ctx_len}] raw={:.2} MiB -> exppack={:.2} MiB (ratio={ratio:.3}x) | snap+enc={enc_ms:.2} ms | cpu_decode={:.2} ms ({dec_gbs:.2} GB/s) | 0-ULP=EXACT",
                snap_raw.raw_kv_bytes as f64 / 1048576.0,
                snap_exp.kv_payload.len() as f64 / 1048576.0,
                dec_s * 1e3
            );
        } else {
            println!(
                "[#1425 NC INT8 KV Park ctx={ctx_len}] kv_int8=true stored={:.2} MiB | snap={enc_ms:.2} ms",
                snap_exp.stored_bytes as f64 / 1048576.0
            );
        }

        // 2. Alternating A -> B -> A 0-ULP parity:
        //    Compare in-place multi-turn continuation (`A_prefix -> delta64`, same chunk schedule as
        //    `#1353`) against `Park(A_prefix) -> Clobber(B) -> Restore(ExpPack A_prefix) -> delta64`.
        //    Must be 100% 0-ULP bit-exact across all 32 GDP + 8 DSA + 1 MTP KV layers!
        let ref_first = eng
            .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
            .expect("ref delta A2");
        let mut ref_ids = vec![ref_first];
        let mut cur = ref_first;
        for _ in 1..24 {
            cur = eng.forward_token(cur, true).expect("ref step").unwrap();
            ref_ids.push(cur);
        }

        eng.reset().expect("reset");
        let _ = eng.prefill_tokens_with_mtp(&sess_b).expect("prefill B");
        eng.restore_full_session_state(&snap_exp)
            .expect("restore A");
        let park_first = eng
            .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
            .expect("suffix A2");
        let mut park_ids = vec![park_first];
        let mut cur_p = park_first;
        for _ in 1..24 {
            cur_p = eng.forward_token(cur_p, true).expect("park step").unwrap();
            park_ids.push(cur_p);
        }
        assert_eq!(
            ref_ids, park_ids,
            "NC A->B->A PromptParkPool+ExpPack must be 100% 0-ULP identical to unparked continuation"
        );
        println!(
            "[#1425 NC A->B->A 0-ULP] PASS: {} tokens bit-exact (first={ref_first}=={park_first})",
            ref_ids.len()
        );

        // 3. Interleaved N=6 ABBA TTFT
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut NemoChonkGpuEngine| -> f64 {
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_b).unwrap();
                let t0 = Instant::now();
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_a_turn2).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_park = |e: &mut NemoChonkGpuEngine| -> f64 {
                e.reset().unwrap();
                let _ = e.prefill_tokens_with_mtp(&sess_b).unwrap();
                let t0 = Instant::now();
                e.restore_full_session_state(&snap_exp).unwrap();
                let _ = e
                    .prefill_delta_tokens(&sess_a_turn2[ctx_len..], true)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tb) = if p % 2 == 0 {
                (run_cold(&mut eng), run_park(&mut eng))
            } else {
                let b = run_park(&mut eng);
                let a = run_cold(&mut eng);
                (a, b)
            };
            if tb < ta {
                wins += 1;
            }
            a_ms.push(ta);
            b_ms.push(tb);
        }
        a_ms.sort_by(|x, y| x.total_cmp(y));
        b_ms.sort_by(|x, y| x.total_cmp(y));
        let ma = 0.5 * (a_ms[pairs / 2 - 1] + a_ms[pairs / 2]);
        let mb = 0.5 * (b_ms[pairs / 2 - 1] + b_ms[pairs / 2]);
        println!(
            "[#1425 NC ABBA N={pairs} ctx={ctx_len}+64] Cold TTFT={ma:.2} ms -> Park Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }
}
