#![allow(unused_imports)]
//! Stage 4: Ultra-Fast Macro-Chunk `mxf4nvf4.m16n8k64` Tensor Core Prefill + Double-Buffered
//! Overlapped Cold-Expert Streaming + `INT8` 64K DSA Sparse MQA for `NemoChonk-Nano-95B-A7B`.
//!
//! Designed to sustain `> 7,600–10,000+ tok/s` at BOTH `16K` and `64K` on `RTX PRO 4500 32GB`
//! (and `> 20,000 tok/s` On-VRAM on `RTX PRO 5000 72GB`) while preserving all `298/512` decode
//! expert cache slots by allocating macro-prefill scratch lazily!

use core::ffi::c_void;
use std::sync::Arc;

use crate::cuda_ffi::{
    check_cu, CUdeviceptr, CUevent, CUstream, CudaContextHandle, DeviceBuf, PinnedHostBuf,
};
use crate::generated_low_ir::{
    nc_cursor_has_more_1387_ir, nc_dsa_use_topk_1387_ir, nc_last_block_dense_start_1433_ir,
    nc_last_block_keep_subbatch_1433_ir, nc_last_block_tail_prune_1433_ir,
    nc_macro_cold_prefetch_has_next_1387_ir, nc_macro_cold_wave_exp_fits_1285_ir,
    nc_macro_grid_y_valid_1387_ir, nc_macro_layer_tiles_overflow_1387_ir,
    nc_macro_sub_batch_len_1285_ir, nc_macro_tc_bf16_eligible_1387_ir,
    nc_macro_tc_nvfp4_eligible_1387_ir, nc_macro_tile_fits_1285_ir, nc_macro_wave_nonempty_1387_ir,
    nc_macro_wave_pair_fits_1285_ir, nc_macro_wy_gdp_eligible_1387_ir,
    nc_offload_slot_resident_1387_ir, nc_prefill_ctx_valid_1387_ir,
    nc_prefill_is_last_chunk_1387_ir, nc_prefill_skip_final_dense_1348_ir,
    nc_tekken_text_nonempty_1387_ir,
};
use crate::generated_spec::{
    NC_COLD_WAVE_EXPS_SSOT, NC_LAYER_MAX_TILES_SSOT, NC_MACRO_B_LARGE_1387_SSOT,
    NC_MACRO_B_MED_1387_SSOT, NC_MACRO_B_SMALL_1387_SSOT, NC_MACRO_B_XL_1387_SSOT,
    NC_MACRO_IDX_SUB_B_SSOT, NC_MACRO_SUB_B_SSOT, NC_NUM_BLOCKS_SSOT, NC_NUM_EXPERTS_SSOT,
    NC_WAVE_MAX_PAIRS_SSOT, NC_WAVE_MAX_TILES_SSOT,
};

use crate::dense_quant_nvfp4::NcLinearPtr;
use crate::moe_offload_lfu::{
    NcExpertStorage, NcOffloadedExpertLayer, NC_W1_DATA_STRIDE, NC_W1_SCALE_STRIDE,
    NC_W2_DATA_STRIDE, NC_W2_SCALE_STRIDE,
};

pub const NC_MACRO_SUB_B: usize = NC_MACRO_SUB_B_SSOT;
pub const NC_MACRO_IDX_SUB_B: usize = NC_MACRO_IDX_SUB_B_SSOT;
pub const NC_WAVE_MAX_PAIRS: usize = NC_WAVE_MAX_PAIRS_SSOT;
pub const NC_WAVE_MAX_TILES: usize = NC_WAVE_MAX_TILES_SSOT;
pub const NC_LAYER_MAX_TILES: usize = NC_LAYER_MAX_TILES_SSOT;
pub const NC_COLD_WAVE_EXPS: usize = NC_COLD_WAVE_EXPS_SSOT;

/// Matches `struct NcMoeWaveTileDesc` in `kernels/nemochonk_sm120.cu` (16 bytes).
const NC_DIM: usize = crate::generated_spec::NC_DIM_SSOT;
const NC_STREAMS: usize = crate::generated_spec::NC_NUM_RESIDUALS_SSOT;
const NC_HIDDEN_DIM: usize = crate::generated_spec::NC_HIDDEN_DIM_1650_SSOT;
const NC_MOE_EXPERTS: usize = crate::generated_spec::NC_NUM_EXPERTS_SSOT;
const NC_MOE_TOPK: usize = crate::generated_spec::NC_TOP_K_SSOT;
const NC_MOE_HIDDEN: usize = crate::generated_spec::NC_EXPERT_HIDDEN_SSOT;
const NC_MOE_LATENT: usize = crate::generated_spec::NC_EXPERT_LATENT_SSOT;
const NC_DSA_HEADS: usize = crate::generated_spec::NC_ATTN_HEADS_SSOT;
const NC_DSA_HEAD_DIM: usize = crate::generated_spec::NC_ATTN_HEAD_DIM_SSOT;
const NC_DSA_IDX_HEADS: usize = crate::generated_spec::NC_DSA_IDX_HEADS_SSOT;
const NC_DSA_IDX_DIM: usize = crate::generated_spec::NC_DSA_IDX_DIM_SSOT;
const NC_DSA_TOPK: usize = crate::generated_spec::NC_DSA_TOPK_SSOT;
const NC_GDP_CONV_CH: usize = crate::generated_spec::NC_GDP_CONV_CH_SSOT;
const NC_GDP_V_TOTAL: usize = crate::generated_spec::NC_GDP_V_TOTAL_SSOT;
const NC_GDP_IN_ROWS: usize = crate::generated_spec::NC_GDP_IN_ROWS_SSOT;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeWaveTileDesc {
    pub local_slot: i32,
    pub wave_pair_base: i32,
    pub global_pair_base: i32,
    pub live_n: i32,
}

pub struct ColdWavePlan {
    /// Global expert IDs to DMA into `stage[buf][0..exps.len()]`.
    pub exps: Vec<usize>,
    /// Global pair positions (`sorted_tok_idx` indices) for this wave.
    pub gpos: Vec<i32>,
    /// 64-token TC tiles referencing `local_slot in 0..exps.len()`.
    pub tiles: Vec<NcMoeWaveTileDesc>,
}

pub struct ResidentWavePlan {
    pub gpos: Vec<i32>,
    pub tiles: Vec<NcMoeWaveTileDesc>,
}

/// Lazily allocated macro-chunk prefill scratch (`~580 MiB` at `b_macro=8192`, `64K` ctx).
pub struct NcMacroPrefillScratch {
    pub b_macro: usize,
    pub max_ctx_alloc: usize,
    // Macro-chunk persistent state across all 40 layers
    pub tok_ids_macro: DeviceBuf,   // [b_macro] U32
    pub streams_macro: DeviceBuf,   // [b_macro, 3, 3072] F32
    pub latent_in: DeviceBuf,       // [b_macro, 768] F32
    pub latent_out: DeviceBuf,      // [b_macro, 768] F32
    pub latent_out_bf16: DeviceBuf, // [b_macro, 768] BF16
    pub top_ids_macro: DeviceBuf,   // [b_macro, 10] I32
    pub top_w_macro: DeviceBuf,     // [b_macro, 10] F32
    // Expert bucketing buffers
    pub exp_counts: DeviceBuf,       // [512] I32
    pub exp_cursors: DeviceBuf,      // [512] I32
    pub h_exp_counts: PinnedHostBuf, // [512] I32 (2 KiB)
    pub h_exp_offsets: PinnedHostBuf,
    pub sorted_tok_idx: DeviceBuf, // [b_macro * 10] I32
    pub sorted_top_w: DeviceBuf,   // [b_macro * 10] F32
    // Sub-batch (`sub_b = 512`) dense / GDP / DSA / Shared scratch
    pub x_sub: DeviceBuf,              // [512, 3072] BF16
    pub upd_sub: DeviceBuf,            // [512, 3072] F32
    pub gdp_in_sub: DeviceBuf,         // [512, 18528] F32
    pub gdp_conv_sub: DeviceBuf,       // [512, 16896] F32
    pub gdp_out_sub: DeviceBuf,        // [512, 1536] BF16
    pub dsa_qkv_sub: DeviceBuf,        // [512, 4608] F32
    pub dsa_out_sub: DeviceBuf,        // [512, 4096] BF16
    pub idx_k_sub: DeviceBuf,          // [512, 128] F32
    pub dense_mid_bf16_sub: DeviceBuf, // [512, 12288] BF16
    pub gate_down_sub: DeviceBuf,      // [512, 1280] F32
    // 1-term NVFP4 TC activation scratch (`[512, max_K=12288]`)
    pub act_codes: DeviceBuf, // [512, 6144] U8
    pub act_sc: DeviceBuf,    // [512, 192] U32
    pub act_gs: DeviceBuf,    // [512] F32
    // GPU Radix Top-2048 Lightning Indexer scratch (`[128, max_ctx]` scores + `[512, 2048]` topk!)
    pub idx_q_norm_sub: DeviceBuf, // [128, 3072] BF16
    pub idx_q_sub: DeviceBuf,      // [128, 512] F32
    pub idx_w_sub: DeviceBuf,      // [128, 4] F32
    pub idx_scores_sub: DeviceBuf, // [128, max_ctx] F32
    pub idx_hist_sub: DeviceBuf,   // [128, 2048] U32
    pub idx_topk_sub: DeviceBuf,   // [512, 2048] I32 (4 MiB -> single 512-CTA MQA launch!)
    // Wave-grouped MoE TC buffers (`<= 4096` pairs per wave; per-layer flat gpos/tiles = 0 race!)
    pub layer_wave_gpos: DeviceBuf, // [b_macro * 10] I32
    pub h_layer_wave_gpos: PinnedHostBuf,
    pub layer_wave_tiles: DeviceBuf, // [NC_LAYER_MAX_TILES] NcMoeWaveTileDesc
    pub h_layer_wave_tiles: PinnedHostBuf,
    pub wave_x_codes: DeviceBuf,   // [4096, 384] U8
    pub wave_x_sc: DeviceBuf,      // [4096, 12] U32
    pub wave_x_gs: DeviceBuf,      // [4096] F32
    pub wave_mid_bf16: DeviceBuf,  // [4096, 4096] BF16 (32 MiB; also reused as WY GDP scratch!)
    pub wave_mid_codes: DeviceBuf, // [4096, 2048] U8 (8 MiB)
    pub wave_mid_sc: DeviceBuf,    // [4096, 64] U32
    pub wave_mid_gs: DeviceBuf,    // [4096] F32
    // Batched MTP KV-only sync scratch (`sub_b = 512`)
    pub mtp_concat_sub: DeviceBuf, // [512, 6144] BF16
    pub mtp_x_f32_sub: DeviceBuf,  // [512, 3072] F32
    // Multi-buffered PCIe cold-expert staging ring (`n_slots x 8` experts, only if offloaded!)
    pub cold_stage: Option<NcColdStageRing>,
}

pub struct NcColdStageRing {
    pub ctx: Arc<CudaContextHandle>,
    pub n_slots: usize,
    pub w1_data: Vec<DeviceBuf>,
    pub w1_scale: Vec<DeviceBuf>,
    pub w1_scale2: Vec<DeviceBuf>,
    pub w2_data: Vec<DeviceBuf>,
    pub w2_scale: Vec<DeviceBuf>,
    pub w2_scale2: Vec<DeviceBuf>,
    pub ev_ready: Vec<CUevent>,
    pub ev_consumed: Vec<CUevent>,
}

unsafe impl Send for NcColdStageRing {}
unsafe impl Send for NcMacroPrefillScratch {}

impl Drop for NcColdStageRing {
    fn drop(&mut self) {
        unsafe {
            for i in 0..self.n_slots.min(NC_COLD_WAVE_EXPS_SSOT) {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_ready[i]);
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_consumed[i]);
            }
        }
    }
}

impl NcColdStageRing {
    pub fn bytes_per_slot() -> usize {
        NC_COLD_WAVE_EXPS
            * (NC_W1_DATA_STRIDE
                + NC_W1_SCALE_STRIDE
                + 4
                + NC_W2_DATA_STRIDE
                + NC_W2_SCALE_STRIDE
                + 4)
    }

    pub fn alloc(ctx: &Arc<CudaContextHandle>, n_slots: usize) -> Result<Self, String> {
        let mut ev_ready = vec![core::ptr::null_mut(); n_slots];
        let mut ev_consumed = vec![core::ptr::null_mut(); n_slots];
        unsafe {
            for i in 0..n_slots.min(NC_COLD_WAVE_EXPS_SSOT) {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev_ready[i], 0x2),
                    "cuEventCreate(cold_ready)",
                )?;
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev_consumed[i], 0x2),
                    "cuEventCreate(cold_consumed)",
                )?;
            }
        }
        let mut w1_data = Vec::with_capacity(n_slots);
        let mut w1_scale = Vec::with_capacity(n_slots);
        let mut w1_scale2 = Vec::with_capacity(n_slots);
        let mut w2_data = Vec::with_capacity(n_slots);
        let mut w2_scale = Vec::with_capacity(n_slots);
        let mut w2_scale2 = Vec::with_capacity(n_slots);
        for _ in 0..n_slots.min(NC_COLD_WAVE_EXPS_SSOT) {
            w1_data.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_COLD_WAVE_EXPS * NC_W1_DATA_STRIDE,
            )?);
            w1_scale.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_COLD_WAVE_EXPS * NC_W1_SCALE_STRIDE,
            )?);
            w1_scale2.push(DeviceBuf::alloc_zeroed(ctx, NC_COLD_WAVE_EXPS * 4)?);
            w2_data.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_COLD_WAVE_EXPS * NC_W2_DATA_STRIDE,
            )?);
            w2_scale.push(DeviceBuf::alloc_zeroed(
                ctx,
                NC_COLD_WAVE_EXPS * NC_W2_SCALE_STRIDE,
            )?);
            w2_scale2.push(DeviceBuf::alloc_zeroed(ctx, NC_COLD_WAVE_EXPS * 4)?);
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            n_slots,
            w1_data,
            w1_scale,
            w1_scale2,
            w2_data,
            w2_scale,
            w2_scale2,
            ev_ready,
            ev_consumed,
        })
    }

    pub(crate) unsafe fn enqueue_wave_h2d(
        &self,
        buf_idx: usize,
        exps: &[usize],
        off: &NcOffloadedExpertLayer,
    ) -> Result<(), String> {
        let h2d = self.ctx.h2d_stream;
        for (slot, &eu) in exps.iter().enumerate() {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w1_data[buf_idx].ptr + (slot * NC_W1_DATA_STRIDE) as u64,
                    off.h_w1_data.host_ptr.add(eu * NC_W1_DATA_STRIDE).cast(),
                    NC_W1_DATA_STRIDE,
                    h2d,
                ),
                "HtoD(macro_cold_w1_d)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w1_scale[buf_idx].ptr + (slot * NC_W1_SCALE_STRIDE) as u64,
                    off.h_w1_scale.host_ptr.add(eu * NC_W1_SCALE_STRIDE).cast(),
                    NC_W1_SCALE_STRIDE,
                    h2d,
                ),
                "HtoD(macro_cold_w1_s)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w1_scale2[buf_idx].ptr + (slot * 4) as u64,
                    off.h_w1_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoD(macro_cold_w1_s2)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w2_data[buf_idx].ptr + (slot * NC_W2_DATA_STRIDE) as u64,
                    off.h_w2_data.host_ptr.add(eu * NC_W2_DATA_STRIDE).cast(),
                    NC_W2_DATA_STRIDE,
                    h2d,
                ),
                "HtoD(macro_cold_w2_d)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w2_scale[buf_idx].ptr + (slot * NC_W2_SCALE_STRIDE) as u64,
                    off.h_w2_scale.host_ptr.add(eu * NC_W2_SCALE_STRIDE).cast(),
                    NC_W2_SCALE_STRIDE,
                    h2d,
                ),
                "HtoD(macro_cold_w2_s)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.w2_scale2[buf_idx].ptr + (slot * 4) as u64,
                    off.h_w2_scale2.host_ptr.add(eu * 4).cast(),
                    4,
                    h2d,
                ),
                "HtoD(macro_cold_w2_s2)",
            )?;
        }
        check_cu(
            (self.ctx.api.cuEventRecord)(self.ev_ready[buf_idx], h2d),
            "cuEventRecord(macro_cold_ready)",
        )
    }
}

impl NcMacroPrefillScratch {
    pub fn alloc(
        ctx: &Arc<CudaContextHandle>,
        max_ctx: usize,
        is_offloaded: bool,
        desired_tokens: usize,
    ) -> Result<Self, String> {
        let (free_bytes, _) = ctx.mem_info().unwrap_or((0, 0));
        // True fixed scratch (sub_b=512 + wave_mid + idx_topk + mtp): ~168 MiB + idx_scores
        let base_fixed: usize = 172 * 1024 * 1024 + (NC_MACRO_IDX_SUB_B * max_ctx * 4);
        // Choose `n_stage_slots` in {8, 6, 4, 2} while keeping the desired macro window intact
        // (`#1303`: respect actual `free_bytes` even for `desired_tokens < 12288` on 16 GB GPUs!).
        let desired_macro_b = if desired_tokens <= NC_MACRO_B_SMALL_1387_SSOT {
            desired_tokens
                .next_multiple_of(NC_MACRO_SUB_B_SSOT)
                .min(NC_MACRO_B_SMALL_1387_SSOT)
        } else if desired_tokens >= NC_MACRO_B_LARGE_1387_SSOT {
            NC_MACRO_B_XL_1387_SSOT
        } else {
            NC_MACRO_B_MED_1387_SSOT
        };
        let desired_macro_bytes: usize = desired_macro_b * 45 * 1024;
        let slot_bytes = NcColdStageRing::bytes_per_slot();
        let n_stage_slots = if !is_offloaded {
            0usize
        } else {
            let mut chosen = 2usize;
            for cand in [8usize, 6, 4, 2] {
                let need = base_fixed + cand * slot_bytes + 48 * 1024 * 1024;
                if !nc_cursor_has_more_1387_ir(
                    free_bytes as u64,
                    (need + desired_macro_bytes) as u64,
                ) {
                    chosen = cand;
                    break;
                }
            }
            chosen
        };
        let fixed_bytes = base_fixed + n_stage_slots * slot_bytes;
        let avail_for_macro = free_bytes.saturating_sub(fixed_bytes + 48 * 1024 * 1024);
        // Per macro token: streams(36 KiB) + latent_in/out/bf16(7.5 KiB) + top/sorted(0.16 KiB) ≈ 44 KiB
        let max_by_vram =
            ((avail_for_macro / (45 * 1024)) / NC_MACRO_SUB_B_SSOT) * NC_MACRO_SUB_B_SSOT;
        let auto_b = if desired_tokens <= NC_MACRO_B_SMALL_1387_SSOT {
            desired_tokens
                .next_multiple_of(NC_MACRO_SUB_B_SSOT)
                .min(NC_MACRO_B_SMALL_1387_SSOT)
        } else if max_by_vram >= NC_MACRO_B_XL_1387_SSOT
            && desired_tokens >= NC_MACRO_B_LARGE_1387_SSOT
        {
            NC_MACRO_B_XL_1387_SSOT
        } else if max_by_vram >= NC_MACRO_B_MED_1387_SSOT {
            NC_MACRO_B_MED_1387_SSOT
        } else if max_by_vram >= NC_MACRO_B_SMALL_1387_SSOT {
            NC_MACRO_B_SMALL_1387_SSOT
        } else {
            max_by_vram.clamp(1024, 2048)
        };
        let b_macro = std::env::var("LEANSONIC_NC_PREFILL_MACRO")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| (v.clamp(NC_MACRO_SUB_B, 16384) / NC_MACRO_SUB_B) * NC_MACRO_SUB_B)
            .unwrap_or(auto_b);

        let sub = NC_MACRO_SUB_B;
        let cold_stage = if is_offloaded {
            Some(NcColdStageRing::alloc(ctx, n_stage_slots)?)
        } else {
            None
        };

        Ok(Self {
            b_macro,
            max_ctx_alloc: max_ctx,
            tok_ids_macro: DeviceBuf::alloc_zeroed(ctx, b_macro * 4)?,
            streams_macro: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_STREAMS * NC_DIM * 4)?,
            latent_in: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_LATENT * 4)?,
            latent_out: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_LATENT * 4)?,
            latent_out_bf16: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_LATENT * 2)?,
            top_ids_macro: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_TOPK * 4)?,
            top_w_macro: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_TOPK * 4)?,
            exp_counts: DeviceBuf::alloc_zeroed(ctx, NC_MOE_EXPERTS * 4)?,
            exp_cursors: DeviceBuf::alloc_zeroed(ctx, NC_MOE_EXPERTS * 4)?,
            h_exp_counts: PinnedHostBuf::alloc_uninit(ctx, NC_MOE_EXPERTS * 4)?,
            h_exp_offsets: PinnedHostBuf::alloc_uninit(ctx, NC_MOE_EXPERTS * 4)?,
            sorted_tok_idx: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_TOPK * 4)?,
            sorted_top_w: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_TOPK * 4)?,
            x_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DIM * 2)?,
            upd_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DIM * 4)?,
            gdp_in_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_GDP_IN_ROWS * 4)?,
            gdp_conv_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_GDP_CONV_CH * 4)?,
            gdp_out_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_GDP_V_TOTAL * 2)?,
            dsa_qkv_sub: DeviceBuf::alloc_zeroed(
                ctx,
                sub * (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) * 4,
            )?,
            dsa_out_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DSA_HEADS * NC_DSA_HEAD_DIM * 2)?,
            idx_k_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DSA_IDX_DIM * 4)?,
            dense_mid_bf16_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_HIDDEN_DIM * 2)?,
            gate_down_sub: DeviceBuf::alloc_zeroed(
                ctx,
                sub * (NC_MOE_EXPERTS + NC_MOE_LATENT) * 4,
            )?,
            act_codes: DeviceBuf::alloc_zeroed(ctx, sub * (NC_HIDDEN_DIM / 2))?,
            act_sc: DeviceBuf::alloc_zeroed(ctx, sub * (NC_HIDDEN_DIM / 64) * 4)?,
            act_gs: DeviceBuf::alloc_zeroed(ctx, sub * 4)?,
            idx_q_norm_sub: DeviceBuf::alloc_zeroed(ctx, NC_MACRO_IDX_SUB_B * NC_DIM * 2)?,
            idx_q_sub: DeviceBuf::alloc_zeroed(
                ctx,
                NC_MACRO_IDX_SUB_B * NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM * 4,
            )?,
            idx_w_sub: DeviceBuf::alloc_zeroed(ctx, NC_MACRO_IDX_SUB_B * NC_DSA_IDX_HEADS * 4)?,
            idx_scores_sub: DeviceBuf::alloc_zeroed(ctx, NC_MACRO_IDX_SUB_B * max_ctx * 4)?,
            idx_hist_sub: DeviceBuf::alloc_zeroed(ctx, NC_MACRO_IDX_SUB_B * 2048 * 4)?,
            idx_topk_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DSA_TOPK * 4)?,
            layer_wave_gpos: DeviceBuf::alloc_zeroed(ctx, b_macro * NC_MOE_TOPK * 4)?,
            h_layer_wave_gpos: PinnedHostBuf::alloc_uninit(ctx, b_macro * NC_MOE_TOPK * 4)?,
            layer_wave_tiles: DeviceBuf::alloc_zeroed(
                ctx,
                NC_LAYER_MAX_TILES * core::mem::size_of::<NcMoeWaveTileDesc>(),
            )?,
            h_layer_wave_tiles: PinnedHostBuf::alloc_uninit(
                ctx,
                NC_LAYER_MAX_TILES * core::mem::size_of::<NcMoeWaveTileDesc>(),
            )?,
            wave_x_codes: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * (NC_MOE_LATENT / 2))?,
            wave_x_sc: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * (NC_MOE_LATENT / 64) * 4)?,
            wave_x_gs: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * 4)?,
            wave_mid_bf16: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * NC_MOE_HIDDEN * 2)?,
            wave_mid_codes: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * (NC_MOE_HIDDEN / 2))?,
            wave_mid_sc: DeviceBuf::alloc_zeroed(
                ctx,
                NC_WAVE_MAX_PAIRS * (NC_MOE_HIDDEN / 64) * 4,
            )?,
            wave_mid_gs: DeviceBuf::alloc_zeroed(ctx, NC_WAVE_MAX_PAIRS * 4)?,
            mtp_concat_sub: DeviceBuf::alloc_zeroed(ctx, sub * (2 * NC_DIM) * 2)?,
            mtp_x_f32_sub: DeviceBuf::alloc_zeroed(ctx, sub * NC_DIM * 4)?,
            cold_stage,
        })
    }
}

/// Plans resident & cold waves of `<= NC_WAVE_MAX_PAIRS` pairs and `<= NC_WAVE_MAX_TILES` 64-tok tiles.
pub fn build_moe_waves(
    exp_counts: &[i32; NC_MOE_EXPERTS],
    exp_offsets: &[i32; NC_MOE_EXPERTS],
    slot_of_expert: Option<&[i16; NC_MOE_EXPERTS]>,
) -> (Vec<ResidentWavePlan>, Vec<ColdWavePlan>) {
    let mut res_waves: Vec<ResidentWavePlan> = Vec::new();
    let mut cold_waves: Vec<ColdWavePlan> = Vec::new();

    let mut cur_res = ResidentWavePlan {
        gpos: Vec::with_capacity(NC_WAVE_MAX_PAIRS),
        tiles: Vec::with_capacity(128),
    };
    let mut cur_cold = ColdWavePlan {
        exps: Vec::with_capacity(NC_COLD_WAVE_EXPS),
        gpos: Vec::with_capacity(NC_WAVE_MAX_PAIRS),
        tiles: Vec::with_capacity(128),
    };

    for e in 0..NC_NUM_EXPERTS_SSOT {
        let total_c = exp_counts[e].max(0) as usize;
        if !nc_cursor_has_more_1387_ir(0, total_c as u64) {
            continue;
        }
        let base_off = exp_offsets[e] as usize;
        let slot_opt = match slot_of_expert {
            Some(map) => {
                let s = map[e];
                if nc_offload_slot_resident_1387_ir((s + 1) as u64) {
                    Some(s as i32)
                } else {
                    None
                }
            }
            None => Some(e as i32),
        };

        if let Some(res_slot) = slot_opt {
            let mut rem = total_c;
            let mut sub_off = 0usize;
            while nc_cursor_has_more_1387_ir(0, rem as u64) {
                let take =
                    nc_macro_sub_batch_len_1285_ir(rem as u64, NC_WAVE_MAX_PAIRS as u64) as usize;
                let need_tiles = take.div_ceil(64);
                if (!cur_res.gpos.is_empty()
                    && !nc_macro_wave_pair_fits_1285_ir(cur_res.gpos.len() as u64, take as u64))
                    || (!cur_res.tiles.is_empty()
                        && !nc_macro_tile_fits_1285_ir(
                            (cur_res.tiles.len() + need_tiles).saturating_sub(1) as u64,
                            NC_WAVE_MAX_TILES as u64,
                        ))
                {
                    res_waves.push(cur_res);
                    cur_res = ResidentWavePlan {
                        gpos: Vec::with_capacity(NC_WAVE_MAX_PAIRS),
                        tiles: Vec::with_capacity(128),
                    };
                }
                let wbase = cur_res.gpos.len();
                let gbase = base_off + sub_off;
                for i in 0..take {
                    cur_res.gpos.push((gbase + i) as i32);
                }
                let mut t = 0usize;
                while nc_cursor_has_more_1387_ir(t as u64, take as u64) {
                    let live = (take - t).min(64);
                    cur_res.tiles.push(NcMoeWaveTileDesc {
                        local_slot: res_slot,
                        wave_pair_base: (wbase + t) as i32,
                        global_pair_base: (gbase + t) as i32,
                        live_n: live as i32,
                    });
                    t += live;
                }
                sub_off += take;
                rem -= take;
            }
        } else {
            let mut rem = total_c;
            let mut sub_off = 0usize;
            while nc_cursor_has_more_1387_ir(0, rem as u64) {
                let take =
                    nc_macro_sub_batch_len_1285_ir(rem as u64, NC_WAVE_MAX_PAIRS as u64) as usize;
                let need_tiles = take.div_ceil(64);
                let already_in = cur_cold.exps.iter().position(|&x| x == e);
                let needs_new_exp = already_in.is_none();
                if (!cur_cold.gpos.is_empty()
                    && !nc_macro_wave_pair_fits_1285_ir(cur_cold.gpos.len() as u64, take as u64))
                    || (!cur_cold.tiles.is_empty()
                        && !nc_macro_tile_fits_1285_ir(
                            (cur_cold.tiles.len() + need_tiles).saturating_sub(1) as u64,
                            NC_WAVE_MAX_TILES as u64,
                        ))
                    || (needs_new_exp
                        && !nc_macro_cold_wave_exp_fits_1285_ir(cur_cold.exps.len() as u64))
                {
                    cold_waves.push(cur_cold);
                    cur_cold = ColdWavePlan {
                        exps: Vec::with_capacity(NC_COLD_WAVE_EXPS),
                        gpos: Vec::with_capacity(NC_WAVE_MAX_PAIRS),
                        tiles: Vec::with_capacity(128),
                    };
                }
                let local_slot = match cur_cold.exps.iter().position(|&x| x == e) {
                    Some(idx) => idx as i32,
                    None => {
                        let idx = cur_cold.exps.len();
                        cur_cold.exps.push(e);
                        idx as i32
                    }
                };
                let wbase = cur_cold.gpos.len();
                let gbase = base_off + sub_off;
                for i in 0..take {
                    cur_cold.gpos.push((gbase + i) as i32);
                }
                let mut t = 0usize;
                while nc_cursor_has_more_1387_ir(t as u64, take as u64) {
                    let live = (take - t).min(64);
                    cur_cold.tiles.push(NcMoeWaveTileDesc {
                        local_slot,
                        wave_pair_base: (wbase + t) as i32,
                        global_pair_base: (gbase + t) as i32,
                        live_n: live as i32,
                    });
                    t += live;
                }
                sub_off += take;
                rem -= take;
            }
        }
    }
    if nc_tekken_text_nonempty_1387_ir(cur_res.gpos.len() as u64) {
        res_waves.push(cur_res);
    }
    if nc_tekken_text_nonempty_1387_ir(cur_cold.gpos.len() as u64) {
        cold_waves.push(cur_cold);
    }
    (res_waves, cold_waves)
}
