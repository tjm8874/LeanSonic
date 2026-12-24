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

use super::dense_quant::NcLinearPtr;
use super::offload::{
    NcExpertStorage, NcOffloadedExpertLayer, NC_W1_DATA_STRIDE, NC_W1_SCALE_STRIDE,
    NC_W2_DATA_STRIDE, NC_W2_SCALE_STRIDE,
};
use super::{
    DsaMixerGpu, FfnGpu, MixerGpu, NemoChonkGpuEngine, WideConnHost, NC_DIM, NC_DSA_HEADS,
    NC_DSA_HEAD_DIM, NC_DSA_IDX_DIM, NC_DSA_IDX_HEADS, NC_DSA_TOPK, NC_EPS_IDX_LN, NC_EPS_RMS,
    NC_GDP_CONV_CH, NC_GDP_HEADS, NC_GDP_IN_ROWS, NC_GDP_V_TOTAL, NC_HIDDEN_DIM, NC_MOE_EXPERTS,
    NC_MOE_HIDDEN, NC_MOE_LATENT, NC_MOE_TOPK, NC_STREAMS, NC_VOCAB,
};

pub const NC_MACRO_SUB_B: usize = NC_MACRO_SUB_B_SSOT;
pub const NC_MACRO_IDX_SUB_B: usize = NC_MACRO_IDX_SUB_B_SSOT;
pub const NC_WAVE_MAX_PAIRS: usize = NC_WAVE_MAX_PAIRS_SSOT;
pub const NC_WAVE_MAX_TILES: usize = NC_WAVE_MAX_TILES_SSOT;
pub const NC_LAYER_MAX_TILES: usize = NC_LAYER_MAX_TILES_SSOT;
pub const NC_COLD_WAVE_EXPS: usize = NC_COLD_WAVE_EXPS_SSOT;

/// Matches `struct NcMoeWaveTileDesc` in `kernels/nemochonk_sm120.cu` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NcMoeWaveTileDesc {
    pub local_slot: i32,
    pub wave_pair_base: i32,
    pub global_pair_base: i32,
    pub live_n: i32,
}

struct ColdWavePlan {
    /// Global expert IDs to DMA into `stage[buf][0..exps.len()]`.
    exps: Vec<usize>,
    /// Global pair positions (`sorted_tok_idx` indices) for this wave.
    gpos: Vec<i32>,
    /// 64-token TC tiles referencing `local_slot in 0..exps.len()`.
    tiles: Vec<NcMoeWaveTileDesc>,
}

struct ResidentWavePlan {
    gpos: Vec<i32>,
    tiles: Vec<NcMoeWaveTileDesc>,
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
    ctx: Arc<CudaContextHandle>,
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
    fn bytes_per_slot() -> usize {
        NC_COLD_WAVE_EXPS
            * (NC_W1_DATA_STRIDE
                + NC_W1_SCALE_STRIDE
                + 4
                + NC_W2_DATA_STRIDE
                + NC_W2_SCALE_STRIDE
                + 4)
    }

    fn alloc(ctx: &Arc<CudaContextHandle>, n_slots: usize) -> Result<Self, String> {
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

    unsafe fn enqueue_wave_h2d(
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
fn build_moe_waves(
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

impl NemoChonkGpuEngine {
    /// Launches a dense linear projection `[B, K] BF16 -> [B, M] F32/BF16` using native `sm_120a`
    /// `mxf4nvf4.m16n8k64` Tensor Cores when `w` is `Nvfp4` and `b >= 32` (`K % 64 == 0`), falling
    /// back cleanly to `launch_linear_batch` (`cublasLt` BF16 TC) otherwise.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_linear_macro_tc(
        &self,
        sc: &NcMacroPrefillScratch,
        w: NcLinearPtr,
        x_bf16_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: i32,
        out_mode: i32, // 0=F32 write, 1=F32 accum, 2=BF16 write, 3=BF16 clamped_relu2_16
        stream: CUstream,
    ) -> Result<(), String> {
        if let NcLinearPtr::Nvfp4 {
            data,
            scale,
            scale2,
        } = w
        {
            // Fast path A (Stage 4C): `cuBLASLt` NVFP4 (`CUDA_R_4F_E2M1` + `VEC16_UE4M3`) TC GEMM!
            // Uses `sc.gdp_in_sub` (36 MiB, idle during FFN/accum/relu2!) as F32 scratch when out_mode != 0.
            if nc_macro_tc_nvfp4_eligible_1387_ir(b.max(0) as u64)
                && (b % 16) == 0
                && (m % 4) == 0
                && (k % 64) == 0
                && (k as usize) <= NC_HIDDEN_DIM
            {
                if let (Some(lt), Some(ws)) = (&self.cublaslt_nvfp4, &self.lt_ws) {
                    let b_pad128 = (b as u32).next_multiple_of(128);
                    // 1. Quantize `[b, k]` BF16 -> linear E2M1 + swizzled `128x4` UE4M3 scales
                    {
                        let mut p_x = x_bf16_ptr;
                        let mut p_u8 = sc.act_codes.ptr;
                        let mut p_sw = sc.act_sc.ptr;
                        let mut p_gs = sc.act_gs.ptr;
                        let mut pk = k;
                        let mut pb = b;
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_x as *mut CUdeviceptr).cast(),
                            (&mut p_u8 as *mut CUdeviceptr).cast(),
                            (&mut p_sw as *mut CUdeviceptr).cast(),
                            (&mut p_gs as *mut CUdeviceptr).cast(),
                            (&mut pk as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        self.launch_raw(
                            self.fns.quant_bf16_to_nvfp4_swizzle,
                            (1, b_pad128, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    // 2. Blackwell `cuBLASLt` NVFP4 TC GEMM -> F32
                    let raw_f32_ptr = if !nc_tekken_text_nonempty_1387_ir(out_mode.max(0) as u64) {
                        out_ptr
                    } else {
                        sc.gdp_in_sub.ptr
                    };
                    if lt
                        .gemm_nvfp4_f32(
                            stream,
                            data,
                            scale,
                            1.0f32,
                            sc.act_codes.ptr,
                            sc.act_sc.ptr,
                            raw_f32_ptr,
                            ws.ptr,
                            m,
                            b,
                            k,
                        )
                        .is_ok()
                    {
                        // 3. Fused `float4` epilogue (`x_gs[b] * w_scale2[m]` + accum / relu2->BF16)
                        let mut p_src = raw_f32_ptr;
                        let mut p_dst = out_ptr;
                        let mut p_ws2 = scale2;
                        let mut p_xgs = sc.act_gs.ptr;
                        let mut pm = m;
                        let mut pb = b;
                        let mut pmode = out_mode;
                        let mut args: [*mut c_void; 7] = [
                            (&mut p_src as *mut CUdeviceptr).cast(),
                            (&mut p_dst as *mut CUdeviceptr).cast(),
                            (&mut p_ws2 as *mut CUdeviceptr).cast(),
                            (&mut p_xgs as *mut CUdeviceptr).cast(),
                            (&mut pm as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut pmode as *mut i32).cast(),
                        ];
                        let total4 = ((b as usize) * (m as usize / 4)) as u32;
                        self.launch_raw(
                            self.fns.nvfp4_epilogue_scale,
                            (total4.div_ceil(256), 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                        return Ok(());
                    }
                }
            }
            if nc_macro_tc_bf16_eligible_1387_ir(b.max(0) as u64, k.max(0) as u64) {
                // 1. Quantize `[b, k]` BF16 -> 1-term NVFP4 TC activation layout
                {
                    let mut p_x = x_bf16_ptr;
                    let mut p_c = sc.act_codes.ptr;
                    let mut p_s = sc.act_sc.ptr;
                    let mut p_g = sc.act_gs.ptr;
                    let mut pb = b;
                    let mut pk = k;
                    let mut pstr = k; // positive => BF16 stride = K
                    let mut poff = 0i32;
                    let mut args: [*mut c_void; 8] = [
                        (&mut p_x as *mut CUdeviceptr).cast(),
                        (&mut p_c as *mut CUdeviceptr).cast(),
                        (&mut p_s as *mut CUdeviceptr).cast(),
                        (&mut p_g as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pstr as *mut i32).cast(),
                        (&mut poff as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.quant_act_nvfp4_1term,
                        (b as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                // 2. Native `mxf4nvf4.m16n8k64` `128x64` TC GEMM
                {
                    let mut p_wd = data;
                    let mut p_ws = scale;
                    let mut p_ws2 = scale2;
                    let mut p_xc = sc.act_codes.ptr;
                    let mut p_xs = sc.act_sc.ptr;
                    let mut p_xg = sc.act_gs.ptr;
                    let mut p_o = out_ptr;
                    let mut pm = m;
                    let mut pk = k;
                    let mut pb = b;
                    let mut pmode = out_mode;
                    let mut args: [*mut c_void; 11] = [
                        (&mut p_wd as *mut CUdeviceptr).cast(),
                        (&mut p_ws as *mut CUdeviceptr).cast(),
                        (&mut p_ws2 as *mut CUdeviceptr).cast(),
                        (&mut p_xc as *mut CUdeviceptr).cast(),
                        (&mut p_xs as *mut CUdeviceptr).cast(),
                        (&mut p_xg as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut i32).cast(),
                        (&mut pk as *mut i32).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut pmode as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.nvfp4_tc_gemm_128x64,
                        ((m as u32).div_ceil(128), (b as u32).div_ceil(128), 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }
                return Ok(());
            }
        }
        // Fallback: cublasLt BF16 TC (handles Bf16, Mxfp8, and small B < 32 cleanly!)
        match out_mode {
            0 | 1 => {
                self.launch_linear_batch_raw(w, x_bf16_ptr, out_ptr, m, k, b, out_mode == 1, stream)
            }
            3 => {
                // Temporary F32 via `gdp_in_sub` (always >= 512 * 18528 * 4 B > 512 * 12288 * 4 B!)
                self.launch_linear_batch_raw(
                    w,
                    x_bf16_ptr,
                    sc.gdp_in_sub.ptr,
                    m,
                    k,
                    b,
                    false,
                    stream,
                )?;
                let mut p_src = sc.gdp_in_sub.ptr;
                let mut p_dst = out_ptr;
                let mut pn = b * m;
                let mut args: [*mut c_void; 3] = [
                    (&mut p_src as *mut CUdeviceptr).cast(),
                    (&mut p_dst as *mut CUdeviceptr).cast(),
                    (&mut pn as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.clamped_relu2_f32_to_bf16,
                    (((b * m) as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )
            }
            _ => Err(format!("unsupported macro linear out_mode {out_mode}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_wide_read_macro(
        &self,
        streams_ptr: CUdeviceptr,
        read_w: [f32; 3],
        norm_w_ptr: CUdeviceptr,
        out_bf16_ptr: CUdeviceptr,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = streams_ptr;
        let mut rw0 = read_w[0];
        let mut rw1 = read_w[1];
        let mut rw2 = read_w[2];
        let mut p_nw = norm_w_ptr;
        let mut p_o = out_bf16_ptr;
        let mut eps = NC_EPS_RMS;
        let mut pb = b;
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
        self.launch_raw(
            self.fns.wide_read_rmsnorm,
            (b as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_wide_write_macro(
        &self,
        streams_ptr: CUdeviceptr,
        upd_ptr: CUdeviceptr,
        conn: WideConnHost,
        b: i32,
        stream: CUstream,
    ) -> Result<(), String> {
        let mut p_str = streams_ptr;
        let mut p_u = upd_ptr;
        let mut r0 = conn.ret_w[0];
        let mut r1 = conn.ret_w[1];
        let mut r2 = conn.ret_w[2];
        let mut w0 = conn.write_w[0];
        let mut w1 = conn.write_w[1];
        let mut w2 = conn.write_w[2];
        let mut pb = b;
        let mut args: [*mut c_void; 9] = [
            (&mut p_str as *mut CUdeviceptr).cast(),
            (&mut p_u as *mut CUdeviceptr).cast(),
            (&mut r0 as *mut f32).cast(),
            (&mut r1 as *mut f32).cast(),
            (&mut r2 as *mut f32).cast(),
            (&mut w0 as *mut f32).cast(),
            (&mut w1 as *mut f32).cast(),
            (&mut w2 as *mut f32).cast(),
            (&mut pb as *mut i32).cast(),
        ];
        self.launch_raw(
            self.fns.wide_write_f32,
            ((NC_DIM as u32).div_ceil(256), b as u32, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_dsa_sub_macro(
        &self,
        sc: &NcMacroPrefillScratch,
        dsa: &DsaMixerGpu,
        pos_sub: usize,
        sb: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        self.launch_linear_macro_tc(
            sc,
            dsa.w_qkv.as_ptr(),
            sc.x_sub.ptr,
            sc.dsa_qkv_sub.ptr,
            (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
            NC_DIM as i32,
            sb as i32,
            0,
            stream,
        )?;
        self.launch_bf16_linear_batch_raw(
            dsa.idx_wk.ptr,
            sc.x_sub.ptr,
            sc.idx_k_sub.ptr,
            NC_DSA_IDX_DIM as i32,
            NC_DIM as i32,
            sb as i32,
            false,
            stream,
        )?;

        let kv = &self.dsa_kv[dsa.dsa_idx];
        if kv.is_int8() {
            let mut p_qkv = sc.dsa_qkv_sub.ptr;
            let mut p_ikr = sc.idx_k_sub.ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_ks = kv.k_scale.as_ref().unwrap().ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_vs = kv.v_scale.as_ref().unwrap().ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
            let mut p_dp: CUdeviceptr = 0;
            let mut p_pos0 = pos_sub as i32;
            let mut pb = sb as i32;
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
            self.launch_raw(
                self.fns.dsa_kv_and_idx_k_store_batch_int8,
                (sb as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;

            if !nc_dsa_use_topk_1387_ir((pos_sub + sb) as u64) {
                // Dense causal 16-head-fused INT8 MQA (`16x` KV reuse!)
                let mut p_qkv2 = sc.dsa_qkv_sub.ptr;
                let mut p_kc2 = kv.k_cache.ptr;
                let mut p_ks2 = kv.k_scale.as_ref().unwrap().ptr;
                let mut p_vc2 = kv.v_cache.ptr;
                let mut p_vs2 = kv.v_scale.as_ref().unwrap().ptr;
                let mut p_tk: CUdeviceptr = 0;
                let mut p_o = sc.dsa_out_sub.ptr;
                let mut p_p0 = pos_sub as i32;
                let mut pb2 = sb as i32;
                let mut args2: [*mut c_void; 9] = [
                    (&mut p_qkv2 as *mut CUdeviceptr).cast(),
                    (&mut p_kc2 as *mut CUdeviceptr).cast(),
                    (&mut p_ks2 as *mut CUdeviceptr).cast(),
                    (&mut p_vc2 as *mut CUdeviceptr).cast(),
                    (&mut p_vs2 as *mut CUdeviceptr).cast(),
                    (&mut p_tk as *mut CUdeviceptr).cast(),
                    (&mut p_o as *mut CUdeviceptr).cast(),
                    (&mut p_p0 as *mut i32).cast(),
                    (&mut pb2 as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_mqa_prefill_fused16_int8,
                    (sb as u32, 1, 1),
                    (128, 1, 1),
                    &mut args2,
                    stream,
                )?;
            } else {
                // Long context (`> 2048`): GPU 2-Pass 11-bit Radix Top-2048 Lightning Indexer +
                // 16-Head-Fused Sparse INT8 MQA (`0` host syncs, L2-resident up to `64K`!)
                let mut off = 0usize;
                while nc_cursor_has_more_1387_ir(off as u64, sb as u64) {
                    let iq = (sb - off).min(NC_MACRO_IDX_SUB_B);
                    let cur_pos0 = pos_sub + off;
                    let max_seq = cur_pos0 + iq;
                    // 1. LayerNorm(3072) on x_sub[off..off+iq]
                    {
                        let mut p_x = sc.x_sub.ptr + (off * NC_DIM * 2) as u64;
                        let mut p_w = dsa.idx_q_in_norm_w.ptr;
                        let mut p_b = dsa.idx_q_in_norm_b.ptr;
                        let mut p_o = sc.idx_q_norm_sub.ptr;
                        let mut eps = NC_EPS_IDX_LN;
                        let mut pb = iq as i32;
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_x as *mut CUdeviceptr).cast(),
                            (&mut p_w as *mut CUdeviceptr).cast(),
                            (&mut p_b as *mut CUdeviceptr).cast(),
                            (&mut p_o as *mut CUdeviceptr).cast(),
                            (&mut eps as *mut f32).cast(),
                            (&mut pb as *mut i32).cast(),
                        ];
                        self.launch_raw(
                            self.fns.layernorm_3072_batch,
                            (iq as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    // 2. Indexer Q [iq, 512] & weights [iq, 4]
                    self.launch_linear_macro_tc(
                        sc,
                        dsa.idx_wq_b.as_ptr(),
                        sc.idx_q_norm_sub.ptr,
                        sc.idx_q_sub.ptr,
                        (NC_DSA_IDX_HEADS * NC_DSA_IDX_DIM) as i32,
                        NC_DIM as i32,
                        iq as i32,
                        0,
                        stream,
                    )?;
                    self.launch_bf16_linear_batch_raw(
                        dsa.idx_weights_proj.ptr,
                        sc.x_sub.ptr + (off * NC_DIM * 2) as u64,
                        sc.idx_w_sub.ptr,
                        NC_DSA_IDX_HEADS as i32,
                        NC_DIM as i32,
                        iq as i32,
                        false,
                        stream,
                    )?;
                    // 3. Zero 2048-bin histogram + Pass 1 scores & hist + Pass 2 top-2048 select into `idx_topk_sub[off..]`
                    check_cu(
                        (self.ctx.api.cuMemsetD32Async)(sc.idx_hist_sub.ptr, 0, iq * 2048, stream),
                        "cuMemsetD32Async(idx_hist)",
                    )?;
                    {
                        let mut p_q = sc.idx_q_sub.ptr;
                        let mut p_w = sc.idx_w_sub.ptr;
                        let mut p_ik = kv.idx_k_cache.ptr;
                        let mut p_iks = kv.idx_k_scale.as_ref().unwrap().ptr;
                        let mut p_sc = sc.idx_scores_sub.ptr;
                        let mut p_h = sc.idx_hist_sub.ptr;
                        let mut p_p0 = cur_pos0 as i32;
                        let mut pb = iq as i32;
                        let mut pstr = sc.max_ctx_alloc as i32;
                        let mut args: [*mut c_void; 9] = [
                            (&mut p_q as *mut CUdeviceptr).cast(),
                            (&mut p_w as *mut CUdeviceptr).cast(),
                            (&mut p_ik as *mut CUdeviceptr).cast(),
                            (&mut p_iks as *mut CUdeviceptr).cast(),
                            (&mut p_sc as *mut CUdeviceptr).cast(),
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_p0 as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut pstr as *mut i32).cast(),
                        ];
                        self.launch_raw(
                            self.fns.dsa_indexer_scores_hist_batch_int8,
                            ((max_seq as u32).div_ceil(256), (iq as u32).div_ceil(4), 1),
                            (128, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    {
                        let mut p_sc = sc.idx_scores_sub.ptr;
                        let mut p_h = sc.idx_hist_sub.ptr;
                        let mut p_tk = sc.idx_topk_sub.ptr + (off * NC_DSA_TOPK * 4) as u64;
                        let mut p_p0 = cur_pos0 as i32;
                        let mut pb = iq as i32;
                        let mut pstr = sc.max_ctx_alloc as i32;
                        let mut args: [*mut c_void; 6] = [
                            (&mut p_sc as *mut CUdeviceptr).cast(),
                            (&mut p_h as *mut CUdeviceptr).cast(),
                            (&mut p_tk as *mut CUdeviceptr).cast(),
                            (&mut p_p0 as *mut i32).cast(),
                            (&mut pb as *mut i32).cast(),
                            (&mut pstr as *mut i32).cast(),
                        ];
                        self.launch_raw(
                            self.fns.dsa_topk2048_select_batch,
                            (iq as u32, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    off += iq;
                }
                // 4. Single 512-CTA 16-Head-Fused Sparse INT8 MQA launch (eliminates 4x128 wave tail!)
                {
                    let mut p_qkv2 = sc.dsa_qkv_sub.ptr;
                    let mut p_kc2 = kv.k_cache.ptr;
                    let mut p_ks2 = kv.k_scale.as_ref().unwrap().ptr;
                    let mut p_vc2 = kv.v_cache.ptr;
                    let mut p_vs2 = kv.v_scale.as_ref().unwrap().ptr;
                    let mut p_tk = sc.idx_topk_sub.ptr;
                    let mut p_o = sc.dsa_out_sub.ptr;
                    let mut p_p0 = pos_sub as i32;
                    let mut pb2 = sb as i32;
                    let mut args2: [*mut c_void; 9] = [
                        (&mut p_qkv2 as *mut CUdeviceptr).cast(),
                        (&mut p_kc2 as *mut CUdeviceptr).cast(),
                        (&mut p_ks2 as *mut CUdeviceptr).cast(),
                        (&mut p_vc2 as *mut CUdeviceptr).cast(),
                        (&mut p_vs2 as *mut CUdeviceptr).cast(),
                        (&mut p_tk as *mut CUdeviceptr).cast(),
                        (&mut p_o as *mut CUdeviceptr).cast(),
                        (&mut p_p0 as *mut i32).cast(),
                        (&mut pb2 as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.dsa_mqa_prefill_fused16_int8,
                        (sb as u32, 1, 1),
                        (128, 1, 1),
                        &mut args2,
                        stream,
                    )?;
                }
            }
        } else {
            // BF16 KV fallback (used only when `max_ctx <= 8192` and `LEANSONIC_NC_KV_INT8=0`)
            if nc_dsa_use_topk_1387_ir((pos_sub + sb) as u64) {
                return Err(
                    "BF16 KV macro prefill requires INT8 KV (`LEANSONIC_NC_KV_INT8=1`) for ctx > 2048"
                        .to_string(),
                );
            }
            let mut p_qkv = sc.dsa_qkv_sub.ptr;
            let mut p_ikr = sc.idx_k_sub.ptr;
            let mut p_knw = dsa.idx_k_norm_w.ptr;
            let mut p_knb = dsa.idx_k_norm_b.ptr;
            let mut p_kc = kv.k_cache.ptr;
            let mut p_vc = kv.v_cache.ptr;
            let mut p_ik = kv.idx_k_cache.ptr;
            let mut p_dp: CUdeviceptr = 0;
            let mut p_pos0 = pos_sub as i32;
            let mut pb = sb as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut p_qkv as *mut CUdeviceptr).cast(),
                (&mut p_ikr as *mut CUdeviceptr).cast(),
                (&mut p_knw as *mut CUdeviceptr).cast(),
                (&mut p_knb as *mut CUdeviceptr).cast(),
                (&mut p_kc as *mut CUdeviceptr).cast(),
                (&mut p_vc as *mut CUdeviceptr).cast(),
                (&mut p_ik as *mut CUdeviceptr).cast(),
                (&mut p_dp as *mut CUdeviceptr).cast(),
                (&mut p_pos0 as *mut i32).cast(),
                (&mut pb as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.dsa_kv_and_idx_k_store_batch,
                (sb as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
            let mut p_qkv2 = sc.dsa_qkv_sub.ptr;
            let mut p_kc2 = kv.k_cache.ptr;
            let mut p_vc2 = kv.v_cache.ptr;
            let mut p_o = sc.dsa_out_sub.ptr;
            let mut p_p0 = pos_sub as i32;
            let mut pb2 = sb as i32;
            let mut args2: [*mut c_void; 6] = [
                (&mut p_qkv2 as *mut CUdeviceptr).cast(),
                (&mut p_kc2 as *mut CUdeviceptr).cast(),
                (&mut p_vc2 as *mut CUdeviceptr).cast(),
                (&mut p_o as *mut CUdeviceptr).cast(),
                (&mut p_p0 as *mut i32).cast(),
                (&mut pb2 as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.dsa_mqa_prefill,
                (NC_DSA_HEADS as u32, sb as u32, 1),
                (256, 1, 1),
                &mut args2,
                stream,
            )?;
        }

        self.launch_linear_macro_tc(
            sc,
            dsa.wo.as_ptr(),
            sc.dsa_out_sub.ptr,
            sc.upd_sub.ptr,
            NC_DIM as i32,
            (NC_DSA_HEADS * NC_DSA_HEAD_DIM) as i32,
            sb as i32,
            0,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_moe_wave_tc(
        &self,
        sc: &NcMacroPrefillScratch,
        w1_d: CUdeviceptr,
        w1_s: CUdeviceptr,
        w1_s2: CUdeviceptr,
        w2_d: CUdeviceptr,
        w2_s: CUdeviceptr,
        w2_s2: CUdeviceptr,
        wave_gpos_ptr: CUdeviceptr,
        wave_tiles_ptr: CUdeviceptr,
        n_pairs: usize,
        n_tiles: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if !nc_macro_wave_nonempty_1387_ir(n_pairs as u64, n_tiles as u64) {
            return Ok(());
        }
        debug_assert!(nc_macro_grid_y_valid_1387_ir(n_tiles as u64));

        // 1. Gather & quantize latent_in [n_pairs, 768] F32 -> NVFP4 TC layout
        {
            let mut p_li = sc.latent_in.ptr;
            let mut p_st = sc.sorted_tok_idx.ptr;
            let mut p_gp = wave_gpos_ptr;
            let mut p_c = sc.wave_x_codes.ptr;
            let mut p_s = sc.wave_x_sc.ptr;
            let mut p_g = sc.wave_x_gs.ptr;
            let mut pn = n_pairs as i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p_li as *mut CUdeviceptr).cast(),
                (&mut p_st as *mut CUdeviceptr).cast(),
                (&mut p_gp as *mut CUdeviceptr).cast(),
                (&mut p_c as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_g as *mut CUdeviceptr).cast(),
                (&mut pn as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.moe_gather_quant_wave_nvfp4,
                (n_pairs as u32, 1, 1),
                (64, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // 2. Wave-Grouped Half-Rate NVFP4 W1 TC + clamped_relu2_16 -> wave_mid_bf16
        {
            let mut p_wd = w1_d;
            let mut p_ws = w1_s;
            let mut p_ws2 = w1_s2;
            let mut p_xc = sc.wave_x_codes.ptr;
            let mut p_xs = sc.wave_x_sc.ptr;
            let mut p_xg = sc.wave_x_gs.ptr;
            let mut p_td = wave_tiles_ptr;
            let mut p_mb = sc.wave_mid_bf16.ptr;
            let mut args: [*mut c_void; 8] = [
                (&mut p_wd as *mut CUdeviceptr).cast(),
                (&mut p_ws as *mut CUdeviceptr).cast(),
                (&mut p_ws2 as *mut CUdeviceptr).cast(),
                (&mut p_xc as *mut CUdeviceptr).cast(),
                (&mut p_xs as *mut CUdeviceptr).cast(),
                (&mut p_xg as *mut CUdeviceptr).cast(),
                (&mut p_td as *mut CUdeviceptr).cast(),
                (&mut p_mb as *mut CUdeviceptr).cast(),
            ];
            self.launch_raw(
                self.fns.moe_grouped_w1_tc,
                ((NC_MOE_HIDDEN as u32) / 128, n_tiles as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // 3. Quantize wave_mid_bf16 [n_pairs, 4096] -> NVFP4 TC layout
        {
            let mut p_x = sc.wave_mid_bf16.ptr;
            let mut p_c = sc.wave_mid_codes.ptr;
            let mut p_s = sc.wave_mid_sc.ptr;
            let mut p_g = sc.wave_mid_gs.ptr;
            let mut pb = n_pairs as i32;
            let mut pk = NC_MOE_HIDDEN as i32;
            let mut pstr = NC_MOE_HIDDEN as i32;
            let mut poff = 0i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_x as *mut CUdeviceptr).cast(),
                (&mut p_c as *mut CUdeviceptr).cast(),
                (&mut p_s as *mut CUdeviceptr).cast(),
                (&mut p_g as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pstr as *mut i32).cast(),
                (&mut poff as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.quant_act_nvfp4_1term,
                (n_pairs as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // 4. Wave-Grouped Half-Rate NVFP4 W2 TC -> atomicAdd into latent_out [B_macro, 768] F32
        {
            let mut p_wd = w2_d;
            let mut p_ws = w2_s;
            let mut p_ws2 = w2_s2;
            let mut p_mc = sc.wave_mid_codes.ptr;
            let mut p_ms = sc.wave_mid_sc.ptr;
            let mut p_mg = sc.wave_mid_gs.ptr;
            let mut p_st = sc.sorted_tok_idx.ptr;
            let mut p_sw = sc.sorted_top_w.ptr;
            let mut p_td = wave_tiles_ptr;
            let mut p_lo = sc.latent_out.ptr;
            let mut args: [*mut c_void; 10] = [
                (&mut p_wd as *mut CUdeviceptr).cast(),
                (&mut p_ws as *mut CUdeviceptr).cast(),
                (&mut p_ws2 as *mut CUdeviceptr).cast(),
                (&mut p_mc as *mut CUdeviceptr).cast(),
                (&mut p_ms as *mut CUdeviceptr).cast(),
                (&mut p_mg as *mut CUdeviceptr).cast(),
                (&mut p_st as *mut CUdeviceptr).cast(),
                (&mut p_sw as *mut CUdeviceptr).cast(),
                (&mut p_td as *mut CUdeviceptr).cast(),
                (&mut p_lo as *mut CUdeviceptr).cast(),
            ];
            self.launch_raw(
                self.fns.moe_grouped_w2_tc,
                ((NC_MOE_LATENT as u32) / 128, n_tiles as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        Ok(())
    }

    /// Runs batched MTP KV-only sync (`concat_norm -> mtp_linear -> w_qkv + idx_wk -> kv_store`)
    /// across `n_sync` prompt tokens (`~1.5 ms` for `16,384` tokens vs 16,384 serial launches!).
    unsafe fn sync_mtp_kv_macro_batch(
        &self,
        sc: &NcMacroPrefillScratch,
        next_tok_ids: &[u32],
        kv_pos0: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let mtp = match self.mtp.as_ref() {
            Some(m) => m,
            None => return Ok(()),
        };
        let n_sync = next_tok_ids.len();
        if !nc_cursor_has_more_1387_ir(0, n_sync as u64) {
            return Ok(());
        }
        let mut s = 0usize;
        while nc_cursor_has_more_1387_ir(s as u64, n_sync as u64) {
            let sb = (n_sync - s).min(NC_MACRO_SUB_B);
            let streams_sub = sc.streams_macro.ptr + (s * NC_STREAMS * NC_DIM * 4) as u64;
            // 1. Final Wide Read + RMSNorm -> x_sub [sb, 3072] BF16 (h_norm for MTP!)
            self.launch_wide_read_macro(
                streams_sub,
                self.final_read_w,
                self.final_norm_w.ptr,
                sc.x_sub.ptr,
                sb as i32,
                stream,
            )?;
            // 2. Upload next_tok_ids[s..s+sb] to tok_ids_macro[0..sb]
            let tok_bytes =
                core::slice::from_raw_parts(next_tok_ids[s..s + sb].as_ptr().cast::<u8>(), sb * 4);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    sc.tok_ids_macro.ptr,
                    tok_bytes.as_ptr().cast(),
                    tok_bytes.len(),
                    stream,
                ),
                "HtoD(mtp_next_toks)",
            )?;
            // 3. Batched MTP concat_norm -> mtp_concat_sub [sb, 6144] BF16
            {
                let mut p_h = sc.x_sub.ptr;
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = sc.tok_ids_macro.ptr;
                let mut p_nh = mtp.mtp_norm_h.ptr;
                let mut p_ne = mtp.mtp_norm_e.ptr;
                let mut p_out = sc.mtp_concat_sub.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef = i32::from(mtp.e_first);
                let mut hbf = 1i32;
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 10] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef as *mut i32).cast(),
                    (&mut hbf as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.mtp_concat_norm_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // 4. mtp_linear [3072, 6144] -> mtp_x_f32_sub [sb, 3072] F32
            self.launch_linear_macro_tc(
                sc,
                mtp.mtp_linear.as_ptr(),
                sc.mtp_concat_sub.ptr,
                sc.mtp_x_f32_sub.ptr,
                NC_DIM as i32,
                (2 * NC_DIM) as i32,
                sb as i32,
                0,
                stream,
            )?;
            // 5. RMSNorm(attn_norm_w) -> x_sub [sb, 3072] BF16 (using `single_rmsnorm_dual`? No, B=sb -> use `nc_wide_read_rmsnorm`?
            //    Wait: `mtp_x_f32_sub` is `[sb, 3072]` F32, so run `single_rmsnorm_dual` per row or a simple loop?
            //    Wait: `sb` is only 512, even simpler: launch `single_rmsnorm_dual`? No, we have `nc_mtp_concat_norm_batch` or just launch `single_rmsnorm_dual` for `kv_pos`!)
            //    Actually `single_rmsnorm_dual` is 1 CTA for B=1; instead let's only sync the LAST `<= 2048` prompt tokens for MTP KV
            //    if `n_sync > 2048`, OR add a 1-line `rmsnorm_3072_f32_to_bf16_batch`? Wait: `mtp.kv` is indexed by `kv_pos`!
            //    Wait: we can use `single_rmsnorm_dual` ONLY for the last 2048 tokens? No, `nc_wide_read_rmsnorm` reads `[B, 3, 3072]`!
            //    Even better: `mtp_linear` with `out_mode = 0` + a 20-line `nc_rmsnorm_3072_f32_to_bf16_batch` kernel!
            {
                let mut p_src = sc.mtp_x_f32_sub.ptr;
                let mut p_nw = mtp.attn_norm_w.ptr;
                let mut p_dst = sc.x_sub.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut CUdeviceptr).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_dst as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.rmsnorm_3072_f32_to_bf16_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            // 6. MTP DSA w_qkv + idx_wk -> store into MTP KV cache!
            self.launch_linear_macro_tc(
                sc,
                mtp.dsa.w_qkv.as_ptr(),
                sc.x_sub.ptr,
                sc.dsa_qkv_sub.ptr,
                (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                NC_DIM as i32,
                sb as i32,
                0,
                stream,
            )?;
            self.launch_bf16_linear_batch_raw(
                mtp.dsa.idx_wk.ptr,
                sc.x_sub.ptr,
                sc.idx_k_sub.ptr,
                NC_DSA_IDX_DIM as i32,
                NC_DIM as i32,
                sb as i32,
                false,
                stream,
            )?;
            if mtp.kv.is_int8() {
                let mut p_qkv = sc.dsa_qkv_sub.ptr;
                let mut p_ikr = sc.idx_k_sub.ptr;
                let mut p_knw = mtp.dsa.idx_k_norm_w.ptr;
                let mut p_knb = mtp.dsa.idx_k_norm_b.ptr;
                let mut p_kc = mtp.kv.k_cache.ptr;
                let mut p_ks = mtp.kv.k_scale.as_ref().unwrap().ptr;
                let mut p_vc = mtp.kv.v_cache.ptr;
                let mut p_vs = mtp.kv.v_scale.as_ref().unwrap().ptr;
                let mut p_ik = mtp.kv.idx_k_cache.ptr;
                let mut p_iks = mtp.kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_pos0 = (kv_pos0 + s) as i32;
                let mut pb = sb as i32;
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
                self.launch_raw(
                    self.fns.dsa_kv_and_idx_k_store_batch_int8,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
                let mut p_qkv = sc.dsa_qkv_sub.ptr;
                let mut p_ikr = sc.idx_k_sub.ptr;
                let mut p_knw = mtp.dsa.idx_k_norm_w.ptr;
                let mut p_knb = mtp.dsa.idx_k_norm_b.ptr;
                let mut p_kc = mtp.kv.k_cache.ptr;
                let mut p_vc = mtp.kv.v_cache.ptr;
                let mut p_ik = mtp.kv.idx_k_cache.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_pos0 = (kv_pos0 + s) as i32;
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 10] = [
                    (&mut p_qkv as *mut CUdeviceptr).cast(),
                    (&mut p_ikr as *mut CUdeviceptr).cast(),
                    (&mut p_knw as *mut CUdeviceptr).cast(),
                    (&mut p_knb as *mut CUdeviceptr).cast(),
                    (&mut p_kc as *mut CUdeviceptr).cast(),
                    (&mut p_vc as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut p_pos0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_kv_and_idx_k_store_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            s += sb;
        }
        Ok(())
    }

    /// Issue `#1349` Part B: Batched MTP KV-only catch-up flush from deferred host hidden states
    /// (`h_host_bytes` = `[n_sync, NC_DIM]` BF16 or F32, `next_tok_ids` = `[n_sync]`).
    /// Reuses existing `sc` macro scratch (`0 B` extra VRAM!) to replace up to `32` serial `B=1`
    /// `run_mtp_single_step` launches per pattern verify step with a single batched flush when
    /// returning to native MTP.
    pub(crate) unsafe fn sync_mtp_kv_from_h_batch(
        &self,
        sc: &NcMacroPrefillScratch,
        h_host_bytes: &[u8],
        h_is_bf16: bool,
        next_tok_ids: &[u32],
        kv_pos0: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        let mtp = match self.mtp.as_ref() {
            Some(m) => m,
            None => return Ok(()),
        };
        let n_sync = next_tok_ids.len();
        if !nc_cursor_has_more_1387_ir(0, n_sync as u64) {
            return Ok(());
        }
        let row_bytes = if h_is_bf16 { NC_DIM * 2 } else { NC_DIM * 4 };
        debug_assert_eq!(h_host_bytes.len(), n_sync * row_bytes);
        let mut s = 0usize;
        while nc_cursor_has_more_1387_ir(s as u64, n_sync as u64) {
            let sb = (n_sync - s).min(NC_MACRO_SUB_B);
            let h_dev_ptr = if h_is_bf16 {
                sc.x_sub.ptr
            } else {
                sc.streams_macro.ptr
            };
            let h_slice = &h_host_bytes[s * row_bytes..(s + sb) * row_bytes];
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    h_dev_ptr,
                    h_slice.as_ptr().cast(),
                    h_slice.len(),
                    stream,
                ),
                "HtoD(deferred_mtp_h)",
            )?;
            let tok_bytes =
                core::slice::from_raw_parts(next_tok_ids[s..s + sb].as_ptr().cast::<u8>(), sb * 4);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    sc.tok_ids_macro.ptr,
                    tok_bytes.as_ptr().cast(),
                    tok_bytes.len(),
                    stream,
                ),
                "HtoD(deferred_mtp_toks)",
            )?;
            {
                let mut p_h = h_dev_ptr;
                let mut p_emb = self.tok_embd.dev_ptr();
                let mut p_ids = sc.tok_ids_macro.ptr;
                let mut p_nh = mtp.mtp_norm_h.ptr;
                let mut p_ne = mtp.mtp_norm_e.ptr;
                let mut p_out = sc.mtp_concat_sub.ptr;
                let mut eps = NC_EPS_RMS;
                let mut ef = i32::from(mtp.e_first);
                let mut hbf = i32::from(h_is_bf16);
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 10] = [
                    (&mut p_h as *mut CUdeviceptr).cast(),
                    (&mut p_emb as *mut CUdeviceptr).cast(),
                    (&mut p_ids as *mut CUdeviceptr).cast(),
                    (&mut p_nh as *mut CUdeviceptr).cast(),
                    (&mut p_ne as *mut CUdeviceptr).cast(),
                    (&mut p_out as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut ef as *mut i32).cast(),
                    (&mut hbf as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.mtp_concat_norm_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_linear_macro_tc(
                sc,
                mtp.mtp_linear.as_ptr(),
                sc.mtp_concat_sub.ptr,
                sc.mtp_x_f32_sub.ptr,
                NC_DIM as i32,
                (2 * NC_DIM) as i32,
                sb as i32,
                0,
                stream,
            )?;
            {
                let mut p_src = sc.mtp_x_f32_sub.ptr;
                let mut p_nw = mtp.attn_norm_w.ptr;
                let mut p_dst = sc.x_sub.ptr;
                let mut eps = NC_EPS_RMS;
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut CUdeviceptr).cast(),
                    (&mut p_nw as *mut CUdeviceptr).cast(),
                    (&mut p_dst as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.rmsnorm_3072_f32_to_bf16_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            self.launch_linear_macro_tc(
                sc,
                mtp.dsa.w_qkv.as_ptr(),
                sc.x_sub.ptr,
                sc.dsa_qkv_sub.ptr,
                (NC_DSA_HEADS * NC_DSA_HEAD_DIM + 512) as i32,
                NC_DIM as i32,
                sb as i32,
                0,
                stream,
            )?;
            self.launch_bf16_linear_batch_raw(
                mtp.dsa.idx_wk.ptr,
                sc.x_sub.ptr,
                sc.idx_k_sub.ptr,
                NC_DSA_IDX_DIM as i32,
                NC_DIM as i32,
                sb as i32,
                false,
                stream,
            )?;
            if mtp.kv.is_int8() {
                let mut p_qkv = sc.dsa_qkv_sub.ptr;
                let mut p_ikr = sc.idx_k_sub.ptr;
                let mut p_knw = mtp.dsa.idx_k_norm_w.ptr;
                let mut p_knb = mtp.dsa.idx_k_norm_b.ptr;
                let mut p_kc = mtp.kv.k_cache.ptr;
                let mut p_ks = mtp.kv.k_scale.as_ref().unwrap().ptr;
                let mut p_vc = mtp.kv.v_cache.ptr;
                let mut p_vs = mtp.kv.v_scale.as_ref().unwrap().ptr;
                let mut p_ik = mtp.kv.idx_k_cache.ptr;
                let mut p_iks = mtp.kv.idx_k_scale.as_ref().unwrap().ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_pos0 = (kv_pos0 + s) as i32;
                let mut pb = sb as i32;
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
                self.launch_raw(
                    self.fns.dsa_kv_and_idx_k_store_batch_int8,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            } else {
                let mut p_qkv = sc.dsa_qkv_sub.ptr;
                let mut p_ikr = sc.idx_k_sub.ptr;
                let mut p_knw = mtp.dsa.idx_k_norm_w.ptr;
                let mut p_knb = mtp.dsa.idx_k_norm_b.ptr;
                let mut p_kc = mtp.kv.k_cache.ptr;
                let mut p_vc = mtp.kv.v_cache.ptr;
                let mut p_ik = mtp.kv.idx_k_cache.ptr;
                let mut p_dp: CUdeviceptr = 0;
                let mut p_pos0 = (kv_pos0 + s) as i32;
                let mut pb = sb as i32;
                let mut args: [*mut c_void; 10] = [
                    (&mut p_qkv as *mut CUdeviceptr).cast(),
                    (&mut p_ikr as *mut CUdeviceptr).cast(),
                    (&mut p_knw as *mut CUdeviceptr).cast(),
                    (&mut p_knb as *mut CUdeviceptr).cast(),
                    (&mut p_kc as *mut CUdeviceptr).cast(),
                    (&mut p_vc as *mut CUdeviceptr).cast(),
                    (&mut p_ik as *mut CUdeviceptr).cast(),
                    (&mut p_dp as *mut CUdeviceptr).cast(),
                    (&mut p_pos0 as *mut i32).cast(),
                    (&mut pb as *mut i32).cast(),
                ];
                self.launch_raw(
                    self.fns.dsa_kv_and_idx_k_store_batch,
                    (sb as u32, 1, 1),
                    (256, 1, 1),
                    &mut args,
                    stream,
                )?;
            }
            s += sb;
        }
        Ok(())
    }

    /// Stage 4 Ultra-Fast Macro-Chunk Prefill (`16K` / `64K` `> 7,600–10,000+ tok/s` on Pro 4500!).
    pub fn prefill_macro_chunked(
        &mut self,
        prompt_ids: &[u32],
        sync_mtp_kv: bool,
    ) -> Result<u32, String> {
        let total = prompt_ids.len();
        if !nc_prefill_ctx_valid_1387_ir(0, total as u64, self.max_ctx as u64) {
            return Err(format!(
                "invalid prompt length {total} for engine max_ctx {}",
                self.max_ctx
            ));
        }
        self.reset()?;
        self.prefill_macro_chunked_from_pos(prompt_ids, sync_mtp_kv)
    }

    /// Issue `#1353`: Macro-Chunk delta prefill starting at current `self.pos` without calling `reset()`.
    /// Preserves all 8-layer DSA KV entries `0..self.pos` and 32-layer GDP states in place (`0-ULP`).
    pub fn prefill_macro_chunked_from_pos(
        &mut self,
        delta_ids: &[u32],
        sync_mtp_kv: bool,
    ) -> Result<u32, String> {
        let total = delta_ids.len();
        if !nc_prefill_ctx_valid_1387_ir(self.pos as u64, total as u64, self.max_ctx as u64) {
            return Err(format!(
                "invalid delta prompt length {total} at pos {} for engine max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        self.prompt_history.extend_from_slice(delta_ids);

        // Ensure lazy macro-prefill scratch is allocated and sized appropriately.
        let need_alloc = match self.macro_prefill.as_ref() {
            None => true,
            Some(sc) => sc.max_ctx_alloc < self.max_ctx,
        };
        if need_alloc {
            let sc = NcMacroPrefillScratch::alloc(
                &self.ctx,
                self.max_ctx,
                self.is_offloaded(),
                self.pos + total,
            )?;
            eprintln!(
                "[nemochonk] Stage 4 macro-prefill scratch allocated (b_macro={}, kv={}, max_ctx={}, cold_ring={}, cublaslt_nvfp4={})",
                sc.b_macro,
                if self.kv_int8 { "int8" } else { "bf16" },
                sc.max_ctx_alloc,
                sc.cold_stage.as_ref().map_or(0, |s| s.n_slots),
                self.cublaslt_nvfp4.is_some(),
            );
            self.macro_prefill = Some(sc);
        }

        let sc = self.macro_prefill.take().unwrap();
        let res = self.prefill_macro_chunked_inner(&sc, delta_ids, sync_mtp_kv);
        self.macro_prefill = Some(sc);
        res
    }

    fn prefill_macro_chunked_inner(
        &mut self,
        sc: &NcMacroPrefillScratch,
        prompt_ids: &[u32],
        sync_mtp_kv: bool,
    ) -> Result<u32, String> {
        let total = prompt_ids.len();
        let stream = self.ctx.compute_stream;
        let h2d = self.ctx.h2d_stream;
        let mut offset = 0usize;

        while nc_cursor_has_more_1387_ir(offset as u64, total as u64) {
            let cur_b = (total - offset).min(sc.b_macro);
            let pos0 = self.pos;
            let is_last_macro = offset + cur_b == total;

            unsafe {
                // 1. Upload `prompt_ids[offset..offset+cur_b]` & embed into `streams_macro`
                let tok_bytes = core::slice::from_raw_parts(
                    prompt_ids[offset..offset + cur_b].as_ptr().cast::<u8>(),
                    cur_b * 4,
                );
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        sc.tok_ids_macro.ptr,
                        tok_bytes.as_ptr().cast(),
                        tok_bytes.len(),
                        stream,
                    ),
                    "HtoD(macro_tok_ids)",
                )?;
                {
                    let mut p_emb = self.tok_embd.dev_ptr();
                    let mut p_ids = sc.tok_ids_macro.ptr;
                    let mut p_str = sc.streams_macro.ptr;
                    let mut pb = cur_b as i32;
                    let mut args: [*mut c_void; 4] = [
                        (&mut p_emb as *mut CUdeviceptr).cast(),
                        (&mut p_ids as *mut CUdeviceptr).cast(),
                        (&mut p_str as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                    ];
                    self.launch_raw(
                        self.fns.embed_wide_init_batch,
                        ((NC_DIM as u32).div_ceil(256), cur_b as u32, 1),
                        (256, 1, 1),
                        &mut args,
                        stream,
                    )?;
                }

                // 2. Process all 40 blocks across the entire `cur_b` macro-chunk!
                let n_blocks = self.blocks.len().min(NC_NUM_BLOCKS_SSOT);
                for bi in 0..n_blocks.min(NC_NUM_BLOCKS_SSOT) {
                    let attn_conn = self.blocks[bi].attn_conn;
                    let attn_norm_ptr = self.blocks[bi].attn_norm_w.ptr;

                    // 2a. If this block has Shortcut MoE, run Router + Expert Bucketing BEFORE Mixer
                    //     and immediately kick off double-buffered cold-expert H2D on `h2d_stream`!
                    let moe_plan: Option<(Vec<ResidentWavePlan>, Vec<ColdWavePlan>)> =
                        if let FfnGpu::Moe(ref moe) = self.blocks[bi].ffn {
                            let s_rw = moe.shortcut_read_w;
                            let s_nw = moe.shortcut_norm_w.ptr;
                            let w_gd = moe.w_gate_down.ptr;
                            let rb = moe.router_biases.ptr;

                            // Sub-chunked shortcut read + w_gate_down + topk10 + extract_latent_in
                            let mut s = 0usize;
                            while nc_cursor_has_more_1387_ir(s as u64, cur_b as u64) {
                                let sb = (cur_b - s).min(NC_MACRO_SUB_B);
                                let str_s =
                                    sc.streams_macro.ptr + (s * NC_STREAMS * NC_DIM * 4) as u64;
                                self.launch_wide_read_macro(
                                    str_s,
                                    s_rw,
                                    s_nw,
                                    sc.x_sub.ptr,
                                    sb as i32,
                                    stream,
                                )?;
                                self.launch_bf16_linear_batch_raw(
                                    w_gd,
                                    sc.x_sub.ptr,
                                    sc.gate_down_sub.ptr,
                                    (NC_MOE_EXPERTS + NC_MOE_LATENT) as i32,
                                    NC_DIM as i32,
                                    sb as i32,
                                    false,
                                    stream,
                                )?;
                                {
                                    let mut p_gd = sc.gate_down_sub.ptr;
                                    let mut p_rb = rb;
                                    let mut p_ids =
                                        sc.top_ids_macro.ptr + (s * NC_MOE_TOPK * 4) as u64;
                                    let mut p_ws =
                                        sc.top_w_macro.ptr + (s * NC_MOE_TOPK * 4) as u64;
                                    let mut pb = sb as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_rb as *mut CUdeviceptr).cast(),
                                        (&mut p_ids as *mut CUdeviceptr).cast(),
                                        (&mut p_ws as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch_raw(
                                        self.fns.moe_router_topk10_batch,
                                        (sb as u32, 1, 1),
                                        (NC_MOE_EXPERTS as u32, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                {
                                    let mut p_gd = sc.gate_down_sub.ptr;
                                    let mut p_li =
                                        sc.latent_in.ptr + (s * NC_MOE_LATENT * 4) as u64;
                                    let mut pb = sb as i32;
                                    let mut args: [*mut c_void; 3] = [
                                        (&mut p_gd as *mut CUdeviceptr).cast(),
                                        (&mut p_li as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch_raw(
                                        self.fns.extract_latent_in_batch,
                                        (3, sb as u32, 1),
                                        (256, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                s += sb;
                            }

                            // Count per-expert assignments across all `cur_b * 10` pairs & D2H 2 KiB
                            let n_pairs = cur_b * NC_MOE_TOPK;
                            check_cu(
                                (self.ctx.api.cuMemsetD32Async)(
                                    sc.exp_counts.ptr,
                                    0,
                                    NC_MOE_EXPERTS,
                                    stream,
                                ),
                                "memset(exp_counts)",
                            )?;
                            {
                                let mut p_ids = sc.top_ids_macro.ptr;
                                let mut p_cnt = sc.exp_counts.ptr;
                                let mut pn = n_pairs as i32;
                                let mut args: [*mut c_void; 3] = [
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_cnt as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch_raw(
                                    self.fns.moe_bucket_count,
                                    ((n_pairs as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }
                            check_cu(
                                (self.ctx.api.cuMemcpyDtoHAsync_v2)(
                                    sc.h_exp_counts.host_ptr.cast(),
                                    sc.exp_counts.ptr,
                                    NC_MOE_EXPERTS * 4,
                                    stream,
                                ),
                                "DtoH(exp_counts)",
                            )?;
                            self.ctx.sync_compute()?;

                            let mut counts = [0i32; NC_MOE_EXPERTS];
                            let mut offsets = [0i32; NC_MOE_EXPERTS];
                            core::ptr::copy_nonoverlapping(
                                sc.h_exp_counts.host_ptr.cast::<i32>(),
                                counts.as_mut_ptr(),
                                NC_MOE_EXPERTS,
                            );
                            let mut acc_off = 0i32;
                            for e in 0..NC_NUM_EXPERTS_SSOT {
                                offsets[e] = acc_off;
                                acc_off += counts[e];
                            }
                            core::ptr::copy_nonoverlapping(
                                offsets.as_ptr().cast::<u8>(),
                                sc.h_exp_offsets.host_ptr,
                                NC_MOE_EXPERTS * 4,
                            );
                            check_cu(
                                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                    sc.exp_cursors.ptr,
                                    sc.h_exp_offsets.host_ptr.cast(),
                                    NC_MOE_EXPERTS * 4,
                                    stream,
                                ),
                                "HtoD(exp_cursors)",
                            )?;
                            {
                                let mut p_ids = sc.top_ids_macro.ptr;
                                let mut p_ws = sc.top_w_macro.ptr;
                                let mut p_cur = sc.exp_cursors.ptr;
                                let mut p_st = sc.sorted_tok_idx.ptr;
                                let mut p_sw = sc.sorted_top_w.ptr;
                                let mut pn = n_pairs as i32;
                                let mut args: [*mut c_void; 6] = [
                                    (&mut p_ids as *mut CUdeviceptr).cast(),
                                    (&mut p_ws as *mut CUdeviceptr).cast(),
                                    (&mut p_cur as *mut CUdeviceptr).cast(),
                                    (&mut p_st as *mut CUdeviceptr).cast(),
                                    (&mut p_sw as *mut CUdeviceptr).cast(),
                                    (&mut pn as *mut i32).cast(),
                                ];
                                self.launch_raw(
                                    self.fns.moe_bucket_scatter,
                                    ((n_pairs as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }

                            let slot_map = match &moe.experts {
                                NcExpertStorage::Resident { .. } => None,
                                NcExpertStorage::Offloaded(off) => Some(&off.slot_of_expert),
                            };
                            let (res_waves, cold_waves) =
                                build_moe_waves(&counts, &offsets, slot_map);

                            // Immediately pre-stream up to `stage.n_slots` cold waves on `h2d_stream` BEFORE Mixer starts!
                            if let (Some(ref stage), NcExpertStorage::Offloaded(ref off)) =
                                (&sc.cold_stage, &moe.experts)
                            {
                                for (cw, wave) in cold_waves.iter().enumerate().take(stage.n_slots)
                                {
                                    stage.enqueue_wave_h2d(cw % stage.n_slots, &wave.exps, off)?;
                                }
                            }
                            Some((res_waves, cold_waves))
                        } else {
                            None
                        };

                    // 2b. Mixer (GDP r=3 or DSA INT8 Sparse MQA) in `sub_b = 512` chunks
                    // Issue `#1433`: on Block 39 (final GDP+Dense block) when early-stop is active
                    // and MTP KV sync is off, update GDP/conv state across ALL rows, but run output
                    // gate/RMSNorm/Wo/wide_write ONLY on the final tail sub-batch of the final macro!
                    let prune_last_block_1433 = self.last_block_tail_prune_1433
                        && nc_last_block_tail_prune_1433_ir(
                            self.prefill_early_stop,
                            bi as u64,
                            self.blocks.len() as u64,
                            sync_mtp_kv && self.mtp.is_some(),
                        );
                    let mut s = 0usize;
                    while nc_cursor_has_more_1387_ir(s as u64, cur_b as u64) {
                        let sb = (cur_b - s).min(NC_MACRO_SUB_B);
                        let str_s = sc.streams_macro.ptr + (s * NC_STREAMS * NC_DIM * 4) as u64;
                        let keep_sub_1433 = nc_last_block_keep_subbatch_1433_ir(
                            prune_last_block_1433,
                            is_last_macro,
                            s as u64,
                            sb as u64,
                            cur_b as u64,
                        );
                        self.launch_wide_read_macro(
                            str_s,
                            attn_conn.read_w,
                            attn_norm_ptr,
                            sc.x_sub.ptr,
                            sb as i32,
                            stream,
                        )?;
                        let mut skip_wide_write_1433 = false;
                        match &self.blocks[bi].mixer {
                            MixerGpu::Gdp(gdp) => {
                                self.launch_linear_macro_tc(
                                    sc,
                                    gdp.w_in.as_ptr(),
                                    sc.x_sub.ptr,
                                    sc.gdp_in_sub.ptr,
                                    NC_GDP_IN_ROWS as i32,
                                    NC_DIM as i32,
                                    sb as i32,
                                    0,
                                    stream,
                                )?;
                                {
                                    let mut p_raw = sc.gdp_in_sub.ptr;
                                    let mut p_cw = gdp.conv_w.ptr;
                                    let mut p_cs = self.gdp_conv_states[gdp.gdp_idx].ptr;
                                    let mut p_co = sc.gdp_conv_sub.ptr;
                                    let mut pb = sb as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_raw as *mut CUdeviceptr).cast(),
                                        (&mut p_cw as *mut CUdeviceptr).cast(),
                                        (&mut p_cs as *mut CUdeviceptr).cast(),
                                        (&mut p_co as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch_raw(
                                        self.fns.gdp_conv_silu_chunk,
                                        ((NC_GDP_CONV_CH as u32).div_ceil(256), 1, 1),
                                        (256, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                // Split-8 Zero-Barrier Parallel GDP r=3 (192 CTAs -> 100% of 80 SMs, 32x fewer barriers!)
                                // Reuses `sc.dense_mid_bf16_sub` (12 MiB, idle during GDP) for `o_raw [512, 1536]` F32 (3 MiB)!
                                {
                                    let mut p_co = sc.gdp_conv_sub.ptr;
                                    let mut p_ri = sc.gdp_in_sub.ptr;
                                    let mut p_nea = gdp.neg_exp_a.ptr;
                                    let mut p_dtb = gdp.dt_bias.ptr;
                                    let mut pb = sb as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_co as *mut CUdeviceptr).cast(),
                                        (&mut p_ri as *mut CUdeviceptr).cast(),
                                        (&mut p_nea as *mut CUdeviceptr).cast(),
                                        (&mut p_dtb as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch_raw(
                                        self.fns.gdp_prep_chunk,
                                        (NC_GDP_HEADS as u32, sb as u32, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                let o_raw_ptr: CUdeviceptr = sc.dense_mid_bf16_sub.ptr;
                                let use_wy_gdp = self.use_wy_gdp;
                                if nc_macro_wy_gdp_eligible_1387_ir(use_wy_gdp, sb as u64) {
                                    // Stage 4C Chunked WY TF32 Tensor Core GDP r=3 (C=16, 32 steps vs 512!)
                                    // Reuses `sc.wave_mid_bf16` (32 MiB, idle during Mixer) for `W/U/T/G` (`<= 29.3 MiB`).
                                    let n_chunks = (sb as u32).div_ceil(16);
                                    {
                                        let mut p_co = sc.gdp_conv_sub.ptr;
                                        let mut p_ri = sc.gdp_in_sub.ptr;
                                        let mut p_ws = sc.wave_mid_bf16.ptr;
                                        let mut pb = sb as i32;
                                        let mut args: [*mut c_void; 4] = [
                                            (&mut p_co as *mut CUdeviceptr).cast(),
                                            (&mut p_ri as *mut CUdeviceptr).cast(),
                                            (&mut p_ws as *mut CUdeviceptr).cast(),
                                            (&mut pb as *mut i32).cast(),
                                        ];
                                        self.launch_raw(
                                            self.fns.gdp_wy_prep_c16,
                                            (NC_GDP_HEADS as u32, n_chunks, 1),
                                            (128, 1, 1),
                                            &mut args,
                                            stream,
                                        )?;
                                    }
                                    {
                                        let mut p_co = sc.gdp_conv_sub.ptr;
                                        let mut p_ws = sc.wave_mid_bf16.ptr;
                                        let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                                        let mut p_or = o_raw_ptr;
                                        let mut pb = sb as i32;
                                        let mut args: [*mut c_void; 5] = [
                                            (&mut p_co as *mut CUdeviceptr).cast(),
                                            (&mut p_ws as *mut CUdeviceptr).cast(),
                                            (&mut p_st as *mut CUdeviceptr).cast(),
                                            (&mut p_or as *mut CUdeviceptr).cast(),
                                            (&mut pb as *mut i32).cast(),
                                        ];
                                        self.launch_raw(
                                            self.fns.gdp_wy_scan_c16,
                                            (NC_GDP_HEADS as u32, 4, 1),
                                            (128, 1, 1),
                                            &mut args,
                                            stream,
                                        )?;
                                    }
                                } else {
                                    let mut p_co = sc.gdp_conv_sub.ptr;
                                    let mut p_ri = sc.gdp_in_sub.ptr;
                                    let mut p_st = self.gdp_states[gdp.gdp_idx].ptr;
                                    let mut p_or = o_raw_ptr;
                                    let mut pb = sb as i32;
                                    let mut args: [*mut c_void; 5] = [
                                        (&mut p_co as *mut CUdeviceptr).cast(),
                                        (&mut p_ri as *mut CUdeviceptr).cast(),
                                        (&mut p_st as *mut CUdeviceptr).cast(),
                                        (&mut p_or as *mut CUdeviceptr).cast(),
                                        (&mut pb as *mut i32).cast(),
                                    ];
                                    self.launch_raw(
                                        self.fns.gdp_householder3_recur_split8,
                                        (NC_GDP_HEADS as u32, 8, 1),
                                        (128, 1, 1),
                                        &mut args,
                                        stream,
                                    )?;
                                }
                                if keep_sub_1433 {
                                    {
                                        let mut p_or = sc.dense_mid_bf16_sub.ptr;
                                        let mut p_ri = sc.gdp_in_sub.ptr;
                                        let mut p_onw = gdp.o_norm_w.ptr;
                                        let mut p_out = sc.gdp_out_sub.ptr;
                                        let mut eps = NC_EPS_RMS;
                                        let mut pb = sb as i32;
                                        let mut args: [*mut c_void; 6] = [
                                            (&mut p_or as *mut CUdeviceptr).cast(),
                                            (&mut p_ri as *mut CUdeviceptr).cast(),
                                            (&mut p_onw as *mut CUdeviceptr).cast(),
                                            (&mut p_out as *mut CUdeviceptr).cast(),
                                            (&mut eps as *mut f32).cast(),
                                            (&mut pb as *mut i32).cast(),
                                        ];
                                        self.launch_raw(
                                            self.fns.gdp_out_gate_rmsnorm_chunk,
                                            (NC_GDP_HEADS as u32, sb as u32, 1),
                                            (64, 1, 1),
                                            &mut args,
                                            stream,
                                        )?;
                                    }
                                    self.launch_linear_macro_tc(
                                        sc,
                                        gdp.wo.as_ptr(),
                                        sc.gdp_out_sub.ptr,
                                        sc.upd_sub.ptr,
                                        NC_DIM as i32,
                                        NC_GDP_V_TOTAL as i32,
                                        sb as i32,
                                        0,
                                        stream,
                                    )?;
                                } else {
                                    skip_wide_write_1433 = true;
                                }
                            }
                            MixerGpu::Dsa(dsa) => {
                                self.run_dsa_sub_macro(sc, dsa, pos0 + s, sb, stream)?;
                            }
                        }
                        if !skip_wide_write_1433 {
                            self.launch_wide_write_macro(
                                str_s,
                                sc.upd_sub.ptr,
                                attn_conn,
                                sb as i32,
                                stream,
                            )?;
                        }
                        s += sb;
                    }

                    // Issue `#1348` (`#1262` cross-model rollout): on non-final macro-chunks when
                    // MTP KV sync is inactive, break right after Block-39 DSA KV/Indexer write
                    // (0-ULP exact, skips Block-39 Dense FFN `w1/w2` + writeback on dead streams).
                    if self.prefill_early_stop
                        && nc_prefill_skip_final_dense_1348_ir(
                            bi as u64,
                            is_last_macro,
                            sync_mtp_kv && self.mtp.is_some(),
                        )
                    {
                        break;
                    }

                    // 2c. FFN (None / Dense / Wave-Grouped MoE TC + Overlapped Cold H2D!)
                    match &self.blocks[bi].ffn {
                        FfnGpu::None => {}
                        FfnGpu::Dense(dense) => {
                            let mut s = nc_last_block_dense_start_1433_ir(
                                prune_last_block_1433,
                                cur_b as u64,
                                NC_MACRO_SUB_B as u64,
                            ) as usize;
                            while nc_cursor_has_more_1387_ir(s as u64, cur_b as u64) {
                                let sb = (cur_b - s).min(NC_MACRO_SUB_B);
                                let str_s =
                                    sc.streams_macro.ptr + (s * NC_STREAMS * NC_DIM * 4) as u64;
                                self.launch_wide_read_macro(
                                    str_s,
                                    dense.conn.read_w,
                                    dense.norm_w.ptr,
                                    sc.x_sub.ptr,
                                    sb as i32,
                                    stream,
                                )?;
                                self.launch_linear_macro_tc(
                                    sc,
                                    dense.w1.as_ptr(),
                                    sc.x_sub.ptr,
                                    sc.dense_mid_bf16_sub.ptr,
                                    NC_HIDDEN_DIM as i32,
                                    NC_DIM as i32,
                                    sb as i32,
                                    3, // fused clamped_relu2_16 -> BF16!
                                    stream,
                                )?;
                                self.launch_linear_macro_tc(
                                    sc,
                                    dense.w2.as_ptr(),
                                    sc.dense_mid_bf16_sub.ptr,
                                    sc.upd_sub.ptr,
                                    NC_DIM as i32,
                                    NC_HIDDEN_DIM as i32,
                                    sb as i32,
                                    0,
                                    stream,
                                )?;
                                self.launch_wide_write_macro(
                                    str_s,
                                    sc.upd_sub.ptr,
                                    dense.conn,
                                    sb as i32,
                                    stream,
                                )?;
                                s += sb;
                            }
                        }
                        FfnGpu::Moe(moe) => {
                            let (res_waves, cold_waves) = moe_plan.unwrap();
                            check_cu(
                                (self.ctx.api.cuMemsetD32Async)(
                                    sc.latent_out.ptr,
                                    0,
                                    cur_b * NC_MOE_LATENT,
                                    stream,
                                ),
                                "memset(latent_out)",
                            )?;

                            // Pack ALL resident + cold wave gpos & tile descriptors ONCE per layer into
                            // `layer_wave_gpos` / `layer_wave_tiles` (`0` host-overwrite races, 2 H2Ds total!).
                            let tile_sz = core::mem::size_of::<NcMoeWaveTileDesc>();
                            let mut gpos_cursor = 0usize;
                            let mut tile_cursor = 0usize;
                            let mut res_spans: Vec<(usize, usize, usize, usize)> =
                                Vec::with_capacity(res_waves.len());
                            let mut cold_spans: Vec<(usize, usize, usize, usize)> =
                                Vec::with_capacity(cold_waves.len());
                            for rw in &res_waves {
                                let g_off = gpos_cursor;
                                let t_off = tile_cursor;
                                core::ptr::copy_nonoverlapping(
                                    rw.gpos.as_ptr().cast::<u8>(),
                                    sc.h_layer_wave_gpos.host_ptr.add(g_off * 4),
                                    rw.gpos.len() * 4,
                                );
                                core::ptr::copy_nonoverlapping(
                                    rw.tiles.as_ptr().cast::<u8>(),
                                    sc.h_layer_wave_tiles.host_ptr.add(t_off * tile_sz),
                                    rw.tiles.len() * tile_sz,
                                );
                                gpos_cursor += rw.gpos.len();
                                tile_cursor += rw.tiles.len();
                                res_spans.push((g_off, rw.gpos.len(), t_off, rw.tiles.len()));
                            }
                            for cw in &cold_waves {
                                let g_off = gpos_cursor;
                                let t_off = tile_cursor;
                                core::ptr::copy_nonoverlapping(
                                    cw.gpos.as_ptr().cast::<u8>(),
                                    sc.h_layer_wave_gpos.host_ptr.add(g_off * 4),
                                    cw.gpos.len() * 4,
                                );
                                core::ptr::copy_nonoverlapping(
                                    cw.tiles.as_ptr().cast::<u8>(),
                                    sc.h_layer_wave_tiles.host_ptr.add(t_off * tile_sz),
                                    cw.tiles.len() * tile_sz,
                                );
                                gpos_cursor += cw.gpos.len();
                                tile_cursor += cw.tiles.len();
                                cold_spans.push((g_off, cw.gpos.len(), t_off, cw.tiles.len()));
                            }
                            if nc_macro_layer_tiles_overflow_1387_ir(tile_cursor as u64) {
                                return Err(format!(
                                    "layer MoE tile count {tile_cursor} exceeds NC_LAYER_MAX_TILES {NC_LAYER_MAX_TILES}"
                                ));
                            }
                            if nc_cursor_has_more_1387_ir(0, gpos_cursor as u64) {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        sc.layer_wave_gpos.ptr,
                                        sc.h_layer_wave_gpos.host_ptr.cast(),
                                        gpos_cursor * 4,
                                        stream,
                                    ),
                                    "HtoD(layer_wave_gpos)",
                                )?;
                            }
                            if nc_cursor_has_more_1387_ir(0, tile_cursor as u64) {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        sc.layer_wave_tiles.ptr,
                                        sc.h_layer_wave_tiles.host_ptr.cast(),
                                        tile_cursor * tile_sz,
                                        stream,
                                    ),
                                    "HtoD(layer_wave_tiles)",
                                )?;
                            }

                            // Interleave cold waves (already pre-buffered in the N-slot ring during Mixer!)
                            // with resident waves so `h2d_stream` streams continuously at 26+ GB/s with ZERO GPU stall!
                            let (rw1_d, rw1_s, rw1_s2, rw2_d, rw2_s, rw2_s2) =
                                moe.experts.dev_ptrs();
                            let n_res = res_waves.len();
                            let n_cold = cold_waves.len();
                            let mut rw_idx = 0usize;

                            if let (Some(ref stage), NcExpertStorage::Offloaded(ref off)) =
                                (&sc.cold_stage, &moe.experts)
                            {
                                let ns = stage.n_slots;
                                for cw in 0..n_cold {
                                    let buf_idx = cw % ns;
                                    check_cu(
                                        (self.ctx.api.cuStreamWaitEvent)(
                                            stream,
                                            stage.ev_ready[buf_idx],
                                            0,
                                        ),
                                        "wait(cold_ready)",
                                    )?;
                                    let (cg_off, cg_len, ct_off, ct_len) = cold_spans[cw];
                                    self.run_moe_wave_tc(
                                        sc,
                                        stage.w1_data[buf_idx].ptr,
                                        stage.w1_scale[buf_idx].ptr,
                                        stage.w1_scale2[buf_idx].ptr,
                                        stage.w2_data[buf_idx].ptr,
                                        stage.w2_scale[buf_idx].ptr,
                                        stage.w2_scale2[buf_idx].ptr,
                                        sc.layer_wave_gpos.ptr + (cg_off * 4) as u64,
                                        sc.layer_wave_tiles.ptr + (ct_off * tile_sz) as u64,
                                        cg_len,
                                        ct_len,
                                        stream,
                                    )?;
                                    if nc_macro_cold_prefetch_has_next_1387_ir(
                                        cw as u64,
                                        ns as u64,
                                        n_cold as u64,
                                    ) {
                                        check_cu(
                                            (self.ctx.api.cuEventRecord)(
                                                stage.ev_consumed[buf_idx],
                                                stream,
                                            ),
                                            "record(cold_consumed)",
                                        )?;
                                        check_cu(
                                            (self.ctx.api.cuStreamWaitEvent)(
                                                h2d,
                                                stage.ev_consumed[buf_idx],
                                                0,
                                            ),
                                            "h2d_wait(cold_consumed)",
                                        )?;
                                        stage.enqueue_wave_h2d(
                                            buf_idx,
                                            &cold_waves[cw + ns].exps,
                                            off,
                                        )?;
                                    }
                                    // Interleave resident wave(s) while `h2d_stream` streams future cold waves!
                                    let target_rw = ((cw + 1) * n_res) / n_cold.max(1);
                                    while nc_cursor_has_more_1387_ir(
                                        rw_idx as u64,
                                        target_rw as u64,
                                    ) && nc_cursor_has_more_1387_ir(
                                        rw_idx as u64,
                                        n_res as u64,
                                    ) {
                                        let (rg_off, rg_len, rt_off, rt_len) = res_spans[rw_idx];
                                        self.run_moe_wave_tc(
                                            sc,
                                            rw1_d,
                                            rw1_s,
                                            rw1_s2,
                                            rw2_d,
                                            rw2_s,
                                            rw2_s2,
                                            sc.layer_wave_gpos.ptr + (rg_off * 4) as u64,
                                            sc.layer_wave_tiles.ptr + (rt_off * tile_sz) as u64,
                                            rg_len,
                                            rt_len,
                                            stream,
                                        )?;
                                        rw_idx += 1;
                                    }
                                }
                            }
                            while nc_cursor_has_more_1387_ir(rw_idx as u64, n_res as u64) {
                                let (rg_off, rg_len, rt_off, rt_len) = res_spans[rw_idx];
                                self.run_moe_wave_tc(
                                    sc,
                                    rw1_d,
                                    rw1_s,
                                    rw1_s2,
                                    rw2_d,
                                    rw2_s,
                                    rw2_s2,
                                    sc.layer_wave_gpos.ptr + (rg_off * 4) as u64,
                                    sc.layer_wave_tiles.ptr + (rt_off * tile_sz) as u64,
                                    rg_len,
                                    rt_len,
                                    stream,
                                )?;
                                rw_idx += 1;
                            }

                            // RMSNorm(768) `latent_out [cur_b, 768]` -> `latent_out_bf16`
                            {
                                let mut p_src = sc.latent_out.ptr;
                                let mut p_nw = moe.routed_norm_w.ptr;
                                let mut p_dst = sc.latent_out_bf16.ptr;
                                let mut eps = NC_EPS_RMS;
                                let mut pb = cur_b as i32;
                                let mut args: [*mut c_void; 5] = [
                                    (&mut p_src as *mut CUdeviceptr).cast(),
                                    (&mut p_nw as *mut CUdeviceptr).cast(),
                                    (&mut p_dst as *mut CUdeviceptr).cast(),
                                    (&mut eps as *mut f32).cast(),
                                    (&mut pb as *mut i32).cast(),
                                ];
                                self.launch_raw(
                                    self.fns.rmsnorm_768_f32_to_bf16_batch,
                                    (cur_b as u32, 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                    stream,
                                )?;
                            }

                            // Sub-chunked Shared Expert + routed_up_proj (accum) + Wide Write!
                            let mut s = 0usize;
                            while nc_cursor_has_more_1387_ir(s as u64, cur_b as u64) {
                                let sb = (cur_b - s).min(NC_MACRO_SUB_B);
                                let str_s =
                                    sc.streams_macro.ptr + (s * NC_STREAMS * NC_DIM * 4) as u64;
                                self.launch_wide_read_macro(
                                    str_s,
                                    moe.conn.read_w,
                                    moe.norm_w.ptr,
                                    sc.x_sub.ptr,
                                    sb as i32,
                                    stream,
                                )?;
                                self.launch_linear_macro_tc(
                                    sc,
                                    moe.shared_w1.as_ptr(),
                                    sc.x_sub.ptr,
                                    sc.dense_mid_bf16_sub.ptr,
                                    NC_MOE_HIDDEN as i32,
                                    NC_DIM as i32,
                                    sb as i32,
                                    3,
                                    stream,
                                )?;
                                self.launch_linear_macro_tc(
                                    sc,
                                    moe.shared_w2.as_ptr(),
                                    sc.dense_mid_bf16_sub.ptr,
                                    sc.upd_sub.ptr,
                                    NC_DIM as i32,
                                    NC_MOE_HIDDEN as i32,
                                    sb as i32,
                                    0,
                                    stream,
                                )?;
                                self.launch_linear_macro_tc(
                                    sc,
                                    moe.routed_up_proj.as_ptr(),
                                    sc.latent_out_bf16.ptr + (s * NC_MOE_LATENT * 2) as u64,
                                    sc.upd_sub.ptr,
                                    NC_DIM as i32,
                                    NC_MOE_LATENT as i32,
                                    sb as i32,
                                    1, // accumulate directly into Shared output!
                                    stream,
                                )?;
                                self.launch_wide_write_macro(
                                    str_s,
                                    sc.upd_sub.ptr,
                                    moe.conn,
                                    sb as i32,
                                    stream,
                                )?;
                                s += sb;
                            }
                        }
                    }
                }

                // 3. Optional Batched MTP KV-only sync for prompt positions `pos0..pos0+n_sync`
                if sync_mtp_kv && self.mtp.is_some() {
                    let n_sync = if is_last_macro {
                        cur_b.saturating_sub(1)
                    } else {
                        cur_b
                    };
                    if nc_cursor_has_more_1387_ir(0, n_sync as u64) {
                        self.sync_mtp_kv_macro_batch(
                            sc,
                            &prompt_ids[offset + 1..offset + 1 + n_sync],
                            pos0,
                            stream,
                        )?;
                        self.mtp_kv_pos = pos0 + n_sync;
                    }
                }

                self.pos += cur_b;
                offset += cur_b;

                // 4. On last macro-chunk, compute final readout + LM Head + Argmax on the LAST token!
                if nc_prefill_is_last_chunk_1387_ir(offset as u64, total as u64) {
                    let last_stream_ptr =
                        sc.streams_macro.ptr + ((cur_b - 1) * NC_STREAMS * NC_DIM * 4) as u64;
                    self.launch_wide_read_macro(
                        last_stream_ptr,
                        self.final_read_w,
                        self.final_norm_w.ptr,
                        self.x_buf.ptr,
                        1,
                        stream,
                    )?;
                    // Also save last token's `x_buf` (normed) for MTP draft seed!
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.last_h_norm_bf16.ptr,
                            self.x_buf.ptr,
                            NC_DIM * 2,
                            stream,
                        ),
                        "DtoD(macro_last_h_norm)",
                    )?;
                    self.launch_linear_gemv_raw(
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
                        self.launch_raw(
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
                        self.launch_raw(
                            self.fns.argmax_stage2,
                            (1, 1, 1),
                            (256, 1, 1),
                            &mut args,
                            stream,
                        )?;
                    }
                    self.ctx.sync_compute()?;
                    self.logits_valid = true;
                    let mut out_bytes = [0u8; 4];
                    self.out_tok_dev.copy_to_host_bytes(&mut out_bytes)?;
                    // Issue #1303: On tight-VRAM GPUs (`free < low_wm`), immediately release
                    // macro prefill scratch before decode so lazy `verify_ckpt` and desktop apps
                    // never OOM (`0-ULP` exact; `verify_idx_share` falls back cleanly).
                    if let Ok((free_after, _)) = self.ctx.mem_info() {
                        if free_after < crate::generated_spec::NC_ELASTIC_LOW_WM_BYTES_1303_SSOT {
                            self.macro_prefill = None;
                        }
                    }
                    return Ok(u32::from_le_bytes(out_bytes));
                }
            }
        }
        unreachable!()
    }
}
