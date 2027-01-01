//! Native `Muse-Glimmer-1.5-30B-NVFP4` Blackwell (`sm_120`) Full-GPU Engine.
//!
//! Clean-room implementation governed by `spec/LeanSonic/Proofs/MuseGlimmer.lean`:
//! - 52 dense layers (`hidden_size = 6656`, `intermediate_size = 19968`, `vocab = 202048`)
//! - 3:1 hybrid attention (`39` SWA `window = 2048` + RoPE `θ = 500000`, `13` Global NoPE)
//! - GQA 16:1 (`32` Q heads, `2` KV heads, `head_dim = 128`)
//! - ModelOpt NVFP4 (`group_size = 16`, E2M1 packed + F8_E4M3 block scale + F32 `weight_scale_2`)
//!   for all text linear projections, `embed_tokens`, and `lm_head` (`< 16 GiB` total VRAM).
//! - Weightless RMSNorm on embeddings & Q/K (`q *= 3.87`), `CenteredRMSNorm` (`1 + w`) on all 4
//!   layer norms (`post_*` with `eps = 1e-8`), standard RMSNorm on final norm, sigmoid output gate,
//!   `output_multiplier = 0.19611613513818404`, and `final_logit_softcapping = 20.0`.

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUmodule, CUstream,
    CapturedGraphExec, CudaContextHandle, DeviceBuf, PinnedHostBuf, CU_EVENT_DISABLE_TIMING,
};
use crate::generated_low_ir::{
    mg_16gb_auto_resident_layers_1293_ir, mg_basin_stage_kv_offset_1298_ir,
    mg_basin_stage_layer_mode_1298_ir, mg_basin_stage_pool_slot_offset_1298_ir,
    mg_basin_stage_reuse_k_1298_ir, mg_basin_stage_stream_end_1298_ir, mg_batch_max_slots_1236_ir,
    mg_batch_slots_valid_1236_ir, mg_decimal_series_eligible_1675_ir,
    mg_df2_adaptive_verify_k_v370_ir, mg_df2_qkv_grid_x_1256_ir, mg_df2_splitkv_align4_1272_ir,
    mg_df2_splitkv_base_splits_1272_ir, mg_df2_splitkv_block_tiles_1272_ir,
    mg_df2_splitkv_prune_eligible_1272_ir, mg_df2_splitkv_used_splits_1272_ir,
    mg_df2_use_kv5l_gemv_1256_ir, mg_df2_verify_y_blocks_v370_ir, mg_full_attn_index_1236_ir,
    mg_fused_scale_argmax_batch_ok_1442_ir, mg_greedy_wide_verify_cap_1311_ir,
    mg_hybrid_next_backoff_1662_ir, mg_hybrid_next_cooldown_1662_ir,
    mg_hybrid_suffix_ext_eligible_1662_ir, mg_is_batched_mode_1236_ir,
    mg_is_df2_target_layer_1236_ir, mg_is_full_attn_1236_ir, mg_is_single_row_1236_ir,
    mg_is_w4a4_batch128_1236_ir, mg_is_w4a4_batch16_1236_ir, mg_is_w4a4_batch32_1236_ir,
    mg_is_w4a4_batch4_1236_ir, mg_is_w4a4_batch64_1236_ir, mg_lt_pad16_v370_ir,
    mg_non_empty_1236_ir, mg_nvfp4_gemv_r4_swiz_eligible_1753_ir, mg_offload_stage_slot_1293_ir,
    mg_pos_fits_ctx_1236_ir, mg_prefill_stop_after_last_kv_1262_ir,
    mg_recent_tokens_bulk_replace_1442_ir, mg_recent_tokens_drop_count_1442_ir,
    mg_recent_tokens_need_drain_1442_ir, mg_should_skip_next_df2_draft_1311_ir,
    mg_sliding_attn_index_1236_ir, mg_slot_in_bounds_1236_ir,
    mg_solo_adaptive_select_bucket_1260_ir, mg_solo_splitkv_splits_1342_ir,
    mg_solo_verify_b16_exact_1662_ir, mg_solo_verify_bucket_idx_1260_ir,
    mg_solo_verify_bucket_width_1260_ir, mg_splitkv_splits_1236_ir,
    mg_swa_block_share_eligible_1549_ir, mg_swa_block_share_new_blocks_1549_ir,
    mg_swa_ckpt_exact_match_plan_1536_ir, mg_swa_ckpt_match_plan_ir,
    mg_swa_live_exact_reuse_ok_1548_ir, mg_use_b16_splitk2_v370_ir, mg_use_basin_stage_1236_ir,
    mg_use_host_mapped_16gb_1293_ir, mg_use_lt_forward_v370_ir, mg_use_lt_lm_head_1260_ir,
    mg_use_lt_swiglu_v370_ir, mg_use_solo_w4a4_fused_1260_ir, mg_wide_lm_head_tile_rows_1328_ir,
    mg_wide_lm_head_uses_mlp_gu_1328_ir, mg_wide_verify_bucket_width_1311_ir,
};
use crate::generated_spec::{
    MG_16GB_TIER_THRESHOLD_BYTES_SSOT, MG_ARGMAX_TILES_SSOT, MG_BASIN_STAGE_HEADROOM_BYTES_SSOT,
    MG_BASIN_STAGE_REUSE_MAX_PINNED_SSOT, MG_BASIN_STAGE_SLICE_ALIGN_SSOT,
    MG_DF2_BATCH_LOGITS_CAP_SSOT, MG_D_SSOT, MG_EPS_NORM_SSOT, MG_EPS_POST_NORM_SSOT,
    MG_FULL_LAYERS_SSOT, MG_FUSED_GATE_UP_DIM_SSOT, MG_FUSED_QKVG_DIM_SSOT, MG_HEADS_SSOT,
    MG_HEAD_DIM_SSOT, MG_HYBRID_BASE_DF2_B_1662_SSOT, MG_HYBRID_EXT_TOKENS_1662_SSOT,
    MG_HYBRID_VERIFY_BUCKET_IDX_1662_SSOT, MG_HYBRID_VERIFY_B_1662_SSOT, MG_INTER_SSOT,
    MG_KV_DIM_SSOT, MG_KV_HEADS_SSOT, MG_LAYERS_SSOT, MG_LAYER_UNIFIED_BYTES_SSOT,
    MG_MAX_CHUNK_SSOT, MG_MAX_SPLITKV_SPLITS_SSOT, MG_MIN_SPLITKV_SPLITS_SSOT,
    MG_MLP_MID_LT_ROWS_SSOT, MG_NORM_BUF_ROWS_SSOT, MG_OFFLOAD_STAGING_SLOTS_SSOT, MG_Q_DIM_SSOT,
    MG_RECENT_TOKENS_CAP_1442_SSOT, MG_RECENT_TOKENS_DRAIN_1442_SSOT,
    MG_SOLO_ADAPTIVE_MIN_POS_SSOT, MG_SOLO_VERIFY_BUCKETS_SSOT, MG_STOP_TOKENS_SSOT,
    MG_SWA_LAYERS_SSOT, MG_SWA_RING_CAP_SSOT, MG_SWA_WINDOW_SSOT, MG_VOCAB_SSOT,
    MG_WIDE_VERIFY_BUCKETS_1311_SSOT, MG_WIDE_VERIFY_MAX_B_1311_SSOT, MG_X1_SCRATCH_ROWS_SSOT,
};
use crate::pattern_extrap::{
    extrapolate_decimal_series_1675, extrapolate_hybrid_suffix_1662, extrapolate_pattern_tokens,
    extrapolate_verbatim_suffix_tokens, pattern_extrap_env_enabled, DecimalTokenTable1675,
};
use crate::safetensors::ShardedSafeTensors;

pub mod alt_linear_1726;
pub mod dflash2_nvfp4;
use crate::cublaslt_nvfp4::{swizzle_nvfp4_scales_host, CublasLtNvfp4};
pub use crate::swa_checkpoints::{
    longest_common_prefix_len, MgSwaCheckpointPool, MuseGlimmerSwaCheckpoint, SwaCheckpointStorage,
    SwaHostBlock, SwaMatchSelection,
};
use dflash2_nvfp4::{
    find_muse_glimmer_assistant_dir, MuseGlimmerDflash2Gpu, DF2_BLOCK, DF2_TARGET_LAYERS,
};

pub const MG_D: usize = MG_D_SSOT;
pub const MG_INTER: usize = MG_INTER_SSOT;
pub const MG_LAYERS: usize = MG_LAYERS_SSOT;
pub const MG_HEADS: usize = MG_HEADS_SSOT;
pub const MG_KV_HEADS: usize = MG_KV_HEADS_SSOT;
pub const MG_HEAD_DIM: usize = MG_HEAD_DIM_SSOT;
pub const MG_Q_DIM: usize = MG_Q_DIM_SSOT;
pub const MG_KV_DIM: usize = MG_KV_DIM_SSOT;
pub const MG_VOCAB: usize = MG_VOCAB_SSOT;
pub const MG_SWA_WINDOW: usize = MG_SWA_WINDOW_SSOT;
pub const MG_SWA_RING_CAP: usize = MG_SWA_RING_CAP_SSOT;
pub const MG_FULL_LAYERS: usize = MG_FULL_LAYERS_SSOT;
pub const MG_SWA_LAYERS: usize = MG_SWA_LAYERS_SSOT;
pub const MG_MAX_CHUNK: usize = MG_MAX_CHUNK_SSOT;

pub const MG_EPS_NORM: f32 = MG_EPS_NORM_SSOT;
pub const MG_EPS_POST_NORM: f32 = MG_EPS_POST_NORM_SSOT;

#[inline]
pub const fn mg_is_full_attn(layer_idx: usize) -> bool {
    mg_is_full_attn_1236_ir(layer_idx as u64)
}

#[inline]
pub const fn mg_full_attn_index(layer_idx: usize) -> usize {
    mg_full_attn_index_1236_ir(layer_idx as u64) as usize
}

#[inline]
pub const fn mg_sliding_attn_index(layer_idx: usize) -> usize {
    mg_sliding_attn_index_1236_ir(layer_idx as u64) as usize
}

/// Detects a `Muse-Glimmer-1.5-30B-NVFP4` directory via `config.json`.
pub fn is_muse_glimmer_dir(dir: &Path) -> bool {
    if let Ok(cfg) = std::fs::read_to_string(dir.join("config.json")) {
        return cfg.contains("\"muse_glimmer\"")
            || cfg.contains("MuseGlimmerForConditionalGeneration");
    }
    false
}

#[inline]
pub(crate) fn mg_unified_swiz_enabled() -> bool {
    std::env::var("LEANSONIC_MG_UNIFIED_SWIZ").ok().as_deref() != Some("0")
}

#[inline]
pub(crate) fn mg_fused_scale_argmax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEANSONIC_MG_FUSED_SCALE_ARGMAX")
            .ok()
            .as_deref()
            != Some("0")
    })
}

#[inline]
fn mg_df2_skip_prefill_taps_enabled() -> bool {
    std::env::var("LEANSONIC_MG_DF2_SKIP_PREFILL_TAPS")
        .ok()
        .as_deref()
        != Some("0")
}

#[inline]
fn mg_basin_stage_reuse_env_enabled() -> bool {
    !matches!(
        std::env::var("LEANSONIC_MG_BASIN_STAGE_REUSE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off" | "no")
    )
}

/// Contiguous single-`DeviceBuf` GPU `basin_stage` holding 26 disjoint aligned K/V slices
/// during prefill (`#1298`), transferred with zero extra allocation to `MgOffloadStager`
/// after final D2H to pin up to `k <= 3` trailing offloaded layers during decode.
struct MgBasinStagePool {
    buf: DeviceBuf,
    slice_bytes: usize,
    k_ptrs: [CUdeviceptr; MG_FULL_LAYERS],
    v_ptrs: [CUdeviceptr; MG_FULL_LAYERS],
}

impl MgBasinStagePool {
    fn alloc_zeroed(ctx: &Arc<CudaContextHandle>, slice_bytes: usize) -> Result<Self, String> {
        let total_bytes = MG_FULL_LAYERS * 2 * slice_bytes;
        let buf = DeviceBuf::alloc_zeroed(ctx, total_bytes)?;
        let mut k_ptrs = [0u64; MG_FULL_LAYERS];
        let mut v_ptrs = [0u64; MG_FULL_LAYERS];
        for fi in 0..MG_FULL_LAYERS {
            k_ptrs[fi] =
                buf.ptr + mg_basin_stage_kv_offset_1298_ir(fi as u64, false, slice_bytes as u64);
            v_ptrs[fi] =
                buf.ptr + mg_basin_stage_kv_offset_1298_ir(fi as u64, true, slice_bytes as u64);
        }
        Ok(Self {
            buf,
            slice_bytes,
            k_ptrs,
            v_ptrs,
        })
    }
}

enum GpuOrMappedStorage {
    Device(DeviceBuf),
    Mapped(PinnedHostBuf),
}

/// GPU-accessible buffer backed by either device VRAM (`DeviceBuf`) or zero-copy PCIe
/// Host-Mapped pinned DDR (`PinnedHostBuf`, `#1293` 16 GB GPU recipe).
pub(crate) struct GpuOrMappedBuf {
    pub ptr: CUdeviceptr,
    pub byte_len: usize,
    storage: GpuOrMappedStorage,
}

impl GpuOrMappedBuf {
    pub(super) fn from_device(buf: DeviceBuf) -> Self {
        let ptr = buf.ptr;
        let byte_len = buf.byte_len;
        Self {
            ptr,
            byte_len,
            storage: GpuOrMappedStorage::Device(buf),
        }
    }

    pub(super) fn from_host_bytes_auto(
        ctx: &Arc<CudaContextHandle>,
        src: &[u8],
        mapped: bool,
    ) -> Result<Self, String> {
        if mapped {
            let buf = PinnedHostBuf::from_bytes(ctx, src)?;
            let ptr = buf.dev_ptr;
            let byte_len = buf.byte_len;
            Ok(Self {
                ptr,
                byte_len,
                storage: GpuOrMappedStorage::Mapped(buf),
            })
        } else {
            Ok(Self::from_device(DeviceBuf::from_host_bytes(ctx, src)?))
        }
    }

    pub(super) fn alloc_zeroed_auto(
        ctx: &Arc<CudaContextHandle>,
        byte_len: usize,
        mapped: bool,
    ) -> Result<Self, String> {
        if mapped {
            let buf = PinnedHostBuf::alloc_zeroed(ctx, byte_len)?;
            let ptr = buf.dev_ptr;
            Ok(Self {
                ptr,
                byte_len,
                storage: GpuOrMappedStorage::Mapped(buf),
            })
        } else {
            Ok(Self::from_device(DeviceBuf::alloc_zeroed(ctx, byte_len)?))
        }
    }

    #[inline]
    pub(super) fn vram_bytes(&self) -> usize {
        match &self.storage {
            GpuOrMappedStorage::Device(b) => b.byte_len,
            GpuOrMappedStorage::Mapped(_) => 0,
        }
    }

    #[inline]
    pub(super) fn copy_to_host_bytes(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() > self.byte_len {
            return Err(format!(
                "GpuOrMappedBuf::copy_to_host_bytes overflow ({} > {})",
                dst.len(),
                self.byte_len
            ));
        }
        match &self.storage {
            GpuOrMappedStorage::Device(b) => b.copy_to_host_bytes(dst),
            GpuOrMappedStorage::Mapped(b) => {
                unsafe {
                    core::ptr::copy_nonoverlapping(b.host_ptr, dst.as_mut_ptr(), dst.len());
                }
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Nvfp4WeightView {
    weight_ptr: CUdeviceptr,
    scale_ptr: CUdeviceptr,
    swiz_ptr: Option<CUdeviceptr>,
    is_swizzled: bool,
    scale2: f32,
}

impl Nvfp4WeightView {
    #[inline]
    fn is_swiz_i32(self) -> i32 {
        i32::from(self.is_swizzled)
    }
}

pub(crate) struct Nvfp4WeightGpu {
    pub weight: GpuOrMappedBuf, // U8 [rows, cols / 2] (VRAM or Host-Mapped #1293)
    pub scale: GpuOrMappedBuf,  // F8_E4M3 linear OR unified 128x4 swizzled (#1286)
    pub scale_swiz: Option<DeviceBuf>, // Optional separate swizzled copy when unified=false
    pub is_swizzled: bool,      // true => `scale` itself is 128x4 swizzled (0 B duplicate!)
    pub scale2: f32,
}

impl Nvfp4WeightGpu {
    pub(super) fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::load_with_swiz_unified(ctx, st, prefix, false, false)
    }

    pub(super) fn load_mapped(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
    ) -> Result<Self, String> {
        let w = st
            .get(&format!("{prefix}.weight"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight"))?;
        let s = st
            .get(&format!("{prefix}.weight_scale"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight_scale"))?;
        let s2 = st
            .get(&format!("{prefix}.weight_scale_2"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight_scale_2"))?;
        let scale2 = s2.as_f32_slice()[0];
        Ok(Self {
            weight: GpuOrMappedBuf::from_host_bytes_auto(ctx, w.data, true)?,
            scale: GpuOrMappedBuf::from_host_bytes_auto(ctx, s.data, true)?,
            scale_swiz: None,
            is_swizzled: false,
            scale2,
        })
    }

    pub(super) fn load_with_swiz(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
        make_swiz: bool,
    ) -> Result<Self, String> {
        Self::load_with_swiz_unified(ctx, st, prefix, make_swiz, false)
    }

    pub(super) fn load_with_swiz_unified(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefix: &str,
        make_swiz: bool,
        unified: bool,
    ) -> Result<Self, String> {
        let w = st
            .get(&format!("{prefix}.weight"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight"))?;
        let s = st
            .get(&format!("{prefix}.weight_scale"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight_scale"))?;
        let s2 = st
            .get(&format!("{prefix}.weight_scale_2"))
            .ok_or_else(|| format!("missing tensor {prefix}.weight_scale_2"))?;
        let scale2 = s2.as_f32_slice()[0];
        let (scale, scale_swiz, is_swizzled) = if make_swiz && s.shape.len() == 2 {
            let swiz = swizzle_nvfp4_scales_host(s.data, s.shape[0], s.shape[1]);
            if unified && s.shape[0] % 128 == 0 && s.shape[1] % 4 == 0 {
                (
                    GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, &swiz)?),
                    None,
                    true,
                )
            } else {
                (
                    GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, s.data)?),
                    Some(DeviceBuf::from_host_bytes(ctx, &swiz)?),
                    false,
                )
            }
        } else {
            (
                GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, s.data)?),
                None,
                false,
            )
        };
        Ok(Self {
            weight: GpuOrMappedBuf::from_device(DeviceBuf::from_host_bytes(ctx, w.data)?),
            scale,
            scale_swiz,
            is_swizzled,
            scale2,
        })
    }

    #[inline]
    fn swiz_ptr(&self) -> Option<CUdeviceptr> {
        if self.is_swizzled {
            Some(self.scale.ptr)
        } else {
            self.scale_swiz.as_ref().map(|b| b.ptr)
        }
    }

    #[inline]
    fn is_swiz_i32(&self) -> i32 {
        i32::from(self.is_swizzled)
    }

    #[inline]
    fn as_view(&self) -> Nvfp4WeightView {
        Nvfp4WeightView {
            weight_ptr: self.weight.ptr,
            scale_ptr: self.scale.ptr,
            swiz_ptr: self.swiz_ptr(),
            is_swizzled: self.is_swizzled,
            scale2: self.scale2,
        }
    }

    pub(super) fn vram_bytes(&self) -> usize {
        self.weight.vram_bytes()
            + self.scale.vram_bytes()
            + self.scale_swiz.as_ref().map_or(0, |b| b.byte_len)
    }
}

/// Contiguous vertical concatenation of multiple NVFP4 weight matrices that share `K`
/// and each have `M_i % 128 == 0` (so swizzled scales concatenate byte-for-byte with ZERO padding!).
/// Enables 1-call fused cuBLASLt NVFP4 (`QKVG 8704`, `GateUp 39936`) with ZERO extra VRAM!
struct Nvfp4FusedGroupGpu {
    weight: DeviceBuf,
    scale: DeviceBuf,
    scale_swiz: Option<DeviceBuf>,
    is_swizzled: bool,
    w_offs: Vec<u64>,
    sc_offs: Vec<u64>,
    scale2s: Vec<f32>,
}

impl Nvfp4FusedGroupGpu {
    fn load_concat(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        prefixes: &[String],
        make_swiz: bool,
        unified: bool,
    ) -> Result<Self, String> {
        let mut w_all = Vec::new();
        let mut s_all = Vec::new();
        let mut sw_all = Vec::new();
        let mut w_offs = Vec::with_capacity(prefixes.len());
        let mut sc_offs = Vec::with_capacity(prefixes.len());
        let mut scale2s = Vec::with_capacity(prefixes.len());
        let mut all_aligned = true;
        for pref in prefixes {
            let w = st
                .get(&format!("{pref}.weight"))
                .ok_or_else(|| format!("missing tensor {pref}.weight"))?;
            let s = st
                .get(&format!("{pref}.weight_scale"))
                .ok_or_else(|| format!("missing tensor {pref}.weight_scale"))?;
            let s2 = st
                .get(&format!("{pref}.weight_scale_2"))
                .ok_or_else(|| format!("missing tensor {pref}.weight_scale_2"))?;
            w_offs.push(w_all.len() as u64);
            sc_offs.push(s_all.len() as u64);
            scale2s.push(s2.as_f32_slice()[0]);
            w_all.extend_from_slice(w.data);
            s_all.extend_from_slice(s.data);
            if make_swiz && s.shape.len() == 2 {
                if s.shape[0] % 128 != 0 || s.shape[1] % 4 != 0 {
                    all_aligned = false;
                }
                let sw = swizzle_nvfp4_scales_host(s.data, s.shape[0], s.shape[1]);
                sw_all.extend_from_slice(&sw);
            } else {
                all_aligned = false;
            }
        }
        let (scale, scale_swiz, is_swizzled) = if make_swiz && !sw_all.is_empty() {
            if unified && all_aligned && sw_all.len() == s_all.len() {
                (DeviceBuf::from_host_bytes(ctx, &sw_all)?, None, true)
            } else {
                (
                    DeviceBuf::from_host_bytes(ctx, &s_all)?,
                    Some(DeviceBuf::from_host_bytes(ctx, &sw_all)?),
                    false,
                )
            }
        } else {
            (DeviceBuf::from_host_bytes(ctx, &s_all)?, None, false)
        };
        Ok(Self {
            weight: DeviceBuf::from_host_bytes(ctx, &w_all)?,
            scale,
            scale_swiz,
            is_swizzled,
            w_offs,
            sc_offs,
            scale2s,
        })
    }

    #[inline]
    fn swiz_ptr(&self) -> Option<CUdeviceptr> {
        if self.is_swizzled {
            Some(self.scale.ptr)
        } else {
            self.scale_swiz.as_ref().map(|b| b.ptr)
        }
    }
    #[inline]
    fn is_swiz_i32(&self) -> i32 {
        i32::from(self.is_swizzled)
    }
    fn vram_bytes(&self) -> usize {
        self.weight.byte_len
            + self.scale.byte_len
            + self.scale_swiz.as_ref().map_or(0, |b| b.byte_len)
    }
}

struct MgLayerWeightsGpu {
    input_ln: DeviceBuf,
    post_attn_ln: DeviceBuf,
    pre_ff_ln: DeviceBuf,
    post_ff_ln: DeviceBuf,
    qkvg: Nvfp4FusedGroupGpu, // [0=Q(4096), 1=K(256), 2=V(256), 3=Gate(4096)] -> 8704x6656
    o_proj: Nvfp4WeightGpu,
    mlp_gu: Nvfp4FusedGroupGpu, // [0=Gate(19968), 1=Up(19968)] -> 39936x6656
    mlp_down: Nvfp4WeightGpu,
}

impl MgLayerWeightsGpu {
    fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        l: usize,
        make_swiz: bool,
        unified_swiz: bool,
    ) -> Result<Self, String> {
        let p = format!("model.language_model.layers.{l}");
        let load_bf16 = |name: &str| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            DeviceBuf::from_host_bytes(ctx, tv.data)
        };
        let qkvg_prefs = [
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
            format!("{p}.self_attn.gate_proj"),
        ];
        let gu_prefs = [format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")];
        Ok(Self {
            input_ln: load_bf16(&format!("{p}.input_layernorm.weight"))?,
            post_attn_ln: load_bf16(&format!("{p}.post_attention_layernorm.weight"))?,
            pre_ff_ln: load_bf16(&format!("{p}.pre_feedforward_layernorm.weight"))?,
            post_ff_ln: load_bf16(&format!("{p}.post_feedforward_layernorm.weight"))?,
            qkvg: Nvfp4FusedGroupGpu::load_concat(ctx, st, &qkvg_prefs, make_swiz, unified_swiz)?,
            o_proj: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.self_attn.o_proj"),
                make_swiz,
                unified_swiz,
            )?,
            mlp_gu: Nvfp4FusedGroupGpu::load_concat(ctx, st, &gu_prefs, make_swiz, unified_swiz)?,
            mlp_down: Nvfp4WeightGpu::load_with_swiz_unified(
                ctx,
                st,
                &format!("{p}.mlp.down_proj"),
                make_swiz,
                unified_swiz,
            )?,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.input_ln.byte_len
            + self.post_attn_ln.byte_len
            + self.pre_ff_ln.byte_len
            + self.post_ff_ln.byte_len
            + self.qkvg.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.mlp_gu.vram_bytes()
            + self.mlp_down.vram_bytes()
    }

    #[inline]
    fn as_view(&self) -> MgLayerView {
        MgLayerView {
            input_ln: self.input_ln.ptr,
            post_attn_ln: self.post_attn_ln.ptr,
            pre_ff_ln: self.pre_ff_ln.ptr,
            post_ff_ln: self.post_ff_ln.ptr,
            qkvg_w: self.qkvg.weight.ptr,
            qkvg_sc: self.qkvg.scale.ptr,
            qkvg_swiz: self.qkvg.swiz_ptr(),
            qkvg_is_swiz: self.qkvg.is_swiz_i32(),
            qkvg_w_offs: [
                self.qkvg.w_offs[0],
                self.qkvg.w_offs[1],
                self.qkvg.w_offs[2],
                self.qkvg.w_offs[3],
            ],
            qkvg_sc_offs: [
                self.qkvg.sc_offs[0],
                self.qkvg.sc_offs[1],
                self.qkvg.sc_offs[2],
                self.qkvg.sc_offs[3],
            ],
            qkvg_s2: [
                self.qkvg.scale2s[0],
                self.qkvg.scale2s[1],
                self.qkvg.scale2s[2],
                self.qkvg.scale2s[3],
            ],
            o_proj: self.o_proj.as_view(),
            mlp_gu_w: self.mlp_gu.weight.ptr,
            mlp_gu_sc: self.mlp_gu.scale.ptr,
            mlp_gu_swiz: self.mlp_gu.swiz_ptr(),
            mlp_gu_is_swiz: self.mlp_gu.is_swiz_i32(),
            mlp_gu_w_offs: [self.mlp_gu.w_offs[0], self.mlp_gu.w_offs[1]],
            mlp_gu_sc_offs: [self.mlp_gu.sc_offs[0], self.mlp_gu.sc_offs[1]],
            mlp_gu_s2: [self.mlp_gu.scale2s[0], self.mlp_gu.scale2s[1]],
            mlp_down: self.mlp_down.as_view(),
        }
    }
}

#[derive(Clone, Copy)]
struct MgLayerView {
    input_ln: CUdeviceptr,
    post_attn_ln: CUdeviceptr,
    pre_ff_ln: CUdeviceptr,
    post_ff_ln: CUdeviceptr,
    qkvg_w: CUdeviceptr,
    qkvg_sc: CUdeviceptr,
    qkvg_swiz: Option<CUdeviceptr>,
    qkvg_is_swiz: i32,
    qkvg_w_offs: [u64; 4],
    qkvg_sc_offs: [u64; 4],
    qkvg_s2: [f32; 4],
    o_proj: Nvfp4WeightView,
    mlp_gu_w: CUdeviceptr,
    mlp_gu_sc: CUdeviceptr,
    mlp_gu_swiz: Option<CUdeviceptr>,
    mlp_gu_is_swiz: i32,
    mlp_gu_w_offs: [u64; 2],
    mlp_gu_sc_offs: [u64; 2],
    mlp_gu_s2: [f32; 2],
    mlp_down: Nvfp4WeightView,
}

impl MgLayerView {
    #[inline]
    fn qkvg_w_ptr(&self, i: usize) -> CUdeviceptr {
        self.qkvg_w + self.qkvg_w_offs[i]
    }
    #[inline]
    fn qkvg_sc_ptr(&self, i: usize) -> CUdeviceptr {
        self.qkvg_sc + self.qkvg_sc_offs[i]
    }
    #[inline]
    fn mlp_gu_w_ptr(&self, i: usize) -> CUdeviceptr {
        self.mlp_gu_w + self.mlp_gu_w_offs[i]
    }
    #[inline]
    fn mlp_gu_sc_ptr(&self, i: usize) -> CUdeviceptr {
        self.mlp_gu_sc + self.mlp_gu_sc_offs[i]
    }
}

/// Pinned host DDR layer blob packed contiguously for single-DMA async double-buffered H2D
/// staging on 16 GB GPUs (`#1293`). The 4 tiny BF16 norms (`52 KiB/layer`) stay in GPU VRAM so
/// layer `(l - 1)`'s fused `post_norm_res_add_prenorm_quant` reads `layers[l].input_ln` with
/// zero cross-stream hazard.
struct MgOffloadedLayerHost {
    input_ln: DeviceBuf,
    post_attn_ln: DeviceBuf,
    pre_ff_ln: DeviceBuf,
    post_ff_ln: DeviceBuf,
    blob: PinnedHostBuf,
    qkvg_w_off: u64,
    qkvg_sc_off: u64,
    qkvg_swiz_off: Option<u64>,
    qkvg_is_swiz: bool,
    qkvg_w_offs: [u64; 4],
    qkvg_sc_offs: [u64; 4],
    qkvg_s2: [f32; 4],
    o_w_off: u64,
    o_sc_off: u64,
    o_swiz_off: Option<u64>,
    o_is_swiz: bool,
    o_s2: f32,
    gu_w_off: u64,
    gu_sc_off: u64,
    gu_swiz_off: Option<u64>,
    gu_is_swiz: bool,
    gu_w_offs: [u64; 2],
    gu_sc_offs: [u64; 2],
    gu_s2: [f32; 2],
    down_w_off: u64,
    down_sc_off: u64,
    down_swiz_off: Option<u64>,
    down_is_swiz: bool,
    down_s2: f32,
}

impl MgOffloadedLayerHost {
    fn load(
        ctx: &Arc<CudaContextHandle>,
        st: &ShardedSafeTensors,
        l: usize,
        make_swiz: bool,
        unified_swiz: bool,
    ) -> Result<Self, String> {
        let p = format!("model.language_model.layers.{l}");
        let load_bf16 = |name: &str| -> Result<DeviceBuf, String> {
            let tv = st
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            DeviceBuf::from_host_bytes(ctx, tv.data)
        };
        let input_ln = load_bf16(&format!("{p}.input_layernorm.weight"))?;
        let post_attn_ln = load_bf16(&format!("{p}.post_attention_layernorm.weight"))?;
        let pre_ff_ln = load_bf16(&format!("{p}.pre_feedforward_layernorm.weight"))?;
        let post_ff_ln = load_bf16(&format!("{p}.post_feedforward_layernorm.weight"))?;

        let mut blob_vec: Vec<u8> = Vec::with_capacity(MG_LAYER_UNIFIED_BYTES_SSOT);
        let push_aligned = |buf: &mut Vec<u8>, bytes: &[u8]| -> u64 {
            let aligned = buf.len().div_ceil(256) * 256;
            if aligned > buf.len() {
                buf.resize(aligned, 0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(bytes);
            off
        };

        struct PackedGroupMeta {
            w_off: u64,
            sc_off: u64,
            swiz_off: Option<u64>,
            is_swiz: bool,
            w_offs: Vec<u64>,
            sc_offs: Vec<u64>,
            scale2s: Vec<f32>,
        }
        let pack_group =
            |buf: &mut Vec<u8>, prefixes: &[String]| -> Result<PackedGroupMeta, String> {
                let mut w_all = Vec::new();
                let mut s_all = Vec::new();
                let mut sw_all = Vec::new();
                let mut w_offs = Vec::with_capacity(prefixes.len());
                let mut sc_offs = Vec::with_capacity(prefixes.len());
                let mut scale2s = Vec::with_capacity(prefixes.len());
                let mut all_aligned = true;
                for pref in prefixes {
                    let w = st
                        .get(&format!("{pref}.weight"))
                        .ok_or_else(|| format!("missing tensor {pref}.weight"))?;
                    let s = st
                        .get(&format!("{pref}.weight_scale"))
                        .ok_or_else(|| format!("missing tensor {pref}.weight_scale"))?;
                    let s2 = st
                        .get(&format!("{pref}.weight_scale_2"))
                        .ok_or_else(|| format!("missing tensor {pref}.weight_scale_2"))?;
                    w_offs.push(w_all.len() as u64);
                    sc_offs.push(s_all.len() as u64);
                    scale2s.push(s2.as_f32_slice()[0]);
                    w_all.extend_from_slice(w.data);
                    s_all.extend_from_slice(s.data);
                    if make_swiz && s.shape.len() == 2 {
                        if s.shape[0] % 128 != 0 || s.shape[1] % 4 != 0 {
                            all_aligned = false;
                        }
                        let sw = swizzle_nvfp4_scales_host(s.data, s.shape[0], s.shape[1]);
                        sw_all.extend_from_slice(&sw);
                    } else {
                        all_aligned = false;
                    }
                }
                let w_off = push_aligned(buf, &w_all);
                let (sc_off, swiz_off, is_swiz) = if make_swiz && !sw_all.is_empty() {
                    if unified_swiz && all_aligned && sw_all.len() == s_all.len() {
                        let off = push_aligned(buf, &sw_all);
                        (off, Some(off), true)
                    } else {
                        let s_off = push_aligned(buf, &s_all);
                        let sw_off = push_aligned(buf, &sw_all);
                        (s_off, Some(sw_off), false)
                    }
                } else {
                    (push_aligned(buf, &s_all), None, false)
                };
                Ok(PackedGroupMeta {
                    w_off,
                    sc_off,
                    swiz_off,
                    is_swiz,
                    w_offs,
                    sc_offs,
                    scale2s,
                })
            };

        let pack_single = |buf: &mut Vec<u8>,
                           prefix: &str|
         -> Result<(u64, u64, Option<u64>, bool, f32), String> {
            let w = st
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| format!("missing tensor {prefix}.weight"))?;
            let s = st
                .get(&format!("{prefix}.weight_scale"))
                .ok_or_else(|| format!("missing tensor {prefix}.weight_scale"))?;
            let s2 = st
                .get(&format!("{prefix}.weight_scale_2"))
                .ok_or_else(|| format!("missing tensor {prefix}.weight_scale_2"))?;
            let scale2 = s2.as_f32_slice()[0];
            let w_off = push_aligned(buf, w.data);
            let (sc_off, swiz_off, is_swiz) = if make_swiz && s.shape.len() == 2 {
                let swiz = swizzle_nvfp4_scales_host(s.data, s.shape[0], s.shape[1]);
                if unified_swiz && s.shape[0] % 128 == 0 && s.shape[1] % 4 == 0 {
                    let off = push_aligned(buf, &swiz);
                    (off, Some(off), true)
                } else {
                    let s_off = push_aligned(buf, s.data);
                    let sw_off = push_aligned(buf, &swiz);
                    (s_off, Some(sw_off), false)
                }
            } else {
                (push_aligned(buf, s.data), None, false)
            };
            Ok((w_off, sc_off, swiz_off, is_swiz, scale2))
        };

        let qkvg_prefs = [
            format!("{p}.self_attn.q_proj"),
            format!("{p}.self_attn.k_proj"),
            format!("{p}.self_attn.v_proj"),
            format!("{p}.self_attn.gate_proj"),
        ];
        let gu_prefs = [format!("{p}.mlp.gate_proj"), format!("{p}.mlp.up_proj")];
        let qkvg_m = pack_group(&mut blob_vec, &qkvg_prefs)?;
        let (o_w_off, o_sc_off, o_swiz_off, o_is_swiz, o_s2) =
            pack_single(&mut blob_vec, &format!("{p}.self_attn.o_proj"))?;
        let gu_m = pack_group(&mut blob_vec, &gu_prefs)?;
        let (down_w_off, down_sc_off, down_swiz_off, down_is_swiz, down_s2) =
            pack_single(&mut blob_vec, &format!("{p}.mlp.down_proj"))?;

        let blob = PinnedHostBuf::from_bytes(ctx, &blob_vec)?;
        Ok(Self {
            input_ln,
            post_attn_ln,
            pre_ff_ln,
            post_ff_ln,
            blob,
            qkvg_w_off: qkvg_m.w_off,
            qkvg_sc_off: qkvg_m.sc_off,
            qkvg_swiz_off: qkvg_m.swiz_off,
            qkvg_is_swiz: qkvg_m.is_swiz,
            qkvg_w_offs: [
                qkvg_m.w_offs[0],
                qkvg_m.w_offs[1],
                qkvg_m.w_offs[2],
                qkvg_m.w_offs[3],
            ],
            qkvg_sc_offs: [
                qkvg_m.sc_offs[0],
                qkvg_m.sc_offs[1],
                qkvg_m.sc_offs[2],
                qkvg_m.sc_offs[3],
            ],
            qkvg_s2: [
                qkvg_m.scale2s[0],
                qkvg_m.scale2s[1],
                qkvg_m.scale2s[2],
                qkvg_m.scale2s[3],
            ],
            o_w_off,
            o_sc_off,
            o_swiz_off,
            o_is_swiz,
            o_s2,
            gu_w_off: gu_m.w_off,
            gu_sc_off: gu_m.sc_off,
            gu_swiz_off: gu_m.swiz_off,
            gu_is_swiz: gu_m.is_swiz,
            gu_w_offs: [gu_m.w_offs[0], gu_m.w_offs[1]],
            gu_sc_offs: [gu_m.sc_offs[0], gu_m.sc_offs[1]],
            gu_s2: [gu_m.scale2s[0], gu_m.scale2s[1]],
            down_w_off,
            down_sc_off,
            down_swiz_off,
            down_is_swiz,
            down_s2,
        })
    }

    #[inline]
    fn vram_bytes(&self) -> usize {
        self.input_ln.byte_len
            + self.post_attn_ln.byte_len
            + self.pre_ff_ln.byte_len
            + self.post_ff_ln.byte_len
    }

    #[inline]
    fn view_in_stage(&self, base: CUdeviceptr) -> MgLayerView {
        MgLayerView {
            input_ln: self.input_ln.ptr,
            post_attn_ln: self.post_attn_ln.ptr,
            pre_ff_ln: self.pre_ff_ln.ptr,
            post_ff_ln: self.post_ff_ln.ptr,
            qkvg_w: base + self.qkvg_w_off,
            qkvg_sc: base + self.qkvg_sc_off,
            qkvg_swiz: self.qkvg_swiz_off.map(|o| base + o),
            qkvg_is_swiz: i32::from(self.qkvg_is_swiz),
            qkvg_w_offs: self.qkvg_w_offs,
            qkvg_sc_offs: self.qkvg_sc_offs,
            qkvg_s2: self.qkvg_s2,
            o_proj: Nvfp4WeightView {
                weight_ptr: base + self.o_w_off,
                scale_ptr: base + self.o_sc_off,
                swiz_ptr: self.o_swiz_off.map(|o| base + o),
                is_swizzled: self.o_is_swiz,
                scale2: self.o_s2,
            },
            mlp_gu_w: base + self.gu_w_off,
            mlp_gu_sc: base + self.gu_sc_off,
            mlp_gu_swiz: self.gu_swiz_off.map(|o| base + o),
            mlp_gu_is_swiz: i32::from(self.gu_is_swiz),
            mlp_gu_w_offs: self.gu_w_offs,
            mlp_gu_sc_offs: self.gu_sc_offs,
            mlp_gu_s2: self.gu_s2,
            mlp_down: Nvfp4WeightView {
                weight_ptr: base + self.down_w_off,
                scale_ptr: base + self.down_sc_off,
                swiz_ptr: self.down_swiz_off.map(|o| base + o),
                is_swizzled: self.down_is_swiz,
                scale2: self.down_s2,
            },
        }
    }
}

enum MgLayerWeightLoc {
    Resident(Box<MgLayerWeightsGpu>),
    Offloaded(Box<MgOffloadedLayerHost>),
}

impl MgLayerWeightLoc {
    #[inline]
    fn input_ln_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Resident(r) => r.input_ln.ptr,
            Self::Offloaded(o) => o.input_ln.ptr,
        }
    }
    #[inline]
    fn has_qkvg_swiz(&self) -> bool {
        match self {
            Self::Resident(r) => r.qkvg.swiz_ptr().is_some(),
            Self::Offloaded(o) => o.qkvg_swiz_off.is_some(),
        }
    }
}

/// Active reclaimed-GPU `basin_stage` overlay for decode (`#1298`): owns the reclaimed single
/// `DeviceBuf`, relocates `1` or `2` ping-pong transfer slots into it, and pins up to `k <= 3`
/// trailing offloaded layers (`{51}`, `{50,51}`, or `{49,50,51}`) with `0 B` extra weight alloc.
struct MgBasinStageReuse {
    ctx: Arc<CudaContextHandle>,
    _pool: DeviceBuf,
    pinned_k: usize,
    active_stage_ptrs: [CUdeviceptr; MG_OFFLOAD_STAGING_SLOTS_SSOT],
    pinned_layer_ptrs: [CUdeviceptr; MG_BASIN_STAGE_REUSE_MAX_PINNED_SSOT],
    ev_pin49_ready: CUevent,
}

impl Drop for MgBasinStageReuse {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current();
        let _ = self.ctx.sync_compute();
        let _ = self.ctx.sync_h2d();
        if !self.ev_pin49_ready.is_null() {
            unsafe {
                let _ = (self.ctx.api.cuEventDestroy_v2)(self.ev_pin49_ready);
            }
            self.ev_pin49_ready = core::ptr::null_mut();
        }
    }
}

/// Async double-buffered H2D layer staging pool (`#1293`, `2` GPU slots + `CUevent` handoff),
/// extended with `#1298` zero-allocation reclaimed `basin_stage` trailing-layer pinning.
struct MgOffloadStager {
    ctx: Arc<CudaContextHandle>,
    stage: [DeviceBuf; MG_OFFLOAD_STAGING_SLOTS_SSOT],
    slot_stride: usize,
    ev_h2d_done: [CUevent; MG_OFFLOAD_STAGING_SLOTS_SSOT],
    ev_comp_done: [CUevent; MG_OFFLOAD_STAGING_SLOTS_SSOT],
    basin_reuse: Option<MgBasinStageReuse>,
}

impl MgOffloadStager {
    fn new(ctx: &Arc<CudaContextHandle>, blob_bytes: usize) -> Result<Self, String> {
        let align = MG_BASIN_STAGE_SLICE_ALIGN_SSOT;
        let slot_stride = blob_bytes.div_ceil(align) * align;
        let stage = [
            DeviceBuf::alloc_zeroed(ctx, blob_bytes)?,
            DeviceBuf::alloc_zeroed(ctx, blob_bytes)?,
        ];
        let mut ev_h2d_done: [CUevent; MG_OFFLOAD_STAGING_SLOTS_SSOT] =
            [core::ptr::null_mut(); MG_OFFLOAD_STAGING_SLOTS_SSOT];
        let mut ev_comp_done: [CUevent; MG_OFFLOAD_STAGING_SLOTS_SSOT] =
            [core::ptr::null_mut(); MG_OFFLOAD_STAGING_SLOTS_SSOT];
        for i in 0..MG_OFFLOAD_STAGING_SLOTS_SSOT {
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev_h2d_done[i], CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(mg_offload_h2d)",
                )?;
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev_comp_done[i], CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(mg_offload_comp)",
                )?;
            }
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            stage,
            slot_stride,
            ev_h2d_done,
            ev_comp_done,
            basin_reuse: None,
        })
    }

    #[inline]
    fn slot_stride_bytes(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    fn vram_bytes(&self) -> usize {
        self.stage.iter().map(|b| b.byte_len).sum()
    }

    #[inline]
    fn pinned_k(&self) -> usize {
        self.basin_reuse.as_ref().map_or(0, |r| r.pinned_k)
    }

    #[inline]
    fn active_stage_ptr(&self, slot: usize) -> CUdeviceptr {
        self.basin_reuse
            .as_ref()
            .map_or(self.stage[slot].ptr, |r| r.active_stage_ptrs[slot])
    }

    /// Prepares a pending `#1298` reclaimed-stage placement from `pool` after final prefill sync
    /// and full BasinKV D2H. For `k == 3`, kicks off ONE async H2D of layer `49` into `pool[2]`
    /// so it overlaps completely with CPU BasinKV compaction. Does NOT publish until compaction
    /// succeeds (`publish_basin_reuse`).
    fn prepare_basin_reuse(
        &self,
        pool: DeviceBuf,
        resident: usize,
        layers: &[MgLayerWeightLoc],
    ) -> Result<Option<MgBasinStageReuse>, String> {
        let k = mg_basin_stage_reuse_k_1298_ir(
            true,
            pool.byte_len as u64,
            self.slot_stride as u64,
            resident as u64,
            MG_LAYERS as u64,
        ) as usize;
        if k == 0 {
            return Ok(None);
        }
        // Guarantee the final prefill chunk's H2D & compute have completely settled so
        // `stage[slot_50]` and `stage[slot_51]` hold exact layers 50 and 51.
        self.ctx.sync_compute()?;
        self.ctx.sync_h2d()?;

        let slot_50 = mg_offload_stage_slot_1293_ir(50, resident as u64) as usize;
        let slot_51 = mg_offload_stage_slot_1293_ir(51, resident as u64) as usize;
        let p0 = pool.ptr + mg_basin_stage_pool_slot_offset_1298_ir(0, self.slot_stride as u64);
        let p1 = pool.ptr + mg_basin_stage_pool_slot_offset_1298_ir(1, self.slot_stride as u64);
        let p2 = pool.ptr + mg_basin_stage_pool_slot_offset_1298_ir(2, self.slot_stride as u64);

        let mut active_stage_ptrs = [self.stage[0].ptr, self.stage[1].ptr];
        let mut pinned_layer_ptrs = [0u64; MG_BASIN_STAGE_REUSE_MAX_PINNED_SSOT];
        let mut ev_pin49_ready: CUevent = core::ptr::null_mut();

        match k {
            1 => {
                active_stage_ptrs[slot_51] = p0;
                pinned_layer_ptrs[0] = self.stage[slot_51].ptr;
            }
            2 => {
                active_stage_ptrs = [p0, p1];
                pinned_layer_ptrs[0] = self.stage[slot_50].ptr;
                pinned_layer_ptrs[1] = self.stage[slot_51].ptr;
            }
            3 => {
                active_stage_ptrs = [p0, p1];
                pinned_layer_ptrs[0] = p2;
                pinned_layer_ptrs[1] = self.stage[slot_50].ptr;
                pinned_layer_ptrs[2] = self.stage[slot_51].ptr;
                let off49 = match layers.get(49) {
                    Some(MgLayerWeightLoc::Offloaded(o)) => o,
                    _ => return Err("mg_basin_stage_reuse: layer 49 is not offloaded".to_string()),
                };
                if off49.blob.byte_len > self.slot_stride {
                    return Err(format!(
                        "mg_basin_stage_reuse: layer 49 blob {} > slot_stride {}",
                        off49.blob.byte_len, self.slot_stride
                    ));
                }
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventCreate)(&mut ev_pin49_ready, CU_EVENT_DISABLE_TIMING),
                        "cuEventCreate(mg_pin49_ready)",
                    )?;
                    let copy_res = check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            p2,
                            off49.blob.host_ptr.cast(),
                            off49.blob.byte_len,
                            self.ctx.h2d_stream,
                        ),
                        "cuMemcpyHtoDAsync(mg_pin49)",
                    )
                    .and_then(|()| {
                        check_cu(
                            (self.ctx.api.cuEventRecord)(ev_pin49_ready, self.ctx.h2d_stream),
                            "cuEventRecord(mg_pin49_ready)",
                        )
                    });
                    if let Err(e) = copy_res {
                        let _ = self.ctx.sync_h2d();
                        let _ = (self.ctx.api.cuEventDestroy_v2)(ev_pin49_ready);
                        return Err(e);
                    }
                }
            }
            _ => unreachable!("Lean SSOT bounds k <= 3"),
        }

        Ok(Some(MgBasinStageReuse {
            ctx: Arc::clone(&self.ctx),
            _pool: pool,
            pinned_k: k,
            active_stage_ptrs,
            pinned_layer_ptrs,
            ev_pin49_ready,
        }))
    }

    fn publish_basin_reuse(&mut self, reuse: MgBasinStageReuse) {
        self.deactivate_basin_reuse();
        self.basin_reuse = Some(reuse);
    }

    fn deactivate_basin_reuse(&mut self) {
        if self.basin_reuse.is_some() {
            let _ = self.ctx.bind_current();
            let _ = self.ctx.sync_compute();
            let _ = self.ctx.sync_h2d();
            self.basin_reuse = None;
        }
    }

    #[inline]
    fn pinned_layer_ptr(
        &self,
        layer_idx: usize,
        compute_stream: CUstream,
    ) -> Result<CUdeviceptr, String> {
        let r = self
            .basin_reuse
            .as_ref()
            .ok_or("pinned_layer_ptr called without active basin_reuse")?;
        let stream_end =
            mg_basin_stage_stream_end_1298_ir(MG_LAYERS as u64, r.pinned_k as u64) as usize;
        if layer_idx < stream_end || layer_idx >= MG_LAYERS {
            return Err(format!(
                "pinned_layer_ptr out of bounds: layer={layer_idx}, stream_end={stream_end}"
            ));
        }
        let idx = layer_idx - stream_end;
        if r.pinned_k == MG_BASIN_STAGE_REUSE_MAX_PINNED_SSOT
            && idx == 0
            && !r.ev_pin49_ready.is_null()
        {
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(compute_stream, r.ev_pin49_ready, 0),
                    "cuStreamWaitEvent(mg_comp_wait_pin49)",
                )?;
            }
        }
        Ok(r.pinned_layer_ptrs[idx])
    }

    #[inline]
    fn prefetch(&self, offloaded: &MgOffloadedLayerHost, slot: usize) -> Result<(), String> {
        let dst_ptr = self.active_stage_ptr(slot);
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(self.ctx.h2d_stream, self.ev_comp_done[slot], 0),
                "cuStreamWaitEvent(mg_h2d_wait_comp)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    dst_ptr,
                    offloaded.blob.host_ptr.cast(),
                    offloaded.blob.byte_len,
                    self.ctx.h2d_stream,
                ),
                "cuMemcpyHtoDAsync(mg_offload_layer)",
            )?;
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_h2d_done[slot], self.ctx.h2d_stream),
                "cuEventRecord(mg_h2d_done)",
            )?;
        }
        Ok(())
    }

    #[inline]
    fn wait_ready(&self, compute_stream: CUstream, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuStreamWaitEvent)(compute_stream, self.ev_h2d_done[slot], 0),
                "cuStreamWaitEvent(mg_comp_wait_h2d)",
            )
        }
    }

    #[inline]
    fn mark_done(&self, compute_stream: CUstream, slot: usize) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.ev_comp_done[slot], compute_stream),
                "cuEventRecord(mg_comp_done)",
            )
        }
    }
}

impl Drop for MgOffloadStager {
    fn drop(&mut self) {
        let _ = self.ctx.bind_current();
        let _ = self.ctx.sync_compute();
        let _ = self.ctx.sync_h2d();
        for ev in self.ev_h2d_done.iter().chain(self.ev_comp_done.iter()) {
            if !ev.is_null() {
                unsafe {
                    let _ = (self.ctx.api.cuEventDestroy_v2)(*ev);
                }
            }
        }
    }
}

pub(crate) struct MgKernelFns {
    _module: CUmodule,
    embed_norm: CUfunction,
    pub(crate) rmsnorm: CUfunction,
    post_norm_res_add: CUfunction,
    post_norm_res_add_prenorm_f16: CUfunction,
    nvfp4_gemv: CUfunction,
    nvfp4_gemv_r4_swiz: CUfunction,
    nvfp4_qkvg_gemv: CUfunction,
    nvfp4_gemm_b8: CUfunction,
    nvfp4_swiglu: CUfunction,
    nvfp4_swiglu_b8: CUfunction,
    quant_f16_nvfp4_2term: CUfunction,
    rmsnorm_quant_2term: CUfunction,
    pub(crate) nvfp4_w4a4_gemm_b16: CUfunction,
    pub(crate) nvfp4_w4a4_gemm_b16_splitk: CUfunction,
    pub(crate) nvfp4_w4a4_qkvg_b16: CUfunction,
    nvfp4_w4a4_df2_qkv_b16: CUfunction,
    nvfp4_df2_kv5l_gemv: CUfunction,
    nvfp4_w4a4_df2_kv5l_b16: CUfunction,
    pub(crate) nvfp4_w4a4_swiglu_b16: CUfunction,
    nvfp4_w4a4_gemm_b64: CUfunction,
    nvfp4_w4a4_qkvg_b64: CUfunction,
    nvfp4_w4a4_qkvg_m32_b64: CUfunction,
    nvfp4_w4a4_swiglu_b64: CUfunction,
    nvfp4_w4a4_gemm_b128: CUfunction,
    nvfp4_w4a4_qkvg_b128: CUfunction,
    nvfp4_w4a4_swiglu_b128: CUfunction,
    swizzle_nvfp4_scales: CUfunction,
    scale_rows_f32: CUfunction,
    #[allow(dead_code)]
    swiglu_scale_f32_to_f16: CUfunction,
    swiglu_quant_swizzle_nvfp4: CUfunction,
    quant_f16_to_nvfp4_swizzle: CUfunction,
    bf16_swiglu_to_f16: CUfunction,
    post_norm_res_add_prenorm_quant: CUfunction,
    qk_norm_rope_kv: CUfunction,
    qk_norm_rope_kv_batched: CUfunction,
    gqa_attn_gate: CUfunction,
    gqa_attn_gate_gqa16: CUfunction,
    gqa_attn_gate_batched: CUfunction,
    gqa16_batched_splitkv_part_tc: CUfunction,
    gqa_flash_attn_tc: CUfunction,
    gqa16_flash_attn_prefill_tc: CUfunction,
    gqa16_splitkv_part_tc: CUfunction,
    gqa16_splitkv_merge: CUfunction,
    lm_head_softcap: CUfunction,
    lm_head_softcap_batch: CUfunction,
    argmax_step: CUfunction,
    argmax_batch: CUfunction,
    scale_argmax_part: CUfunction,
    scale_argmax_reduce: CUfunction,
}

impl MgKernelFns {
    pub(crate) fn compile(ctx: &Arc<CudaContextHandle>, cuda_src: &str) -> Result<Self, String> {
        let img = compile_cuda_to_ptx_nvrtc(cuda_src, "compute_120")?;
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, img.as_ptr().cast()),
                "cuModuleLoadData(muse_glimmer_sm120)",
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
            embed_norm: get_fn("mg_embed_norm_nvfp4")?,
            rmsnorm: get_fn("mg_rmsnorm_f32")?,
            post_norm_res_add: get_fn("mg_post_norm_res_add_f32")?,
            post_norm_res_add_prenorm_f16: get_fn("mg_post_norm_res_add_prenorm_f16")?,
            nvfp4_gemv: get_fn("mg_nvfp4_gemv_f32")?,
            nvfp4_gemv_r4_swiz: get_fn("mg_nvfp4_gemv_r4_swiz_f32")?,
            nvfp4_qkvg_gemv: get_fn("mg_nvfp4_qkvg_gemv_f32")?,
            nvfp4_gemm_b8: get_fn("mg_nvfp4_gemm_b8_f32")?,
            nvfp4_swiglu: get_fn("mg_nvfp4_swiglu_gemv_f32")?,
            nvfp4_swiglu_b8: get_fn("mg_nvfp4_swiglu_b8_f32")?,
            quant_f16_nvfp4_2term: get_fn("mg_quant_f16_to_nvfp4_2term")?,
            rmsnorm_quant_2term: get_fn("mg_rmsnorm_quant_2term")?,
            nvfp4_w4a4_gemm_b16: get_fn("mg_nvfp4_w4a4_gemm_b16")?,
            nvfp4_w4a4_gemm_b16_splitk: get_fn("mg_nvfp4_w4a4_gemm_b16_splitk")?,
            nvfp4_w4a4_qkvg_b16: get_fn("mg_nvfp4_w4a4_qkvg_b16")?,
            nvfp4_w4a4_df2_qkv_b16: get_fn("mg_nvfp4_w4a4_df2_qkv_b16_f32")?,
            nvfp4_df2_kv5l_gemv: get_fn("mg_nvfp4_df2_kv5l_gemv_f32")?,
            nvfp4_w4a4_df2_kv5l_b16: get_fn("mg_nvfp4_w4a4_df2_kv5l_b16_f32")?,
            nvfp4_w4a4_swiglu_b16: get_fn("mg_nvfp4_w4a4_swiglu_b16")?,
            nvfp4_w4a4_gemm_b64: get_fn("mg_nvfp4_w4a4_gemm_b64")?,
            nvfp4_w4a4_qkvg_b64: get_fn("mg_nvfp4_w4a4_qkvg_b64")?,
            nvfp4_w4a4_qkvg_m32_b64: get_fn("mg_nvfp4_w4a4_qkvg_m32_b64")?,
            nvfp4_w4a4_swiglu_b64: get_fn("mg_nvfp4_w4a4_swiglu_b64")?,
            nvfp4_w4a4_gemm_b128: get_fn("mg_nvfp4_w4a4_gemm_b128")?,
            nvfp4_w4a4_qkvg_b128: get_fn("mg_nvfp4_w4a4_qkvg_b128")?,
            nvfp4_w4a4_swiglu_b128: get_fn("mg_nvfp4_w4a4_swiglu_b128")?,
            swizzle_nvfp4_scales: get_fn("mg_swizzle_nvfp4_scales")?,
            scale_rows_f32: get_fn("mg_scale_rows_f32")?,
            swiglu_scale_f32_to_f16: get_fn("mg_swiglu_scale_f32_to_f16")?,
            swiglu_quant_swizzle_nvfp4: get_fn("mg_swiglu_quant_swizzle_nvfp4")?,
            quant_f16_to_nvfp4_swizzle: get_fn("mg_quant_f16_to_nvfp4_swizzle")?,
            bf16_swiglu_to_f16: get_fn("mg_bf16_swiglu_to_f16")?,
            post_norm_res_add_prenorm_quant: get_fn("mg_post_norm_res_add_prenorm_quant")?,
            qk_norm_rope_kv: get_fn("mg_qk_norm_rope_kv_write")?,
            qk_norm_rope_kv_batched: get_fn("mg_qk_norm_rope_kv_write_batched")?,
            gqa_attn_gate: get_fn("mg_gqa_attn_gate_f32")?,
            gqa_attn_gate_gqa16: get_fn("mg_gqa_attn_gate_gqa16")?,
            gqa_attn_gate_batched: get_fn("mg_gqa_attn_gate_batched")?,
            gqa16_batched_splitkv_part_tc: get_fn("mg_gqa16_batched_splitkv_part_tc")?,
            gqa_flash_attn_tc: get_fn("mg_gqa_flash_attn_tc")?,
            gqa16_flash_attn_prefill_tc: get_fn("mg_gqa16_flash_attn_prefill_tc")?,
            gqa16_splitkv_part_tc: get_fn("mg_gqa16_splitkv_part_tc")?,
            gqa16_splitkv_merge: get_fn("mg_gqa16_splitkv_merge")?,
            lm_head_softcap: get_fn("mg_nvfp4_lm_head_softcap_f32")?,
            lm_head_softcap_batch: get_fn("mg_nvfp4_lm_head_softcap_batch_f32")?,
            argmax_step: get_fn("mg_argmax_step_f32")?,
            argmax_batch: get_fn("mg_argmax_batch_f32")?,
            scale_argmax_part: get_fn("mg_scale_argmax_part_f32")?,
            scale_argmax_reduce: get_fn("mg_scale_argmax_reduce_f32")?,
        })
    }
}

pub struct SwaGqaDenseNvfp4Engine {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) fns: MgKernelFns,
    embed_tokens: Nvfp4WeightGpu,
    pub(crate) final_norm: DeviceBuf,
    pub(crate) lm_head: Nvfp4WeightGpu,
    layers: Vec<MgLayerWeightLoc>,
    pub(crate) alt_linear: Option<Box<alt_linear_1726::MgAltLinearBackend>>,
    resident_layers: usize,
    use_host_mapped: bool,
    offload_stager: Option<MgOffloadStager>,
    // KV caches (BF16)
    full_k: Vec<DeviceBuf>, // 13 x [max_ctx, 2, 128]
    full_v: Vec<DeviceBuf>,
    swa_k: Vec<DeviceBuf>, // 39 x [2112, 2, 128]
    swa_v: Vec<DeviceBuf>,
    // Scratch buffers (sized for MG_MAX_CHUNK rows)
    pub(crate) h_buf: DeviceBuf,      // [chunk_cap, 6656] F32
    pub(crate) norm_buf: DeviceBuf,   // [64, 6656] FP16 (only used for B<=64 final norm / B<4)
    qkvg_buf: DeviceBuf, // [chunk_cap, 8704] F32 (fused [Q,K,V,G] for cuBLASLt; 4 slabs for b16/b1)
    attn_buf: DeviceBuf, // [chunk_cap, 4096] FP16
    branch_buf: DeviceBuf, // [chunk_cap, 6656] F32
    mlp_mid: DeviceBuf,  // [64 or chunk_cap, 19968] FP16 (only B<32 when cuBLASLt active!)
    pub(crate) logits_buf: DeviceBuf, // [202048] F32
    tok_ids_buf: DeviceBuf, // [MG_MAX_CHUNK] I32
    step_meta: DeviceBuf, // [2] I32: [0]=tok_id, [1]=pos
    // 2-Term NVFP4 activation scratch for native sm_120a mxf4nvf4.m16n8k64 (max K = 5 * 6656 = 33280)
    x0_u8: DeviceBuf,
    x0_sc: DeviceBuf,
    pub(crate) x0_gs: DeviceBuf,
    x1_u8: DeviceBuf,
    x1_sc: DeviceBuf,
    x1_gs: DeviceBuf,
    // 8-Split-KV scratch for B=16 long-context (16K/64K) FlashAttention-2
    pub(crate) splitkv_o: DeviceBuf,
    pub(crate) splitkv_m: DeviceBuf,
    splitkv_l: DeviceBuf,
    // cuBLASLt NVFP4 Prefill backend + scratch
    cublaslt: Option<CublasLtNvfp4>,
    lt_ws: Option<DeviceBuf>,
    x0_sc_swiz: DeviceBuf,
    pub(crate) mlp_gu_bf16: DeviceBuf, // [chunk_cap, 2 * 19968] BF16 (fused Gate+Up output!)
    // Multi-slot continuous batching state (`C = 1..16`)
    max_slots: usize,
    pub(crate) slot_pos: Vec<usize>,
    slot_full_pos: Vec<usize>,
    batch_slots_buf: DeviceBuf,
    batch_pos_buf: DeviceBuf,
    batch_full_pos_buf: DeviceBuf,
    batch_out_ids_buf: DeviceBuf,
    pub(crate) batch_logits_buf: Option<DeviceBuf>,
    // Opt-in BasinKV (`LEANSONIC_MG_BASIN_KV=1`, default OFF) for 13 Global NoPE layers (#1241)
    basin_cfg: Option<crate::basin_kv::BasinKvConfig>,
    gpu_full_cap: usize,
    full_pos: usize,
    full_step_meta: DeviceBuf,
    basin_stage_k: Option<Vec<GpuOrMappedBuf>>,
    basin_stage_v: Option<Vec<GpuOrMappedBuf>>,
    basin_stage_pool: Option<MgBasinStagePool>,
    basin_stage_reuse: bool,
    last_basin_stage_was_gpu: bool,
    basin_q_last_buf: Option<DeviceBuf>,
    basin_slots: Vec<Vec<crate::basin_kv::BasinKvHostSlot>>,
    pub(crate) chunk_cap: usize,
    swa_ring_cap: usize,
    pub(crate) sm_count: usize,
    pub(crate) splitkv_splits: usize,
    max_ctx: usize,
    pub(crate) pos: usize,
    written_high_water: usize,
    use_graph: bool,
    decode_graph: Option<CapturedGraphExec>,
    verify_graphs: [Option<CapturedGraphExec>; MG_WIDE_VERIFY_BUCKETS_1311_SSOT],
    /// `#1328`: LM Head tile width captured into each solo verify graph bucket (auto re-captures on change).
    verify_graph_lm_tiles: [usize; MG_WIDE_VERIFY_BUCKETS_1311_SSOT],
    /// `#1328`: enables aliasing dead post-layer-51 `mlp_gu_bf16` for wide solo LM Head (`32`/`64` rows, `+0 B` VRAM).
    wide_lm_head_reuse: bool,
    /// `#1342`: extends `mg_gqa16_splitkv_part_tc` (`+0 B` VRAM) to `B=1` SWA and wide solo-verify (`B=32..64`).
    solo_splitkv_wide: bool,
    last_verify_lm_head_calls: usize,
    solo_adaptive: SoloAdaptiveVerifyController,
    batch_graphs: Vec<Option<CapturedGraphExec>>,
    batched_df2_splitkv_mode: BatchedDf2SplitKvMode,
    last_batched_df2_splits: (usize, usize),
    /// Issue `#1311`: greedy pattern extrapolation + periodic verbatim suffix copy + wide verify (`B=32..64`) & full-accept DF2 skip.
    pattern_extrap: bool,
    /// Issue `#1662`: toggles post-DFlash-2 hybrid suffix extension (`B=32`) + pre-draft `copy_consensus` (for isolated same-binary ABBA).
    hybrid_suffix_1662: bool,
    /// Issue `#1675`: host-only (`~16 KiB <= 64 KiB`, `+0 B` VRAM) `0..=999` 1-token roundtrip lookup.
    decimal_table_1675: Option<Arc<DecimalTokenTable1675>>,
    /// Issue `#1675`: toggles 4-period (`p ∈ 32..=128`) decimal-difference `31`-token extrapolation (`B=32` verify).
    decimal_series_1675: bool,
    /// Issue `#1675`: exact count of committed output tokens in the active decode turn (excludes prompt & prior turns).
    turn_committed_count_1675: usize,
    last_decimal_series_skip_cycles_1675: usize,
    recent_tokens: Vec<u32>,
    last_pattern_skip_cycles: usize,
    last_hybrid_ext_cycles: usize,
    pub(crate) df2: Option<MuseGlimmerDflash2Gpu>,
}

/// Issue `#1425`: Host-RAM parked snapshot of `Muse-Glimmer-1.5` slot-0 BF16 KV state
/// (13 Global layers + 39 SWA rings + optional 5-layer DFlash-2 ring), optionally compressed
/// `100% 0-ULP` with `ExpPack`.
#[derive(Clone)]
pub struct MuseGlimmerParkedState {
    pub pos: usize,
    pub full_pos: usize,
    pub written_high_water: usize,
    pub swa_rows: usize,
    pub df2_ctx_len: Option<usize>,
    pub df2_active_rows: usize,
    /// Issue `#1582` (`TensorFold#12252`): `true` iff captured strictly at a pure-prefill
    /// boundary with zero post-decode KV/SWA contamination.
    pub pure_prefill: bool,
    pub compressed: bool,
    pub raw_kv_bytes: usize,
    pub stored_bytes: usize,
    pub kv_payload: Vec<u8>,
}

impl crate::prefix_park::ParkedSnapshot for MuseGlimmerParkedState {
    #[inline]
    fn stored_bytes(&self) -> usize {
        self.stored_bytes
    }

    #[inline]
    fn snap_pos(&self) -> usize {
        self.pos
    }

    #[inline]
    fn is_pure_prefill(&self) -> bool {
        self.pure_prefill
    }
}

/// Split-KV partition count selection policy for batched `DFlash-2` verification (`#1272`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchedDf2SplitKvMode {
    /// Arm A (`main` baseline): fixed SM/capacity upper bound `S`.
    FullBase,
    /// Arm B (simple cap): `min(S, max_{(i,o)} T)` (still leaves empty splits when `T > S`).
    SimpleCap,
    /// Arm D (proposed `#1272`): exact trailing empty-split pruning `S' = max_{(i,o)} U`,
    /// preserving `tiles_per = P` and merge reduction order identically (`0-ULP`) across all slots.
    PrunedExact,
    /// Arm D4 (4-aligned `#1272`): rounds `max_{(i,o)} U` up to the next multiple of 4 clamped to `S`
    /// (`U <= S'' <= S`), avoiding `mg_gqa16_splitkv_merge`'s 4x-unroll serial remainder penalty while
    /// preserving `tiles_per = P` and `0-ULP` reduction order identically.
    PrunedAlign4,
}

/// Computes `(splits_full, splits_swa)` ONCE before the 52-layer batched `DFlash-2` forward pass (`#1272`).
///
/// Uses Lean 4 SSOT `LowRustIR` (`MuseGlimmerSsotV370.lean`) with zero D2H transfers, zero sync,
/// and zero extra GPU buffers. Falls back to the exact base upper bound `(base_full, base_swa)`
/// whenever `C < 2`, `BasinKV` is enabled, `verify_k ∉ {4, 8, 16}`, or any slot position is `< 0`.
pub fn plan_batched_df2_splitkv_splits(
    sm_count: usize,
    verify_k: usize,
    has_basin: bool,
    slot_positions: &[i32],
    mode: BatchedDf2SplitKvMode,
) -> (usize, usize) {
    let n_slots = slot_positions.len();
    let y_blocks = mg_df2_verify_y_blocks_v370_ir(n_slots as u64, verify_k as u64);
    let b = (n_slots as u64).saturating_mul(verify_k as u64);
    let base_full = mg_df2_splitkv_base_splits_1272_ir(sm_count as u64, y_blocks, b, true);
    let base_swa = mg_df2_splitkv_base_splits_1272_ir(sm_count as u64, y_blocks, b, false);
    if mode == BatchedDf2SplitKvMode::FullBase
        || !mg_df2_splitkv_prune_eligible_1272_ir(n_slots as u64, verify_k as u64, has_basin)
        || slot_positions.iter().any(|&p| p < 0)
    {
        return (base_full as usize, base_swa as usize);
    }
    let w = (verify_k as u64).min(8);
    let offsets: &[u64] =
        if crate::generated_low_ir::swa_splitkv_has_second_half_1650_ir(verify_k as u64) {
            &[0, 8]
        } else {
            &[0]
        };
    let mut s_full = 1u64;
    let mut s_swa = 1u64;
    for &pos_i32 in slot_positions {
        let pos = pos_i32 as u64;
        for &o in offsets {
            let q = pos.saturating_add(o);
            let t_full = mg_df2_splitkv_block_tiles_1272_ir(q, w, true);
            let t_swa = mg_df2_splitkv_block_tiles_1272_ir(q, w, false);
            match mode {
                BatchedDf2SplitKvMode::FullBase => unreachable!(),
                BatchedDf2SplitKvMode::SimpleCap => {
                    s_full = s_full.max(t_full.min(base_full));
                    s_swa = s_swa.max(t_swa.min(base_swa));
                }
                BatchedDf2SplitKvMode::PrunedExact | BatchedDf2SplitKvMode::PrunedAlign4 => {
                    let u_full = mg_df2_splitkv_used_splits_1272_ir(t_full, base_full);
                    let u_swa = mg_df2_splitkv_used_splits_1272_ir(t_swa, base_swa);
                    s_full = s_full.max(u_full);
                    s_swa = s_swa.max(u_swa);
                }
            }
        }
    }
    if mode == BatchedDf2SplitKvMode::PrunedAlign4 {
        s_full = mg_df2_splitkv_align4_1272_ir(s_full, base_full);
        s_swa = mg_df2_splitkv_align4_1272_ir(s_swa, base_swa);
    }
    (
        crate::generated_low_ir::swa_splitkv_clamp_splits_1650_ir(s_full, base_full) as usize,
        crate::generated_low_ir::swa_splitkv_clamp_splits_1650_ir(s_swa, base_swa) as usize,
    )
}

/// Long-context (`pos >= 8,192`) Solo DFlash-2 expected-throughput adaptive verify-width
/// controller over buckets `{2, 4, 8, 16}` (`#1260`, clean-room `basalt#3519`).
///
/// Uses prefix survival products from the drafter's top-16 softmax probabilities, online ratio
/// calibration `gamma`, and a SKU-adaptive step-time model (excluding first-time CUDA Graph
/// capture latency) to choose `k* ∈ {2, 4, 8, 16}` via Lean 4 SSOT
/// `mg_solo_adaptive_select_bucket_1260_ir`.
#[derive(Debug, Clone)]
pub struct SoloAdaptiveVerifyController {
    gamma_num: f64,
    gamma_den: f64,
    bucket_ms_ema: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT],
    bucket_ms_pos: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT],
    bucket_obs: [u32; MG_SOLO_VERIFY_BUCKETS_SSOT],
    dense_base_ms: f64,
    enabled: bool,
    fixed_bucket: Option<usize>,
    pub skipped_capture_obs: u64,
}

impl SoloAdaptiveVerifyController {
    // Hardware-calibrated relative step costs on Blackwell `mg_gqa16_splitkv_part_tc`:
    // buckets 0..=2 (`k = 2, 4, 8`) run `grid.y = 1` (1x Global KV read), while bucket 3 (`k = 16`)
    // runs `grid.y = 2` (2x Global KV read).
    const DENSE_REL: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT] =
        crate::generated_spec::MG_SOLO_DENSE_REL_1581_SSOT;
    const KV_PER_64K_REL: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT] =
        crate::generated_spec::MG_SOLO_KV_PER_64K_REL_1581_SSOT;

    pub fn new(sm_count: usize) -> Self {
        let enabled = std::env::var("LEANSONIC_MG_SOLO_ADAPTIVE").ok().as_deref() != Some("0");
        let fixed_bucket = std::env::var("LEANSONIC_MG_SOLO_VERIFY_K")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&k| matches!(k, 2 | 4 | 8 | 16))
            .map(|k| mg_solo_verify_bucket_idx_1260_ir(k) as usize);
        let dense_base_ms = if sm_count >= 100 { 18.0 } else { 27.0 };
        Self {
            gamma_num: 1.0,
            gamma_den: 1.0,
            bucket_ms_ema: [0.0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            bucket_ms_pos: [0.0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            bucket_obs: [0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            dense_base_ms,
            enabled,
            fixed_bucket,
            skipped_capture_obs: 0,
        }
    }

    pub fn new_for_test(sm_count: usize, enabled: bool, fixed_k: Option<u64>) -> Self {
        let dense_base_ms = if sm_count >= 100 { 18.0 } else { 27.0 };
        Self {
            gamma_num: 1.0,
            gamma_den: 1.0,
            bucket_ms_ema: [0.0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            bucket_ms_pos: [0.0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            bucket_obs: [0; MG_SOLO_VERIFY_BUCKETS_SSOT],
            dense_base_ms,
            enabled,
            fixed_bucket: fixed_k.map(|k| mg_solo_verify_bucket_idx_1260_ir(k) as usize),
            skipped_capture_obs: 0,
        }
    }

    /// Resets per-prompt acceptance calibration (`gamma`) while preserving hardware timing EMAs.
    pub fn reset_prompt_calibration(&mut self) {
        self.gamma_num = 1.0;
        self.gamma_den = 1.0;
    }

    #[inline]
    pub fn should_read_probs(&self, pos: usize) -> bool {
        self.enabled && self.fixed_bucket.is_none() && pos >= MG_SOLO_ADAPTIVE_MIN_POS_SSOT
    }

    #[inline]
    pub fn gamma(&self) -> f64 {
        if self.gamma_den > 1e-6 {
            (self.gamma_num / self.gamma_den).clamp(0.35, 1.80)
        } else {
            1.0
        }
    }

    #[inline]
    pub fn estimate_step_ms(&self, idx: usize, pos: usize) -> f64 {
        let pos64 = (pos as f64) / 65_536.0;
        let prior = (self.dense_base_ms
            * (Self::DENSE_REL[idx] + Self::KV_PER_64K_REL[idx] * pos64))
            .max(0.5);
        let obs = self.bucket_obs[idx];
        if obs == 0 {
            prior
        } else {
            let dpos64 = ((pos as f64) - self.bucket_ms_pos[idx]) / 65_536.0;
            let shifted = (self.bucket_ms_ema[idx]
                + self.dense_base_ms * Self::KV_PER_64K_REL[idx] * dpos64)
                .clamp(prior * 0.65, prior * 1.50);
            let w = (obs as f64) / (obs as f64 + 2.0);
            ((1.0 - w) * prior + w * shifted).max(0.5)
        }
    }

    /// Selects bucket index `0..=3` (`k ∈ {2, 4, 8, 16}`) maximizing `E[acc(k)] / T_step(pos, k)`.
    pub fn select_bucket(&self, pos: usize, draft_probs: &[f32]) -> usize {
        if let Some(fb) = self.fixed_bucket {
            return fb;
        }
        if !self.enabled || pos < MG_SOLO_ADAPTIVE_MIN_POS_SSOT {
            return mg_solo_adaptive_select_bucket_1260_ir(pos as u64, 0, 0, 0, 0) as usize;
        }
        let gamma = self.gamma();
        let mut prefix_mass = [0.0f64; 16];
        let mut prod = 1.0f64;
        let mut sum = 0.0f64;
        for (i, slot) in prefix_mass.iter_mut().enumerate().skip(1) {
            let p = draft_probs
                .get(i - 1)
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| f64::from(v.clamp(0.01, 0.999)))
                .unwrap_or(0.5);
            prod *= p;
            sum += prod;
            *slot = sum;
        }
        let mut rates = [0u64; MG_SOLO_VERIFY_BUCKETS_SSOT];
        for (b, slot) in rates.iter_mut().enumerate() {
            let k = mg_solo_verify_bucket_width_1260_ir(b as u64) as usize;
            let exp_acc = 1.0 + gamma * prefix_mass[k - 1];
            let step_ms = self.estimate_step_ms(b, pos);
            *slot = ((exp_acc / step_ms) * 1_000_000.0).clamp(1.0, 1.0e12) as u64;
        }
        mg_solo_adaptive_select_bucket_1260_ir(pos as u64, rates[0], rates[1], rates[2], rates[3])
            as usize
    }

    /// Updates online `gamma` calibration and (when `!captured_graph`) bucket step-time EMA.
    pub fn observe(
        &mut self,
        bucket_idx: usize,
        pos: usize,
        draft_probs: &[f32],
        accepted: usize,
        cycle_ms: f64,
        captured_graph: bool,
    ) {
        let k = mg_solo_verify_bucket_width_1260_ir(bucket_idx as u64) as usize;
        let mut prod = 1.0f64;
        let mut pred_mass = 0.0f64;
        for i in 0..(k - 1) {
            let p = draft_probs
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| f64::from(v.clamp(0.01, 0.999)))
                .unwrap_or(0.5);
            prod *= p;
            pred_mass += prod;
        }
        self.gamma_num = 0.85 * self.gamma_num + 0.15 * (accepted as f64);
        self.gamma_den = 0.85 * self.gamma_den + 0.15 * pred_mass;

        if captured_graph {
            self.skipped_capture_obs += 1;
            return;
        }
        if !cycle_ms.is_finite() || !(0.5..=500.0).contains(&cycle_ms) {
            return;
        }
        let pos64 = (pos as f64) / 65_536.0;
        let rel = Self::DENSE_REL[bucket_idx] + Self::KV_PER_64K_REL[bucket_idx] * pos64;
        let implied_base = (cycle_ms / rel).clamp(2.0, 200.0);
        if self.bucket_obs.iter().all(|&c| c == 0) {
            self.dense_base_ms = implied_base;
        } else {
            self.dense_base_ms = 0.80 * self.dense_base_ms + 0.20 * implied_base;
        }
        if self.bucket_obs[bucket_idx] == 0 {
            self.bucket_ms_ema[bucket_idx] = cycle_ms;
        } else {
            self.bucket_ms_ema[bucket_idx] =
                0.75 * self.bucket_ms_ema[bucket_idx] + 0.25 * cycle_ms;
        }
        self.bucket_ms_pos[bucket_idx] = pos as f64;
        self.bucket_obs[bucket_idx] = self.bucket_obs[bucket_idx].saturating_add(1);
    }
}

// SAFETY: `MuseGlimmerGpuEngine` owns its CUDA device allocations and modules exclusively;
// callers serialize access (e.g. via `Mutex`) and bind the CUDA context on the active thread.
unsafe impl Send for SwaGqaDenseNvfp4Engine {}

impl SwaGqaDenseNvfp4Engine {
    pub fn load_from_dir_with_cuda(
        dir: &Path,
        max_ctx: usize,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let planned_slots = std::env::var("LEANSONIC_SEQS")
            .ok()
            .or_else(|| std::env::var("LEANSONIC_MG_CONCURRENCY").ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 16);
        Self::load_from_dir_with_cuda_and_hints(dir, max_ctx, true, planned_slots, cuda_src)
    }

    pub fn load_from_dir_with_cuda_and_hints(
        dir: &Path,
        max_ctx: usize,
        want_dflash2: bool,
        planned_slots: usize,
        cuda_src: &str,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let device_ordinal = std::env::var("LEANSONIC_GPU")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let ctx = CudaContextHandle::init(device_ordinal)?;
        let fns = MgKernelFns::compile(&ctx, cuda_src)?;
        let is_alt_1726 = alt_linear_1726::is_fitq2_mg_dir(dir);
        let st_opt = if is_alt_1726 {
            None
        } else {
            Some(
                ShardedSafeTensors::open_dir(dir)
                    .map_err(|e| format!("ShardedSafeTensors::open_dir: {e}"))?,
            )
        };
        let decimal_table_1675 = {
            let tok_path = dir.join("tokenizer.json");
            if tok_path.exists() {
                crate::qwen_bpe::QwenBpeTokenizer::load_from_file(&tok_path)
                    .ok()
                    .map(|tok| {
                        Arc::new(DecimalTokenTable1675::from_qwen_bpe(
                            &tok,
                            MG_VOCAB,
                            &MG_STOP_TOKENS_SSOT,
                        ))
                    })
            } else {
                None
            }
        };

        let lt_ws_bytes: usize = 32 * 1024 * 1024;
        let cublaslt = CublasLtNvfp4::try_load(lt_ws_bytes);
        let make_swiz = cublaslt.is_some();
        let unified_swiz = make_swiz && mg_unified_swiz_enabled();

        let total_vram = ctx.mem_info().map(|(_, t)| t).unwrap_or(0);
        let force_16gb_recipe = match std::env::var("LEANSONIC_MG_16GB_RECIPE").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => total_vram > 0 && total_vram < MG_16GB_TIER_THRESHOLD_BYTES_SSOT,
        };

        // Opt-in BasinKV (`LEANSONIC_MG_BASIN_KV=1`, auto-ON on 16 GB recipe when `max_ctx > 4096`)
        // for 13 Global NoPE layers (#1241, #1293); computed up front so `#1661` knows exact `gpu_full_cap`.
        let basin_enabled = match std::env::var("LEANSONIC_MG_BASIN_KV").ok().as_deref() {
            Some("1") => true,
            Some("0") => false,
            _ => force_16gb_recipe && max_ctx > 4096,
        };
        let basin_cfg = if basin_enabled {
            let mut cfg = crate::basin_kv::BasinKvConfig::ink2_default(true);
            let w = std::env::var("LEANSONIC_MG_BASIN_W")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2048);
            let w = (w.clamp(1536, max_ctx.max(1536)) / 32) * 32;
            let loc = std::env::var("LEANSONIC_MG_BASIN_LOCAL")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1024);
            let loc = (loc.clamp(256, w.saturating_sub(256)) / 32) * 32;
            cfg.working_set = w;
            cfg.sinks = 128;
            cfg.local_window = loc;
            cfg.block_size = 32;
            cfg.alpha = 0.25;
            cfg.host_budget_bytes = 128usize * 1024 * 1024 * 1024;
            Some(cfg)
        } else {
            None
        };
        let gpu_full_cap = match basin_cfg {
            Some(cfg) => max_ctx.min(cfg.working_set + 512),
            None => max_ctx,
        };

        let (
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            alt_linear,
            resident_layers,
            use_host_mapped,
            offload_stager,
            weight_bytes,
        ) = if is_alt_1726 {
            let use_host_mapped = match std::env::var("LEANSONIC_MG_HOST_MAPPED").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => {
                    force_16gb_recipe
                        || alt_linear_1726::default_fitq2_host_mapped_embed(total_vram)
                }
            };
            let alt_chunk_hint = if let Ok(v) = std::env::var("LEANSONIC_MG_MAX_CHUNK") {
                (v.parse::<usize>().unwrap_or(512).clamp(MG_MAX_CHUNK, 2048) / 64) * 64
            } else if force_16gb_recipe {
                512
            } else {
                2048
            };
            let (alt_be, emb, fn_buf, lm) = alt_linear_1726::MgAltLinearBackend::load(
                &ctx,
                dir,
                alt_chunk_hint,
                use_host_mapped,
                make_swiz,
                unified_swiz,
            )?;
            let wb = emb.vram_bytes()
                + fn_buf.byte_len
                + lm.vram_bytes()
                + alt_be.core_weight_vram_bytes();
            (
                emb,
                fn_buf,
                lm,
                Vec::new(),
                Some(Box::new(alt_be)),
                MG_LAYERS,
                use_host_mapped,
                None,
                wb,
            )
        } else {
            let st = st_opt.as_ref().unwrap();
            let final_norm_tv = st
                .get("model.language_model.norm.weight")
                .ok_or("missing model.language_model.norm.weight")?;
            let final_norm = DeviceBuf::from_host_bytes(&ctx, final_norm_tv.data)?;
            let lm_head = Nvfp4WeightGpu::load_with_swiz_unified(
                &ctx,
                st,
                "lm_head",
                make_swiz,
                unified_swiz,
            )?;
            let free_after_lm_head = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            let layer_bytes_est = if unified_swiz {
                MG_LAYER_UNIFIED_BYTES_SSOT
            } else {
                MG_LAYER_UNIFIED_BYTES_SSOT + 30_408_704
            };
            let reserve_1661 = crate::generated_low_ir::mg_16gb_reserve_bytes_1661_ir(
                u64::from(want_dflash2),
                planned_slots.max(1) as u64,
                gpu_full_cap as u64,
            );
            let resident_layers = if let Ok(v) = std::env::var("LEANSONIC_MG_RESIDENT_LAYERS") {
                v.parse::<usize>().unwrap_or(MG_LAYERS).min(MG_LAYERS)
            } else if force_16gb_recipe {
                mg_16gb_auto_resident_layers_1293_ir(
                    free_after_lm_head as u64,
                    layer_bytes_est as u64,
                    reserve_1661,
                    MG_LAYERS as u64,
                ) as usize
            } else {
                MG_LAYERS
            };
            let use_host_mapped = match std::env::var("LEANSONIC_MG_HOST_MAPPED").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => mg_use_host_mapped_16gb_1293_ir(
                    total_vram as u64,
                    force_16gb_recipe,
                    resident_layers as u64,
                ),
            };
            let embed_tokens = if use_host_mapped {
                Nvfp4WeightGpu::load_mapped(&ctx, st, "model.language_model.embed_tokens")?
            } else {
                Nvfp4WeightGpu::load(&ctx, st, "model.language_model.embed_tokens")?
            };

            let mut layers = Vec::with_capacity(MG_LAYERS);
            let mut weight_bytes =
                embed_tokens.vram_bytes() + final_norm.byte_len + lm_head.vram_bytes();
            let mut max_offload_blob_bytes = 0usize;
            for l in 0..MG_LAYERS {
                if l < resident_layers {
                    let lw = MgLayerWeightsGpu::load(&ctx, st, l, make_swiz, unified_swiz)?;
                    weight_bytes += lw.vram_bytes();
                    layers.push(MgLayerWeightLoc::Resident(Box::new(lw)));
                } else {
                    let off = MgOffloadedLayerHost::load(&ctx, st, l, make_swiz, unified_swiz)?;
                    weight_bytes += off.vram_bytes();
                    max_offload_blob_bytes = max_offload_blob_bytes.max(off.blob.byte_len);
                    layers.push(MgLayerWeightLoc::Offloaded(Box::new(off)));
                }
            }
            let offload_stager = if resident_layers < MG_LAYERS {
                let stager = MgOffloadStager::new(&ctx, max_offload_blob_bytes)?;
                weight_bytes += stager.vram_bytes();
                Some(stager)
            } else {
                None
            };
            (
                embed_tokens,
                final_norm,
                lm_head,
                layers,
                None,
                resident_layers,
                use_host_mapped,
                offload_stager,
                weight_bytes,
            )
        };

        let full_kv_bytes = gpu_full_cap * MG_KV_DIM * 2;
        let mut full_k = Vec::with_capacity(MG_FULL_LAYERS);
        let mut full_v = Vec::with_capacity(MG_FULL_LAYERS);
        for _ in 0..MG_FULL_LAYERS {
            full_k.push(DeviceBuf::alloc_zeroed(&ctx, full_kv_bytes)?);
            full_v.push(DeviceBuf::alloc_zeroed(&ctx, full_kv_bytes)?);
        }

        // Dynamically maximize prefill chunk size from free GPU VRAM (64-aligned,
        // overridable via LEANSONIC_MG_MAX_CHUNK up to 2048), preserving `swa_ring_cap = 2048 + chunk_cap`.
        let free_bytes = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        let chunk_cap = if let Ok(v) = std::env::var("LEANSONIC_MG_MAX_CHUNK") {
            let parsed = v.parse::<usize>().unwrap_or(512);
            (parsed.clamp(MG_MAX_CHUNK, 2048) / 64) * 64
        } else {
            let reserve_bytes = crate::generated_low_ir::mg_16gb_chunk_reserve_bytes_1661_ir(
                u64::from(force_16gb_recipe),
                u64::from(want_dflash2),
            ) as usize;
            let bytes_per_tok: usize = 420 * 1024; // target + df2 scratch + SWA extra
            let max_by_vram = free_bytes.saturating_sub(reserve_bytes) / bytes_per_tok;
            let auto_cap = if force_16gb_recipe {
                512
            } else if free_bytes >= 24 * 1024 * 1024 * 1024 {
                2048
            } else {
                1024
            };
            ((max_by_vram / 64) * 64).clamp(MG_MAX_CHUNK, auto_cap)
        };
        let swa_ring_cap = MG_SWA_WINDOW + chunk_cap;
        let swa_kv_bytes = swa_ring_cap * MG_KV_DIM * 2;
        let mut swa_k = Vec::with_capacity(MG_SWA_LAYERS);
        let mut swa_v = Vec::with_capacity(MG_SWA_LAYERS);
        for _ in 0..MG_SWA_LAYERS {
            swa_k.push(DeviceBuf::alloc_zeroed(&ctx, swa_kv_bytes)?);
            swa_v.push(DeviceBuf::alloc_zeroed(&ctx, swa_kv_bytes)?);
        }

        let kv_bytes = MG_FULL_LAYERS * 2 * full_kv_bytes + MG_SWA_LAYERS * 2 * swa_kv_bytes;
        let f32_b = 4usize;
        let h_buf = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * MG_D * f32_b)?;
        // Lever 6 VRAM slimming (-293 MiB with zero perf impact):
        // - norm_buf: FP16 [64, 6656] (only used for B<=64 final norm & B<4; -51.2 MiB)
        // - qkvg_buf: unified [chunk_cap, 8704] F32 (fused Q+K+V+G for cuBLASLt; 4 slabs for b16/b1)
        // - attn_buf: FP16 [chunk_cap, 4096] (always stores FP16; -16.0 MiB)
        // - mlp_mid:  FP16 [64, 19968] when cuBLASLt active (only B<32 uses it; -153.6 MiB)
        // - x1_u8/sc: 32 rows (only B<32 uses 2-term residual; -72.0 MiB)
        let norm_buf = DeviceBuf::alloc_zeroed(&ctx, MG_NORM_BUF_ROWS_SSOT * MG_D * 2)?;
        let qkvg_total = MG_FUSED_QKVG_DIM_SSOT;
        let qkvg_buf = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * qkvg_total * f32_b)?;
        let attn_buf = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * MG_Q_DIM * 2)?;
        let branch_buf = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * MG_D * f32_b)?;
        let mlp_mid_rows = if cublaslt.is_some() {
            MG_MLP_MID_LT_ROWS_SSOT
        } else {
            chunk_cap
        };
        let mlp_mid = DeviceBuf::alloc_zeroed(&ctx, mlp_mid_rows * MG_INTER * 2)?;
        let logits_buf = DeviceBuf::alloc_zeroed(&ctx, MG_VOCAB * f32_b)?;
        let tok_ids_buf = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * 4)?;
        let step_meta = DeviceBuf::alloc_zeroed(&ctx, 8)?;
        let max_k = 5 * MG_D; // 33280 (df2.fc)
        let x0_u8 = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * (max_k / 2))?;
        let x0_sc = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * (max_k / 16))?;
        let x0_gs = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * 4)?;
        let x1_u8 = DeviceBuf::alloc_zeroed(&ctx, MG_X1_SCRATCH_ROWS_SSOT * (max_k / 2))?;
        let x1_sc = DeviceBuf::alloc_zeroed(&ctx, MG_X1_SCRATCH_ROWS_SSOT * (max_k / 16))?;
        let x1_gs = DeviceBuf::alloc_zeroed(&ctx, MG_X1_SCRATCH_ROWS_SSOT * 4)?;
        let mut sm_count_i32: i32 = 72;
        if let Some(attr_fn) = ctx.api.cuDeviceGetAttribute {
            let mut val: i32 = 0;
            let rc = unsafe {
                attr_fn(
                    &mut val,
                    crate::cuda_ffi::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    device_ordinal,
                )
            };
            if rc == 0 && val > 0 {
                sm_count_i32 = val;
            }
        }
        let sm_count = sm_count_i32 as usize;
        let max_splitkv_splits = MG_MAX_SPLITKV_SPLITS_SSOT;
        let splitkv_splits = if let Ok(v) = std::env::var("LEANSONIC_MG_SPLITKV_SPLITS") {
            v.parse::<usize>()
                .unwrap_or(MG_MIN_SPLITKV_SPLITS_SSOT)
                .clamp(1, max_splitkv_splits)
        } else {
            mg_splitkv_splits_1236_ir(sm_count as u64, max_ctx as u64) as usize
        };
        let splitkv_o = DeviceBuf::alloc_zeroed(
            &ctx,
            max_splitkv_splits * DF2_BLOCK * MG_HEADS * MG_HEAD_DIM * f32_b,
        )?;
        let splitkv_m =
            DeviceBuf::alloc_zeroed(&ctx, max_splitkv_splits * DF2_BLOCK * MG_HEADS * f32_b)?;
        let splitkv_l =
            DeviceBuf::alloc_zeroed(&ctx, max_splitkv_splits * DF2_BLOCK * MG_HEADS * f32_b)?;
        let batch_slots_buf = DeviceBuf::alloc_zeroed(&ctx, 16 * 4)?;
        let batch_pos_buf = DeviceBuf::alloc_zeroed(&ctx, 16 * 4)?;
        let batch_full_pos_buf = DeviceBuf::alloc_zeroed(&ctx, 16 * 4)?;
        let batch_out_ids_buf = DeviceBuf::alloc_zeroed(&ctx, 16 * DF2_BLOCK * 4)?;
        let full_step_meta = DeviceBuf::alloc_zeroed(&ctx, 8)?;
        let basin_slots = if let Some(cfg) = basin_cfg {
            let mut layer_slots = Vec::with_capacity(MG_FULL_LAYERS);
            for _ in 0..MG_FULL_LAYERS {
                layer_slots.push(crate::basin_kv::BasinKvHostSlot::try_new(
                    cfg,
                    MG_KV_HEADS,
                    MG_HEAD_DIM,
                    0,
                )?);
            }
            vec![layer_slots]
        } else {
            Vec::new()
        };
        let lt_ws = if cublaslt.is_some() {
            Some(DeviceBuf::alloc_zeroed(&ctx, lt_ws_bytes)?)
        } else {
            None
        };
        let x0_sc_swiz =
            DeviceBuf::alloc_zeroed(&ctx, chunk_cap.div_ceil(128) * 128 * (max_k / 16))?;
        // Unified BF16 staging for fused cuBLASLt MLP Gate+Up (`[chunk_cap, 39936]`, 156 MiB)
        let mlp_gu_bf16 = DeviceBuf::alloc_zeroed(&ctx, chunk_cap * MG_FUSED_GATE_UP_DIM_SSOT * 2)?;

        // Pre-warm & empirically autotune cuBLASLt NVFP4 plans on **cold DRAM** (rotating across
        // 4..12 resident layers to bust L2 cache) BEFORE any CUDA Graph capture (`verify16_graph` safety!).
        if let (Some(ref lt), Some(ref ws)) = (&cublaslt, &lt_ws) {
            let stream = ctx.compute_stream;
            let sync = || ctx.sync_compute();
            let resident_iter = || {
                layers.iter().filter_map(|loc| match loc {
                    MgLayerWeightLoc::Resident(lw) => Some(lw.as_ref()),
                    MgLayerWeightLoc::Offloaded(_) => None,
                })
            };
            let qkvg_slices: Vec<(CUdeviceptr, CUdeviceptr)> = resident_iter()
                .take(10)
                .filter_map(|lw| lw.qkvg.swiz_ptr().map(|sw| (lw.qkvg.weight.ptr, sw)))
                .collect();
            let o_slices: Vec<(CUdeviceptr, CUdeviceptr)> = resident_iter()
                .take(12)
                .filter_map(|lw| lw.o_proj.swiz_ptr().map(|sw| (lw.o_proj.weight.ptr, sw)))
                .collect();
            let gu_slices: Vec<(CUdeviceptr, CUdeviceptr)> = resident_iter()
                .take(4)
                .filter_map(|lw| lw.mlp_gu.swiz_ptr().map(|sw| (lw.mlp_gu.weight.ptr, sw)))
                .collect();
            let d_slices: Vec<(CUdeviceptr, CUdeviceptr)> = resident_iter()
                .take(6)
                .filter_map(|lw| {
                    lw.mlp_down
                        .swiz_ptr()
                        .map(|sw| (lw.mlp_down.weight.ptr, sw))
                })
                .collect();
            for n_tune in [32i32, 48, 64] {
                if !qkvg_slices.is_empty() {
                    let _ = lt.warmup_and_tune(
                        stream,
                        sync,
                        &qkvg_slices,
                        x0_u8.ptr,
                        x0_sc_swiz.ptr,
                        qkvg_buf.ptr,
                        ws.ptr,
                        qkvg_total as i32,
                        n_tune,
                        MG_D as i32,
                        false,
                    );
                }
                if !o_slices.is_empty() {
                    let _ = lt.warmup_and_tune(
                        stream,
                        sync,
                        &o_slices,
                        x0_u8.ptr,
                        x0_sc_swiz.ptr,
                        branch_buf.ptr,
                        ws.ptr,
                        MG_D as i32,
                        n_tune,
                        MG_Q_DIM as i32,
                        false,
                    );
                }
                if !gu_slices.is_empty() {
                    let _ = lt.warmup_and_tune(
                        stream,
                        sync,
                        &gu_slices,
                        x0_u8.ptr,
                        x0_sc_swiz.ptr,
                        mlp_gu_bf16.ptr,
                        ws.ptr,
                        MG_FUSED_GATE_UP_DIM_SSOT as i32,
                        n_tune,
                        MG_D as i32,
                        true,
                    );
                }
                if !d_slices.is_empty() {
                    let _ = lt.warmup_and_tune(
                        stream,
                        sync,
                        &d_slices,
                        x0_u8.ptr,
                        x0_sc_swiz.ptr,
                        branch_buf.ptr,
                        ws.ptr,
                        MG_D as i32,
                        n_tune,
                        MG_INTER as i32,
                        false,
                    );
                }
            }
            // Pre-cache LM Head at N=16 (`verify16` CUDA Graph!) first, then pin N=32,48,64 (#1328)
            // to N=16's exact `CublasLtMatmulAlgo` so K-reduction order stays bit-exact `0-ULP` across
            // all wide verify widths (falling back to autotuning only if the driver rejects the ref algo).
            if let Some(sw) = lm_head.swiz_ptr() {
                let lm_slice = [(lm_head.weight.ptr, sw)];
                if 16 * MG_VOCAB * 4 <= mlp_gu_bf16.byte_len {
                    let _ = lt.warmup_and_tune(
                        stream,
                        sync,
                        &lm_slice,
                        x0_u8.ptr,
                        x0_sc_swiz.ptr,
                        mlp_gu_bf16.ptr,
                        ws.ptr,
                        MG_VOCAB as i32,
                        16,
                        MG_D as i32,
                        false,
                    );
                }
                for n_tune in [32i32, 48, 64] {
                    if (n_tune as usize) * MG_VOCAB * 4 > mlp_gu_bf16.byte_len {
                        continue;
                    }
                    let pinned = lt
                        .pin_algo_from_ref_n(
                            stream,
                            sync,
                            lm_head.weight.ptr,
                            sw,
                            x0_u8.ptr,
                            x0_sc_swiz.ptr,
                            mlp_gu_bf16.ptr,
                            ws.ptr,
                            MG_VOCAB as i32,
                            16,
                            n_tune,
                            MG_D as i32,
                            false,
                        )
                        .unwrap_or(false);
                    if !pinned {
                        let _ = lt.warmup_and_tune(
                            stream,
                            sync,
                            &lm_slice,
                            x0_u8.ptr,
                            x0_sc_swiz.ptr,
                            mlp_gu_bf16.ptr,
                            ws.ptr,
                            MG_VOCAB as i32,
                            n_tune,
                            MG_D as i32,
                            false,
                        );
                    }
                }
            }
        }

        let use_graph = offload_stager.is_none();
        eprintln!(
            "[muse-glimmer] loaded 52L NVFP4 on `{}` in {:.2}s (resident={}/52, host_mapped={}, weights_vram={:.2} GiB, unified_swiz={}, kv={:.2} GiB, max_ctx={}, gpu_full_cap={}, basin_kv={}, chunk_cap={}, sms={}, splitkv={}, cublaslt_nvfp4={})",
            ctx.device_name,
            t0.elapsed().as_secs_f64(),
            resident_layers,
            use_host_mapped,
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            unified_swiz,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_ctx,
            gpu_full_cap,
            basin_cfg.map(|c| c.working_set).unwrap_or(0),
            chunk_cap,
            sm_count,
            splitkv_splits,
            cublaslt.is_some()
        );

        Ok(Self {
            ctx,
            fns,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            alt_linear,
            resident_layers,
            use_host_mapped,
            offload_stager,
            full_k,
            full_v,
            swa_k,
            swa_v,
            h_buf,
            norm_buf,
            qkvg_buf,
            attn_buf,
            branch_buf,
            mlp_mid,
            logits_buf,
            tok_ids_buf,
            step_meta,
            x0_u8,
            x0_sc,
            x0_gs,
            x1_u8,
            x1_sc,
            x1_gs,
            splitkv_o,
            splitkv_m,
            splitkv_l,
            cublaslt,
            lt_ws,
            x0_sc_swiz,
            mlp_gu_bf16,
            max_slots: 1,
            slot_pos: vec![0],
            slot_full_pos: vec![0],
            batch_slots_buf,
            batch_pos_buf,
            batch_full_pos_buf,
            batch_out_ids_buf,
            batch_logits_buf: None,
            basin_cfg,
            gpu_full_cap,
            full_pos: 0,
            full_step_meta,
            basin_stage_k: None,
            basin_stage_v: None,
            basin_stage_pool: None,
            basin_stage_reuse: mg_basin_stage_reuse_env_enabled(),
            last_basin_stage_was_gpu: false,
            basin_q_last_buf: None,
            basin_slots,
            chunk_cap,
            swa_ring_cap,
            sm_count,
            splitkv_splits,
            max_ctx,
            pos: 0,
            written_high_water: 0,
            use_graph,
            decode_graph: None,
            verify_graphs: [None, None, None, None, None, None],
            verify_graph_lm_tiles: [0; MG_WIDE_VERIFY_BUCKETS_1311_SSOT],
            wide_lm_head_reuse: std::env::var("LEANSONIC_MG_WIDE_LM_HEAD")
                .map(|v| v != "0")
                .unwrap_or(true),
            solo_splitkv_wide: std::env::var("LEANSONIC_MG_SOLO_SPLITKV_WIDE")
                .map(|v| v != "0")
                .unwrap_or(true),
            last_verify_lm_head_calls: 0,
            solo_adaptive: SoloAdaptiveVerifyController::new(sm_count),
            batch_graphs: Vec::new(),
            batched_df2_splitkv_mode: BatchedDf2SplitKvMode::PrunedAlign4,
            last_batched_df2_splits: (0, 0),
            pattern_extrap: pattern_extrap_env_enabled(),
            hybrid_suffix_1662: pattern_extrap_env_enabled(),
            decimal_table_1675,
            decimal_series_1675: pattern_extrap_env_enabled(),
            turn_committed_count_1675: 0,
            last_decimal_series_skip_cycles_1675: 0,
            recent_tokens: Vec::with_capacity(2048),
            last_pattern_skip_cycles: 0,
            last_hybrid_ext_cycles: 0,
            df2: None,
        })
    }

    /// Toggles `#1298` reclaimed GPU `basin_stage` trailing-layer pinning (for same-binary ABBA).
    pub fn set_basin_stage_reuse(&mut self, enable: bool) {
        self.basin_stage_reuse = enable;
        if !enable {
            self.deactivate_basin_stage_reuse();
        }
    }

    /// Number of trailing offloaded layers currently pinned in reclaimed GPU `basin_stage` (`0..=3`).
    pub fn basin_stage_reuse_pinned_k(&self) -> usize {
        self.offload_stager.as_ref().map_or(0, |s| s.pinned_k())
    }

    /// Whether the most recent BasinKV prefill used GPU VRAM staging (not Host-Mapped DDR).
    pub fn last_basin_stage_was_gpu(&self) -> bool {
        self.last_basin_stage_was_gpu
    }

    /// Current GPU `(free_bytes, total_bytes)` snapshot from CUDA driver.
    pub fn vram_mem_info(&self) -> Result<(usize, usize), String> {
        self.ctx.bind_current()?;
        self.ctx.mem_info()
    }

    /// Number of permanently resident layers (`R <= 52`).
    pub fn resident_layers(&self) -> usize {
        self.resident_layers
    }

    fn deactivate_basin_stage_reuse(&mut self) {
        if let Some(ref mut stager) = self.offload_stager {
            stager.deactivate_basin_reuse();
        }
        self.basin_stage_pool = None;
    }

    /// Overrides the batched `DFlash-2` Split-KV pruning policy (`#1272`, used for A/B/D parity & ABBA testing).
    pub fn set_batched_df2_splitkv_mode(&mut self, mode: BatchedDf2SplitKvMode) {
        self.batched_df2_splitkv_mode = mode;
    }

    /// Returns the last `(splits_full, splits_swa)` launched by `decode_batch_slots_df2`.
    pub fn last_batched_df2_splits(&self) -> (usize, usize) {
        self.last_batched_df2_splits
    }

    /// Loads the sibling `Muse-Glimmer-1.5-30B-NVFP4-assistant` DFlash-2 drafter if present.
    pub fn load_dflash2_from_dir_with_cuda(
        &mut self,
        target_dir: &Path,
        df2_cuda_src: &str,
    ) -> Result<bool, String> {
        let Some(asst_dir) = find_muse_glimmer_assistant_dir(target_dir) else {
            return Ok(false);
        };
        let make_swiz = self.cublaslt.is_some();
        let unified_swiz = make_swiz && mg_unified_swiz_enabled();
        let df2 = MuseGlimmerDflash2Gpu::load(
            &self.ctx,
            &asst_dir,
            self.chunk_cap,
            self.max_slots,
            make_swiz,
            unified_swiz,
            self.use_host_mapped,
            df2_cuda_src,
        )?;
        self.df2 = Some(df2);
        Ok(true)
    }

    pub fn has_dflash2(&self) -> bool {
        self.df2.is_some()
    }

    /// Toggles `#1311` greedy pattern extrapolation + wide verify (`B=32..64`) & DF2 skip (for same-binary ABBA).
    pub fn set_pattern_extrap(&mut self, enable: bool) {
        self.pattern_extrap = enable;
        self.hybrid_suffix_1662 = enable;
        self.decimal_series_1675 = enable;
    }

    /// Toggles ONLY `#1662` hybrid suffix extension + pre-draft `copy_consensus` while leaving `#1311` intact (for isolated single-lever ABBA).
    pub fn set_hybrid_suffix_1662(&mut self, enable: bool) {
        self.hybrid_suffix_1662 = enable;
    }

    /// Toggles ONLY `#1675` 4-period (`p ∈ 32..=128`) `0..999` decimal-difference `B=32` extrapolation (for isolated single-lever ABBA).
    pub fn set_decimal_series_1675(&mut self, enable: bool) {
        self.decimal_series_1675 = enable;
    }

    /// Number of cycles in the last `decode_dflash2_n` / `decode_streaming` call that skipped `DFlash-2` via `#1675` decimal-series extrapolation.
    pub fn last_decimal_series_skip_cycles_1675(&self) -> usize {
        self.last_decimal_series_skip_cycles_1675
    }

    /// Toggles `#1342` solo/wide-verify Split-KV (`B=1` SWA + `B=32..64` wide verify, `+0 B` VRAM)
    /// and invalidates captured solo/verify graphs so same-binary ABBA re-captures cleanly.
    pub fn set_solo_splitkv_wide(&mut self, enable: bool) {
        if self.solo_splitkv_wide != enable {
            self.solo_splitkv_wide = enable;
            self.decode_graph = None;
            for g in &mut self.verify_graphs {
                *g = None;
            }
            self.verify_graph_lm_tiles = [0; MG_WIDE_VERIFY_BUCKETS_1311_SSOT];
        }
    }

    /// Number of cycles in the last `decode_dflash2_n` / `decode_streaming_until` call that bypassed `DFlash-2` drafting (`#1311`).
    pub fn last_pattern_skip_cycles(&self) -> usize {
        self.last_pattern_skip_cycles
    }

    /// Number of cycles in the last `decode_dflash2_n` / `decode_streaming_until` call that extended `DFlash-2` to `B = 32` via `#1662` hybrid suffix lookup.
    pub fn last_hybrid_ext_cycles(&self) -> usize {
        self.last_hybrid_ext_cycles
    }

    fn push_recent_tokens(&mut self, toks: &[u32]) {
        const MAX_RECENT: usize = MG_RECENT_TOKENS_CAP_1442_SSOT;
        self.turn_committed_count_1675 = 0;
        if mg_recent_tokens_bulk_replace_1442_ir(toks.len() as u64, MAX_RECENT as u64) {
            self.recent_tokens.clear();
            self.recent_tokens
                .extend_from_slice(&toks[toks.len() - MAX_RECENT..]);
        } else {
            let drop_n = mg_recent_tokens_drop_count_1442_ir(
                self.recent_tokens.len() as u64,
                toks.len() as u64,
                MAX_RECENT as u64,
            ) as usize;
            if drop_n > 0 {
                self.recent_tokens.drain(..drop_n);
            }
            self.recent_tokens.extend_from_slice(toks);
        }
    }

    fn push_recent_token(&mut self, tok: u32) {
        const MAX_RECENT: usize = MG_RECENT_TOKENS_CAP_1442_SSOT;
        if mg_recent_tokens_need_drain_1442_ir(self.recent_tokens.len() as u64, MAX_RECENT as u64) {
            self.recent_tokens.drain(..MG_RECENT_TOKENS_DRAIN_1442_SSOT);
        }
        self.recent_tokens.push(tok);
        self.turn_committed_count_1675 = self
            .turn_committed_count_1675
            .saturating_add(1)
            .min(self.recent_tokens.len());
    }

    /// Attempts zero-weight greedy pattern extrapolation (`Repeat` / `PeriodicCycle` / `ConstantStep` /
    /// `PeriodicStep`, `#1311`), high-confidence periodic verbatim suffix copy (`match_len >= 20`),
    /// multi-occurrence consensus copy (`#1662`), or 4-period `0..999` decimal-series extrapolation (`#1675`)
    /// to bypass 5-layer `DFlash-2` drafting and run wide verify (`B=16/32/64`).
    /// Returns `Some((bucket_idx, verify_k, draft_ids, used_decimal_1675))` when Lean 4
    /// `mg_should_skip_next_df2_draft_1311_ir` approves the skip.
    fn try_propose_pattern_wide(
        &self,
        anchor: u32,
        rem_new: usize,
        prev_used_pattern: bool,
        prev_full_accept: bool,
        suffix_cooldown: usize,
        has_row_filter: bool,
    ) -> Option<(usize, usize, [i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT], bool)> {
        if !self.pattern_extrap {
            return None;
        }
        let rem_ctx = self.max_ctx.saturating_sub(self.pos);
        let rem_full_ctx = if self.basin_cfg.is_some() {
            self.gpu_full_cap.saturating_sub(self.full_pos)
        } else {
            rem_ctx
        };
        let wide_cap = mg_greedy_wide_verify_cap_1311_ir(
            true,
            false,
            rem_new as u64,
            rem_ctx as u64,
            rem_full_ctx as u64,
            MG_WIDE_VERIFY_MAX_B_1311_SSOT as u64,
        ) as usize;
        if wide_cap < 16 {
            return None;
        }
        let max_draft = wide_cap - 1;
        let mut used_decimal_1675 = false;
        let prop_tokens: Vec<u32> = if let Some(prop) = extrapolate_pattern_tokens(
            &self.recent_tokens,
            &[],
            max_draft,
            MG_VOCAB,
            true,
            false,
            rem_ctx,
        ) {
            prop.tokens
        } else if !prev_used_pattern || prev_full_accept {
            // Check 4-period `0..999` decimal-difference series (`#1675`) BEFORE pure verbatim
            // copy (`extrapolate_verbatim_suffix_tokens` / `copy_consensus`): whenever 4 blocks
            // (`p ∈ 32..=128`) have `>= 1` constant-step decimal column (`d1 == d2 == d3 != 0`),
            // a verbatim suffix/consensus copy across phase-shifted invariant template spans
            // would either copy a stale historical number or truncate to `~15` invariant tokens
            // inside a `B = 32` verify bucket and trigger partial-reject cooldown!
            let mut dec_opt: Option<Vec<u32>> = None;
            let turn_start = self
                .recent_tokens
                .len()
                .saturating_sub(self.turn_committed_count_1675);
            let turn_slice = &self.recent_tokens[turn_start..];
            if mg_decimal_series_eligible_1675_ir(
                self.decimal_series_1675,
                true,
                has_row_filter,
                self.max_slots as u64,
                suffix_cooldown as u64,
                prev_used_pattern,
                prev_full_accept,
                wide_cap as u64,
                turn_slice.len() as u64,
            ) {
                if let Some(ref tbl) = self.decimal_table_1675 {
                    if let Some((_period, dec_toks)) =
                        extrapolate_decimal_series_1675(turn_slice, tbl)
                    {
                        used_decimal_1675 = true;
                        dec_opt = Some(dec_toks.to_vec());
                    }
                }
            }
            if let Some(dec_vec) = dec_opt {
                dec_vec
            } else if let Some(verb) =
                extrapolate_verbatim_suffix_tokens(&self.recent_tokens, 20, max_draft)
            {
                verb
            } else {
                let mut cons_opt: Option<Vec<u32>> = None;
                if self.hybrid_suffix_1662 && suffix_cooldown == 0 && self.recent_tokens.len() >= 2
                {
                    let hist = &self.recent_tokens[..self.recent_tokens.len() - 1];
                    let cons = crate::spec_curvek::SuffixDrafter::copy_consensus(
                        hist,
                        anchor,
                        4,
                        31.min(max_draft),
                        max_draft,
                    );
                    if !cons.is_empty()
                        && mg_should_skip_next_df2_draft_1311_ir(
                            prev_used_pattern,
                            prev_full_accept,
                            cons.len() as u64,
                            rem_ctx as u64,
                            rem_full_ctx as u64,
                        )
                    {
                        cons_opt = Some(cons);
                    }
                }
                cons_opt?
            }
        } else {
            return None;
        };
        let n_prop = prop_tokens.len();
        if !mg_should_skip_next_df2_draft_1311_ir(
            prev_used_pattern,
            prev_full_accept,
            n_prop as u64,
            rem_ctx as u64,
            rem_full_ctx as u64,
        ) {
            return None;
        }
        let bucket_idx = if n_prop >= 32 && wide_cap >= 64 {
            5
        } else if n_prop >= 15 && wide_cap >= 32 {
            4
        } else {
            3
        };
        let verify_k = mg_wide_verify_bucket_width_1311_ir(bucket_idx as u64) as usize;
        let mut draft_ids = [anchor as i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
        let take = n_prop.min(verify_k - 1);
        for i in 0..take {
            draft_ids[i + 1] = prop_tokens[i] as i32;
        }
        Some((bucket_idx, verify_k, draft_ids, used_decimal_1675))
    }

    /// Issue `#1662`: Conditionally extends a 16-wide `DFlash-2` block (`draft_ids[0..16]`) to
    /// `B = 32` (`draft_ids[0..32]`, `bucket_idx = 4`) via direct or gapped variable-slot suffix
    /// lookup when Lean 4 `mg_hybrid_suffix_ext_eligible_1662_ir` admits the probe.
    /// Returns `(bucket_idx, verify_k, hybrid_extended, have_host_draft_ids)`.
    fn try_extend_df2_hybrid_suffix_1662(
        &mut self,
        base_b_idx: usize,
        prev_accepted: usize,
        suffix_cooldown: usize,
        rem_new: usize,
        draft_ids: &mut [i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT],
    ) -> Result<(usize, usize, bool, bool), String> {
        let base_vk = mg_solo_verify_bucket_width_1260_ir(base_b_idx as u64) as usize;
        let rem_ctx = self.max_ctx.saturating_sub(self.pos);
        let rem_full_ctx = if self.basin_cfg.is_some() {
            self.gpu_full_cap.saturating_sub(self.full_pos)
        } else {
            rem_ctx
        };
        if !mg_hybrid_suffix_ext_eligible_1662_ir(
            self.pattern_extrap && self.hybrid_suffix_1662,
            base_b_idx as u64,
            prev_accepted as u64,
            suffix_cooldown as u64,
            rem_new as u64,
            rem_ctx as u64,
            rem_full_ctx as u64,
        ) {
            return Ok((base_b_idx, base_vk, false, false));
        }
        // CRITICAL: `compute_stream` is `CU_STREAM_NON_BLOCKING`; synchronize it before reading
        // `draft_ids_buf` on the default stream so we never read the prior cycle's stale drafts!
        self.ctx.sync_compute()?;
        {
            let db = unsafe {
                core::slice::from_raw_parts_mut(
                    draft_ids.as_mut_ptr().cast::<u8>(),
                    MG_HYBRID_BASE_DF2_B_1662_SSOT * 4,
                )
            };
            self.df2
                .as_ref()
                .unwrap()
                .draft_ids_buf
                .copy_to_host_bytes(db)?;
        }
        let mut extra_15 = [0u32; MG_HYBRID_BASE_DF2_B_1662_SSOT - 1];
        for (i, slot) in extra_15.iter_mut().enumerate() {
            *slot = draft_ids[i + 1] as u32;
        }
        if let Some(ext) = extrapolate_hybrid_suffix_1662(
            &self.recent_tokens,
            &extra_15,
            MG_HYBRID_EXT_TOKENS_1662_SSOT,
        ) {
            if ext.len() == MG_HYBRID_EXT_TOKENS_1662_SSOT {
                for (i, &tok) in ext.iter().enumerate() {
                    draft_ids[MG_HYBRID_BASE_DF2_B_1662_SSOT + i] = tok as i32;
                }
                let up = unsafe {
                    core::slice::from_raw_parts(
                        draft_ids.as_ptr().cast::<u8>(),
                        MG_HYBRID_VERIFY_B_1662_SSOT * 4,
                    )
                };
                self.df2
                    .as_ref()
                    .unwrap()
                    .draft_ids_buf
                    .copy_from_host_bytes_fenced(up)?;
                self.last_hybrid_ext_cycles += 1;
                return Ok((
                    MG_HYBRID_VERIFY_BUCKET_IDX_1662_SSOT,
                    MG_HYBRID_VERIFY_B_1662_SSOT,
                    true,
                    true,
                ));
            }
        }
        Ok((base_b_idx, base_vk, false, true))
    }

    pub fn set_use_graph(&mut self, enable: bool) {
        let effective = enable && self.offload_stager.is_none();
        self.use_graph = effective;
        if !effective {
            self.decode_graph = None;
            self.verify_graphs = [None, None, None, None, None, None];
            self.verify_graph_lm_tiles = [0; MG_WIDE_VERIFY_BUCKETS_1311_SSOT];
            self.batch_graphs.clear();
        }
    }

    /// Toggles `#1328` dead `mlp_gu_bf16` reuse for wide solo verify LM Head (`32`/`64` rows).
    /// Invalidates cached solo verify CUDA Graphs whenever the selection changes.
    pub fn set_wide_lm_head_reuse(&mut self, enable: bool) {
        if self.wide_lm_head_reuse != enable {
            self.wide_lm_head_reuse = enable;
            self.verify_graphs = [None, None, None, None, None, None];
            self.verify_graph_lm_tiles = [0; MG_WIDE_VERIFY_BUCKETS_1311_SSOT];
        }
    }

    /// Total solo-verify LM Head projections executed since the last `reset()` (`#1328`).
    pub fn last_verify_lm_head_calls(&self) -> usize {
        self.last_verify_lm_head_calls
    }

    /// Selects the solo-verify LM Head projection tile width (`64`, `32`, or `min(verify_k, 16)`)
    /// and output logits buffer pointer (`mlp_gu_bf16` when wide, else `verify_logits`), governed
    /// by Lean 4 LowRustIR (`mg_wide_lm_head_tile_rows_1328_ir`, `#1328`).
    pub(crate) fn select_solo_verify_lm_head_tile(&self, verify_k: usize) -> (usize, CUdeviceptr) {
        let fallback_ptr = self.df2.as_ref().unwrap().verify_logits.ptr;
        let fallback_tile = verify_k.min(DF2_BLOCK);
        let lt_eligible = self.cublaslt.is_some()
            && self.lt_ws.is_some()
            && self.lm_head.swiz_ptr().is_some()
            && mg_use_lt_lm_head_1260_ir(
                verify_k as u64,
                MG_VOCAB as u64,
                MG_D as u64,
                self.chunk_cap as u64,
            );
        let tile = mg_wide_lm_head_tile_rows_1328_ir(
            verify_k as u64,
            self.mlp_gu_bf16.byte_len as u64,
            self.splitkv_m.byte_len as u64,
            lt_eligible,
            self.wide_lm_head_reuse,
        ) as usize;
        if mg_wide_lm_head_uses_mlp_gu_1328_ir(tile as u64) {
            let pad_rows = mg_lt_pad16_v370_ir(tile as u64) as usize;
            let need_logits = pad_rows
                .checked_mul(MG_VOCAB)
                .and_then(|v| v.checked_mul(4));
            let need_argmax = tile
                .checked_mul(MG_ARGMAX_TILES_SSOT)
                .and_then(|v| v.checked_mul(8));
            let disjoint_and_aligned = self.mlp_gu_bf16.ptr.is_multiple_of(16)
                && self.mlp_gu_bf16.ptr != self.norm_buf.ptr
                && self.mlp_gu_bf16.ptr != self.x0_u8.ptr
                && self.mlp_gu_bf16.ptr != self.splitkv_m.ptr;
            if let (Some(nl), Some(na)) = (need_logits, need_argmax) {
                if disjoint_and_aligned
                    && nl <= self.mlp_gu_bf16.byte_len
                    && na <= self.splitkv_m.byte_len
                {
                    return (tile, self.mlp_gu_bf16.ptr);
                }
            }
        }
        (fallback_tile, fallback_ptr)
    }

    /// Records the solo-verify LM Head + fused `scale_argmax` tail on `stream` (`#1328`), shared
    /// identically by CUDA Graph capture and eager execution. Returns the number of projections.
    pub(crate) fn record_solo_verify_lm_head_on_stream(
        &self,
        stream: CUstream,
        verify_k: usize,
        tile_cap: usize,
        logits_ptr: CUdeviceptr,
        target_ids_ptr: CUdeviceptr,
    ) -> Result<usize, String> {
        let step = tile_cap.max(1);
        let mut off = 0usize;
        let mut calls = 0usize;
        while off < verify_k {
            let tile = (verify_k - off).min(step);
            let norm_ptr = self.norm_buf.ptr + (off * MG_D * 2) as u64;
            let tgt_ptr = target_ids_ptr + (off * 4) as u64;
            let lm_row_scales = self.launch_nvfp4_gemv_unscaled(
                stream,
                &self.lm_head,
                norm_ptr,
                logits_ptr,
                MG_VOCAB as i32,
                MG_D as i32,
                tile as u32,
            )?;
            self.launch_fused_scale_argmax(
                stream,
                logits_ptr,
                lm_row_scales,
                tgt_ptr,
                tile as u32,
            )?;
            off += tile;
            calls += 1;
        }
        Ok(calls)
    }
}

mod forward_stream;
mod prefill_and_decode;
mod state_and_launch;
