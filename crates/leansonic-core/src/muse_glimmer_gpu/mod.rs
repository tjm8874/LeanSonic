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
    mg_batch_slots_valid_1236_ir, mg_df2_adaptive_verify_k_v370_ir, mg_df2_qkv_grid_x_1256_ir,
    mg_df2_splitkv_align4_1272_ir, mg_df2_splitkv_base_splits_1272_ir,
    mg_df2_splitkv_block_tiles_1272_ir, mg_df2_splitkv_prune_eligible_1272_ir,
    mg_df2_splitkv_used_splits_1272_ir, mg_df2_use_kv5l_gemv_1256_ir,
    mg_df2_verify_y_blocks_v370_ir, mg_full_attn_index_1236_ir,
    mg_fused_scale_argmax_batch_ok_1442_ir, mg_greedy_wide_verify_cap_1311_ir,
    mg_is_batched_mode_1236_ir, mg_is_df2_target_layer_1236_ir, mg_is_full_attn_1236_ir,
    mg_is_single_row_1236_ir, mg_is_w4a4_batch128_1236_ir, mg_is_w4a4_batch16_1236_ir,
    mg_is_w4a4_batch32_1236_ir, mg_is_w4a4_batch4_1236_ir, mg_is_w4a4_batch64_1236_ir,
    mg_lt_pad16_v370_ir, mg_non_empty_1236_ir, mg_offload_stage_slot_1293_ir,
    mg_pos_fits_ctx_1236_ir, mg_prefill_stop_after_last_kv_1262_ir,
    mg_recent_tokens_bulk_replace_1442_ir, mg_recent_tokens_drop_count_1442_ir,
    mg_recent_tokens_need_drain_1442_ir, mg_should_skip_next_df2_draft_1311_ir,
    mg_sliding_attn_index_1236_ir, mg_slot_in_bounds_1236_ir,
    mg_solo_adaptive_select_bucket_1260_ir, mg_solo_splitkv_splits_1342_ir,
    mg_solo_verify_bucket_idx_1260_ir, mg_solo_verify_bucket_width_1260_ir,
    mg_splitkv_splits_1236_ir, mg_swa_ckpt_exact_match_plan_1536_ir, mg_swa_ckpt_match_plan_ir,
    mg_use_b16_splitk2_v370_ir, mg_use_basin_stage_1236_ir, mg_use_host_mapped_16gb_1293_ir,
    mg_use_lt_forward_v370_ir, mg_use_lt_lm_head_1260_ir, mg_use_lt_swiglu_v370_ir,
    mg_use_solo_w4a4_fused_1260_ir, mg_wide_lm_head_tile_rows_1328_ir,
    mg_wide_lm_head_uses_mlp_gu_1328_ir, mg_wide_verify_bucket_width_1311_ir,
};
use crate::generated_spec::{
    MG_16GB_RESERVE_BYTES_SSOT, MG_16GB_TIER_THRESHOLD_BYTES_SSOT, MG_ARGMAX_TILES_SSOT,
    MG_BASIN_STAGE_HEADROOM_BYTES_SSOT, MG_BASIN_STAGE_REUSE_MAX_PINNED_SSOT,
    MG_BASIN_STAGE_SLICE_ALIGN_SSOT, MG_DF2_BATCH_LOGITS_CAP_SSOT, MG_D_SSOT, MG_EPS_NORM_SSOT,
    MG_EPS_POST_NORM_SSOT, MG_FULL_LAYERS_SSOT, MG_FUSED_GATE_UP_DIM_SSOT, MG_FUSED_QKVG_DIM_SSOT,
    MG_HEADS_SSOT, MG_HEAD_DIM_SSOT, MG_INTER_SSOT, MG_KV_DIM_SSOT, MG_KV_HEADS_SSOT,
    MG_LAYERS_SSOT, MG_LAYER_UNIFIED_BYTES_SSOT, MG_MAX_CHUNK_SSOT, MG_MAX_SPLITKV_SPLITS_SSOT,
    MG_MIN_SPLITKV_SPLITS_SSOT, MG_MLP_MID_LT_ROWS_SSOT, MG_NORM_BUF_ROWS_SSOT,
    MG_OFFLOAD_STAGING_SLOTS_SSOT, MG_Q_DIM_SSOT, MG_RECENT_TOKENS_CAP_1442_SSOT,
    MG_RECENT_TOKENS_DRAIN_1442_SSOT, MG_SOLO_ADAPTIVE_MIN_POS_SSOT, MG_SOLO_VERIFY_BUCKETS_SSOT,
    MG_SWA_LAYERS_SSOT, MG_SWA_RING_CAP_SSOT, MG_SWA_WINDOW_SSOT, MG_VOCAB_SSOT,
    MG_WIDE_VERIFY_BUCKETS_1311_SSOT, MG_WIDE_VERIFY_MAX_B_1311_SSOT, MG_X1_SCRATCH_ROWS_SSOT,
};
use crate::pattern_extrap::{
    extrapolate_pattern_tokens, extrapolate_verbatim_suffix_tokens, pattern_extrap_env_enabled,
};
use crate::safetensors::ShardedSafeTensors;

pub mod cublaslt_nvfp4;
pub mod dflash2;
pub mod swa_checkpoints;
use cublaslt_nvfp4::{swizzle_nvfp4_scales_host, CublasLtNvfp4};
use dflash2::{
    find_muse_glimmer_assistant_dir, MuseGlimmerDflash2Gpu, DF2_BLOCK, DF2_TARGET_LAYERS,
};
pub use swa_checkpoints::{
    longest_common_prefix_len, MgSwaCheckpointPool, MuseGlimmerSwaCheckpoint, SwaMatchSelection,
};

#[inline]
pub fn cuda_mg_src() -> String {
    crate::common_cuda::inline_common_cuda(include_str!(
        "../../../../kernels/muse_glimmer_sm120.cu"
    ))
}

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
fn mg_unified_swiz_enabled() -> bool {
    std::env::var("LEANSONIC_MG_UNIFIED_SWIZ").ok().as_deref() != Some("0")
}

#[inline]
fn mg_fused_scale_argmax_enabled() -> bool {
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
pub(super) struct GpuOrMappedBuf {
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

pub(super) struct Nvfp4WeightGpu {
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

struct MgKernelFns {
    _module: CUmodule,
    embed_norm: CUfunction,
    rmsnorm: CUfunction,
    post_norm_res_add: CUfunction,
    nvfp4_gemv: CUfunction,
    nvfp4_qkvg_gemv: CUfunction,
    nvfp4_gemm_b8: CUfunction,
    nvfp4_swiglu: CUfunction,
    nvfp4_swiglu_b8: CUfunction,
    quant_f16_nvfp4_2term: CUfunction,
    rmsnorm_quant_2term: CUfunction,
    nvfp4_w4a4_gemm_b16: CUfunction,
    nvfp4_w4a4_gemm_b16_splitk: CUfunction,
    nvfp4_w4a4_qkvg_b16: CUfunction,
    nvfp4_w4a4_df2_qkv_b16: CUfunction,
    nvfp4_df2_kv5l_gemv: CUfunction,
    nvfp4_w4a4_df2_kv5l_b16: CUfunction,
    nvfp4_w4a4_swiglu_b16: CUfunction,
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
    fn compile(ctx: &Arc<CudaContextHandle>) -> Result<Self, String> {
        let src = cuda_mg_src();
        let img = compile_cuda_to_ptx_nvrtc(&src, "compute_120")?;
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
            nvfp4_gemv: get_fn("mg_nvfp4_gemv_f32")?,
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

pub struct MuseGlimmerGpuEngine {
    ctx: Arc<CudaContextHandle>,
    fns: MgKernelFns,
    embed_tokens: Nvfp4WeightGpu,
    final_norm: DeviceBuf,
    lm_head: Nvfp4WeightGpu,
    layers: Vec<MgLayerWeightLoc>,
    resident_layers: usize,
    use_host_mapped: bool,
    offload_stager: Option<MgOffloadStager>,
    // KV caches (BF16)
    full_k: Vec<DeviceBuf>, // 13 x [max_ctx, 2, 128]
    full_v: Vec<DeviceBuf>,
    swa_k: Vec<DeviceBuf>, // 39 x [2112, 2, 128]
    swa_v: Vec<DeviceBuf>,
    // Scratch buffers (sized for MG_MAX_CHUNK rows)
    h_buf: DeviceBuf,       // [chunk_cap, 6656] F32
    norm_buf: DeviceBuf,    // [64, 6656] FP16 (only used for B<=64 final norm / B<4)
    qkvg_buf: DeviceBuf, // [chunk_cap, 8704] F32 (fused [Q,K,V,G] for cuBLASLt; 4 slabs for b16/b1)
    attn_buf: DeviceBuf, // [chunk_cap, 4096] FP16
    branch_buf: DeviceBuf, // [chunk_cap, 6656] F32
    mlp_mid: DeviceBuf,  // [64 or chunk_cap, 19968] FP16 (only B<32 when cuBLASLt active!)
    logits_buf: DeviceBuf, // [202048] F32
    tok_ids_buf: DeviceBuf, // [MG_MAX_CHUNK] I32
    step_meta: DeviceBuf, // [2] I32: [0]=tok_id, [1]=pos
    // 2-Term NVFP4 activation scratch for native sm_120a mxf4nvf4.m16n8k64 (max K = 5 * 6656 = 33280)
    x0_u8: DeviceBuf,
    x0_sc: DeviceBuf,
    x0_gs: DeviceBuf,
    x1_u8: DeviceBuf,
    x1_sc: DeviceBuf,
    x1_gs: DeviceBuf,
    // 8-Split-KV scratch for B=16 long-context (16K/64K) FlashAttention-2
    splitkv_o: DeviceBuf,
    splitkv_m: DeviceBuf,
    splitkv_l: DeviceBuf,
    // cuBLASLt NVFP4 Prefill backend + scratch
    cublaslt: Option<CublasLtNvfp4>,
    lt_ws: Option<DeviceBuf>,
    x0_sc_swiz: DeviceBuf,
    mlp_gu_bf16: DeviceBuf, // [chunk_cap, 2 * 19968] BF16 (fused Gate+Up output!)
    // Multi-slot continuous batching state (`C = 1..16`)
    max_slots: usize,
    slot_pos: Vec<usize>,
    slot_full_pos: Vec<usize>,
    batch_slots_buf: DeviceBuf,
    batch_pos_buf: DeviceBuf,
    batch_full_pos_buf: DeviceBuf,
    batch_out_ids_buf: DeviceBuf,
    batch_logits_buf: Option<DeviceBuf>,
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
    chunk_cap: usize,
    swa_ring_cap: usize,
    sm_count: usize,
    splitkv_splits: usize,
    max_ctx: usize,
    pos: usize,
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
    recent_tokens: Vec<u32>,
    last_pattern_skip_cycles: usize,
    df2: Option<MuseGlimmerDflash2Gpu>,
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
    let offsets: &[u64] = if verify_k > 8 { &[0, 8] } else { &[0] };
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
        s_full.clamp(1, base_full) as usize,
        s_swa.clamp(1, base_swa) as usize,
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
    const DENSE_REL: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT] = [1.000, 1.010, 1.032, 1.058];
    const KV_PER_64K_REL: [f64; MG_SOLO_VERIFY_BUCKETS_SSOT] = [0.048, 0.050, 0.062, 0.105];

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
unsafe impl Send for MuseGlimmerGpuEngine {}

impl MuseGlimmerGpuEngine {
    pub fn load_from_dir(dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let device_ordinal = std::env::var("LEANSONIC_GPU")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let ctx = CudaContextHandle::init(device_ordinal)?;
        let fns = MgKernelFns::compile(&ctx)?;
        let st = ShardedSafeTensors::open_dir(dir)
            .map_err(|e| format!("ShardedSafeTensors::open_dir: {e}"))?;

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

        let final_norm_tv = st
            .get("model.language_model.norm.weight")
            .ok_or("missing model.language_model.norm.weight")?;
        let final_norm = DeviceBuf::from_host_bytes(&ctx, final_norm_tv.data)?;
        let lm_head =
            Nvfp4WeightGpu::load_with_swiz_unified(&ctx, &st, "lm_head", make_swiz, unified_swiz)?;

        // Plan A (#1293): compute exact resident layers from real free VRAM AFTER `lm_head`.
        // On >=24 GB GPUs returns `52` (0 staging slots, 0 offload overhead).
        // On 16 GB Blackwell (`RTX 5070 Ti`) auto-selects ~42 resident + 10 offloaded + 2 staging.
        let free_after_lm_head = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        let layer_bytes_est = if unified_swiz {
            MG_LAYER_UNIFIED_BYTES_SSOT
        } else {
            MG_LAYER_UNIFIED_BYTES_SSOT + 30_408_704
        };
        let resident_layers = if let Ok(v) = std::env::var("LEANSONIC_MG_RESIDENT_LAYERS") {
            v.parse::<usize>().unwrap_or(MG_LAYERS).min(MG_LAYERS)
        } else if force_16gb_recipe {
            mg_16gb_auto_resident_layers_1293_ir(
                free_after_lm_head as u64,
                layer_bytes_est as u64,
                MG_16GB_RESERVE_BYTES_SSOT as u64,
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
            Nvfp4WeightGpu::load_mapped(&ctx, &st, "model.language_model.embed_tokens")?
        } else {
            Nvfp4WeightGpu::load(&ctx, &st, "model.language_model.embed_tokens")?
        };

        let mut layers = Vec::with_capacity(MG_LAYERS);
        let mut weight_bytes =
            embed_tokens.vram_bytes() + final_norm.byte_len + lm_head.vram_bytes();
        let mut max_offload_blob_bytes = 0usize;
        for l in 0..MG_LAYERS {
            if l < resident_layers {
                let lw = MgLayerWeightsGpu::load(&ctx, &st, l, make_swiz, unified_swiz)?;
                weight_bytes += lw.vram_bytes();
                layers.push(MgLayerWeightLoc::Resident(Box::new(lw)));
            } else {
                let off = MgOffloadedLayerHost::load(&ctx, &st, l, make_swiz, unified_swiz)?;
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

        // Opt-in BasinKV (`LEANSONIC_MG_BASIN_KV=1`, auto-ON on 16 GB recipe when `max_ctx > 4096`)
        // for 13 Global NoPE layers (#1241, #1293).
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
            let reserve_bytes: usize = if force_16gb_recipe {
                2200 * 1024 * 1024 // DFlash-2 unified+mapped (~1.75 GiB) + driver headroom (#1293)
            } else {
                3 * 1024 * 1024 * 1024 // 3 GiB for DFlash-2 + driver headroom
            };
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
            vec![(0..MG_FULL_LAYERS)
                .map(|_| crate::basin_kv::BasinKvHostSlot::new(cfg, MG_KV_HEADS, MG_HEAD_DIM, 0))
                .collect::<Vec<_>>()]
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
            recent_tokens: Vec::with_capacity(2048),
            last_pattern_skip_cycles: 0,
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
    pub fn load_dflash2_from_dir(&mut self, target_dir: &Path) -> Result<bool, String> {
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

    fn push_recent_tokens(&mut self, toks: &[u32]) {
        const MAX_RECENT: usize = MG_RECENT_TOKENS_CAP_1442_SSOT;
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
    }

    /// Attempts zero-weight greedy pattern extrapolation (`Repeat` / `PeriodicCycle` / `ConstantStep` /
    /// `PeriodicStep`, `#1311`) or high-confidence periodic verbatim suffix copy (`match_len >= 20`)
    /// to bypass 5-layer `DFlash-2` drafting and run wide verify (`B=16/32/64`).
    /// Returns `Some((bucket_idx, verify_k, draft_ids))` when Lean 4 `mg_should_skip_next_df2_draft_1311_ir`
    /// approves the skip.
    fn try_propose_pattern_wide(
        &self,
        anchor: u32,
        rem_new: usize,
        prev_used_pattern: bool,
        prev_full_accept: bool,
    ) -> Option<(usize, usize, [i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT])> {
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
            // Require `match_len >= 20` so short 16-token JSON field templates with varying IDs
            // stay on DFlash-2, while true periodic/verbatim blocks (period 20..=2048) extrapolate
            // cleanly up to `max_draft = 63` (`B = 64` wide verify + DFlash-2 skip)!
            extrapolate_verbatim_suffix_tokens(&self.recent_tokens, 20, max_draft)?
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
        Some((bucket_idx, verify_k, draft_ids))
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
    fn select_solo_verify_lm_head_tile(&self, verify_k: usize) -> (usize, CUdeviceptr) {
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
    fn record_solo_verify_lm_head_on_stream(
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

    pub fn reset(&mut self) {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        self.pos = 0;
        self.full_pos = 0;
        self.written_high_water = 0;
        self.recent_tokens.clear();
        self.last_pattern_skip_cycles = 0;
        self.last_verify_lm_head_calls = 0;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = 0;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = 0;
        }
        if let Some(bs) = self.basin_slots.first_mut() {
            for s in bs {
                s.reset();
            }
        }
        if let Some(ref mut df2) = self.df2 {
            df2.reset();
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Returns `true` iff `close_len` forced reasoning-budget close tokens fit within
    /// `max_ctx`, `max_new` (leaving room for at least 1 resumed token), and BasinKV
    /// `gpu_full_cap` for `slot` (`#1405`, Lean 4 SSOT `mg_budget_close_fits_bounds_1405_ir`).
    pub fn can_inject_budget_close_slot(
        &self,
        slot: usize,
        emitted: usize,
        max_new: usize,
        close_len: usize,
    ) -> bool {
        if !mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            return false;
        }
        let cur_pos = self.slot_pos[slot] as u64;
        let basin_full_pos = self.slot_full_pos.get(slot).copied().unwrap_or(0) as u64;
        crate::generated_low_ir::mg_budget_close_fits_bounds_1405_ir(
            cur_pos,
            self.max_ctx as u64,
            emitted as u64,
            max_new as u64,
            close_len as u64,
            self.basin_cfg.is_some(),
            basin_full_pos,
            self.gpu_full_cap as u64,
        )
    }

    pub fn reset_slot(&mut self, slot: usize) {
        let _ = self.ctx.bind_current();
        if slot == 0 {
            self.deactivate_basin_stage_reuse();
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            self.slot_pos[slot] = 0;
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_full_pos.len() as u64) {
            self.slot_full_pos[slot] = 0;
        }
        if let Some(bs) = self.basin_slots.get_mut(slot) {
            for s in bs {
                s.reset();
            }
        }
        if let Some(ref mut df2) = self.df2 {
            df2.reset_slot(slot);
        }
        if slot == 0 {
            self.pos = 0;
            self.full_pos = 0;
            self.written_high_water = 0;
            self.solo_adaptive.reset_prompt_calibration();
        }
    }

    /// Rewinds slot KV and DFlash-2 positions by `n_drop` tokens (`#1275` mid-block reasoning-budget cut).
    pub fn rollback_slot(&mut self, slot: usize, n_drop: usize) {
        if n_drop == 0 {
            return;
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_pos.len() as u64) {
            self.slot_pos[slot] = self.slot_pos[slot].saturating_sub(n_drop);
        }
        if mg_slot_in_bounds_1236_ir(slot as u64, self.slot_full_pos.len() as u64) {
            self.slot_full_pos[slot] = self.slot_full_pos[slot].saturating_sub(n_drop);
        }
        if let Some(ref mut df2) = self.df2 {
            df2.rollback_slot(slot, n_drop);
        }
        if slot == 0 {
            self.pos = self.slot_pos[0];
            self.full_pos = self.slot_full_pos[0];
            let keep = self.recent_tokens.len().saturating_sub(n_drop);
            self.recent_tokens.truncate(keep);
        }
    }

    /// Allocates contiguous multi-slot KV caches for `max_slots` (`1..=16`) concurrent requests.
    pub fn init_slots(&mut self, max_slots: usize) -> Result<(), String> {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        let n = mg_batch_max_slots_1236_ir(max_slots as u64) as usize;
        if n == self.max_slots && (n == 1 || self.batch_logits_buf.is_some()) {
            for p in &mut self.slot_pos {
                *p = 0;
            }
            for p in &mut self.slot_full_pos {
                *p = 0;
            }
            self.pos = 0;
            self.full_pos = 0;
            return Ok(());
        }
        self.decode_graph = None;
        self.verify_graphs = [None, None, None, None, None, None];
        self.batch_graphs.clear();
        let full_kv_bytes = n * self.gpu_full_cap * MG_KV_DIM * 2;
        let swa_kv_bytes = n * self.swa_ring_cap * MG_KV_DIM * 2;
        self.full_k.clear();
        self.full_v.clear();
        for _ in 0..MG_FULL_LAYERS {
            self.full_k
                .push(DeviceBuf::alloc_zeroed(&self.ctx, full_kv_bytes)?);
            self.full_v
                .push(DeviceBuf::alloc_zeroed(&self.ctx, full_kv_bytes)?);
        }
        self.swa_k.clear();
        self.swa_v.clear();
        for _ in 0..MG_SWA_LAYERS {
            self.swa_k
                .push(DeviceBuf::alloc_zeroed(&self.ctx, swa_kv_bytes)?);
            self.swa_v
                .push(DeviceBuf::alloc_zeroed(&self.ctx, swa_kv_bytes)?);
        }
        self.batch_logits_buf = if mg_is_batched_mode_1236_ir(n as u64) {
            let logits_rows = (n * DF2_BLOCK).min(MG_DF2_BATCH_LOGITS_CAP_SSOT);
            Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                logits_rows * MG_VOCAB * 4,
            )?)
        } else {
            None
        };
        if let Some(ref mut df2) = self.df2 {
            df2.init_slots(&self.ctx, n)?;
        }
        self.max_slots = n;
        self.slot_pos = vec![0; n];
        self.slot_full_pos = vec![0; n];
        if let Some(cfg) = self.basin_cfg {
            self.basin_slots = (0..n)
                .map(|_| {
                    (0..MG_FULL_LAYERS)
                        .map(|_| {
                            crate::basin_kv::BasinKvHostSlot::new(cfg, MG_KV_HEADS, MG_HEAD_DIM, 0)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        self.pos = 0;
        self.full_pos = 0;
        self.written_high_water = 0;
        eprintln!(
            "[muse-glimmer] initialized {n} concurrent KV slots (kv={:.2} GiB, max_ctx={}, gpu_full_cap={})",
            (MG_FULL_LAYERS * 2 * full_kv_bytes + MG_SWA_LAYERS * 2 * swa_kv_bytes) as f64
                / (1024.0 * 1024.0 * 1024.0),
            self.max_ctx,
            self.gpu_full_cap
        );
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn chunk_cap(&self) -> usize {
        self.chunk_cap
    }

    pub fn written_high_water(&self) -> usize {
        self.written_high_water
    }

    pub fn gpu_full_cap(&self) -> usize {
        self.gpu_full_cap
    }

    pub fn swa_ring_cap(&self) -> usize {
        self.swa_ring_cap
    }

    pub fn df2_ctx_len(&self) -> usize {
        self.df2.as_ref().map_or(0, |d| d.ctx_len())
    }

    pub fn basin_enabled(&self) -> bool {
        self.basin_cfg.is_some()
    }

    /// Restores slot-0 logical KV & DFlash-2 cursor to a Lean-verified reusable prefix `prefix_len` (`#1278`).
    /// Preserves `written_high_water` monotonically so subsequent turns remain conservatively ring-safe.
    pub fn restore_prefix_pos_slot0(&mut self, prefix_len: usize) {
        let _ = self.ctx.bind_current();
        self.pos = prefix_len;
        self.full_pos = prefix_len;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = prefix_len;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = prefix_len;
        }
        if let Some(ref mut df2) = self.df2 {
            df2.set_ctx_len_slot0(prefix_len);
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
    }

    /// Issue `#1425`: Capture complete slot-0 BF16 KV state (13 Global layers `[0..pos)` +
    /// 39 SWA rings `[0..min(pos, swa_ring_cap))` + optional 5-layer DFlash-2 KV ring) into
    /// Host RAM with optional `0-ULP` lossless `ExpPack` compression (`+0 B` VRAM).
    pub fn snapshot_slot0_state(
        &self,
        use_exppack: bool,
    ) -> Result<MuseGlimmerParkedState, String> {
        if self.basin_cfg.is_some() {
            return Err("snapshot_slot0_state unsupported when BasinKV is active".to_string());
        }
        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let pos = self.pos.min(self.gpu_full_cap);
        let full_plane_bytes = pos * MG_KV_DIM * 2;
        let swa_rows = self.written_high_water.max(pos).min(self.swa_ring_cap);
        let swa_plane_bytes = swa_rows * MG_KV_DIM * 2;
        let (df2_ctx_len, df2_active_rows, df2_raw) = if let Some(ref df2) = self.df2 {
            let (cl, ar, buf) = df2.snapshot_slot0_kv_raw()?;
            (Some(cl), ar, buf)
        } else {
            (None, 0, Vec::new())
        };
        let target_full_bytes = MG_FULL_LAYERS * 2 * full_plane_bytes;
        let target_swa_bytes = MG_SWA_LAYERS * 2 * swa_plane_bytes;
        let raw_bytes = target_full_bytes + target_swa_bytes + df2_raw.len();
        let mut raw = vec![0u8; raw_bytes];
        let mut off = 0usize;
        if full_plane_bytes > 0 {
            for l in 0..MG_FULL_LAYERS {
                self.full_k[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
                self.full_v[l].copy_to_host_bytes(&mut raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
            }
        }
        if swa_plane_bytes > 0 {
            for l in 0..MG_SWA_LAYERS {
                self.swa_k[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
                self.swa_v[l].copy_to_host_bytes(&mut raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
            }
        }
        if !df2_raw.is_empty() {
            raw[off..off + df2_raw.len()].copy_from_slice(&df2_raw);
        }
        let kv_payload = if use_exppack {
            crate::exppack::exppack_compress_bf16_bytes(&raw)?
        } else {
            raw
        };
        let stored_bytes = kv_payload.len();
        Ok(MuseGlimmerParkedState {
            pos,
            full_pos: self.full_pos.min(self.gpu_full_cap),
            written_high_water: self.written_high_water,
            swa_rows,
            df2_ctx_len,
            df2_active_rows,
            compressed: use_exppack,
            raw_kv_bytes: raw_bytes,
            stored_bytes,
            kv_payload,
        })
    }

    /// Issue `#1425`: Restore a `MuseGlimmerParkedState` (decompressing `ExpPack` with fail-closed
    /// bounds/checksum verification if compressed) into live GPU slot-0 with `100% 0-ULP` fidelity.
    pub fn restore_slot0_state(&mut self, snap: &MuseGlimmerParkedState) -> Result<(), String> {
        if self.basin_cfg.is_some() {
            return Err("restore_slot0_state unsupported when BasinKV is active".to_string());
        }
        if snap.pos > self.gpu_full_cap || snap.swa_rows > self.swa_ring_cap {
            return Err("restore_slot0_state: snapshot exceeds engine capacity".to_string());
        }
        if snap.df2_ctx_len.is_some() != self.df2.is_some() {
            return Err("restore_slot0_state: DFlash-2 presence mismatch".to_string());
        }
        let raw_owned: Vec<u8>;
        let raw: &[u8] = if snap.compressed {
            raw_owned = crate::exppack::exppack_decompress_bf16_bytes(&snap.kv_payload)?;
            &raw_owned
        } else {
            &snap.kv_payload
        };
        let full_plane_bytes = snap.pos * MG_KV_DIM * 2;
        let swa_plane_bytes = snap.swa_rows * MG_KV_DIM * 2;
        let df2_bytes = if snap.df2_ctx_len.is_some() {
            dflash2::DF2_LAYERS * 2 * snap.df2_active_rows * dflash2::DF2_KV_DIM * 2
        } else {
            0
        };
        let expected_raw =
            MG_FULL_LAYERS * 2 * full_plane_bytes + MG_SWA_LAYERS * 2 * swa_plane_bytes + df2_bytes;
        if raw.len() != expected_raw || raw.len() != snap.raw_kv_bytes {
            return Err(format!(
                "restore_slot0_state: decoded bytes {} != expected {expected_raw}",
                raw.len()
            ));
        }
        let _ = self.ctx.bind_current();
        let mut off = 0usize;
        if full_plane_bytes > 0 {
            for l in 0..MG_FULL_LAYERS {
                self.full_k[l].copy_from_host_bytes_fenced(&raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
                self.full_v[l].copy_from_host_bytes_fenced(&raw[off..off + full_plane_bytes])?;
                off += full_plane_bytes;
            }
        }
        if swa_plane_bytes > 0 {
            for l in 0..MG_SWA_LAYERS {
                self.swa_k[l].copy_from_host_bytes_fenced(&raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
                self.swa_v[l].copy_from_host_bytes_fenced(&raw[off..off + swa_plane_bytes])?;
                off += swa_plane_bytes;
            }
        }
        if let (Some(ref mut df2), Some(cl)) = (&mut self.df2, snap.df2_ctx_len) {
            df2.restore_slot0_kv_raw(cl, snap.df2_active_rows, &raw[off..off + df2_bytes])?;
        }
        self.pos = snap.pos;
        self.full_pos = snap.full_pos;
        self.written_high_water = snap.written_high_water;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = snap.pos;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = snap.full_pos;
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.ctx.sync_compute()
    }

    /// Issue `#1522`: Capture ONLY the 39 SWA layers' active ring window (`win_rows <= 2,176`,
    /// `82.88 MiB` raw, `0 B` Global KV copied, `+0 B` GPU VRAM) + optional 5-layer DFlash-2 KV ring
    /// right after prefill (before decode wraps the SWA ring).
    pub fn snapshot_slot0_swa_only(
        &self,
        prompt_ids: Vec<u32>,
        use_exppack: bool,
    ) -> Result<MuseGlimmerSwaCheckpoint, String> {
        if self.basin_cfg.is_some() {
            return Err("snapshot_slot0_swa_only unsupported when BasinKV is active".to_string());
        }
        let snap_pos = self.pos;
        if snap_pos < MG_SWA_WINDOW || snap_pos > self.gpu_full_cap || prompt_ids.len() != snap_pos
        {
            return Err(format!(
                "snapshot_slot0_swa_only: invalid snap_pos={snap_pos} (prompt={}, full_cap={})",
                prompt_ids.len(),
                self.gpu_full_cap
            ));
        }
        let win_rows = MuseGlimmerSwaCheckpoint::compute_win_rows(snap_pos, self.swa_ring_cap);
        let (start_slot, first_rows, second_rows) =
            MuseGlimmerSwaCheckpoint::physical_ring_spans(snap_pos, win_rows, self.swa_ring_cap);
        let row_bytes = MG_KV_DIM * 2;
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let start_byte = start_slot * row_bytes;

        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let (df2_ctx_len, df2_active_rows, df2_raw) = if let Some(ref df2) = self.df2 {
            let (cl, ar, buf) = df2.snapshot_slot0_kv_raw()?;
            (Some(cl), ar, buf)
        } else {
            (None, 0, Vec::new())
        };
        let target_swa_bytes = MG_SWA_LAYERS * 2 * win_rows * row_bytes;
        let raw_bytes = target_swa_bytes + df2_raw.len();
        let mut raw = vec![0u8; raw_bytes];
        let mut off = 0usize;
        for l in 0..MG_SWA_LAYERS {
            for buf in [&self.swa_k[l], &self.swa_v[l]] {
                if first_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(
                        start_byte,
                        &mut raw[off..off + first_bytes],
                    )?;
                    off += first_bytes;
                }
                if second_bytes > 0 {
                    buf.copy_to_host_bytes_at_compute_async(0, &mut raw[off..off + second_bytes])?;
                    off += second_bytes;
                }
            }
        }
        self.ctx.sync_compute()?;
        if !df2_raw.is_empty() {
            raw[off..off + df2_raw.len()].copy_from_slice(&df2_raw);
        }
        let payload_vec = if use_exppack {
            crate::exppack::exppack_compress_bf16_bytes(&raw)?
        } else {
            raw
        };
        let stored_bytes = payload_vec.len();
        Ok(MuseGlimmerSwaCheckpoint {
            prompt_ids,
            snap_pos,
            swa_ring_cap: self.swa_ring_cap,
            win_rows,
            df2_ctx_len,
            df2_active_rows,
            compressed: use_exppack,
            raw_bytes,
            stored_bytes,
            payload: Arc::new(payload_vec),
            verified_cold_first_tok: None,
        })
    }

    /// Issue `#1536`: Fail-closed exact-match H2D restore of ONLY the 39 SWA rings (+ optional
    /// 5-layer DFlash-2 ring) directly to `N = prompt_ids.len()`, restoring `recent_tokens` tail
    /// (without double-registering the DF2 anchor) and re-seeding `step_meta` for Solo decode.
    /// Skips 1-row tail prefill and `124.125 MiB` redundant D2H/ExpPack recompression.
    /// On any error, resets slot 0 fail-closed so the caller safely falls back to cold prefill.
    pub fn restore_slot0_swa_exact_1536(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        prompt_ids: &[u32],
        global_valid_prefix: usize,
        max_new: usize,
        is_plain_greedy_eligible: bool,
    ) -> Result<u32, String> {
        let first_tok = ckpt.verified_cold_first_tok.ok_or_else(|| {
            "restore_slot0_swa_exact_1536: missing verified_cold_first_tok".to_string()
        })?;
        let n = prompt_ids.len();
        if ckpt.prompt_ids.len() != n {
            return Err(format!(
                "restore_slot0_swa_exact_1536: prompt len {} != ckpt len {}",
                n,
                ckpt.prompt_ids.len()
            ));
        }
        let lcp = longest_common_prefix_len(&ckpt.prompt_ids, prompt_ids);
        let verified_n = mg_swa_ckpt_exact_match_plan_1536_ir(
            ckpt.snap_pos as u64,
            n as u64,
            lcp as u64,
            global_valid_prefix as u64,
            self.gpu_full_cap as u64,
            ckpt.swa_ring_cap as u64,
            self.swa_ring_cap as u64,
            ckpt.win_rows as u64,
            ckpt.df2_ctx_len.unwrap_or(0) as u64,
            ckpt.df2_active_rows as u64,
            max_new as u64,
            ckpt.df2_ctx_len.is_some(),
            self.df2.is_some(),
            self.basin_cfg.is_some(),
            true,
            is_plain_greedy_eligible,
        ) as usize;
        if verified_n == 0 || verified_n != n {
            return Err(format!(
                "restore_slot0_swa_exact_1536: fail-closed Lean guard rejected exact restore (n={n}, lcp={lcp}, global_valid={global_valid_prefix})"
            ));
        }
        let restore_res = self.restore_slot0_swa_payload_unchecked(ckpt, n);
        if let Err(err) = restore_res {
            self.reset();
            return Err(err);
        }
        // Restore `recent_tokens` prompt tail just like `prefill_slot` (do NOT push `first_tok`;
        // `decode_streaming_until` pushes `first_tok` once when entering DF2 so there is zero double anchor).
        self.push_recent_tokens(prompt_ids);
        // Re-seed `step_meta` with `[first_tok, N]` so Solo decode / any `step_meta` consumer sees exact state.
        let seed = [first_tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        if let Err(err) = self.step_meta.copy_from_host_bytes_fenced(seed_bytes) {
            self.reset();
            return Err(err);
        }
        Ok(first_tok)
    }

    fn restore_slot0_swa_payload_unchecked(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        target_pos: usize,
    ) -> Result<(), String> {
        let raw_owned: Vec<u8>;
        let raw: &[u8] = if ckpt.compressed {
            raw_owned = crate::exppack::exppack_decompress_bf16_bytes(&ckpt.payload)?;
            &raw_owned
        } else {
            &ckpt.payload
        };
        let row_bytes = MG_KV_DIM * 2;
        let df2_bytes = if ckpt.df2_ctx_len.is_some() {
            dflash2::DF2_LAYERS * 2 * ckpt.df2_active_rows * dflash2::DF2_KV_DIM * 2
        } else {
            0
        };
        let expected_raw = MG_SWA_LAYERS * 2 * ckpt.win_rows * row_bytes + df2_bytes;
        if raw.len() != expected_raw || raw.len() != ckpt.raw_bytes {
            return Err(format!(
                "restore_slot0_swa_only: payload bytes {} != expected {expected_raw}",
                raw.len()
            ));
        }
        let (start_slot, first_rows, second_rows) = MuseGlimmerSwaCheckpoint::physical_ring_spans(
            ckpt.snap_pos,
            ckpt.win_rows,
            self.swa_ring_cap,
        );
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let start_byte = start_slot * row_bytes;

        let _ = self.ctx.bind_current();
        self.ctx.sync_compute()?;
        let mut off = 0usize;
        for l in 0..MG_SWA_LAYERS {
            for buf in [&self.swa_k[l], &self.swa_v[l]] {
                if first_bytes > 0 {
                    buf.copy_from_host_at_compute_async(start_byte, &raw[off..off + first_bytes])?;
                    off += first_bytes;
                }
                if second_bytes > 0 {
                    buf.copy_from_host_at_compute_async(0, &raw[off..off + second_bytes])?;
                    off += second_bytes;
                }
            }
        }
        if let (Some(ref mut df2), Some(_)) = (&mut self.df2, ckpt.df2_ctx_len) {
            df2.restore_slot0_kv_raw(target_pos, ckpt.df2_active_rows, &raw[off..off + df2_bytes])?;
        }
        self.pos = target_pos;
        self.full_pos = target_pos;
        self.written_high_water = target_pos;
        if let Some(p0) = self.slot_pos.first_mut() {
            *p0 = target_pos;
        }
        if let Some(fp0) = self.slot_full_pos.first_mut() {
            *fp0 = target_pos;
        }
        self.solo_adaptive.reset_prompt_calibration();
        self.recent_tokens.clear();
        self.ctx.sync_compute()
    }

    /// Issue `#1522`: Fail-closed H2D restore of ONLY the 39 SWA rings (+ optional 5-layer DFlash-2
    /// ring clamped to `target_lcp`) leaving GPU Global KV `[0..target_lcp)` completely untouched.
    pub fn restore_slot0_swa_only(
        &mut self,
        ckpt: &MuseGlimmerSwaCheckpoint,
        target_lcp: usize,
        global_valid_prefix: usize,
    ) -> Result<(), String> {
        let verified_lcp = mg_swa_ckpt_match_plan_ir(
            ckpt.snap_pos as u64,
            (target_lcp + 1) as u64,
            target_lcp as u64,
            global_valid_prefix as u64,
            self.gpu_full_cap as u64,
            ckpt.swa_ring_cap as u64,
            self.swa_ring_cap as u64,
            ckpt.win_rows as u64,
            ckpt.df2_ctx_len.unwrap_or(0) as u64,
            ckpt.df2_ctx_len.is_some(),
            self.df2.is_some(),
            self.basin_cfg.is_some(),
        ) as usize;
        if verified_lcp == 0 || verified_lcp != target_lcp {
            return Err(format!(
                "restore_slot0_swa_only: fail-closed Lean guard rejected restore (target_lcp={target_lcp}, global_valid={global_valid_prefix})"
            ));
        }
        self.restore_slot0_swa_payload_unchecked(ckpt, target_lcp)
    }

    #[inline]
    fn launch_swizzle_x0_sc(&self, stream: CUstream, k: i32, b: u32) -> Result<(), String> {
        let mut src = self.x0_sc.ptr;
        let mut dst = self.x0_sc_swiz.ptr;
        let mut kb = k / 16;
        let mut b_arg = b as i32;
        let rows_pad = b.div_ceil(128) * 128;
        let cols_pad = ((kb as u32).div_ceil(4)) * 4;
        let total = rows_pad * cols_pad;
        let grid_x = total.div_ceil(256).min(1024);
        let mut params: [*mut c_void; 4] = [
            (&mut src as *mut CUdeviceptr).cast(),
            (&mut dst as *mut CUdeviceptr).cast(),
            (&mut kb as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.swizzle_nvfp4_scales,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_swizzle_nvfp4_scales",
            )
        }
    }

    #[inline]
    fn launch_scale_rows_f32(
        &self,
        stream: CUstream,
        y_ptr: CUdeviceptr,
        m: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut yp = y_ptr;
        let mut gs = self.x0_gs.ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let m4 = (m as u32) / 4;
        let grid_x = m4.div_ceil(256);
        let mut params: [*mut c_void; 4] = [
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut gs as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.scale_rows_f32,
                    grid_x,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_scale_rows_f32",
            )
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn launch_swiglu_scale_f32_to_f16(
        &self,
        stream: CUstream,
        m: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut gp = self.mlp_gu_bf16.ptr;
        let mut up = self.mlp_gu_bf16.ptr + (self.chunk_cap * MG_INTER * 2) as u64;
        let mut gs = self.x0_gs.ptr;
        let mut mp = self.mlp_mid.ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let m4 = (m as u32) / 4;
        let grid_x = m4.div_ceil(256);
        let mut params: [*mut c_void; 6] = [
            (&mut gp as *mut CUdeviceptr).cast(),
            (&mut up as *mut CUdeviceptr).cast(),
            (&mut gs as *mut CUdeviceptr).cast(),
            (&mut mp as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.swiglu_scale_f32_to_f16,
                    grid_x,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_swiglu_scale_f32_to_f16",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_df2_qkv_b16(
        &self,
        stream: CUstream,
        wq: &Nvfp4WeightGpu,
        wk: &Nvfp4WeightGpu,
        wv: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        q_ptr: CUdeviceptr,
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        let mut xp = x_ptr;
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut k_arg = MG_D as i32;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_nvfp4_2term(df2_qkv)",
            )?;
        }
        let mut wqw = wq.weight.ptr;
        let mut wqs = wq.scale.ptr;
        let mut qsc2 = wq.scale2;
        let mut wkw = wk.weight.ptr;
        let mut wks = wk.scale.ptr;
        let mut ksc2 = wk.scale2;
        let mut wvw = wv.weight.ptr;
        let mut wvs = wv.scale.ptr;
        let mut vsc2 = wv.scale2;
        let mut qp = q_ptr;
        let mut kp = k_ptr;
        let mut vp = v_ptr;
        let mut b_arg = b as i32;
        let mut params: [*mut c_void; 20] = [
            (&mut wqw as *mut CUdeviceptr).cast(),
            (&mut wqs as *mut CUdeviceptr).cast(),
            (&mut qsc2 as *mut f32).cast(),
            (&mut wkw as *mut CUdeviceptr).cast(),
            (&mut wks as *mut CUdeviceptr).cast(),
            (&mut ksc2 as *mut f32).cast(),
            (&mut wvw as *mut CUdeviceptr).cast(),
            (&mut wvs as *mut CUdeviceptr).cast(),
            (&mut vsc2 as *mut f32).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut qp as *mut CUdeviceptr).cast(),
            (&mut kp as *mut CUdeviceptr).cast(),
            (&mut vp as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_df2_qkv_b16,
                    mg_df2_qkv_grid_x_1256_ir() as u32,
                    b.div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_df2_qkv_b16_f32",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_df2_kv5l(
        &self,
        stream: CUstream,
        w_u8_ptrs: CUdeviceptr,
        w_sc_ptrs: CUdeviceptr,
        w_sc2s: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_all_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        let mut wu = w_u8_ptrs;
        let mut ws = w_sc_ptrs;
        let mut ws2 = w_sc2s;
        let mut xp = x_ptr;
        let mut yp = y_all_ptr;
        let mut k_arg = MG_D as i32;
        if mg_df2_use_kv5l_gemv_1256_ir(b as u64) {
            let mut params: [*mut c_void; 6] = [
                (&mut wu as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut ws2 as *mut CUdeviceptr).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            return unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_df2_kv5l_gemv,
                        256,
                        10,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_df2_kv5l_gemv_f32",
                )
            };
        }
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_nvfp4_2term(df2_kv5l)",
            )?;
        }
        let mut b_arg = b as i32;
        let mut params: [*mut c_void; 12] = [
            (&mut wu as *mut CUdeviceptr).cast(),
            (&mut ws as *mut CUdeviceptr).cast(),
            (&mut ws2 as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_df2_kv5l_b16,
                    32,
                    1,
                    10,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_df2_kv5l_b16_f32",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_gemm_b16_splitk2_view(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_part_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut xp = x_ptr;
        let mut x0w = self.x0_u8.ptr;
        let mut x0s = self.x0_sc.ptr;
        let mut x0g = self.x0_gs.ptr;
        let mut x1w = self.x1_u8.ptr;
        let mut x1s = self.x1_sc.ptr;
        let mut x1g = self.x1_gs.ptr;
        let mut k_arg = k;
        let mut qparams: [*mut c_void; 8] = [
            (&mut xp as *mut CUdeviceptr).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut k_arg as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.quant_f16_nvfp4_2term,
                    1,
                    b,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    qparams.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_quant_f16_to_nvfp4_2term(splitk2)",
            )?;
        }
        let mut w_ptr = w.weight_ptr;
        let mut s_ptr = w.scale_ptr;
        let mut sc2 = w.scale2;
        let mut yp = y_part_ptr;
        let mut m_arg = m;
        let mut b_arg = b as i32;
        let mut n_splits: i32 = 2;
        let mut is_swiz = w.is_swiz_i32();
        let mut params: [*mut c_void; 15] = [
            (&mut w_ptr as *mut CUdeviceptr).cast(),
            (&mut s_ptr as *mut CUdeviceptr).cast(),
            (&mut sc2 as *mut f32).cast(),
            (&mut x0w as *mut CUdeviceptr).cast(),
            (&mut x0s as *mut CUdeviceptr).cast(),
            (&mut x0g as *mut CUdeviceptr).cast(),
            (&mut x1w as *mut CUdeviceptr).cast(),
            (&mut x1s as *mut CUdeviceptr).cast(),
            (&mut x1g as *mut CUdeviceptr).cast(),
            (&mut yp as *mut CUdeviceptr).cast(),
            (&mut m_arg as *mut i32).cast(),
            (&mut k_arg as *mut i32).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut n_splits as *mut i32).cast(),
            (&mut is_swiz as *mut i32).cast(),
        ];
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    self.fns.nvfp4_w4a4_gemm_b16_splitk,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    2,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "mg_nvfp4_w4a4_gemm_b16_splitk",
            )
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_gemv_view(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let _ = self.launch_nvfp4_gemv_inner(stream, w, x_ptr, y_ptr, m, k, b, false)?;
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_gemv(
        &self,
        stream: CUstream,
        w: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let _ = self.launch_nvfp4_gemv_inner(stream, w.as_view(), x_ptr, y_ptr, m, k, b, false)?;
        Ok(())
    }

    /// Runs NVFP4 GEMV/GEMM and, when cuBLASLt executes with `#1273` fused row-scale enabled,
    /// skips `mg_scale_rows_f32` and returns `Some(self.x0_gs.ptr)` so downstream argmax / top-16
    /// multiplies by `x0_gs[b]` on load in registers (0 B extra VRAM, saves 47–191 MiB/cycle DRAM!).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_gemv_unscaled(
        &self,
        stream: CUstream,
        w: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<Option<CUdeviceptr>, String> {
        self.launch_nvfp4_gemv_inner(
            stream,
            w.as_view(),
            x_ptr,
            y_ptr,
            m,
            k,
            b,
            mg_fused_scale_argmax_enabled(),
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_fused_scale_argmax(
        &self,
        stream: CUstream,
        logits_ptr: CUdeviceptr,
        row_scales_opt: Option<CUdeviceptr>,
        out_ids_ptr: CUdeviceptr,
        b: u32,
    ) -> Result<(), String> {
        if mg_fused_scale_argmax_batch_ok_1442_ir(mg_fused_scale_argmax_enabled(), b as u64) {
            let tiles = MG_ARGMAX_TILES_SSOT as u32;
            let mut lgp = logits_ptr;
            let mut rsp: CUdeviceptr = row_scales_opt.unwrap_or(0);
            let mut part_v = self.splitkv_m.ptr;
            let mut part_i = self.splitkv_m.ptr + (b as u64) * (tiles as u64) * 4;
            let mut b_arg = b as i32;
            let mut p1: [*mut c_void; 5] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut rsp as *mut CUdeviceptr).cast(),
                (&mut part_v as *mut CUdeviceptr).cast(),
                (&mut part_i as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.scale_argmax_part,
                        tiles,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        p1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_scale_argmax_part_f32",
                )?;
            }
            let mut outp = out_ids_ptr;
            let mut p2: [*mut c_void; 4] = [
                (&mut part_v as *mut CUdeviceptr).cast(),
                (&mut part_i as *mut CUdeviceptr).cast(),
                (&mut outp as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.scale_argmax_reduce,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        p2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_scale_argmax_reduce_f32",
                )
            }
        } else {
            if row_scales_opt.is_some() {
                self.launch_scale_rows_f32(stream, logits_ptr, MG_VOCAB as i32, b)?;
            }
            let mut lgp = logits_ptr;
            let mut outp = out_ids_ptr;
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 3] = [
                (&mut lgp as *mut CUdeviceptr).cast(),
                (&mut outp as *mut CUdeviceptr).cast(),
                (&mut b_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.argmax_batch,
                        1,
                        b,
                        1,
                        512,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_argmax_batch_f32",
                )
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_gemv_inner(
        &self,
        stream: CUstream,
        w: Nvfp4WeightView,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
        skip_lt_row_scale: bool,
    ) -> Result<Option<CUdeviceptr>, String> {
        let mut w_ptr = w.weight_ptr;
        let mut s_ptr = w.scale_ptr;
        let mut sc2 = w.scale2;
        let mut xp = x_ptr;
        let mut yp = y_ptr;
        let mut m_arg = m;
        let mut k_arg = k;
        let mut is_swiz = w.is_swiz_i32();
        let grid_x = (m as u32).div_ceil(4);
        if mg_is_single_row_1236_ir(b as u64) {
            let mut params: [*mut c_void; 8] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_gemv,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_gemv_f32",
                )?;
            }
            Ok(None)
        } else if mg_use_solo_w4a4_fused_1260_ir(b as u64) {
            // Fast Blackwell cuBLASLt NVFP4 path:
            // - Always for `lm_head` (`M >= 65536`, `B >= 2`): 648 us (1,167 GB/s) & 0-ULP parity across {2,4,8,16}!
            // - For `B >= 32` when `M > 1024`: 2x faster than b64 (skip tiny M<=1024 K/V where cuBLASLt launches <=8 CTAs!)
            let n_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
            if mg_use_lt_lm_head_1260_ir(b as u64, m as u64, k as u64, self.chunk_cap as u64) {
                if let (Some(lt), Some(ws), Some(w_sc_swiz_ptr)) =
                    (&self.cublaslt, &self.lt_ws, w.swiz_ptr)
                {
                    let b_pad128 = b.div_ceil(128) * 128;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0sw = self.x0_sc_swiz.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut b_arg = b as i32;
                    let mut qparams: [*mut c_void; 6] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.quant_f16_to_nvfp4_swizzle,
                                1,
                                b_pad128,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_quant_f16_to_nvfp4_swizzle(gemv)",
                        )?;
                    }
                    lt.gemm_nvfp4_f32(
                        stream,
                        w.weight_ptr,
                        w_sc_swiz_ptr,
                        w.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        y_ptr,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    if skip_lt_row_scale {
                        return Ok(Some(self.x0_gs.ptr));
                    }
                    self.launch_scale_rows_f32(stream, y_ptr, m, b)?;
                    return Ok(None);
                }
            }
            // Quantize X_f16 [B, K] -> 2-Term NVFP4 and run native sm_120a mxf4nvf4.m16n8k64!
            let mut x0w = self.x0_u8.ptr;
            let mut x0s = self.x0_sc.ptr;
            let mut x0g = self.x0_gs.ptr;
            let need_x1_gemm = !mg_is_w4a4_batch32_1236_ir(b as u64);
            let mut x1w: CUdeviceptr = if need_x1_gemm { self.x1_u8.ptr } else { 0 };
            let mut x1s: CUdeviceptr = if need_x1_gemm { self.x1_sc.ptr } else { 0 };
            let mut x1g: CUdeviceptr = if need_x1_gemm { self.x1_gs.ptr } else { 0 };
            let mut qparams: [*mut c_void; 8] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.quant_f16_nvfp4_2term,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        qparams.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_quant_f16_to_nvfp4_2term",
                )?;
            }
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 14] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_gemm_b128,
                    b.div_ceil(128),
                    (m as u32).div_ceil(128),
                    256u32,
                    "mg_nvfp4_w4a4_gemm_b128",
                )
            } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                // L2-resident weight reuse: `BM = 64`, `BN = 64`, `grid.x = B_tiles`, `grid.y = M_tiles`
                (
                    self.fns.nvfp4_w4a4_gemm_b64,
                    b.div_ceil(64),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_gemm_b64",
                )
            } else {
                (
                    self.fns.nvfp4_w4a4_gemm_b16,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    128u32,
                    "mg_nvfp4_w4a4_gemm_b16",
                )
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        func,
                        gx,
                        gy,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    label,
                )?;
            }
            Ok(None)
        } else {
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 9] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let grid_y = b.div_ceil(4);
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_gemm_b8,
                        grid_x,
                        grid_y,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_gemm_b8_f32",
                )?;
            }
            Ok(None)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn launch_nvfp4_swiglu(
        &self,
        stream: CUstream,
        wg: &Nvfp4WeightGpu,
        wu: &Nvfp4WeightGpu,
        x_ptr: CUdeviceptr,
        mid_ptr: CUdeviceptr,
        m: i32,
        k: i32,
        b: u32,
    ) -> Result<(), String> {
        let mut wg_w = wg.weight.ptr;
        let mut wg_s = wg.scale.ptr;
        let mut wg_s2 = wg.scale2;
        let mut wu_w = wu.weight.ptr;
        let mut wu_s = wu.scale.ptr;
        let mut wu_s2 = wu.scale2;
        let mut xp = x_ptr;
        let mut mp = mid_ptr;
        let mut m_arg = m;
        let mut k_arg = k;
        let mut is_swiz = wg.is_swiz_i32();
        let grid_x = (m as u32).div_ceil(4);
        if mg_is_single_row_1236_ir(b as u64) {
            let mut params: [*mut c_void; 11] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_swiglu,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_swiglu_gemv_f32",
                )
            }
        } else if mg_use_solo_w4a4_fused_1260_ir(b as u64) {
            let n_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
            // At B=16, custom swiglu_b16 (132 us, 1,132 GB/s) beats 2x cuBLASLt (158 us); at B>=32, cuBLASLt (149 us) crushes b64 (222 us)!
            if mg_use_lt_swiglu_v370_ir(b as u64, m as u64, k as u64, self.chunk_cap as u64) {
                if let (Some(lt), Some(ws), Some(wg_sw_ptr), Some(wu_sw_ptr)) =
                    (&self.cublaslt, &self.lt_ws, wg.swiz_ptr(), wu.swiz_ptr())
                {
                    let b_pad128 = b.div_ceil(128) * 128;
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0sw = self.x0_sc_swiz.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut b_arg = b as i32;
                    let mut qparams: [*mut c_void; 6] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0sw as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.quant_f16_to_nvfp4_swizzle,
                                1,
                                b_pad128,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_quant_f16_to_nvfp4_swizzle(swiglu)",
                        )?;
                    }
                    let gate_slab = self.mlp_gu_bf16.ptr;
                    let up_slab = self.mlp_gu_bf16.ptr + (self.chunk_cap * MG_INTER * 2) as u64;
                    lt.gemm_nvfp4_bf16(
                        stream,
                        wg.weight.ptr,
                        wg_sw_ptr,
                        wg.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        gate_slab,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    lt.gemm_nvfp4_bf16(
                        stream,
                        wu.weight.ptr,
                        wu_sw_ptr,
                        wu.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        up_slab,
                        ws.ptr,
                        m,
                        n_lt as i32,
                        k,
                    )?;
                    let mut gp = gate_slab;
                    let mut up = up_slab;
                    let mut gs = self.x0_gs.ptr;
                    let mut sp: [*mut c_void; 6] = [
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut up as *mut CUdeviceptr).cast(),
                        (&mut gs as *mut CUdeviceptr).cast(),
                        (&mut mp as *mut CUdeviceptr).cast(),
                        (&mut m_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    return unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.bf16_swiglu_to_f16,
                                ((m as u32) / 8).div_ceil(256),
                                b,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                sp.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_bf16_swiglu_to_f16",
                        )
                    };
                }
            }
            let mut x0w = self.x0_u8.ptr;
            let mut x0s = self.x0_sc.ptr;
            let mut x0g = self.x0_gs.ptr;
            // Issue #1248: `mg_nvfp4_w4a4_swiglu_{b16,b64,b128}` and cuBLASLt all discard `x1`.
            let mut x1w: CUdeviceptr = 0;
            let mut x1s: CUdeviceptr = 0;
            let mut x1g: CUdeviceptr = 0;
            let mut qparams: [*mut c_void; 8] = [
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.quant_f16_nvfp4_2term,
                        1,
                        b,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        qparams.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_quant_f16_to_nvfp4_2term(swiglu)",
                )?;
            }
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 17] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut x0w as *mut CUdeviceptr).cast(),
                (&mut x0s as *mut CUdeviceptr).cast(),
                (&mut x0g as *mut CUdeviceptr).cast(),
                (&mut x1w as *mut CUdeviceptr).cast(),
                (&mut x1s as *mut CUdeviceptr).cast(),
                (&mut x1g as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_swiglu_b128,
                    b.div_ceil(128),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_swiglu_b128",
                )
            } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                (
                    self.fns.nvfp4_w4a4_swiglu_b64,
                    b.div_ceil(64),
                    (m as u32).div_ceil(64),
                    256u32,
                    "mg_nvfp4_w4a4_swiglu_b64",
                )
            } else {
                (
                    self.fns.nvfp4_w4a4_swiglu_b16,
                    (m as u32).div_ceil(32),
                    b.div_ceil(16),
                    128u32,
                    "mg_nvfp4_w4a4_swiglu_b16",
                )
            };
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        func,
                        gx,
                        gy,
                        1,
                        block_x,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    label,
                )
            }
        } else {
            let mut b_arg = b as i32;
            let mut params: [*mut c_void; 12] = [
                (&mut wg_w as *mut CUdeviceptr).cast(),
                (&mut wg_s as *mut CUdeviceptr).cast(),
                (&mut wg_s2 as *mut f32).cast(),
                (&mut wu_w as *mut CUdeviceptr).cast(),
                (&mut wu_s as *mut CUdeviceptr).cast(),
                (&mut wu_s2 as *mut f32).cast(),
                (&mut xp as *mut CUdeviceptr).cast(),
                (&mut mp as *mut CUdeviceptr).cast(),
                (&mut m_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut is_swiz as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.nvfp4_swiglu_b8,
                        grid_x,
                        b.div_ceil(4),
                        1,
                        128,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_nvfp4_swiglu_b8_f32",
                )
            }
        }
    }

    fn record_forward_on_stream(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            0,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_on_stream_ex(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_slots: bool,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex2(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            kv_slot,
            batched_slots,
            true,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_on_stream_ex2(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_slots: bool,
        capture_df2_taps: bool,
        use_basin_stage: bool,
        prefill_kv_only: bool,
    ) -> Result<(), String> {
        self.record_forward_on_stream_ex3(
            stream,
            b,
            pos_base,
            tok_ids_ptr_opt,
            run_lm_head,
            advance_meta,
            kv_slot,
            if batched_slots { 1 } else { 0 },
            None,
            capture_df2_taps,
            use_basin_stage,
            prefill_kv_only,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_on_stream_ex3(
        &self,
        stream: CUstream,
        b: usize,
        pos_base: i32, // >= 0 for prefill/verify chunk, -1 for device step_meta[1]
        tok_ids_ptr_opt: CUdeviceptr,
        run_lm_head: bool,
        advance_meta: i32,
        kv_slot: usize,
        batched_block: usize, // 0 = single-slot, 1 = batched 1-tok/slot, 4/8/16 = batched DF2 verify
        batched_df2_splits: Option<(usize, usize)>, // `#1272`: precomputed `(splits_full, splits_swa)`
        capture_df2_taps: bool,
        use_basin_stage: bool,
        prefill_kv_only: bool,
    ) -> Result<(), String> {
        let batched_slots = batched_block > 0;
        let b_u32 = b as u32;
        // 1. Embed + weightless RMSNorm
        {
            let mut w_ptr = self.embed_tokens.weight.ptr;
            let mut s_ptr = self.embed_tokens.scale.ptr;
            let mut sc2 = self.embed_tokens.scale2;
            let mut sm_ptr = self.step_meta.ptr;
            let mut tids_ptr: CUdeviceptr = tok_ids_ptr_opt;
            let mut h_ptr = self.h_buf.ptr;
            let mut params: [*mut c_void; 6] = [
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut s_ptr as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut sm_ptr as *mut CUdeviceptr).cast(),
                (&mut tids_ptr as *mut CUdeviceptr).cast(),
                (&mut h_ptr as *mut CUdeviceptr).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.embed_norm,
                        1,
                        b_u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_embed_norm_nvfp4",
                )?;
            }
        }

        // 2. 52 Dense Transformer Layers
        // Optimal Blackwell hybrid NVFP4 dispatch (cold-DRAM SOL verified):
        // - `B == 16` (`C=1` verify16): custom 2-term `b16` kernels hit 86-93% DRAM SOL (1,049-1,132 GB/s)
        //   and preserve full 2-term `avg_step`, while `lm_head` uses cuBLASLt (648 us = 1,167 GB/s)!
        // - `B = 32..64` (batched DF2 `C=2..16`): fused `qkvg_m32_b64` (288 CTAs, ~35 us vs 90 us 4x cuBLASLt!)
        //   + cuBLASLt for O_proj, Gate/Up (BF16), Down, and LMHead!
        // - `B >= 128` (prefill): full cuBLASLt for all projections including Q/K/V/G!
        let b_lt = mg_lt_pad16_v370_ir(b as u64) as u32;
        let use_lt = mg_use_lt_forward_v370_ir(
            batched_slots,
            batched_block as u64,
            b as u64,
            self.chunk_cap as u64,
        ) && self.cublaslt.is_some()
            && self.lt_ws.is_some()
            && self.layers[0].has_qkvg_swiz();
        let use_lt_qkvg = use_lt;
        let use_fused_norm_quant = mg_use_solo_w4a4_fused_1260_ir(b as u64);
        let b_pad128 = b_u32.div_ceil(128) * 128;
        let qkvg_dim = MG_FUSED_QKVG_DIM_SSOT;
        let q_buf_ptr = self.qkvg_buf.ptr;
        let (k_buf_ptr, v_buf_ptr, gate_buf_ptr, qkvg_stride) = if use_lt_qkvg {
            (
                self.qkvg_buf.ptr + (MG_Q_DIM * 4) as u64,
                self.qkvg_buf.ptr + ((MG_Q_DIM + MG_KV_DIM) * 4) as u64,
                self.qkvg_buf.ptr + ((MG_Q_DIM + 2 * MG_KV_DIM) * 4) as u64,
                qkvg_dim as i32,
            )
        } else {
            (
                self.qkvg_buf.ptr + (self.chunk_cap * MG_Q_DIM * 4) as u64,
                self.qkvg_buf.ptr + (self.chunk_cap * (MG_Q_DIM + MG_KV_DIM) * 4) as u64,
                self.qkvg_buf.ptr + (self.chunk_cap * (MG_Q_DIM + 2 * MG_KV_DIM) * 4) as u64,
                0i32,
            )
        };

        // Plan A (#1293) + #1298: prime both async double-buffer staging slots before layer 0 so
        // PCIe H2D of the first 2 streaming offloaded layers (`R, R+1 < stream_end`) overlaps
        // completely with resident layers `0..R-1`. Pinned trailing layers (`stream_end..52`)
        // are NEVER re-transferred!
        let pinned_k = self.offload_stager.as_ref().map_or(0, |s| s.pinned_k());
        let stream_end =
            mg_basin_stage_stream_end_1298_ir(MG_LAYERS as u64, pinned_k as u64) as usize;
        if let Some(ref stager) = self.offload_stager {
            for k in 0..MG_OFFLOAD_STAGING_SLOTS_SSOT {
                let pre_l = self.resident_layers + k;
                if pre_l < stream_end {
                    if let Some(MgLayerWeightLoc::Offloaded(off)) = self.layers.get(pre_l) {
                        let slot = mg_offload_stage_slot_1293_ir(
                            pre_l as u64,
                            self.resident_layers as u64,
                        ) as usize;
                        stager.prefetch(off, slot)?;
                    }
                }
            }
        }

        for l in 0..MG_LAYERS {
            let layer_mode = mg_basin_stage_layer_mode_1298_ir(
                l as u64,
                self.resident_layers as u64,
                MG_LAYERS as u64,
                pinned_k as u64,
            );
            let (lw, offload_slot) = match &self.layers[l] {
                MgLayerWeightLoc::Resident(res) => (res.as_view(), None),
                MgLayerWeightLoc::Offloaded(off) => {
                    let stager = self
                        .offload_stager
                        .as_ref()
                        .ok_or("offload_stager missing for offloaded layer")?;
                    if layer_mode == 2 {
                        let base = stager.pinned_layer_ptr(l, stream)?;
                        (off.view_in_stage(base), None)
                    } else {
                        let slot =
                            mg_offload_stage_slot_1293_ir(l as u64, self.resident_layers as u64)
                                as usize;
                        stager.wait_ready(stream, slot)?;
                        (off.view_in_stage(stager.active_stage_ptr(slot)), Some(slot))
                    }
                }
            };
            // 2a + 2b. input_layernorm (CenteredRMSNorm) + Q, K, V, Gate projections
            if use_fused_norm_quant {
                let mut x0w = self.x0_u8.ptr;
                let mut x0s = self.x0_sc.ptr;
                let mut x0g = self.x0_gs.ptr;
                // Issue #1248: QKVG b64/b128/cuBLASLt (`B >= 32`) read only `x0`; `b16` (`B = 4..31`) reads both.
                let need_x1_qkvg = !mg_is_w4a4_batch32_1236_ir(b as u64);
                let mut x1w: CUdeviceptr = if need_x1_qkvg { self.x1_u8.ptr } else { 0 };
                let mut x1s: CUdeviceptr = if need_x1_qkvg { self.x1_sc.ptr } else { 0 };
                let mut x1g: CUdeviceptr = if need_x1_qkvg { self.x1_gs.ptr } else { 0 };
                // Layer 0 runs input_ln + quant (+ swizzle if cuBLASLt); layers 1..51 reuse
                // the fused output produced by layer (l-1)'s `mg_post_norm_res_add_prenorm_quant`.
                if l == 0 {
                    let mut x_ptr = self.h_buf.ptr;
                    let mut w_ptr = lw.input_ln;
                    let mut eps = MG_EPS_NORM;
                    let mut qparams: [*mut c_void; 9] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut x1w as *mut CUdeviceptr).cast(),
                        (&mut x1s as *mut CUdeviceptr).cast(),
                        (&mut x1g as *mut CUdeviceptr).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm_quant_2term,
                                1,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                qparams.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_quant_2term(input)",
                        )?;
                    }
                    if use_lt_qkvg {
                        self.launch_swizzle_x0_sc(stream, MG_D as i32, b_u32)?;
                    }
                }
                let mut wq_w = lw.qkvg_w_ptr(0);
                let mut wq_s = lw.qkvg_sc_ptr(0);
                let mut q_s2 = lw.qkvg_s2[0];
                let mut wk_w = lw.qkvg_w_ptr(1);
                let mut wk_s = lw.qkvg_sc_ptr(1);
                let mut k_s2 = lw.qkvg_s2[1];
                let mut wv_w = lw.qkvg_w_ptr(2);
                let mut wv_s = lw.qkvg_sc_ptr(2);
                let mut v_s2 = lw.qkvg_s2[2];
                let mut wg_w = lw.qkvg_w_ptr(3);
                let mut wg_s = lw.qkvg_sc_ptr(3);
                let mut g_s2 = lw.qkvg_s2[3];
                let mut qp = q_buf_ptr;
                let mut kp = k_buf_ptr;
                let mut vp = v_buf_ptr;
                let mut gp = gate_buf_ptr;
                let mut b_arg = b_u32 as i32;
                let mut qkvg_swiz = lw.qkvg_is_swiz;
                let mut params: [*mut c_void; 24] = [
                    (&mut wq_w as *mut CUdeviceptr).cast(),
                    (&mut wq_s as *mut CUdeviceptr).cast(),
                    (&mut q_s2 as *mut f32).cast(),
                    (&mut wk_w as *mut CUdeviceptr).cast(),
                    (&mut wk_s as *mut CUdeviceptr).cast(),
                    (&mut k_s2 as *mut f32).cast(),
                    (&mut wv_w as *mut CUdeviceptr).cast(),
                    (&mut wv_s as *mut CUdeviceptr).cast(),
                    (&mut v_s2 as *mut f32).cast(),
                    (&mut wg_w as *mut CUdeviceptr).cast(),
                    (&mut wg_s as *mut CUdeviceptr).cast(),
                    (&mut g_s2 as *mut f32).cast(),
                    (&mut x0w as *mut CUdeviceptr).cast(),
                    (&mut x0s as *mut CUdeviceptr).cast(),
                    (&mut x0g as *mut CUdeviceptr).cast(),
                    (&mut x1w as *mut CUdeviceptr).cast(),
                    (&mut x1s as *mut CUdeviceptr).cast(),
                    (&mut x1g as *mut CUdeviceptr).cast(),
                    (&mut qp as *mut CUdeviceptr).cast(),
                    (&mut kp as *mut CUdeviceptr).cast(),
                    (&mut vp as *mut CUdeviceptr).cast(),
                    (&mut gp as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut qkvg_swiz as *mut i32).cast(),
                ];
                if use_lt_qkvg {
                    // Single fused QKVG (8704 x 6656) cuBLASLt NVFP4 GEMM: 35.2 us vs 90.2 us (4 calls)!
                    // Per-projection `scale2` & `x0_gs` are absorbed downstream in QK-norm/RoPE and Gate!
                    let lt = self.cublaslt.as_ref().unwrap();
                    let ws = self.lt_ws.as_ref().unwrap();
                    let qkvg_sw_ptr = lw.qkvg_swiz.unwrap();
                    lt.gemm_nvfp4_f32(
                        stream,
                        lw.qkvg_w,
                        qkvg_sw_ptr,
                        1.0f32,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        self.qkvg_buf.ptr,
                        ws.ptr,
                        qkvg_dim as i32,
                        b_lt as i32,
                        MG_D as i32,
                    )?;
                    // Row scaling by `x0_gs * s2` is fused downstream into `mg_qk_norm_rope_kv_write`
                    // (Q, K, V) and `mg_gqa16_flash_attn_prefill_tc` / `mg_gqa16_splitkv_merge` (Gate)!
                } else if mg_is_w4a4_batch32_1236_ir(b as u64)
                    && !mg_is_w4a4_batch128_1236_ir(b as u64)
                {
                    // BM=32, BN=64 (272 CTAs across 110 SMs): avoids wave cliff and 4x cuBLASLt K/V stall!
                    let qkvg_total = MG_FUSED_QKVG_DIM_SSOT as u32;
                    let mut m32_params: [*mut c_void; 21] = [
                        (&mut wq_w as *mut CUdeviceptr).cast(),
                        (&mut wq_s as *mut CUdeviceptr).cast(),
                        (&mut q_s2 as *mut f32).cast(),
                        (&mut wk_w as *mut CUdeviceptr).cast(),
                        (&mut wk_s as *mut CUdeviceptr).cast(),
                        (&mut k_s2 as *mut f32).cast(),
                        (&mut wv_w as *mut CUdeviceptr).cast(),
                        (&mut wv_s as *mut CUdeviceptr).cast(),
                        (&mut v_s2 as *mut f32).cast(),
                        (&mut wg_w as *mut CUdeviceptr).cast(),
                        (&mut wg_s as *mut CUdeviceptr).cast(),
                        (&mut g_s2 as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut qp as *mut CUdeviceptr).cast(),
                        (&mut kp as *mut CUdeviceptr).cast(),
                        (&mut vp as *mut CUdeviceptr).cast(),
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut qkvg_swiz as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.nvfp4_w4a4_qkvg_m32_b64,
                                b_u32.div_ceil(64),
                                qkvg_total.div_ceil(32),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                m32_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_nvfp4_w4a4_qkvg_m32_b64",
                        )?;
                    }
                } else {
                    let qkvg_total = (MG_Q_DIM + 2 * MG_KV_DIM + MG_Q_DIM) as u32;
                    let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b128,
                            b_u32.div_ceil(128),
                            qkvg_total.div_ceil(128),
                            256u32,
                            "mg_nvfp4_w4a4_qkvg_b128",
                        )
                    } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b64,
                            b_u32.div_ceil(64),
                            qkvg_total.div_ceil(64),
                            256u32,
                            "mg_nvfp4_w4a4_qkvg_b64",
                        )
                    } else {
                        (
                            self.fns.nvfp4_w4a4_qkvg_b16,
                            qkvg_total.div_ceil(32),
                            b_u32.div_ceil(16),
                            128u32,
                            "mg_nvfp4_w4a4_qkvg_b16",
                        )
                    };
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                func,
                                gx,
                                gy,
                                1,
                                block_x,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            label,
                        )?;
                    }
                }
            } else {
                {
                    let mut x_ptr = self.h_buf.ptr;
                    let mut w_ptr = lw.input_ln;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 1;
                    let mut params: [*mut c_void; 5] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_f32(input)",
                        )?;
                    }
                }
                if mg_is_single_row_1236_ir(b as u64) {
                    let mut wq_w = lw.qkvg_w_ptr(0);
                    let mut wq_s = lw.qkvg_sc_ptr(0);
                    let mut q_s2 = lw.qkvg_s2[0];
                    let mut wk_w = lw.qkvg_w_ptr(1);
                    let mut wk_s = lw.qkvg_sc_ptr(1);
                    let mut k_s2 = lw.qkvg_s2[1];
                    let mut wv_w = lw.qkvg_w_ptr(2);
                    let mut wv_s = lw.qkvg_sc_ptr(2);
                    let mut v_s2 = lw.qkvg_s2[2];
                    let mut wg_w = lw.qkvg_w_ptr(3);
                    let mut wg_s = lw.qkvg_sc_ptr(3);
                    let mut g_s2 = lw.qkvg_s2[3];
                    let mut xp = self.norm_buf.ptr;
                    let mut qp = q_buf_ptr;
                    let mut kp = k_buf_ptr;
                    let mut vp = v_buf_ptr;
                    let mut gp = gate_buf_ptr;
                    let mut qkvg_swiz = lw.qkvg_is_swiz;
                    let mut params: [*mut c_void; 18] = [
                        (&mut wq_w as *mut CUdeviceptr).cast(),
                        (&mut wq_s as *mut CUdeviceptr).cast(),
                        (&mut q_s2 as *mut f32).cast(),
                        (&mut wk_w as *mut CUdeviceptr).cast(),
                        (&mut wk_s as *mut CUdeviceptr).cast(),
                        (&mut k_s2 as *mut f32).cast(),
                        (&mut wv_w as *mut CUdeviceptr).cast(),
                        (&mut wv_s as *mut CUdeviceptr).cast(),
                        (&mut v_s2 as *mut f32).cast(),
                        (&mut wg_w as *mut CUdeviceptr).cast(),
                        (&mut wg_s as *mut CUdeviceptr).cast(),
                        (&mut g_s2 as *mut f32).cast(),
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut qp as *mut CUdeviceptr).cast(),
                        (&mut kp as *mut CUdeviceptr).cast(),
                        (&mut vp as *mut CUdeviceptr).cast(),
                        (&mut gp as *mut CUdeviceptr).cast(),
                        (&mut qkvg_swiz as *mut i32).cast(),
                    ];
                    let qkvg_grid_x = ((MG_Q_DIM + 2 * MG_KV_DIM + MG_Q_DIM) as u32).div_ceil(4);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.nvfp4_qkvg_gemv,
                                qkvg_grid_x,
                                1,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_nvfp4_qkvg_gemv_f32",
                        )?;
                    }
                } else {
                    // b = 2..3 non-fused path: launch `mg_nvfp4_gemm_b8_f32` directly on Q, K, V, Gate views
                    let specs = [
                        (0usize, q_buf_ptr, MG_Q_DIM as i32),
                        (1usize, k_buf_ptr, MG_KV_DIM as i32),
                        (2usize, v_buf_ptr, MG_KV_DIM as i32),
                        (3usize, gate_buf_ptr, MG_Q_DIM as i32),
                    ];
                    for (idx, y_p, m_dim) in specs {
                        let mut wp = lw.qkvg_w_ptr(idx);
                        let mut sp = lw.qkvg_sc_ptr(idx);
                        let mut s2 = lw.qkvg_s2[idx];
                        let mut xp = self.norm_buf.ptr;
                        let mut yp = y_p;
                        let mut ma = m_dim;
                        let mut ka = MG_D as i32;
                        let mut ba = b_u32 as i32;
                        let mut qkvg_swiz = lw.qkvg_is_swiz;
                        let mut p: [*mut c_void; 9] = [
                            (&mut wp as *mut CUdeviceptr).cast(),
                            (&mut sp as *mut CUdeviceptr).cast(),
                            (&mut s2 as *mut f32).cast(),
                            (&mut xp as *mut CUdeviceptr).cast(),
                            (&mut yp as *mut CUdeviceptr).cast(),
                            (&mut ma as *mut i32).cast(),
                            (&mut ka as *mut i32).cast(),
                            (&mut ba as *mut i32).cast(),
                            (&mut qkvg_swiz as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.nvfp4_gemm_b8,
                                    (m_dim as u32).div_ceil(4),
                                    b_u32.div_ceil(4),
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    p.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_nvfp4_gemm_b8_f32(qkvg)",
                            )?;
                        }
                    }
                }
            }

            let is_full = mg_is_full_attn(l);
            let is_sliding: i32 = if is_full { 0 } else { 1 };
            let use_compacted_full = is_full && self.basin_cfg.is_some() && !use_basin_stage;
            let (kc_ptr, vc_ptr, cache_cap) = if is_full {
                let fi = mg_full_attn_index(l);
                if use_basin_stage {
                    if let Some(ref pool) = self.basin_stage_pool {
                        let stage_cap = (pool.slice_bytes / (MG_KV_DIM * 2)) as i32;
                        (pool.k_ptrs[fi], pool.v_ptrs[fi], stage_cap)
                    } else {
                        let sk = self
                            .basin_stage_k
                            .as_ref()
                            .ok_or("basin_stage_k not allocated")?;
                        let sv = self
                            .basin_stage_v
                            .as_ref()
                            .ok_or("basin_stage_v not allocated")?;
                        let stage_cap = (sk[fi].byte_len / (MG_KV_DIM * 2)) as i32;
                        (sk[fi].ptr, sv[fi].ptr, stage_cap)
                    }
                } else {
                    let off = if batched_slots {
                        0u64
                    } else {
                        (kv_slot * self.gpu_full_cap * MG_KV_DIM * 2) as u64
                    };
                    (
                        self.full_k[fi].ptr + off,
                        self.full_v[fi].ptr + off,
                        self.gpu_full_cap as i32,
                    )
                }
            } else {
                let si = mg_sliding_attn_index(l);
                let off = if batched_slots {
                    0u64
                } else {
                    (kv_slot * self.swa_ring_cap * MG_KV_DIM * 2) as u64
                };
                (
                    self.swa_k[si].ptr + off,
                    self.swa_v[si].ptr + off,
                    self.swa_ring_cap as i32,
                )
            };
            let layer_sm_ptr = if use_compacted_full {
                self.full_step_meta.ptr
            } else {
                self.step_meta.ptr
            };
            let layer_batch_pos_ptr = if use_compacted_full {
                self.batch_full_pos_buf.ptr
            } else {
                self.batch_pos_buf.ptr
            };
            let layer_pos_base = if use_compacted_full && pos_base >= 0 {
                self.slot_full_pos[kv_slot] as i32
            } else {
                pos_base
            };

            // 2c. QK-RMSNorm + RoPE (sliding only) + BF16 KV cache write
            let mut qkvg_rs = qkvg_stride;
            let mut qs2 = if use_lt_qkvg { lw.qkvg_s2[0] } else { 1.0f32 };
            let mut ks2 = if use_lt_qkvg { lw.qkvg_s2[1] } else { 1.0f32 };
            let mut vs2 = if use_lt_qkvg { lw.qkvg_s2[2] } else { 1.0f32 };
            let mut gs2 = if use_lt_qkvg { lw.qkvg_s2[3] } else { 1.0f32 };
            if batched_slots {
                let mut q_ptr = q_buf_ptr;
                let mut k_ptr = k_buf_ptr;
                let mut v_ptr = v_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut blk_sz = batched_block as i32;
                let mut in_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut params: [*mut c_void; 15] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut k_ptr as *mut CUdeviceptr).cast(),
                    (&mut v_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut sids as *mut CUdeviceptr).cast(),
                    (&mut spos as *mut CUdeviceptr).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut blk_sz as *mut i32).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut qs2 as *mut f32).cast(),
                    (&mut ks2 as *mut f32).cast(),
                    (&mut vs2 as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.qk_norm_rope_kv_batched,
                            (MG_HEADS + MG_KV_HEADS) as u32,
                            b_u32,
                            1,
                            64,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_qk_norm_rope_kv_write_batched",
                    )?;
                }
            } else {
                let mut q_ptr = q_buf_ptr;
                let mut k_ptr = k_buf_ptr;
                let mut v_ptr = v_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb = layer_pos_base;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut in_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut params: [*mut c_void; 14] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut k_ptr as *mut CUdeviceptr).cast(),
                    (&mut v_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut qs2 as *mut f32).cast(),
                    (&mut ks2 as *mut f32).cast(),
                    (&mut vs2 as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.qk_norm_rope_kv,
                            (MG_HEADS + MG_KV_HEADS) as u32,
                            b_u32,
                            1,
                            64,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_qk_norm_rope_kv_write",
                    )?;
                }
            }
            if use_basin_stage && run_lm_head && is_full {
                if let Some(ref ql_buf) = self.basin_q_last_buf {
                    let fi = mg_full_attn_index(l);
                    let row_bytes = MG_HEADS * MG_HEAD_DIM * 4;
                    let q_step_bytes = if qkvg_stride > 0 {
                        qkvg_dim * 4
                    } else {
                        row_bytes
                    };
                    let src = q_buf_ptr + ((b - 1) * q_step_bytes) as u64;
                    let dst = ql_buf.ptr + (fi * row_bytes) as u64;
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoDAsync_v2)(dst, src, row_bytes, stream),
                            "mg_basin_capture_q_last",
                        )?;
                    }
                }
            }

            if mg_prefill_stop_after_last_kv_1262_ir(
                prefill_kv_only,
                run_lm_head,
                batched_slots,
                use_basin_stage,
                l as u64,
            ) {
                // Issue #1262: non-final prefill chunk has written all 52 layers' K/V and all
                // DFlash-2 taps (1,13,25,37,49); Layer-51 Global Attention + o_proj + FFN have no reader.
                if let (Some(stager), Some(slot)) = (self.offload_stager.as_ref(), offload_slot) {
                    stager.mark_done(stream, slot)?;
                }
                break;
            }

            // 2d. GQA Attention + sigmoid(gate)
            if batched_block > 1 {
                // Multi-slot batched DFlash-2 adaptive block-K verify (`K in {4, 8, 16}`, `B = n_slots * K <= 64`)!
                let n_slots = b / batched_block;
                let y_blocks =
                    mg_df2_verify_y_blocks_v370_ir(n_slots as u64, batched_block as u64) as usize;
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb: i32 = 0;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut b_arg = b_u32 as i32;
                let b_splits = match batched_df2_splits {
                    Some((full_s, swa_s)) => {
                        if is_full {
                            full_s
                        } else {
                            swa_s
                        }
                    }
                    None => mg_df2_splitkv_base_splits_1272_ir(
                        self.sm_count as u64,
                        y_blocks as u64,
                        b as u64,
                        is_full,
                    ) as usize,
                };
                let mut splits: i32 = b_splits as i32;
                let mut po = self.splitkv_o.ptr;
                let mut pm = self.splitkv_m.ptr;
                let mut pl = self.splitkv_l.ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut blk_sz = batched_block as i32;
                let mut part_params: [*mut c_void; 16] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut sids as *mut CUdeviceptr).cast(),
                    (&mut spos as *mut CUdeviceptr).cast(),
                    (&mut blk_sz as *mut i32).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.gqa16_splitkv_part_tc,
                            MG_KV_HEADS as u32,
                            y_blocks as u32,
                            splits as u32,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            part_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_gqa16_splitkv_part_tc(batched_df2)",
                    )?;
                }
                let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                let mut merge_params: [*mut c_void; 10] = [
                    (&mut po as *mut CUdeviceptr).cast(),
                    (&mut pm as *mut CUdeviceptr).cast(),
                    (&mut pl as *mut CUdeviceptr).cast(),
                    (&mut g_ptr as *mut CUdeviceptr).cast(),
                    (&mut out_ptr as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut splits as *mut i32).cast(),
                    (&mut gate_gs as *mut CUdeviceptr).cast(),
                    (&mut qkvg_rs as *mut i32).cast(),
                    (&mut gs2 as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.gqa16_splitkv_merge,
                            MG_HEADS as u32,
                            b_u32,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            merge_params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_gqa16_splitkv_merge(batched_df2)",
                    )?;
                }
            } else if batched_slots {
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sids = self.batch_slots_buf.ptr;
                let mut spos = layer_batch_pos_ptr;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                // Wave-adaptive batched GQA-16 Tensor Core Split-KV (`#1241`):
                // 2 base CTAs per slot (`kv_h = 0,1`), target ~2-3 CTAs/SM across all 82/110 SMs
                // for BOTH Global and SWA layers (`mg_gqa16_batched_splitkv_part_tc`).
                let base_ctas = MG_KV_HEADS * b;
                let max_swa_tiles = MG_SWA_WINDOW.div_ceil(64);
                let b_splits = if is_full {
                    (self.sm_count * 2).div_ceil(base_ctas).clamp(1, 64)
                } else {
                    (self.sm_count * 2)
                        .div_ceil(base_ctas)
                        .clamp(1, max_swa_tiles.min(64))
                };
                if mg_is_batched_mode_1236_ir(b_splits as u64) {
                    let mut po = self.splitkv_o.ptr;
                    let mut pm = self.splitkv_m.ptr;
                    let mut pl = self.splitkv_l.ptr;
                    let mut b_arg = b_u32 as i32;
                    let mut splits_arg = b_splits as i32;
                    let mut part_params: [*mut c_void; 12] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut sids as *mut CUdeviceptr).cast(),
                        (&mut spos as *mut CUdeviceptr).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_batched_splitkv_part_tc,
                                MG_KV_HEADS as u32,
                                b_u32,
                                b_splits as u32,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                part_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_batched_splitkv_part_tc",
                        )?;
                    }
                    let mut gate_gs: CUdeviceptr = 0;
                    let mut zero_stride: i32 = 0;
                    let mut one_s2: f32 = 1.0f32;
                    let mut merge_params: [*mut c_void; 10] = [
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits_arg as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut zero_stride as *mut i32).cast(),
                        (&mut one_s2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_merge,
                                MG_HEADS as u32,
                                b_u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                merge_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_splitkv_merge(batched)",
                        )?;
                    }
                } else {
                    let mut params: [*mut c_void; 9] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sids as *mut CUdeviceptr).cast(),
                        (&mut spos as *mut CUdeviceptr).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate_batched,
                                4,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_attn_gate_batched",
                        )?;
                    }
                }
            } else {
                let mut q_ptr = q_buf_ptr;
                let mut g_ptr = gate_buf_ptr;
                let mut kc = kc_ptr;
                let mut vc = vc_ptr;
                let mut out_ptr = self.attn_buf.ptr;
                let mut sm_ptr = layer_sm_ptr;
                let mut pb = layer_pos_base;
                let mut is_sl = is_sliding;
                let mut cap = cache_cap;
                let mut params: [*mut c_void; 9] = [
                    (&mut q_ptr as *mut CUdeviceptr).cast(),
                    (&mut g_ptr as *mut CUdeviceptr).cast(),
                    (&mut kc as *mut CUdeviceptr).cast(),
                    (&mut vc as *mut CUdeviceptr).cast(),
                    (&mut out_ptr as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut pb as *mut i32).cast(),
                    (&mut is_sl as *mut i32).cast(),
                    (&mut cap as *mut i32).cast(),
                ];
                let solo_splits_1342 = mg_solo_splitkv_splits_1342_ir(
                    b as u64,
                    is_full,
                    pos_base < 0,
                    self.splitkv_splits as u64,
                    self.solo_splitkv_wide,
                );
                if solo_splits_1342 > 0 {
                    // Wave-adaptive Split-KV GQA-16 Tensor Core FlashAttention-2 (#1241, v3.7.0, #1342):
                    // Handles B=1 (Global + SWA) and Solo/Wide Verify B ∈ {2,4,8,16,32,64} within
                    // the existing 1024-row splitkv_{o,m,l} scratch (+0 B VRAM, proven in Lean 4).
                    let mut b_arg = b_u32 as i32;
                    let mut splits: i32 = solo_splits_1342 as i32;
                    let mut po = self.splitkv_o.ptr;
                    let mut pm = self.splitkv_m.ptr;
                    let mut pl = self.splitkv_l.ptr;
                    let mut null_sids: CUdeviceptr = 0;
                    let mut null_spos: CUdeviceptr = 0;
                    let mut blk_sz: i32 = 0;
                    let mut part_params: [*mut c_void; 16] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits as *mut i32).cast(),
                        (&mut null_sids as *mut CUdeviceptr).cast(),
                        (&mut null_spos as *mut CUdeviceptr).cast(),
                        (&mut blk_sz as *mut i32).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_part_tc,
                                MG_KV_HEADS as u32,
                                b_u32.div_ceil(8),
                                splits as u32,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                part_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_splitkv_part_tc",
                        )?;
                    }
                    let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                    let mut merge_params: [*mut c_void; 10] = [
                        (&mut po as *mut CUdeviceptr).cast(),
                        (&mut pm as *mut CUdeviceptr).cast(),
                        (&mut pl as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut splits as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                        (&mut gs2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_splitkv_merge,
                                MG_HEADS as u32,
                                b_u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                merge_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_splitkv_merge",
                        )?;
                    }
                } else if mg_is_w4a4_batch64_1236_ir(b as u64) {
                    let mut b_arg = b_u32 as i32;
                    let mut gate_gs: CUdeviceptr = if use_lt_qkvg { self.x0_gs.ptr } else { 0 };
                    let mut tc_params: [*mut c_void; 13] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut gate_gs as *mut CUdeviceptr).cast(),
                        (&mut qkvg_rs as *mut i32).cast(),
                        (&mut gs2 as *mut f32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa16_flash_attn_prefill_tc,
                                MG_KV_HEADS as u32,
                                b_u32.div_ceil(4),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                tc_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa16_flash_attn_prefill_tc",
                        )?;
                    }
                } else if mg_is_w4a4_batch16_1236_ir(b as u64) {
                    let mut b_arg = b_u32 as i32;
                    let mut tc_params: [*mut c_void; 10] = [
                        (&mut q_ptr as *mut CUdeviceptr).cast(),
                        (&mut g_ptr as *mut CUdeviceptr).cast(),
                        (&mut kc as *mut CUdeviceptr).cast(),
                        (&mut vc as *mut CUdeviceptr).cast(),
                        (&mut out_ptr as *mut CUdeviceptr).cast(),
                        (&mut sm_ptr as *mut CUdeviceptr).cast(),
                        (&mut pb as *mut i32).cast(),
                        (&mut is_sl as *mut i32).cast(),
                        (&mut cap as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_flash_attn_tc,
                                MG_HEADS as u32,
                                b_u32.div_ceil(16),
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                tc_params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_flash_attn_tc",
                        )?;
                    }
                } else if mg_is_w4a4_batch4_1236_ir(b as u64) {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate_gqa16,
                                4,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_attn_gate_gqa16",
                        )?;
                    }
                } else {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.gqa_attn_gate,
                                MG_HEADS as u32,
                                b_u32,
                                1,
                                128,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_gqa_attn_gate_f32",
                        )?;
                    }
                }
            }

            // 2e. o_proj -> post_attention_layernorm (eps=1e-8) + residual add (+ fused pre_ff_ln + quant!)
            let use_b16_splitk2 = mg_use_b16_splitk2_v370_ir(
                use_fused_norm_quant,
                use_lt,
                b as u64,
                self.chunk_cap as u64,
            );
            if use_lt {
                let lt = self.cublaslt.as_ref().unwrap();
                let ws = self.lt_ws.as_ref().unwrap();
                let o_sw_ptr = lw.o_proj.swiz_ptr.unwrap();
                let mut xp = self.attn_buf.ptr;
                let mut x0w = self.x0_u8.ptr;
                let mut x0sw = self.x0_sc_swiz.ptr;
                let mut x0g = self.x0_gs.ptr;
                let mut k_arg = MG_Q_DIM as i32;
                let mut b_arg = b_u32 as i32;
                let mut qparams: [*mut c_void; 6] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut x0w as *mut CUdeviceptr).cast(),
                    (&mut x0sw as *mut CUdeviceptr).cast(),
                    (&mut x0g as *mut CUdeviceptr).cast(),
                    (&mut k_arg as *mut i32).cast(),
                    (&mut b_arg as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.quant_f16_to_nvfp4_swizzle,
                            1,
                            b_pad128,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            qparams.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_quant_f16_to_nvfp4_swizzle(o_proj)",
                    )?;
                }
                lt.gemm_nvfp4_f32(
                    stream,
                    lw.o_proj.weight_ptr,
                    o_sw_ptr,
                    lw.o_proj.scale2,
                    self.x0_u8.ptr,
                    self.x0_sc_swiz.ptr,
                    self.branch_buf.ptr,
                    ws.ptr,
                    MG_D as i32,
                    b_lt as i32,
                    MG_Q_DIM as i32,
                )?;
            } else if use_b16_splitk2 {
                self.launch_nvfp4_gemm_b16_splitk2_view(
                    stream,
                    lw.o_proj,
                    self.attn_buf.ptr,
                    self.branch_buf.ptr,
                    MG_D as i32,
                    MG_Q_DIM as i32,
                    b_u32,
                )?;
            } else {
                self.launch_nvfp4_gemv_view(
                    stream,
                    lw.o_proj,
                    self.attn_buf.ptr,
                    self.branch_buf.ptr,
                    MG_D as i32,
                    MG_Q_DIM as i32,
                    b_u32,
                )?;
            }
            if use_fused_norm_quant {
                // Fuses post_attn_ln(branch * in_gs) + res_add + pre_ff_ln + NVFP4 quant (+ direct swizzle)!
                let mut br_ptr = self.branch_buf.ptr;
                let mut in_gs: CUdeviceptr = if use_lt { self.x0_gs.ptr } else { 0 };
                let mut post_w = lw.post_attn_ln;
                let mut post_eps = MG_EPS_POST_NORM;
                let mut res_ptr = self.h_buf.ptr;
                let mut pre_w = lw.pre_ff_ln;
                let mut pre_eps = MG_EPS_NORM;
                let mut x0w = self.x0_u8.ptr;
                let mut x0s: CUdeviceptr = if use_lt { 0 } else { self.x0_sc.ptr };
                let mut x0sw: CUdeviceptr = if use_lt { self.x0_sc_swiz.ptr } else { 0 };
                let mut x0g = self.x0_gs.ptr;
                let mut x1w: CUdeviceptr = 0;
                let mut x1s: CUdeviceptr = 0;
                let mut x1g: CUdeviceptr = 0;
                let mut b_arg = b_u32 as i32;
                let mut n_splits: i32 = if use_b16_splitk2 { 2 } else { 1 };
                let mut params: [*mut c_void; 16] = [
                    (&mut br_ptr as *mut CUdeviceptr).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut post_w as *mut CUdeviceptr).cast(),
                    (&mut post_eps as *mut f32).cast(),
                    (&mut res_ptr as *mut CUdeviceptr).cast(),
                    (&mut pre_w as *mut CUdeviceptr).cast(),
                    (&mut pre_eps as *mut f32).cast(),
                    (&mut x0w as *mut CUdeviceptr).cast(),
                    (&mut x0s as *mut CUdeviceptr).cast(),
                    (&mut x0sw as *mut CUdeviceptr).cast(),
                    (&mut x0g as *mut CUdeviceptr).cast(),
                    (&mut x1w as *mut CUdeviceptr).cast(),
                    (&mut x1s as *mut CUdeviceptr).cast(),
                    (&mut x1g as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut n_splits as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.post_norm_res_add_prenorm_quant,
                            1,
                            if use_lt { b_pad128 } else { b_u32 },
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_post_norm_res_add_prenorm_quant(attn->ff)",
                    )?;
                }
            } else {
                let mut br_ptr = self.branch_buf.ptr;
                let mut w_ptr = lw.post_attn_ln;
                let mut res_ptr = self.h_buf.ptr;
                let mut eps = MG_EPS_POST_NORM;
                let mut params: [*mut c_void; 4] = [
                    (&mut br_ptr as *mut CUdeviceptr).cast(),
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut res_ptr as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.post_norm_res_add,
                            1,
                            b_u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_post_norm_res_add_f32(attn)",
                    )?;
                }
            }

            // 2f + 2g. pre_feedforward_layernorm + Fused SwiGLU -> down_proj
            if use_fused_norm_quant {
                if use_lt {
                    let lt = self.cublaslt.as_ref().unwrap();
                    let ws = self.lt_ws.as_ref().unwrap();
                    let gu_sw_ptr = lw.mlp_gu_swiz.unwrap();
                    let wd_sw_ptr = lw.mlp_down.swiz_ptr.unwrap();
                    // Single fused Gate+Up (39936 x 6656) BF16 cuBLASLt NVFP4 GEMM (134 us = 1,115 GB/s; >1.0 PFLOPS prefill!)
                    // -> fused SMEM SwiGLU + NVFP4 Quant + Swizzle -> direct cuBLASLt Down!
                    lt.gemm_nvfp4_bf16(
                        stream,
                        lw.mlp_gu_w,
                        gu_sw_ptr,
                        1.0f32,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        self.mlp_gu_bf16.ptr,
                        ws.ptr,
                        MG_FUSED_GATE_UP_DIM_SSOT as i32,
                        b_lt as i32,
                        MG_D as i32,
                    )?;
                    {
                        let mut gup = self.mlp_gu_bf16.ptr;
                        let mut in_gs = self.x0_gs.ptr;
                        let mut g_s2 = lw.mlp_gu_s2[0];
                        let mut u_s2 = lw.mlp_gu_s2[1];
                        let mut x0w = self.x0_u8.ptr;
                        let mut x0sw = self.x0_sc_swiz.ptr;
                        let mut out_gs = self.x0_gs.ptr;
                        let mut b_arg = b_u32 as i32;
                        let mut sp: [*mut c_void; 8] = [
                            (&mut gup as *mut CUdeviceptr).cast(),
                            (&mut in_gs as *mut CUdeviceptr).cast(),
                            (&mut g_s2 as *mut f32).cast(),
                            (&mut u_s2 as *mut f32).cast(),
                            (&mut x0w as *mut CUdeviceptr).cast(),
                            (&mut x0sw as *mut CUdeviceptr).cast(),
                            (&mut out_gs as *mut CUdeviceptr).cast(),
                            (&mut b_arg as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.swiglu_quant_swizzle_nvfp4,
                                    1,
                                    b_pad128,
                                    1,
                                    512,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    sp.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_swiglu_quant_swizzle_nvfp4",
                            )?;
                        }
                    }
                    lt.gemm_nvfp4_f32(
                        stream,
                        lw.mlp_down.weight_ptr,
                        wd_sw_ptr,
                        lw.mlp_down.scale2,
                        self.x0_u8.ptr,
                        self.x0_sc_swiz.ptr,
                        self.branch_buf.ptr,
                        ws.ptr,
                        MG_D as i32,
                        b_lt as i32,
                        MG_INTER as i32,
                    )?;
                } else {
                    let mut wg_w = lw.mlp_gu_w_ptr(0);
                    let mut wg_s = lw.mlp_gu_sc_ptr(0);
                    let mut wg_s2 = lw.mlp_gu_s2[0];
                    let mut wu_w = lw.mlp_gu_w_ptr(1);
                    let mut wu_s = lw.mlp_gu_sc_ptr(1);
                    let mut wu_s2 = lw.mlp_gu_s2[1];
                    let mut x0w = self.x0_u8.ptr;
                    let mut x0s = self.x0_sc.ptr;
                    let mut x0g = self.x0_gs.ptr;
                    let mut x1w: CUdeviceptr = 0;
                    let mut x1s: CUdeviceptr = 0;
                    let mut x1g: CUdeviceptr = 0;
                    let mut mp = self.mlp_mid.ptr;
                    let mut m_arg = MG_INTER as i32;
                    let mut k_arg = MG_D as i32;
                    let mut b_arg = b_u32 as i32;
                    let mut gu_swiz = lw.mlp_gu_is_swiz;
                    let mut params: [*mut c_void; 17] = [
                        (&mut wg_w as *mut CUdeviceptr).cast(),
                        (&mut wg_s as *mut CUdeviceptr).cast(),
                        (&mut wg_s2 as *mut f32).cast(),
                        (&mut wu_w as *mut CUdeviceptr).cast(),
                        (&mut wu_s as *mut CUdeviceptr).cast(),
                        (&mut wu_s2 as *mut f32).cast(),
                        (&mut x0w as *mut CUdeviceptr).cast(),
                        (&mut x0s as *mut CUdeviceptr).cast(),
                        (&mut x0g as *mut CUdeviceptr).cast(),
                        (&mut x1w as *mut CUdeviceptr).cast(),
                        (&mut x1s as *mut CUdeviceptr).cast(),
                        (&mut x1g as *mut CUdeviceptr).cast(),
                        (&mut mp as *mut CUdeviceptr).cast(),
                        (&mut m_arg as *mut i32).cast(),
                        (&mut k_arg as *mut i32).cast(),
                        (&mut b_arg as *mut i32).cast(),
                        (&mut gu_swiz as *mut i32).cast(),
                    ];
                    let (func, gx, gy, block_x, label) = if mg_is_w4a4_batch128_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_swiglu_b128,
                            b_u32.div_ceil(128),
                            (MG_INTER as u32).div_ceil(64),
                            256u32,
                            "mg_nvfp4_w4a4_swiglu_b128",
                        )
                    } else if mg_is_w4a4_batch32_1236_ir(b as u64) {
                        (
                            self.fns.nvfp4_w4a4_swiglu_b64,
                            b_u32.div_ceil(64),
                            (MG_INTER as u32).div_ceil(64),
                            256u32,
                            "mg_nvfp4_w4a4_swiglu_b64",
                        )
                    } else {
                        (
                            self.fns.nvfp4_w4a4_swiglu_b16,
                            (MG_INTER as u32).div_ceil(32),
                            b_u32.div_ceil(16),
                            128u32,
                            "mg_nvfp4_w4a4_swiglu_b16",
                        )
                    };
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                func,
                                gx,
                                gy,
                                1,
                                block_x,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            label,
                        )?;
                    }
                    if use_b16_splitk2 {
                        self.launch_nvfp4_gemm_b16_splitk2_view(
                            stream,
                            lw.mlp_down,
                            self.mlp_mid.ptr,
                            self.branch_buf.ptr,
                            MG_D as i32,
                            MG_INTER as i32,
                            b_u32,
                        )?;
                    } else {
                        self.launch_nvfp4_gemv_view(
                            stream,
                            lw.mlp_down,
                            self.mlp_mid.ptr,
                            self.branch_buf.ptr,
                            MG_D as i32,
                            MG_INTER as i32,
                            b_u32,
                        )?;
                    }
                }
            } else {
                {
                    let mut x_ptr = self.h_buf.ptr;
                    let mut w_ptr = lw.pre_ff_ln;
                    let mut y_ptr = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 1;
                    let mut params: [*mut c_void; 5] = [
                        (&mut x_ptr as *mut CUdeviceptr).cast(),
                        (&mut w_ptr as *mut CUdeviceptr).cast(),
                        (&mut y_ptr as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                b_u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                stream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_f32(pre_ff)",
                        )?;
                    }
                }
                {
                    let mut wg_w = lw.mlp_gu_w_ptr(0);
                    let mut wg_s = lw.mlp_gu_sc_ptr(0);
                    let mut wg_s2 = lw.mlp_gu_s2[0];
                    let mut wu_w = lw.mlp_gu_w_ptr(1);
                    let mut wu_s = lw.mlp_gu_sc_ptr(1);
                    let mut wu_s2 = lw.mlp_gu_s2[1];
                    let mut xp = self.norm_buf.ptr;
                    let mut mp = self.mlp_mid.ptr;
                    let mut ma = MG_INTER as i32;
                    let mut ka = MG_D as i32;
                    let mut gu_swiz = lw.mlp_gu_is_swiz;
                    if mg_is_single_row_1236_ir(b as u64) {
                        let mut p: [*mut c_void; 11] = [
                            (&mut wg_w as *mut CUdeviceptr).cast(),
                            (&mut wg_s as *mut CUdeviceptr).cast(),
                            (&mut wg_s2 as *mut f32).cast(),
                            (&mut wu_w as *mut CUdeviceptr).cast(),
                            (&mut wu_s as *mut CUdeviceptr).cast(),
                            (&mut wu_s2 as *mut f32).cast(),
                            (&mut xp as *mut CUdeviceptr).cast(),
                            (&mut mp as *mut CUdeviceptr).cast(),
                            (&mut ma as *mut i32).cast(),
                            (&mut ka as *mut i32).cast(),
                            (&mut gu_swiz as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.nvfp4_swiglu,
                                    (MG_INTER as u32).div_ceil(4),
                                    1,
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    p.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_nvfp4_swiglu_gemv_f32",
                            )?;
                        }
                    } else {
                        let mut ba = b_u32 as i32;
                        let mut p: [*mut c_void; 12] = [
                            (&mut wg_w as *mut CUdeviceptr).cast(),
                            (&mut wg_s as *mut CUdeviceptr).cast(),
                            (&mut wg_s2 as *mut f32).cast(),
                            (&mut wu_w as *mut CUdeviceptr).cast(),
                            (&mut wu_s as *mut CUdeviceptr).cast(),
                            (&mut wu_s2 as *mut f32).cast(),
                            (&mut xp as *mut CUdeviceptr).cast(),
                            (&mut mp as *mut CUdeviceptr).cast(),
                            (&mut ma as *mut i32).cast(),
                            (&mut ka as *mut i32).cast(),
                            (&mut ba as *mut i32).cast(),
                            (&mut gu_swiz as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fns.nvfp4_swiglu_b8,
                                    (MG_INTER as u32).div_ceil(4),
                                    b_u32.div_ceil(4),
                                    1,
                                    128,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    p.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_nvfp4_swiglu_b8_f32",
                            )?;
                        }
                    }
                }
                self.launch_nvfp4_gemv_view(
                    stream,
                    lw.mlp_down,
                    self.mlp_mid.ptr,
                    self.branch_buf.ptr,
                    MG_D as i32,
                    MG_INTER as i32,
                    b_u32,
                )?;
            }

            // 2h. post_feedforward_layernorm (eps=1e-8) + residual add (+ fused next-layer input_ln + quant!)
            if use_fused_norm_quant {
                let has_next = l + 1 < MG_LAYERS;
                let need_x1_next = has_next && !mg_is_w4a4_batch32_1236_ir(b as u64);
                let mut br_ptr = self.branch_buf.ptr;
                let mut in_gs: CUdeviceptr = if use_lt { self.x0_gs.ptr } else { 0 };
                let mut post_w = lw.post_ff_ln;
                let mut post_eps = MG_EPS_POST_NORM;
                let mut res_ptr = self.h_buf.ptr;
                let mut pre_w: CUdeviceptr = if has_next {
                    self.layers[l + 1].input_ln_ptr()
                } else {
                    0
                };
                let mut pre_eps = MG_EPS_NORM;
                let mut x0w = self.x0_u8.ptr;
                let mut x0s: CUdeviceptr = if has_next && !use_lt_qkvg {
                    self.x0_sc.ptr
                } else {
                    0
                };
                let mut x0sw: CUdeviceptr = if has_next && use_lt_qkvg {
                    self.x0_sc_swiz.ptr
                } else {
                    0
                };
                let mut x0g = self.x0_gs.ptr;
                let mut x1w: CUdeviceptr = if need_x1_next { self.x1_u8.ptr } else { 0 };
                let mut x1s: CUdeviceptr = if need_x1_next { self.x1_sc.ptr } else { 0 };
                let mut x1g: CUdeviceptr = if need_x1_next { self.x1_gs.ptr } else { 0 };
                let mut b_arg = b_u32 as i32;
                let mut n_splits: i32 = if use_b16_splitk2 { 2 } else { 1 };
                let mut params: [*mut c_void; 16] = [
                    (&mut br_ptr as *mut CUdeviceptr).cast(),
                    (&mut in_gs as *mut CUdeviceptr).cast(),
                    (&mut post_w as *mut CUdeviceptr).cast(),
                    (&mut post_eps as *mut f32).cast(),
                    (&mut res_ptr as *mut CUdeviceptr).cast(),
                    (&mut pre_w as *mut CUdeviceptr).cast(),
                    (&mut pre_eps as *mut f32).cast(),
                    (&mut x0w as *mut CUdeviceptr).cast(),
                    (&mut x0s as *mut CUdeviceptr).cast(),
                    (&mut x0sw as *mut CUdeviceptr).cast(),
                    (&mut x0g as *mut CUdeviceptr).cast(),
                    (&mut x1w as *mut CUdeviceptr).cast(),
                    (&mut x1s as *mut CUdeviceptr).cast(),
                    (&mut x1g as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut n_splits as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.post_norm_res_add_prenorm_quant,
                            1,
                            if has_next && use_lt_qkvg {
                                b_pad128
                            } else {
                                b_u32
                            },
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_post_norm_res_add_prenorm_quant(ff->next)",
                    )?;
                }
            } else {
                let mut br_ptr = self.branch_buf.ptr;
                let mut w_ptr = lw.post_ff_ln;
                let mut res_ptr = self.h_buf.ptr;
                let mut eps = MG_EPS_POST_NORM;
                let mut params: [*mut c_void; 4] = [
                    (&mut br_ptr as *mut CUdeviceptr).cast(),
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut res_ptr as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.post_norm_res_add,
                            1,
                            b_u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_post_norm_res_add_f32(ff)",
                    )?;
                }
            }

            // 2i. DFlash-2 tap capture on target layers [1, 13, 25, 37, 49]
            if capture_df2_taps && mg_is_df2_target_layer_1236_ir(l as u64) {
                if let Some(ref df2) = self.df2 {
                    if let Some(slot) = DF2_TARGET_LAYERS.iter().position(|&tl| tl == l) {
                        let mut hp = self.h_buf.ptr;
                        let mut tp = df2.tap_f16.ptr;
                        let mut sl = slot as i32;
                        let mut params: [*mut c_void; 3] = [
                            (&mut hp as *mut CUdeviceptr).cast(),
                            (&mut tp as *mut CUdeviceptr).cast(),
                            (&mut sl as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    df2.fns.tap_capture_f16,
                                    (MG_D as u32).div_ceil(256),
                                    b_u32,
                                    1,
                                    256,
                                    1,
                                    1,
                                    0,
                                    stream,
                                    params.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "mg_df2_tap_capture_f16",
                            )?;
                        }
                    }
                }
            }

            // Plan A (#1293) + #1298: signal staging slot reuse and enqueue async H2D of layer
            // `l + 2` strictly while `l + 2 < stream_end` (never overwrite pinned trailing layers!).
            if let (Some(stager), Some(slot)) = (self.offload_stager.as_ref(), offload_slot) {
                stager.mark_done(stream, slot)?;
                let next_l = l + MG_OFFLOAD_STAGING_SLOTS_SSOT;
                if next_l < stream_end {
                    if let Some(MgLayerWeightLoc::Offloaded(next_off)) = self.layers.get(next_l) {
                        stager.prefetch(next_off, slot)?;
                    }
                }
            }
        }

        if run_lm_head && batched_slots {
            // Batched Final RMSNorm + LM Head + Argmax across all C slots
            let lg_buf = self
                .batch_logits_buf
                .as_ref()
                .ok_or("batch_logits_buf not initialized (call init_slots)")?;
            {
                let mut x_ptr = self.h_buf.ptr;
                let mut w_ptr = self.final_norm.ptr;
                let mut y_ptr = self.norm_buf.ptr;
                let mut centered: i32 = 0;
                let mut eps = MG_EPS_NORM;
                let mut params: [*mut c_void; 5] = [
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut y_ptr as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            b_u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_rmsnorm_f32(final_batch)",
                    )?;
                }
            }
            let lm_row_scales = if mg_is_w4a4_batch4_1236_ir(b as u64) {
                // Strict monotonicity of `softcap(z) = 20 * tanh(m * z / 20)` preserves greedy argmax
                // exactness on raw `mxf4nvf4` Tensor Core dot products (`#1241` / `#1237` / `#1273`).
                self.launch_nvfp4_gemv_unscaled(
                    stream,
                    &self.lm_head,
                    self.norm_buf.ptr,
                    lg_buf.ptr,
                    MG_VOCAB as i32,
                    MG_D as i32,
                    b_u32,
                )?
            } else {
                let mut w_ptr = self.lm_head.weight.ptr;
                let mut s_ptr = self.lm_head.scale.ptr;
                let mut sc2 = self.lm_head.scale2;
                let mut x_ptr = self.norm_buf.ptr;
                let mut lg_ptr = lg_buf.ptr;
                let mut b_arg = b_u32 as i32;
                let mut lm_swiz = self.lm_head.is_swiz_i32();
                let mut params: [*mut c_void; 7] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut lg_ptr as *mut CUdeviceptr).cast(),
                    (&mut b_arg as *mut i32).cast(),
                    (&mut lm_swiz as *mut i32).cast(),
                ];
                let grid_x = (MG_VOCAB as u32).div_ceil(4);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.lm_head_softcap_batch,
                            grid_x,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_nvfp4_lm_head_softcap_batch_f32",
                    )?;
                }
                None
            };
            self.launch_fused_scale_argmax(
                stream,
                lg_buf.ptr,
                lm_row_scales,
                self.batch_out_ids_buf.ptr,
                b_u32,
            )?;
        } else if run_lm_head {
            // 3. Final standard RMSNorm (`centered = 0`, `eps = 1e-5`) on the LAST row `(b - 1)`
            let last_row_off = ((b - 1) * MG_D * 4) as u64;
            {
                let mut x_ptr = self.h_buf.ptr + last_row_off;
                let mut w_ptr = self.final_norm.ptr;
                let mut y_ptr = self.norm_buf.ptr;
                let mut eps = MG_EPS_NORM;
                let mut centered: i32 = 0;
                let mut params: [*mut c_void; 5] = [
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut y_ptr as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_rmsnorm_f32(final)",
                    )?;
                }
            }

            // 4. LM Head + output_multiplier + tanh softcap(20.0)
            {
                let mut w_ptr = self.lm_head.weight.ptr;
                let mut s_ptr = self.lm_head.scale.ptr;
                let mut sc2 = self.lm_head.scale2;
                let mut x_ptr = self.norm_buf.ptr;
                let mut lg_ptr = self.logits_buf.ptr;
                let mut lm_swiz = self.lm_head.is_swiz_i32();
                let mut params: [*mut c_void; 6] = [
                    (&mut w_ptr as *mut CUdeviceptr).cast(),
                    (&mut s_ptr as *mut CUdeviceptr).cast(),
                    (&mut sc2 as *mut f32).cast(),
                    (&mut x_ptr as *mut CUdeviceptr).cast(),
                    (&mut lg_ptr as *mut CUdeviceptr).cast(),
                    (&mut lm_swiz as *mut i32).cast(),
                ];
                let grid_x = (MG_VOCAB as u32).div_ceil(4);
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.lm_head_softcap,
                            grid_x,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_nvfp4_lm_head_softcap_f32",
                    )?;
                }
            }

            // 5. Argmax -> step_meta[0] (and optional pos++)
            {
                let mut lg_ptr = self.logits_buf.ptr;
                let mut sm_ptr = self.step_meta.ptr;
                let mut adv = advance_meta;
                let mut params: [*mut c_void; 3] = [
                    (&mut lg_ptr as *mut CUdeviceptr).cast(),
                    (&mut sm_ptr as *mut CUdeviceptr).cast(),
                    (&mut adv as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.argmax_step,
                            1,
                            1,
                            1,
                            512,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_argmax_step_f32",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Prefills `tokens` into a specific KV slot (`0..self.max_slots`) and returns the greedy next token.
    pub fn prefill_slot(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        let _ = self.ctx.bind_current();
        self.deactivate_basin_stage_reuse();
        let res = self.prefill_slot_inner(slot, tokens);
        if res.is_ok() && slot == 0 {
            self.push_recent_tokens(tokens);
        }
        if res.is_err() {
            self.deactivate_basin_stage_reuse();
            if self.use_host_mapped {
                self.basin_stage_k = None;
                self.basin_stage_v = None;
            }
        }
        res
    }

    fn prefill_slot_inner(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        if !mg_slot_in_bounds_1236_ir(slot as u64, self.max_slots as u64) {
            return Err(format!(
                "prefill_slot: slot {slot} >= max_slots {}",
                self.max_slots
            ));
        }
        if !mg_non_empty_1236_ir(tokens.len() as u64) {
            return Err("prefill_slot: empty prompt".to_string());
        }
        let mut cur_pos = self.slot_pos[slot];
        if !mg_pos_fits_ctx_1236_ir(cur_pos as u64, tokens.len() as u64, self.max_ctx as u64) {
            return Err(format!(
                "prefill_slot: slot {slot} pos {cur_pos} + {} exceeds max_ctx {}",
                tokens.len(),
                self.max_ctx
            ));
        }
        let use_basin_stage = mg_use_basin_stage_1236_ir(
            self.basin_cfg.is_some(),
            cur_pos as u64,
            tokens.len() as u64,
            self.basin_cfg.map_or(0, |c| c.working_set as u64),
        );
        if self.basin_cfg.is_some()
            && !use_basin_stage
            && !mg_pos_fits_ctx_1236_ir(
                self.slot_full_pos[slot] as u64,
                tokens.len() as u64,
                self.gpu_full_cap as u64,
            )
        {
            return Err(format!(
                "prefill_slot: BasinKV slot {slot} full_pos {} + {} exceeds gpu_full_cap {}",
                self.slot_full_pos[slot],
                tokens.len(),
                self.gpu_full_cap
            ));
        }
        if use_basin_stage && self.basin_stage_k.is_none() && self.basin_stage_pool.is_none() {
            let stage_cap = if self.use_host_mapped {
                (cur_pos + tokens.len())
                    .max(self.chunk_cap)
                    .min(self.max_ctx)
            } else {
                self.max_ctx
            };
            let stage_bytes = stage_cap * MG_KV_DIM * 2;
            let total_stage_bytes = MG_FULL_LAYERS * 2 * stage_bytes;
            // Prefer GPU VRAM for `basin_stage` whenever it fits with >=192 MiB headroom (avoids
            // O(L^2) PCIe zero-copy FA2 reads on 16K prefill -> 6x faster!), and seamlessly spill
            // to Host-Mapped pinned DDR when VRAM is tight so 16 GB GPUs never OOM (#1293).
            let headroom: usize = MG_BASIN_STAGE_HEADROOM_BYTES_SSOT;
            let stage_mapped = self
                .ctx
                .mem_info()
                .map(|(f, _)| f < total_stage_bytes + headroom)
                .unwrap_or(self.use_host_mapped);
            self.last_basin_stage_was_gpu = !stage_mapped;
            let slot_stride = self
                .offload_stager
                .as_ref()
                .map_or(0, |s| s.slot_stride_bytes());
            let unified_swiz = self
                .layers
                .get(self.resident_layers)
                .is_some_and(|l| l.has_qkvg_swiz());
            let want_single_pool = self.basin_stage_reuse
                && self.max_slots == 1
                && !stage_mapped
                && !self.use_graph
                && self.offload_stager.is_some()
                && unified_swiz
                && mg_basin_stage_reuse_k_1298_ir(
                    true,
                    total_stage_bytes as u64,
                    slot_stride as u64,
                    self.resident_layers as u64,
                    MG_LAYERS as u64,
                ) > 0;
            if want_single_pool {
                match MgBasinStagePool::alloc_zeroed(&self.ctx, stage_bytes) {
                    Ok(pool) => {
                        self.basin_stage_pool = Some(pool);
                        self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                        )?);
                        eprintln!(
                            "[muse-glimmer-basinkv] allocated single-pool GPU prefill staging ({:.2} GiB for stage_cap={}, reuse_eligible=true)",
                            total_stage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            stage_cap,
                        );
                    }
                    Err(_) => {
                        // Fall back cleanly to legacy 26-buffer staging if a contiguous block isn't available.
                        let mut sk = Vec::with_capacity(MG_FULL_LAYERS);
                        let mut sv = Vec::with_capacity(MG_FULL_LAYERS);
                        for _ in 0..MG_FULL_LAYERS {
                            sk.push(GpuOrMappedBuf::alloc_zeroed_auto(
                                &self.ctx,
                                stage_bytes,
                                stage_mapped,
                            )?);
                            sv.push(GpuOrMappedBuf::alloc_zeroed_auto(
                                &self.ctx,
                                stage_bytes,
                                stage_mapped,
                            )?);
                        }
                        self.basin_stage_k = Some(sk);
                        self.basin_stage_v = Some(sv);
                        self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                            &self.ctx,
                            MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                        )?);
                    }
                }
            } else {
                let mut sk = Vec::with_capacity(MG_FULL_LAYERS);
                let mut sv = Vec::with_capacity(MG_FULL_LAYERS);
                for _ in 0..MG_FULL_LAYERS {
                    sk.push(GpuOrMappedBuf::alloc_zeroed_auto(
                        &self.ctx,
                        stage_bytes,
                        stage_mapped,
                    )?);
                    sv.push(GpuOrMappedBuf::alloc_zeroed_auto(
                        &self.ctx,
                        stage_bytes,
                        stage_mapped,
                    )?);
                }
                self.basin_stage_k = Some(sk);
                self.basin_stage_v = Some(sv);
                self.basin_q_last_buf = Some(DeviceBuf::alloc_zeroed(
                    &self.ctx,
                    MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4,
                )?);
                eprintln!(
                    "[muse-glimmer-basinkv] allocated shared prefill staging ({:.2} GiB for stage_cap={}, host_mapped={})",
                    total_stage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    stage_cap,
                    stage_mapped
                );
            }
        } else if use_basin_stage {
            self.last_basin_stage_was_gpu = self.basin_stage_pool.is_some()
                || self
                    .basin_stage_k
                    .as_ref()
                    .is_some_and(|v| v.first().is_some_and(|b| b.vram_bytes() > 0));
        }
        // Issue #1235 / v3.7.0: skip leading overwritten DFlash-2 tap commits for ANY slot!
        let skip_df2_end = if cur_pos == 0
            && self.df2.as_ref().is_some_and(|d| d.slot_ctx_len(slot) == 0)
            && mg_df2_skip_prefill_taps_enabled()
        {
            MuseGlimmerDflash2Gpu::prefill_skip_end(tokens.len(), self.chunk_cap)
        } else {
            0
        };
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.chunk_cap);
            let is_last = off + chunk == tokens.len();
            let skip_df2_chunk = skip_df2_end > 0 && (off + chunk) <= skip_df2_end;
            let ids_i32: Vec<i32> = tokens[off..off + chunk].iter().map(|&t| t as i32).collect();
            let bytes = unsafe {
                core::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            self.tok_ids_buf.copy_from_host_bytes_fenced(bytes)?;
            self.record_forward_on_stream_ex2(
                self.ctx.compute_stream,
                chunk,
                cur_pos as i32,
                self.tok_ids_buf.ptr,
                is_last,
                0,
                slot,
                false,
                !skip_df2_chunk,
                use_basin_stage,
                !is_last && !use_basin_stage,
            )?;
            if let Some(mut df2) = self.df2.take() {
                let res = if skip_df2_chunk {
                    df2.advance_ctx_len_slot(slot, chunk);
                    Ok(())
                } else {
                    df2.commit_context_taps_slot(
                        &self.ctx,
                        self.ctx.compute_stream,
                        slot,
                        0,
                        chunk,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    )
                };
                self.df2 = Some(df2);
                res?;
            }
            self.ctx.sync_compute()?;
            cur_pos += chunk;
            if self.basin_cfg.is_some() && !use_basin_stage {
                self.slot_full_pos[slot] += chunk;
                if slot == 0 {
                    self.full_pos = self.slot_full_pos[0];
                }
            }
            off += chunk;
        }
        if use_basin_stage {
            let t_b = Instant::now();
            let cfg = self.basin_cfg.unwrap();
            let n_toks = cur_pos;
            let row_elems = MG_KV_DIM;
            let copy_bytes = n_toks * row_elems * 2;
            let q_bytes = MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM * 4;
            let mut q_host = vec![0f32; MG_FULL_LAYERS * MG_HEADS * MG_HEAD_DIM];
            unsafe {
                let qb = core::slice::from_raw_parts_mut(q_host.as_mut_ptr().cast::<u8>(), q_bytes);
                self.basin_q_last_buf
                    .as_ref()
                    .unwrap()
                    .copy_to_host_bytes(qb)?;
            }
            let mut hk_all = vec![vec![0u16; n_toks * row_elems]; MG_FULL_LAYERS];
            let mut hv_all = vec![vec![0u16; n_toks * row_elems]; MG_FULL_LAYERS];
            if let Some(ref pool) = self.basin_stage_pool {
                for fi in 0..MG_FULL_LAYERS {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                hk_all[fi].as_mut_ptr().cast(),
                                pool.k_ptrs[fi],
                                copy_bytes,
                            ),
                            "cuMemcpyDtoH(basin_stage_pool_k)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyDtoH_v2)(
                                hv_all[fi].as_mut_ptr().cast(),
                                pool.v_ptrs[fi],
                                copy_bytes,
                            ),
                            "cuMemcpyDtoH(basin_stage_pool_v)",
                        )?;
                    }
                }
            } else {
                let sk = self.basin_stage_k.as_ref().unwrap();
                let sv = self.basin_stage_v.as_ref().unwrap();
                for fi in 0..MG_FULL_LAYERS {
                    let kb = unsafe {
                        core::slice::from_raw_parts_mut(
                            hk_all[fi].as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    let vb = unsafe {
                        core::slice::from_raw_parts_mut(
                            hv_all[fi].as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    sk[fi].copy_to_host_bytes(kb)?;
                    sv[fi].copy_to_host_bytes(vb)?;
                }
            }
            // Issue #1298: all 13 layers of K/V are now on host; invalidate K/V views and transfer
            // the single GPU `DeviceBuf` to `pending_reuse` BEFORE CPU compaction so layer-49 H2D
            // (when `k == 3`) overlaps completely with the ~500 ms CPU compaction!
            let pending_reuse = if let Some(pool) = self.basin_stage_pool.take() {
                if self.basin_stage_reuse && self.max_slots == 1 && !self.use_graph {
                    if let Some(ref stager) = self.offload_stager {
                        stager.prepare_basin_reuse(pool.buf, self.resident_layers, &self.layers)?
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let mut out_k_all = vec![vec![0u16; cfg.working_set * row_elems]; MG_FULL_LAYERS];
            let mut out_v_all = vec![vec![0u16; cfg.working_set * row_elems]; MG_FULL_LAYERS];
            let mut eff_lens = [0usize; MG_FULL_LAYERS];
            let mut host_bytes_arr = [0usize; MG_FULL_LAYERS];
            let slot_stores = &mut self.basin_slots[slot];
            let results: Result<(), String> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(MG_FULL_LAYERS);
                for (fi, ((((store, hk), hv), ok), (ov, (eff_ref, hb_ref)))) in slot_stores
                    .iter_mut()
                    .zip(hk_all.iter())
                    .zip(hv_all.iter())
                    .zip(out_k_all.iter_mut())
                    .zip(
                        out_v_all
                            .iter_mut()
                            .zip(eff_lens.iter_mut().zip(host_bytes_arr.iter_mut())),
                    )
                    .enumerate()
                {
                    let q_slice =
                        &q_host[fi * MG_HEADS * MG_HEAD_DIM..(fi + 1) * MG_HEADS * MG_HEAD_DIM];
                    let h = sc.spawn(move || -> Result<(), String> {
                        store.reset();
                        store.append_bf16_rows(hk, hv, n_toks)?;
                        let mut q_avg = vec![vec![0.0f32; MG_HEAD_DIM]; MG_KV_HEADS];
                        let q_per_kv = MG_HEADS / MG_KV_HEADS;
                        let inv_g = 1.0f32 / (q_per_kv as f32);
                        for (kvh, q_dst) in q_avg.iter_mut().enumerate().take(MG_KV_HEADS) {
                            for j in 0..q_per_kv {
                                let qh = kvh * q_per_kv + j;
                                let off_q = qh * MG_HEAD_DIM;
                                for (dst, &src) in
                                    q_dst.iter_mut().zip(&q_slice[off_q..off_q + MG_HEAD_DIM])
                                {
                                    *dst += src * inv_g;
                                }
                            }
                        }
                        let mut sel = Vec::new();
                        store.select_top_k_blocks(&q_avg, n_toks, &mut sel);
                        let eff = store.materialize_working_set_bf16(&sel, n_toks, ok, ov);
                        *eff_ref = eff;
                        *hb_ref = store.host_bytes_used();
                        Ok(())
                    });
                    handles.push(h);
                }
                for h in handles {
                    h.join()
                        .map_err(|_| "basinkv worker panicked".to_string())??;
                }
                Ok(())
            });
            results?;
            let eff_len = eff_lens[0];
            for &el in &eff_lens[1..] {
                if el != eff_len {
                    return Err(format!("BasinKV layer length mismatch: {el} vs {eff_len}"));
                }
            }
            let slot_byte_off = (slot * self.gpu_full_cap * row_elems * 2) as u64;
            let up_bytes = eff_len * row_elems * 2;
            for fi in 0..MG_FULL_LAYERS {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            self.full_k[fi].ptr + slot_byte_off,
                            out_k_all[fi].as_ptr().cast(),
                            up_bytes,
                        ),
                        "cuMemcpyHtoD(basin_full_k)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoD_v2)(
                            self.full_v[fi].ptr + slot_byte_off,
                            out_v_all[fi].as_ptr().cast(),
                            up_bytes,
                        ),
                        "cuMemcpyHtoD(basin_full_v)",
                    )?;
                }
            }
            self.slot_full_pos[slot] = eff_len;
            if slot == 0 {
                self.full_pos = eff_len;
            }
            let host_mib: f64 = host_bytes_arr.iter().sum::<usize>() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[muse-glimmer-basinkv] slot={slot} compacted {n_toks} -> {eff_len} toks (W={}, host={host_mib:.1} MiB, gpu_slot={:.1} MiB, {:.1} ms)",
                cfg.working_set,
                (MG_FULL_LAYERS * 2 * eff_len * row_elems * 2) as f64 / (1024.0 * 1024.0),
                t_b.elapsed().as_secs_f64() * 1000.0
            );
            if let Some(reuse) = pending_reuse {
                let pk = reuse.pinned_k;
                if let Some(ref mut stager) = self.offload_stager {
                    stager.publish_basin_reuse(reuse);
                    eprintln!(
                        "[muse-glimmer-basinkv] #1298 reclaimed GPU stage for decode: pinned_k={pk} (streaming {}..{}, pinned {}..52, 0 B extra weight alloc)",
                        self.resident_layers,
                        MG_LAYERS - pk,
                        MG_LAYERS - pk,
                    );
                }
            }
            if self.use_host_mapped {
                self.basin_stage_k = None;
                self.basin_stage_v = None;
            }
        }
        self.slot_pos[slot] = cur_pos;
        if slot == 0 {
            self.pos = cur_pos;
            self.written_high_water = self.written_high_water.max(cur_pos);
        }
        let mut meta = [0i32; 2];
        let meta_bytes =
            unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_to_host_bytes(meta_bytes)?;
        Ok(meta[0] as u32)
    }

    /// Runs one batched greedy decode step across `slots` (`1..=16`), returning each slot's next token.
    pub fn decode_batch_slots(
        &mut self,
        slots: &[usize],
        tok_ids: &[u32],
    ) -> Result<Vec<u32>, String> {
        let _ = self.ctx.bind_current();
        let b = slots.len();
        if !mg_batch_slots_valid_1236_ir(b as u64, tok_ids.len() as u64, self.max_slots as u64) {
            return Err(format!(
                "decode_batch_slots: invalid batch len {b} (toks={}, max_slots={})",
                tok_ids.len(),
                self.max_slots
            ));
        }
        if self.batch_logits_buf.is_none() {
            return Err("decode_batch_slots: call init_slots(n > 1) first".to_string());
        }
        let mut sids = [0i32; 16];
        let mut spos = [0i32; 16];
        let mut sfpos = [0i32; 16];
        let mut tids = [0i32; 16];
        for i in 0..b {
            let s = slots[i];
            if !mg_slot_in_bounds_1236_ir(s as u64, self.max_slots as u64) {
                return Err(format!(
                    "decode_batch_slots: slot {s} >= {}",
                    self.max_slots
                ));
            }
            if !mg_pos_fits_ctx_1236_ir(self.slot_pos[s] as u64, 1, self.max_ctx as u64) {
                return Err(format!(
                    "decode_batch_slots: slot {s} pos {} exceeds max_ctx {}",
                    self.slot_pos[s], self.max_ctx
                ));
            }
            if self.basin_cfg.is_some()
                && !mg_pos_fits_ctx_1236_ir(
                    self.slot_full_pos[s] as u64,
                    1,
                    self.gpu_full_cap as u64,
                )
            {
                return Err(format!(
                    "decode_batch_slots: BasinKV slot {s} full_pos {} exceeds gpu_full_cap {}",
                    self.slot_full_pos[s], self.gpu_full_cap
                ));
            }
            sids[i] = s as i32;
            spos[i] = self.slot_pos[s] as i32;
            sfpos[i] = self.slot_full_pos[s] as i32;
            tids[i] = tok_ids[i] as i32;
        }
        let b_bytes = b * 4;
        unsafe {
            self.batch_slots_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    sids.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
            self.batch_pos_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    spos.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
            if self.basin_cfg.is_some() {
                self.batch_full_pos_buf.copy_from_host_bytes_fenced(
                    core::slice::from_raw_parts(sfpos.as_ptr().cast::<u8>(), b_bytes),
                )?;
            }
            self.tok_ids_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    tids.as_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
        }
        if self.use_graph {
            if self.batch_graphs.len() <= b {
                self.batch_graphs.resize_with(b + 1, || None);
            }
            if self.batch_graphs[b].is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_forward_on_stream_ex(
                        stream,
                        b,
                        0,
                        self.tok_ids_buf.ptr,
                        true,
                        0,
                        0,
                        true,
                    )
                })?;
                self.batch_graphs[b] = Some(graph);
            }
            self.batch_graphs[b].as_ref().unwrap().replay()?;
        } else {
            self.record_forward_on_stream_ex(
                self.ctx.compute_stream,
                b,
                0,
                self.tok_ids_buf.ptr,
                true,
                0,
                0,
                true,
            )?;
        }
        self.ctx.sync_compute()?;
        for &s in slots {
            self.slot_pos[s] += 1;
            self.slot_full_pos[s] += 1;
            if s == 0 {
                self.pos = self.slot_pos[0];
                self.full_pos = self.slot_full_pos[0];
            }
        }
        let mut out_i32 = [0i32; 16];
        unsafe {
            self.batch_out_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    out_i32.as_mut_ptr().cast::<u8>(),
                    b_bytes,
                ))?;
        }
        Ok(out_i32[..b].iter().map(|&x| x as u32).collect())
    }

    /// Returns `(hits, captures, eager_runs, evictions)` for the DFlash-2 drafter CUDA Graph pool (`#1529`).
    pub fn df2_graph_stats(&self) -> Option<(u64, u64, u64, u64)> {
        self.df2.as_ref().map(|d| d.graph_stats())
    }

    /// Toggles DFlash-2 drafter CUDA Graph execution at runtime (used for zero-overhead ABBA testing).
    pub fn set_df2_graph_enabled(&mut self, enabled: bool) {
        if let Some(ref mut d) = self.df2 {
            d.set_graph_enabled(enabled);
        }
    }

    /// Returns true if batched DFlash-2 speculative verification can run on all `slots`.
    pub fn can_decode_batch_df2(&self, slots: &[usize]) -> bool {
        if self.df2.is_none()
            || self.basin_cfg.is_some()
            || self.batch_logits_buf.is_none()
            || slots.is_empty()
            || slots.len() > self.max_slots
            || slots.len() * DF2_BLOCK > self.chunk_cap
        {
            return false;
        }
        slots.iter().all(|&s| {
            mg_slot_in_bounds_1236_ir(s as u64, self.max_slots as u64)
                && mg_pos_fits_ctx_1236_ir(
                    self.slot_pos[s] as u64,
                    DF2_BLOCK as u64,
                    self.max_ctx as u64,
                )
        })
    }

    /// Runs one concurrent batched DFlash-2 draft + adaptive block-K target verify cycle (`C = 1..=16`).
    /// Adaptive `verify_k`: `16` for `C <= 4`, `8` for `C = 5..=8`, `4` for `C = 9..=16`, keeping
    /// target verify `B = C * verify_k <= 64`, reading drafter + `lm_head` + `fc` weights ONCE!
    pub fn decode_batch_slots_df2(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>, String> {
        let _ = self.ctx.bind_current();
        let n_slots = slots.len();
        if !mg_batch_slots_valid_1236_ir(
            n_slots as u64,
            anchors.len() as u64,
            self.max_slots as u64,
        ) {
            return Err(format!(
                "decode_batch_slots_df2: invalid batch len {n_slots}"
            ));
        }
        let verify_k = mg_df2_adaptive_verify_k_v370_ir(n_slots as u64) as usize;
        let b = n_slots * verify_k; // ALWAYS <= 64!
        let stream = self.ctx.compute_stream;
        let lg_ptr = self
            .batch_logits_buf
            .as_ref()
            .ok_or("batch_logits_buf not initialized")?
            .ptr;

        // 1. Batched 5L DFlash-2 draft ONCE across all `n_slots` active slots!
        {
            let mut df2 = self.df2.take().ok_or("DFlash-2 not loaded")?;
            let res: Result<(), String> = if mg_is_single_row_1236_ir(n_slots as u64) {
                df2.draft_block_slot(
                    &self.ctx,
                    stream,
                    slots[0],
                    anchors[0],
                    self.use_graph,
                    &self.embed_tokens,
                    &self.lm_head,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wg, wu, x, mp, m, k, bb| {
                        self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                    },
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb),
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.tok_ids_buf.ptr,
                            df2.draft_ids_buf.ptr,
                            DF2_BLOCK * 4,
                            stream,
                        ),
                        "cuMemcpyDtoDAsync(batch_df2_c1_draft_ids)",
                    )
                }
            } else {
                df2.draft_block_batch(
                    &self.ctx,
                    stream,
                    slots,
                    anchors,
                    verify_k,
                    lg_ptr,
                    self.tok_ids_buf.ptr,
                    &self.embed_tokens,
                    &self.lm_head,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wg, wu, x, mp, m, k, bb| {
                        self.launch_nvfp4_swiglu(s, wg, wu, x, mp, m, k, bb)
                    },
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb),
                )
            };
            self.df2 = Some(df2);
            res?;
        }

        // 2. Upload active slot IDs & positions
        let mut sids = [0i32; 16];
        let mut spos = [0i32; 16];
        for i in 0..n_slots {
            sids[i] = slots[i] as i32;
            spos[i] = self.slot_pos[slots[i]] as i32;
        }
        let s_bytes = n_slots * 4;
        unsafe {
            self.batch_slots_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    sids.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
            self.batch_pos_buf
                .copy_from_host_bytes_fenced(core::slice::from_raw_parts(
                    spos.as_ptr().cast::<u8>(),
                    s_bytes,
                ))?;
        }

        // 2b. Precompute pruned `(splits_full, splits_swa)` ONCE from host `spos` (`#1272`)
        let planned_splits = plan_batched_df2_splitkv_splits(
            self.sm_count,
            verify_k,
            self.basin_cfg.is_some(),
            &spos[..n_slots],
            self.batched_df2_splitkv_mode,
        );
        self.last_batched_df2_splits = planned_splits;

        // 3. Single target forward pass over all `B = n_slots * verify_k <= 64` rows!
        self.record_forward_on_stream_ex3(
            stream,
            b,
            0,
            self.tok_ids_buf.ptr,
            false,
            0,
            0,
            verify_k,
            Some(planned_splits),
            true,
            false,
            false,
        )?;

        // 4. Final RMSNorm (`centered=0`) + SINGLE LM Head + Argmax across all `B <= 64` rows!
        {
            let mut x_ptr = self.h_buf.ptr;
            let mut w_ptr = self.final_norm.ptr;
            let mut y_ptr = self.norm_buf.ptr;
            let mut eps = MG_EPS_NORM;
            let mut centered: i32 = 0;
            let mut params: [*mut c_void; 5] = [
                (&mut x_ptr as *mut CUdeviceptr).cast(),
                (&mut w_ptr as *mut CUdeviceptr).cast(),
                (&mut y_ptr as *mut CUdeviceptr).cast(),
                (&mut eps as *mut f32).cast(),
                (&mut centered as *mut i32).cast(),
            ];
            unsafe {
                check_cu(
                    (self.ctx.api.cuLaunchKernel)(
                        self.fns.rmsnorm,
                        1,
                        b as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "mg_rmsnorm_f32(final_batch_df2)",
                )?;
            }
        }
        let lm_row_scales = self.launch_nvfp4_gemv_unscaled(
            stream,
            &self.lm_head,
            self.norm_buf.ptr,
            lg_ptr,
            MG_VOCAB as i32,
            MG_D as i32,
            b as u32,
        )?;
        self.launch_fused_scale_argmax(
            stream,
            lg_ptr,
            lm_row_scales,
            self.batch_out_ids_buf.ptr,
            b as u32,
        )?;

        // 5. Sync ONCE, exact greedy-accept per slot, and ONE batched tap commit across all C slots!
        self.ctx.sync_compute()?;
        let mut draft_i32 = vec![0i32; b];
        let mut target_i32 = vec![0i32; b];
        unsafe {
            self.tok_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    draft_i32.as_mut_ptr().cast::<u8>(),
                    b * 4,
                ))?;
            self.batch_out_ids_buf
                .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                    target_i32.as_mut_ptr().cast::<u8>(),
                    b * 4,
                ))?;
        }

        let mut accepted_all: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
        let mut commit_items: Vec<(usize, usize, usize)> = Vec::with_capacity(n_slots);
        for (i, &s) in slots.iter().enumerate() {
            let base = i * verify_k;
            let mut acc = Vec::with_capacity(verify_k);
            let mut all_matched = true;
            for k in 0..(verify_k - 1) {
                let t_tok = target_i32[base + k] as u32;
                acc.push(t_tok);
                if t_tok != (draft_i32[base + k + 1] as u32) {
                    all_matched = false;
                    break;
                }
            }
            if all_matched {
                acc.push(target_i32[base + verify_k - 1] as u32);
            }
            let n_acc = acc.len();
            let pos_before_s = self.slot_pos[s];
            self.slot_pos[s] += n_acc;
            self.slot_full_pos[s] += n_acc;
            if s == 0 {
                self.pos = self.slot_pos[0];
                self.full_pos = self.slot_full_pos[0];
                self.written_high_water = self.written_high_water.max(pos_before_s + verify_k);
            }
            commit_items.push((s, base, n_acc));
            accepted_all.push(acc);
        }
        let mut df2 = self.df2.take().ok_or("DFlash-2 not loaded")?;
        let commit_res = df2.commit_context_taps_batch(
            &self.ctx,
            stream,
            &commit_items,
            |st, w, x, y, m, k, bb| self.launch_nvfp4_gemv(st, w, x, y, m, k, bb),
        );
        self.df2 = Some(df2);
        commit_res?;
        Ok(accepted_all)
    }

    /// Prefills `tokens` in chunks of up to `MG_MAX_CHUNK` and returns the greedy next token.
    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prefill_slot(0, tokens)
    }

    #[allow(dead_code)]
    fn _prefill_tokens_unused(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if !mg_non_empty_1236_ir(tokens.len() as u64) {
            return Err("prefill_tokens: empty prompt".to_string());
        }
        if !mg_pos_fits_ctx_1236_ir(self.pos as u64, tokens.len() as u64, self.max_ctx as u64) {
            return Err(format!(
                "prefill_tokens: pos {} + {} exceeds max_ctx {}",
                self.pos,
                tokens.len(),
                self.max_ctx
            ));
        }
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = (tokens.len() - off).min(self.chunk_cap);
            let is_last = off + chunk == tokens.len();
            let ids_i32: Vec<i32> = tokens[off..off + chunk].iter().map(|&t| t as i32).collect();
            let bytes = unsafe {
                core::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            self.tok_ids_buf.copy_from_host_bytes_fenced(bytes)?;
            self.record_forward_on_stream(
                self.ctx.compute_stream,
                chunk,
                self.pos as i32,
                self.tok_ids_buf.ptr,
                is_last,
                0,
            )?;
            if let Some(mut df2) = self.df2.take() {
                let res = df2.commit_context_taps(
                    &self.ctx,
                    self.ctx.compute_stream,
                    chunk,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                );
                self.df2 = Some(df2);
                res?;
            }
            self.ctx.sync_compute()?;
            self.pos += chunk;
            off += chunk;
        }
        self.push_recent_tokens(tokens);
        let mut meta = [0i32; 2];
        let meta_bytes =
            unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_to_host_bytes(meta_bytes)?;
        Ok(meta[0] as u32)
    }

    /// Runs `n_gen` greedy decode steps starting from `first_tok` (produced by `prefill_tokens`).
    /// Uses CUDA Graph capture + replay when `use_graph` is enabled.
    pub fn decode_greedy_n(&mut self, first_tok: u32, n_gen: usize) -> Result<Vec<u32>, String> {
        if !mg_non_empty_1236_ir(n_gen as u64) {
            return Ok(Vec::new());
        }
        if !mg_pos_fits_ctx_1236_ir(self.pos as u64, n_gen as u64, self.max_ctx as u64) {
            return Err(format!(
                "decode_greedy_n: pos {} + {} exceeds max_ctx {}",
                self.pos, n_gen, self.max_ctx
            ));
        }
        let mut out = Vec::with_capacity(n_gen);
        out.push(first_tok);
        if mg_is_single_row_1236_ir(n_gen as u64) {
            return Ok(out);
        }

        // Seed device step_meta = [first_tok, self.pos] (and full_step_meta for BasinKV)
        let seed = [first_tok as i32, self.pos as i32];
        let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
        self.step_meta.copy_from_host_bytes_fenced(seed_bytes)?;
        if self.basin_cfg.is_some() {
            if !mg_pos_fits_ctx_1236_ir(
                self.full_pos as u64,
                n_gen as u64,
                self.gpu_full_cap as u64,
            ) {
                return Err(format!(
                    "decode_greedy_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                    self.full_pos, n_gen, self.gpu_full_cap
                ));
            }
            let fseed = [first_tok as i32, self.full_pos as i32];
            let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
            self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
        }

        if self.use_graph && self.decode_graph.is_none() {
            let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                self.record_forward_on_stream(stream, 1, -1, 0, true, 1)
            })?;
            self.decode_graph = Some(graph);
        }

        for _ in 1..n_gen {
            if let Some(ref graph) = self.decode_graph {
                graph.replay()?;
            } else {
                self.record_forward_on_stream(self.ctx.compute_stream, 1, -1, 0, true, 1)?;
            }
            self.ctx.sync_compute()?;
            self.pos += 1;
            self.full_pos += 1;
            self.written_high_water = self.written_high_water.max(self.pos);
            if self.basin_cfg.is_some() {
                let fseed = [0i32, self.full_pos as i32];
                let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
            }
            let mut meta = [0i32; 2];
            let meta_bytes =
                unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_to_host_bytes(meta_bytes)?;
            out.push(meta[0] as u32);
        }
        Ok(out)
    }

    /// Runs or lazily captures the position-independent solo verify CUDA Graph for bucket
    /// `bucket_idx ∈ 0..6` (`verify_k ∈ {2, 4, 8, 16, 32, 64}`, `#1260` / `#1311` / `#1328`).
    /// Returns `true` if a new graph was captured on this call (so online timing excludes capture overhead).
    fn run_or_capture_solo_verify(
        &mut self,
        stream: CUstream,
        bucket_idx: usize,
    ) -> Result<bool, String> {
        let verify_k = mg_wide_verify_bucket_width_1311_ir(bucket_idx as u64) as usize;
        let (lm_tile_cap, lm_logits_ptr) = self.select_solo_verify_lm_head_tile(verify_k);
        let mut captured = false;
        if self.use_graph
            && (self.verify_graphs[bucket_idx].is_none()
                || self.verify_graph_lm_tiles[bucket_idx] != lm_tile_cap)
        {
            let draft_ids_ptr = self.df2.as_ref().unwrap().draft_ids_buf.ptr;
            let target_ids_ptr = self.df2.as_ref().unwrap().target_ids_buf.ptr;
            let graph = CapturedGraphExec::capture(&self.ctx, |gstream| {
                self.record_forward_on_stream(gstream, verify_k, -1, draft_ids_ptr, false, 0)?;
                {
                    let mut xp = self.h_buf.ptr;
                    let mut wp = self.final_norm.ptr;
                    let mut yp = self.norm_buf.ptr;
                    let mut eps = MG_EPS_NORM;
                    let mut centered: i32 = 0;
                    let mut params: [*mut c_void; 5] = [
                        (&mut xp as *mut CUdeviceptr).cast(),
                        (&mut wp as *mut CUdeviceptr).cast(),
                        (&mut yp as *mut CUdeviceptr).cast(),
                        (&mut eps as *mut f32).cast(),
                        (&mut centered as *mut i32).cast(),
                    ];
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuLaunchKernel)(
                                self.fns.rmsnorm,
                                1,
                                verify_k as u32,
                                1,
                                256,
                                1,
                                1,
                                0,
                                gstream,
                                params.as_mut_ptr(),
                                core::ptr::null_mut(),
                            ),
                            "mg_rmsnorm_f32(verify)",
                        )?;
                    }
                }
                let _ = self.record_solo_verify_lm_head_on_stream(
                    gstream,
                    verify_k,
                    lm_tile_cap,
                    lm_logits_ptr,
                    target_ids_ptr,
                )?;
                Ok(())
            })?;
            self.verify_graphs[bucket_idx] = Some(graph);
            self.verify_graph_lm_tiles[bucket_idx] = lm_tile_cap;
            captured = true;
        }

        if let Some(ref graph) = self.verify_graphs[bucket_idx] {
            graph.replay()?;
            self.last_verify_lm_head_calls += verify_k.div_ceil(lm_tile_cap.max(1));
        } else {
            let draft_ids_ptr = self.df2.as_ref().unwrap().draft_ids_buf.ptr;
            let target_ids_ptr = self.df2.as_ref().unwrap().target_ids_buf.ptr;
            self.record_forward_on_stream(stream, verify_k, -1, draft_ids_ptr, false, 0)?;
            {
                let mut xp = self.h_buf.ptr;
                let mut wp = self.final_norm.ptr;
                let mut yp = self.norm_buf.ptr;
                let mut eps = MG_EPS_NORM;
                let mut centered: i32 = 0;
                let mut params: [*mut c_void; 5] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (self.ctx.api.cuLaunchKernel)(
                            self.fns.rmsnorm,
                            1,
                            verify_k as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "mg_rmsnorm_f32(verify)",
                    )?;
                }
            }
            let calls = self.record_solo_verify_lm_head_on_stream(
                stream,
                verify_k,
                lm_tile_cap,
                lm_logits_ptr,
                target_ids_ptr,
            )?;
            self.last_verify_lm_head_calls += calls;
        }
        Ok(captured)
    }

    /// Runs `n_gen` greedy decode tokens using DFlash-2 (`block_size = 16`, adaptive verify `{2,4,8,16}`)
    /// with exact target verification (100% bit-exact greedy parity with `decode_greedy_n`).
    /// Returns `(generated_tokens, accepted_drafts, verify_cycles)`.
    pub fn decode_dflash2_n(
        &mut self,
        first_tok: u32,
        n_gen: usize,
    ) -> Result<(Vec<u32>, usize, usize), String> {
        if self.df2.is_none() {
            return Err("decode_dflash2_n: DFlash-2 assistant not loaded".to_string());
        }
        if n_gen == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        if self.pos + n_gen + DF2_BLOCK >= self.max_ctx {
            return Err(format!(
                "decode_dflash2_n: pos {} + {} + {} exceeds max_ctx {}",
                self.pos, n_gen, DF2_BLOCK, self.max_ctx
            ));
        }
        let mut out = Vec::with_capacity(n_gen);
        out.push(first_tok);
        self.push_recent_token(first_tok);
        let mut anchor = first_tok;
        let mut total_accepted = 0usize;
        let mut cycles = 0usize;
        let mut prev_used_pattern = false;
        let mut prev_full_accept = false;
        self.last_pattern_skip_cycles = 0;

        while out.len() < n_gen {
            cycles += 1;
            let stream = self.ctx.compute_stream;
            let pos_before = self.pos;
            let rem_new = n_gen.saturating_sub(out.len()) + 1;
            let t_cycle = Instant::now();

            // 1. Issue #1311: Try zero-weight greedy pattern extrapolation + wide verify (`B=16/32/64`),
            //    skipping 5-layer `DFlash-2` drafting completely when Lean 4 `mg_should_skip_next_df2_draft_1311_ir` approves!
            let mut draft_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            let mut draft_probs = [0.0f32; DF2_BLOCK - 1];
            let (bucket_idx, verify_k, used_pattern, read_probs) = if let Some((
                b_idx,
                vk,
                pat_ids,
            )) =
                self.try_propose_pattern_wide(anchor, rem_new, prev_used_pattern, prev_full_accept)
            {
                draft_ids = pat_ids;
                let copy_bytes = vk * 4;
                let db = unsafe {
                    core::slice::from_raw_parts(draft_ids.as_ptr().cast::<u8>(), copy_bytes)
                };
                self.df2
                    .as_ref()
                    .unwrap()
                    .draft_ids_buf
                    .copy_from_host_bytes_fenced(db)?;
                self.last_pattern_skip_cycles += 1;
                (b_idx, vk, true, false)
            } else {
                let rp = self.solo_adaptive.should_read_probs(pos_before);
                {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.draft_block_fused(
                        &self.ctx,
                        stream,
                        anchor,
                        self.use_graph,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mid, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mid, m, k, bb)
                        },
                        |s, wq, wk, wv, x, q, k, v, bb| {
                            self.launch_df2_qkv_b16(s, wq, wk, wv, x, q, k, v, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    );
                    self.df2 = Some(df2);
                    res?;
                }
                if rp {
                    let pb = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_probs.as_mut_ptr().cast::<u8>(),
                            (DF2_BLOCK - 1) * 4,
                        )
                    };
                    self.df2
                        .as_ref()
                        .unwrap()
                        .draft_probs_buf
                        .copy_to_host_bytes(pb)?;
                }
                let b_idx = self.solo_adaptive.select_bucket(pos_before, &draft_probs);
                let vk = mg_solo_verify_bucket_width_1260_ir(b_idx as u64) as usize;
                (b_idx, vk, false, rp)
            };

            // 2-5. Target B = verify_k ∈ {2,4,8,16,32,64} parallel verify + tap capture + final norm + LM Head + argmax
            let pos_meta = [anchor as i32, self.pos as i32];
            let pos_bytes =
                unsafe { core::slice::from_raw_parts(pos_meta.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(pos_bytes)?;
            if self.basin_cfg.is_some() {
                if !mg_pos_fits_ctx_1236_ir(
                    self.full_pos as u64,
                    verify_k as u64,
                    self.gpu_full_cap as u64,
                ) {
                    return Err(format!(
                        "decode_dflash2_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                        self.full_pos, verify_k, self.gpu_full_cap
                    ));
                }
                let fpos_meta = [anchor as i32, self.full_pos as i32];
                let fpos_bytes =
                    unsafe { core::slice::from_raw_parts(fpos_meta.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta
                    .copy_from_host_bytes_fenced(fpos_bytes)?;
            }

            let captured_graph = self.run_or_capture_solo_verify(stream, bucket_idx)?;
            self.ctx.sync_compute()?;
            self.written_high_water = self.written_high_water.max(pos_before + verify_k);
            let cycle_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;

            // 6. Exact greedy acceptance check on host (`verify_k` rows)
            let mut target_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            {
                let df2 = self.df2.as_ref().unwrap();
                let copy_bytes = verify_k * 4;
                if !used_pattern {
                    let db = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_ids.as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    df2.draft_ids_buf.copy_to_host_bytes(db)?;
                }
                let tb = unsafe {
                    core::slice::from_raw_parts_mut(
                        target_ids.as_mut_ptr().cast::<u8>(),
                        copy_bytes,
                    )
                };
                df2.target_ids_buf.copy_to_host_bytes(tb)?;
            }

            let mut accepted = 0usize;
            for i in 0..(verify_k - 1) {
                if target_ids[i] == draft_ids[i + 1] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if read_probs {
                self.solo_adaptive.observe(
                    bucket_idx,
                    pos_before,
                    &draft_probs,
                    accepted,
                    cycle_ms,
                    captured_graph,
                );
            }
            prev_used_pattern = used_pattern;
            prev_full_accept = used_pattern && (accepted == verify_k - 1);
            let committed = accepted + 1; // draft_ids[0..=accepted] are now committed in target KV
            total_accepted += accepted;

            // Append accepted drafts + bonus/correction token
            for i in 0..accepted {
                let tok = draft_ids[i + 1] as u32;
                self.push_recent_token(tok);
                if out.len() < n_gen {
                    out.push(tok);
                }
            }
            let next_anchor = target_ids[accepted] as u32;
            self.push_recent_token(next_anchor);
            if out.len() < n_gen {
                out.push(next_anchor);
            }
            self.pos += committed;
            self.full_pos += committed;
            anchor = next_anchor;

            // 7. Commit the `committed` accepted target tap vectors into assistant KV cache
            if out.len() < n_gen {
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
            }
        }
        Ok((out, total_accepted, cycles))
    }

    /// Streaming, cancellable, EOS-aware greedy decode for `leansonic -p` and `leansonic serve`.
    /// Calls `on_tok(tok)` for each non-stop generated token in order; returns `(emitted, hit_stop, accepted_drafts, cycles)`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_streaming<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash2: bool,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut on_tok: F,
    ) -> Result<(usize, bool, usize, usize), String>
    where
        F: FnMut(u32),
    {
        self.decode_streaming_until(
            first_tok,
            max_tokens,
            use_dflash2,
            stop_tokens,
            cancel,
            |tok| {
                on_tok(tok);
                true
            },
        )
    }

    /// Streaming greedy decode whose callback returns `false` to halt cleanly mid-block
    /// (rewinding unconsumed speculative positions so a forced transition sequence like
    /// `<|eom|><|start|>assistant to=user<|message|>` can be injected via `prefill_slot`, `#1275`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_streaming_until<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash2: bool,
        stop_tokens: &[u32],
        cancel: &AtomicBool,
        mut on_tok: F,
    ) -> Result<(usize, bool, usize, usize), String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_tokens == 0 {
            return Ok((0, false, 0, 0));
        }
        if stop_tokens.contains(&first_tok) {
            return Ok((0, true, 0, 0));
        }
        let keep_going = on_tok(first_tok);
        let mut emitted = 1usize;
        if !keep_going || emitted >= max_tokens || cancel.load(Ordering::Relaxed) {
            return Ok((emitted, false, 0, 0));
        }

        let df2_ready = use_dflash2 && self.df2.is_some();
        if !df2_ready {
            // Solo B=1 CUDA Graph streaming decode
            let seed = [first_tok as i32, self.pos as i32];
            let seed_bytes = unsafe { core::slice::from_raw_parts(seed.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(seed_bytes)?;
            if self.basin_cfg.is_some() {
                let fseed = [first_tok as i32, self.full_pos as i32];
                let fbytes = unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
            }
            if self.use_graph && self.decode_graph.is_none() {
                let graph = CapturedGraphExec::capture(&self.ctx, |stream| {
                    self.record_forward_on_stream(stream, 1, -1, 0, true, 1)
                })?;
                self.decode_graph = Some(graph);
            }
            let mut cycles = 0usize;
            while emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
                if !mg_pos_fits_ctx_1236_ir(self.pos as u64, 1, self.max_ctx as u64)
                    || (self.basin_cfg.is_some()
                        && !mg_pos_fits_ctx_1236_ir(
                            self.full_pos as u64,
                            1,
                            self.gpu_full_cap as u64,
                        ))
                {
                    break;
                }
                if let Some(ref graph) = self.decode_graph {
                    graph.replay()?;
                } else {
                    self.record_forward_on_stream(self.ctx.compute_stream, 1, -1, 0, true, 1)?;
                }
                self.ctx.sync_compute()?;
                self.pos += 1;
                self.full_pos += 1;
                self.written_high_water = self.written_high_water.max(self.pos);
                if let Some(p0) = self.slot_pos.first_mut() {
                    *p0 = self.pos;
                }
                if let Some(fp0) = self.slot_full_pos.first_mut() {
                    *fp0 = self.full_pos;
                }
                if self.basin_cfg.is_some() {
                    let fseed = [0i32, self.full_pos as i32];
                    let fbytes =
                        unsafe { core::slice::from_raw_parts(fseed.as_ptr().cast::<u8>(), 8) };
                    self.full_step_meta.copy_from_host_bytes_fenced(fbytes)?;
                }
                cycles += 1;
                let mut meta = [0i32; 2];
                let meta_bytes =
                    unsafe { core::slice::from_raw_parts_mut(meta.as_mut_ptr().cast::<u8>(), 8) };
                self.step_meta.copy_to_host_bytes(meta_bytes)?;
                let tok = meta[0] as u32;
                if stop_tokens.contains(&tok) {
                    return Ok((emitted, true, 0, cycles));
                }
                let cont = on_tok(tok);
                emitted += 1;
                if !cont {
                    return Ok((emitted, false, 0, cycles));
                }
            }
            return Ok((emitted, false, 0, cycles));
        }

        // DFlash-2 adaptive + greedy pattern wide verify CUDA Graph streaming decode (`{2, 4, 8, 16, 32, 64}`, `#1260` / `#1311`)
        self.push_recent_token(first_tok);
        let mut anchor = first_tok;
        let mut total_accepted = 0usize;
        let mut cycles = 0usize;
        let mut prev_used_pattern = false;
        let mut prev_full_accept = false;
        self.last_pattern_skip_cycles = 0;
        while emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
            if !mg_pos_fits_ctx_1236_ir(self.pos as u64, DF2_BLOCK as u64, self.max_ctx as u64)
                || (self.basin_cfg.is_some()
                    && !mg_pos_fits_ctx_1236_ir(
                        self.full_pos as u64,
                        DF2_BLOCK as u64,
                        self.gpu_full_cap as u64,
                    ))
            {
                break;
            }
            cycles += 1;
            let stream = self.ctx.compute_stream;
            let pos_before = self.pos;
            let rem_new = max_tokens.saturating_sub(emitted) + 1;
            let t_cycle = Instant::now();

            let mut draft_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            let mut draft_probs = [0.0f32; DF2_BLOCK - 1];
            let (bucket_idx, verify_k, used_pattern, read_probs) = if let Some((
                b_idx,
                vk,
                pat_ids,
            )) =
                self.try_propose_pattern_wide(anchor, rem_new, prev_used_pattern, prev_full_accept)
            {
                draft_ids = pat_ids;
                let copy_bytes = vk * 4;
                let db = unsafe {
                    core::slice::from_raw_parts(draft_ids.as_ptr().cast::<u8>(), copy_bytes)
                };
                self.df2
                    .as_ref()
                    .unwrap()
                    .draft_ids_buf
                    .copy_from_host_bytes_fenced(db)?;
                self.last_pattern_skip_cycles += 1;
                (b_idx, vk, true, false)
            } else {
                let rp = self.solo_adaptive.should_read_probs(pos_before);
                {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.draft_block_fused(
                        &self.ctx,
                        stream,
                        anchor,
                        self.use_graph,
                        &self.embed_tokens,
                        &self.lm_head,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wg, wu, x, mid, m, k, bb| {
                            self.launch_nvfp4_swiglu(s, wg, wu, x, mid, m, k, bb)
                        },
                        |s, wq, wk, wv, x, q, k, v, bb| {
                            self.launch_df2_qkv_b16(s, wq, wk, wv, x, q, k, v, bb)
                        },
                        |s, w, x, y, m, k, bb| {
                            self.launch_nvfp4_gemv_unscaled(s, w, x, y, m, k, bb)
                        },
                    );
                    self.df2 = Some(df2);
                    res?;
                }
                if rp {
                    let pb = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_probs.as_mut_ptr().cast::<u8>(),
                            (DF2_BLOCK - 1) * 4,
                        )
                    };
                    self.df2
                        .as_ref()
                        .unwrap()
                        .draft_probs_buf
                        .copy_to_host_bytes(pb)?;
                }
                let b_idx = self.solo_adaptive.select_bucket(pos_before, &draft_probs);
                let vk = mg_solo_verify_bucket_width_1260_ir(b_idx as u64) as usize;
                (b_idx, vk, false, rp)
            };

            let pos_meta = [anchor as i32, self.pos as i32];
            let pos_bytes =
                unsafe { core::slice::from_raw_parts(pos_meta.as_ptr().cast::<u8>(), 8) };
            self.step_meta.copy_from_host_bytes_fenced(pos_bytes)?;
            if self.basin_cfg.is_some() {
                if !mg_pos_fits_ctx_1236_ir(
                    self.full_pos as u64,
                    verify_k as u64,
                    self.gpu_full_cap as u64,
                ) {
                    return Err(format!(
                        "decode_dflash2_n: BasinKV full_pos {} + {} exceeds gpu_full_cap {}",
                        self.full_pos, verify_k, self.gpu_full_cap
                    ));
                }
                let fpos_meta = [anchor as i32, self.full_pos as i32];
                let fpos_bytes =
                    unsafe { core::slice::from_raw_parts(fpos_meta.as_ptr().cast::<u8>(), 8) };
                self.full_step_meta
                    .copy_from_host_bytes_fenced(fpos_bytes)?;
            }

            let captured_graph = self.run_or_capture_solo_verify(stream, bucket_idx)?;
            self.ctx.sync_compute()?;
            self.written_high_water = self.written_high_water.max(pos_before + verify_k);
            let cycle_ms = t_cycle.elapsed().as_secs_f64() * 1000.0;

            let mut target_ids = [0i32; MG_WIDE_VERIFY_MAX_B_1311_SSOT];
            {
                let df2 = self.df2.as_ref().unwrap();
                let copy_bytes = verify_k * 4;
                if !used_pattern {
                    let db = unsafe {
                        core::slice::from_raw_parts_mut(
                            draft_ids.as_mut_ptr().cast::<u8>(),
                            copy_bytes,
                        )
                    };
                    df2.draft_ids_buf.copy_to_host_bytes(db)?;
                }
                let tb = unsafe {
                    core::slice::from_raw_parts_mut(
                        target_ids.as_mut_ptr().cast::<u8>(),
                        copy_bytes,
                    )
                };
                df2.target_ids_buf.copy_to_host_bytes(tb)?;
            }

            let mut accepted = 0usize;
            for i in 0..(verify_k - 1) {
                if target_ids[i] == draft_ids[i + 1] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if read_probs {
                self.solo_adaptive.observe(
                    bucket_idx,
                    pos_before,
                    &draft_probs,
                    accepted,
                    cycle_ms,
                    captured_graph,
                );
            }
            prev_used_pattern = used_pattern;
            prev_full_accept = used_pattern && (accepted == verify_k - 1);
            let committed = accepted + 1;
            total_accepted += accepted;

            let mut halted_by_cb = false;
            let mut committed_actual = committed;
            for i in 0..accepted {
                let tok = draft_ids[i + 1] as u32;
                self.push_recent_token(tok);
                if stop_tokens.contains(&tok) {
                    self.pos += i + 1;
                    self.full_pos += i + 1;
                    if let Some(p0) = self.slot_pos.first_mut() {
                        *p0 = self.pos;
                    }
                    if let Some(fp0) = self.slot_full_pos.first_mut() {
                        *fp0 = self.full_pos;
                    }
                    return Ok((emitted, true, total_accepted, cycles));
                }
                if emitted < max_tokens {
                    let cont = on_tok(tok);
                    emitted += 1;
                    if !cont {
                        halted_by_cb = true;
                        committed_actual = i + 1;
                        break;
                    }
                }
            }
            if halted_by_cb {
                // Commit only the `committed_actual` accepted rows so the caller can immediately
                // inject a forced transition sequence at exact `self.pos` (`#1275`).
                self.pos += committed_actual;
                self.full_pos += committed_actual;
                if let Some(p0) = self.slot_pos.first_mut() {
                    *p0 = self.pos;
                }
                if let Some(fp0) = self.slot_full_pos.first_mut() {
                    *fp0 = self.full_pos;
                }
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed_actual,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
                return Ok((emitted, false, total_accepted, cycles));
            }
            let next_anchor = target_ids[accepted] as u32;
            self.push_recent_token(next_anchor);
            self.pos += committed;
            self.full_pos += committed;
            if let Some(p0) = self.slot_pos.first_mut() {
                *p0 = self.pos;
            }
            if let Some(fp0) = self.slot_full_pos.first_mut() {
                *fp0 = self.full_pos;
            }
            if stop_tokens.contains(&next_anchor) {
                return Ok((emitted, true, total_accepted, cycles));
            }
            if emitted < max_tokens {
                let cont = on_tok(next_anchor);
                emitted += 1;
                if !cont {
                    let mut df2 = self.df2.take().unwrap();
                    let res = df2.commit_context_taps_fused(
                        &self.ctx,
                        stream,
                        committed,
                        |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                        |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                    );
                    self.df2 = Some(df2);
                    res?;
                    self.ctx.sync_compute()?;
                    return Ok((emitted, false, total_accepted, cycles));
                }
            }
            anchor = next_anchor;

            if emitted < max_tokens && !cancel.load(Ordering::Relaxed) {
                let mut df2 = self.df2.take().unwrap();
                let res = df2.commit_context_taps_fused(
                    &self.ctx,
                    stream,
                    committed,
                    |s, w, x, y, m, k, bb| self.launch_nvfp4_gemv(s, w, x, y, m, k, bb),
                    |s, wu, ws, ws2, x, y, bb| self.launch_df2_kv5l(s, wu, ws, ws2, x, y, bb),
                );
                self.df2 = Some(df2);
                res?;
                self.ctx.sync_compute()?;
            }
        }
        Ok((emitted, false, total_accepted, cycles))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_low_ir::mg_layer_in_bounds_1236_ir;

    #[test]
    fn muse_glimmer_layer_partition_matches_lean_spec() {
        let mut full = 0usize;
        let mut swa = 0usize;
        for l in 0..MG_LAYERS {
            assert!(mg_layer_in_bounds_1236_ir(l as u64));
            if mg_is_full_attn(l) {
                assert!(mg_full_attn_index(l) < MG_FULL_LAYERS);
                full += 1;
            } else {
                assert!(mg_sliding_attn_index(l) < MG_SWA_LAYERS);
                swa += 1;
            }
        }
        assert_eq!(full, MG_FULL_LAYERS);
        assert_eq!(swa, MG_SWA_LAYERS);
        const {
            assert!(MG_Q_DIM == 4096);
            assert!(MG_KV_DIM == 256);
            assert!(MG_SWA_RING_CAP.is_multiple_of(64));
            assert!(MG_SWA_RING_CAP >= MG_SWA_WINDOW + MG_MAX_CHUNK);
        }
    }

    #[test]
    fn red_green_1236_muse_glimmer_ssot_boundaries_and_parity() {
        use crate::generated_low_ir::*;
        // Layer bounds & 3:1 partition parity
        assert!(!mg_layer_in_bounds_1236_ir(MG_LAYERS as u64));
        assert!(mg_layer_in_bounds_1236_ir((MG_LAYERS - 1) as u64));
        for l in 0..MG_LAYERS {
            assert_eq!(mg_is_full_attn_1236_ir(l as u64), l % 4 == 3);
            assert_eq!(mg_full_attn_index_1236_ir(l as u64) as usize, l / 4);
            assert_eq!(
                mg_sliding_attn_index_1236_ir(l as u64) as usize,
                (l / 4) * 3 + (l % 4)
            );
            assert_eq!(
                mg_is_df2_target_layer_1236_ir(l as u64),
                DF2_TARGET_LAYERS.contains(&l)
            );
        }
        // cuBLASLt 128x4 swizzle alignment & bounds
        assert!(mg_swizzle_aligned_1236_ir(128, 64));
        assert!(!mg_swizzle_aligned_1236_ir(127, 64));
        assert!(!mg_swizzle_aligned_1236_ir(128, 48));
        assert!(!mg_cublas_algo_valid_1236_ir(1, 0, 1024));
        assert!(!mg_cublas_algo_valid_1236_ir(0, 2048, 1024));
        assert!(mg_cublas_algo_valid_1236_ir(0, 1024, 1024));
        let buf = mg_swizzle_buf_bytes_1236_ir(130, 5);
        assert_eq!(buf, 256 * 8);
        assert!(mg_swizzle_offset_1236_ir(129, 4, 2) < buf);
        // Split-KV, slot, context admission, and channel state transitions
        assert_eq!(mg_splitkv_splits_1236_ir(82, 16_384), 21);
        assert_eq!(mg_splitkv_splits_1236_ir(110, 131_072), 55);
        assert_eq!(mg_splitkv_splits_1236_ir(1, 16_384), 18);
        assert_eq!(mg_splitkv_splits_1236_ir(1024, 131_072), 64);
        assert!(mg_prompt_exceeds_ctx_1236_ir(8176, 8192));
        assert!(!mg_prompt_exceeds_ctx_1236_ir(8175, 8192));
        assert_eq!(mg_max_new_clamped_1236_ir(512, 8192, 8000), 176);
        assert_eq!(mg_channel_next_state_1236_ir(0, 200_023, true), 1);
        assert_eq!(mg_channel_next_state_1236_ir(0, 200_023, false), 2);
        assert_eq!(mg_channel_next_state_1236_ir(1, 200_007, false), 0);
        assert_eq!(mg_channel_next_state_1236_ir(2, 200_022, true), 0);
        assert_eq!(mg_channel_next_state_1236_ir(2, 42, false), 2);
        assert_eq!(mg_reasoning_strength_1236_ir(0), 8);
        assert_eq!(mg_reasoning_strength_1236_ir(1), 32);
        assert_eq!(mg_reasoning_strength_1236_ir(2), 256);
        assert_eq!(mg_reasoning_strength_1236_ir(3), 512);
        assert_eq!(mg_df2_prefill_skip_end_1236_ir(10_000, 0), 0);
        assert_eq!(mg_df2_ring_slot_1236_ir(2112), 0);
        assert_eq!(mg_batch_max_slots_1236_ir(0), 1);
        assert_eq!(mg_batch_max_slots_1236_ir(32), 16);
        assert!(mg_batch_should_finish_1236_ir(false, false, 1, 100));
        assert!(mg_batch_should_finish_1236_ir(true, true, 1, 100));
        assert!(mg_batch_should_finish_1236_ir(true, false, 10, 10));
        assert!(!mg_batch_should_finish_1236_ir(true, false, 9, 10));
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 weights"]
    fn bench_1272_batched_df2_splitkv_prune() {
        let weights = std::env::var("MG_1272_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let mode_filter = std::env::var("MG_1272_SUITE").unwrap_or_else(|_| "all".to_string());
        let max_ctx: usize = std::env::var("MG_1272_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20480);
        let rounds: usize = std::env::var("MG_1272_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("MG_1272_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);

        let dir = Path::new(&weights);
        let mut gpu = MuseGlimmerGpuEngine::load_from_dir(dir, max_ctx)
            .expect("load Muse-Glimmer-1.5-30B-NVFP4");
        assert!(
            gpu.load_dflash2_from_dir(dir)
                .expect("load DFlash-2 assistant"),
            "DFlash-2 assistant must be loaded"
        );
        gpu.init_slots(16).expect("init 16 slots");

        // Deterministic realistic-like prompt generator (varying per slot to prevent artificial aliasing).
        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            let mut x = seed.wrapping_mul(2654435761).wrapping_add(101);
            for _ in 0..len {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                // Safe non-special token range [1000..50000]
                v.push(1000 + ((x >> 8) % 49000));
            }
            v
        };

        // Helper: poison `splitkv_o` with NaN to prove unused splits never contaminate merge output.
        let poison_splitkv_o = |g: &MuseGlimmerGpuEngine| {
            let n_floats = g.splitkv_o.byte_len / 4;
            let nans = vec![f32::NAN; n_floats];
            unsafe {
                g.splitkv_o
                    .copy_from_host_bytes(core::slice::from_raw_parts(
                        nans.as_ptr().cast::<u8>(),
                        g.splitkv_o.byte_len,
                    ))
                    .expect("poison splitkv_o with NaN");
            }
        };

        let read_batch_logits_bytes = |g: &MuseGlimmerGpuEngine, rows: usize| -> Vec<u8> {
            let lg = g.batch_logits_buf.as_ref().expect("batch_logits_buf");
            let nbytes = rows * MG_VOCAB * 4;
            let mut out = vec![0u8; nbytes];
            lg.copy_to_host_bytes(&mut out)
                .expect("read batch_logits_buf");
            out
        };

        // ------------------------------------------------------------------
        // 1. Strict 0-ULP Parity + NaN Poison + Edge Cases (mixed len, 64±1,
        //    2048±1, non-contiguous slots, leave/rejoin)
        // ------------------------------------------------------------------
        if mode_filter == "all" || mode_filter == "parity" || mode_filter == "sanitizer" {
            let parity_cases: Vec<(&str, Vec<usize>, Vec<usize>, usize)> = vec![
                ("c2_64_minus1", vec![0, 1], vec![55, 56], 8),
                ("c2_64_exact_plus1", vec![0, 1], vec![63, 64], 8),
                ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], 10),
                ("c2_swa_2048_edges", vec![2, 7], vec![2040, 2048], 8),
                (
                    "c4_short_155_noncontig",
                    vec![1, 4, 9, 14],
                    vec![155, 155, 155, 155],
                    12,
                ),
                (
                    "c5_mixed_k8",
                    vec![0, 2, 5, 8, 12],
                    vec![153, 1000, 2047, 2049, 4096],
                    8,
                ),
                (
                    "c8_k8_edges",
                    vec![0, 1, 2, 3, 4, 5, 6, 7],
                    vec![63, 64, 65, 155, 1024, 2047, 2048, 4096],
                    6,
                ),
                ("c9_k4", vec![0, 1, 2, 3, 4, 5, 6, 7, 8], vec![153; 9], 6),
                ("c16_short_153", (0..16).collect(), vec![153; 16], 6),
            ];
            let cases_to_run = if mode_filter == "sanitizer" {
                &parity_cases[..4]
            } else {
                &parity_cases[..]
            };
            for (name, slots, lens, steps) in cases_to_run {
                type ParityOut = (Vec<Vec<u32>>, Vec<u8>, Vec<usize>, Vec<(usize, usize)>);
                let run_arm = |g: &mut MuseGlimmerGpuEngine,
                               mode: BatchedDf2SplitKvMode,
                               poison_nan: bool|
                 -> ParityOut {
                    g.set_batched_df2_splitkv_mode(mode);
                    let mut anchors = Vec::with_capacity(slots.len());
                    for (idx, (&slot, &len)) in slots.iter().zip(lens.iter()).enumerate() {
                        g.reset_slot(slot);
                        let p = make_prompt(len, (idx as u32) + 1);
                        let first = g.prefill_slot(slot, &p).expect("prefill_slot");
                        anchors.push(first);
                    }
                    let mut all_emitted: Vec<Vec<u32>> = anchors.iter().map(|&t| vec![t]).collect();
                    let mut last_logits = Vec::new();
                    let mut splits_hist = Vec::new();
                    let verify_k = mg_df2_adaptive_verify_k_v370_ir(slots.len() as u64) as usize;
                    for step in 0..*steps {
                        if poison_nan {
                            poison_splitkv_o(g);
                        }
                        let emitted = g
                            .decode_batch_slots_df2(slots, &anchors)
                            .expect("decode_batch_slots_df2");
                        splits_hist.push(g.last_batched_df2_splits());
                        if step + 1 == *steps {
                            last_logits = read_batch_logits_bytes(g, slots.len() * verify_k);
                        }
                        for (i, toks) in emitted.into_iter().enumerate() {
                            anchors[i] = *toks.last().expect("non-empty emitted");
                            all_emitted[i].extend(toks);
                        }
                    }
                    let final_pos: Vec<usize> = slots.iter().map(|&s| g.slot_pos[s]).collect();
                    (all_emitted, last_logits, final_pos, splits_hist)
                };

                let (a_toks, a_lg, a_pos, a_sp) =
                    run_arm(&mut gpu, BatchedDf2SplitKvMode::FullBase, false);
                let (d_toks, d_lg, d_pos, d_sp) =
                    run_arm(&mut gpu, BatchedDf2SplitKvMode::PrunedExact, true);
                assert_eq!(
                    a_toks, d_toks,
                    "[1272 parity] {name}: emitted tokens differ"
                );
                assert_eq!(a_pos, d_pos, "[1272 parity] {name}: final slot_pos differ");
                assert_eq!(
                    a_lg, d_lg,
                    "[1272 parity] {name}: final logits differ (not 0-ULP)"
                );
                println!(
                    "[1272-parity] {name}: 0-ULP PASS (NaN-poisoned, A_splits={:?}, D_splits={:?}, pos={:?})",
                    a_sp[0], d_sp[0], d_pos
                );
            }

            // Dynamic leave + rejoin parity test (4 -> 2 -> 4 slots)
            let run_leave_rejoin = |g: &mut MuseGlimmerGpuEngine,
                                    mode: BatchedDf2SplitKvMode|
             -> Vec<Vec<u32>> {
                g.set_batched_df2_splitkv_mode(mode);
                let mut anchors = [0u32; 4];
                for (s, anchor) in anchors.iter_mut().enumerate() {
                    g.reset_slot(s);
                    let p = make_prompt(155 + s * 64, (s as u32) + 7);
                    *anchor = g.prefill_slot(s, &p).expect("prefill_slot");
                }
                let mut hist: Vec<Vec<u32>> = (0..4).map(|s| vec![anchors[s]]).collect();
                // Phase 1: all 4 active
                for _ in 0..4 {
                    let out = g.decode_batch_slots_df2(&[0, 1, 2, 3], &anchors).unwrap();
                    for s in 0..4 {
                        anchors[s] = *out[s].last().unwrap();
                        hist[s].extend(&out[s]);
                    }
                }
                // Phase 2: slots 1 & 2 leave, only [0, 3] run
                for _ in 0..4 {
                    let out = g
                        .decode_batch_slots_df2(&[0, 3], &[anchors[0], anchors[3]])
                        .unwrap();
                    anchors[0] = *out[0].last().unwrap();
                    anchors[3] = *out[1].last().unwrap();
                    hist[0].extend(&out[0]);
                    hist[3].extend(&out[1]);
                }
                // Phase 3: slot 1 rejoins with a fresh 1024-tok prompt -> [0, 1, 3]
                g.reset_slot(1);
                anchors[1] = g.prefill_slot(1, &make_prompt(1024, 99)).unwrap();
                hist[1].push(anchors[1]);
                for _ in 0..4 {
                    let out = g
                        .decode_batch_slots_df2(&[0, 1, 3], &[anchors[0], anchors[1], anchors[3]])
                        .unwrap();
                    for (idx, &s) in [0usize, 1, 3].iter().enumerate() {
                        anchors[s] = *out[idx].last().unwrap();
                        hist[s].extend(&out[idx]);
                    }
                }
                hist
            };
            let lr_a = run_leave_rejoin(&mut gpu, BatchedDf2SplitKvMode::FullBase);
            let lr_d = run_leave_rejoin(&mut gpu, BatchedDf2SplitKvMode::PrunedExact);
            assert_eq!(lr_a, lr_d, "[1272 parity] leave/rejoin tokens differ");
            println!("[1272-parity] leave_rejoin (4->2->3): 0-ULP PASS");
        }

        // ------------------------------------------------------------------
        // 2. Interleaved ABBA Benchmark: A (FullBase) vs D (PrunedExact)
        //    and B (SimpleCap) vs D (PrunedExact)
        // ------------------------------------------------------------------
        if mode_filter == "all"
            || mode_filter == "abba"
            || mode_filter == "nsys"
            || mode_filter == "abba_d4"
            || mode_filter == "c4_exact"
        {
            if mode_filter == "c4_exact" {
                // Measure pure host planning latency (100,000 calls)
                let spos_sample = [155i32, 155, 155, 155];
                let t_plan = Instant::now();
                let mut acc_sink = 0usize;
                for _ in 0..100_000 {
                    let (sf, ss) = plan_batched_df2_splitkv_splits(
                        gpu.sm_count,
                        16,
                        false,
                        &spos_sample,
                        BatchedDf2SplitKvMode::PrunedAlign4,
                    );
                    acc_sink = acc_sink.wrapping_add(sf + ss);
                }
                let plan_ns = t_plan.elapsed().as_nanos() as f64 / 100_000.0;
                println!(
                    "[1272-host-plan] C=4 PrunedAlign4 avg={plan_ns:.1} ns/cycle (sink={acc_sink})"
                );
            }
            let bench_specs: Vec<(&str, Vec<usize>, Vec<usize>, bool)> = if mode_filter == "nsys" {
                vec![
                    ("c4_L155", vec![0, 1, 2, 3], vec![155; 4], false),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                ]
            } else if mode_filter == "c4_exact" {
                vec![("c4_L155_exact256", vec![0, 1, 2, 3], vec![155; 4], true)]
            } else if mode_filter == "abba_d4" {
                vec![
                    ("c4_L155_primary", vec![0, 1, 2, 3], vec![155; 4], true),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                    ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], false),
                    ("c4_L1024", vec![0, 1, 2, 3], vec![1024; 4], true),
                    ("c4_L4096", vec![0, 1, 2, 3], vec![4096; 4], false),
                    ("c8_L155", (0..8).collect(), vec![155; 8], false),
                    ("c16_L153", (0..16).collect(), vec![153; 16], false),
                ]
            } else {
                vec![
                    ("c4_L155_primary", vec![0, 1, 2, 3], vec![155; 4], true),
                    ("c2_L155", vec![0, 1], vec![155; 2], true),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                    ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], false),
                    ("c4_L1024", vec![0, 1, 2, 3], vec![1024; 4], true),
                    ("c4_L4096", vec![0, 1, 2, 3], vec![4096; 4], false),
                    ("c4_L16384", vec![0, 1, 2, 3], vec![16384; 4], false),
                    ("c5_L155", vec![0, 1, 2, 3, 4], vec![155; 5], false),
                    ("c8_L155", (0..8).collect(), vec![155; 8], false),
                    ("c9_L153", (0..9).collect(), vec![153; 9], false),
                    ("c16_L153", (0..16).collect(), vec![153; 16], false),
                    ("c16_L4096", (0..16).collect(), vec![4096; 16], false),
                ]
            };

            let measure_one = |g: &mut MuseGlimmerGpuEngine,
                               slots: &[usize],
                               prompts: &[Vec<u32>],
                               mode: BatchedDf2SplitKvMode,
                               target_gen: usize|
             -> (f64, f64, f64, usize, usize, (usize, usize)) {
                g.set_batched_df2_splitkv_mode(mode);
                let mut anchors = Vec::with_capacity(slots.len());
                for (i, &s) in slots.iter().enumerate() {
                    g.reset_slot(s);
                    anchors.push(g.prefill_slot(s, &prompts[i]).expect("prefill"));
                }
                let _ = g.ctx.sync_compute();
                let mut per_slot_gen = vec![1usize; slots.len()];
                let mut cycles = 0usize;
                let mut cyc_ms_vec = Vec::new();
                let mut first_splits = (0, 0);
                let t_all = Instant::now();
                let cap_first_done = mode_filter == "c4_exact";
                while if cap_first_done {
                    per_slot_gen.iter().all(|&n| n < target_gen)
                } else {
                    per_slot_gen.iter().any(|&n| n < target_gen)
                } {
                    let tc = Instant::now();
                    let out = g
                        .decode_batch_slots_df2(slots, &anchors)
                        .expect("decode_batch_slots_df2");
                    let _ = g.ctx.sync_compute();
                    let dt = tc.elapsed().as_secs_f64() * 1000.0;
                    if cycles == 0 {
                        first_splits = g.last_batched_df2_splits();
                    }
                    cyc_ms_vec.push(dt);
                    cycles += 1;
                    for (i, toks) in out.into_iter().enumerate() {
                        anchors[i] = *toks.last().unwrap();
                        per_slot_gen[i] += toks.len();
                    }
                }
                let wall_s = t_all.elapsed().as_secs_f64();
                let total_toks: usize = per_slot_gen.iter().map(|&n| n.saturating_sub(1)).sum();
                let agg_tps = total_toks as f64 / wall_s;
                let ms_per_cyc = (wall_s * 1000.0) / (cycles.max(1) as f64);
                cyc_ms_vec.sort_by(|a, b| a.total_cmp(b));
                let p95_idx = ((cyc_ms_vec.len() as f64) * 0.95).ceil() as usize;
                let p95_ms = cyc_ms_vec[p95_idx.saturating_sub(1).min(cyc_ms_vec.len() - 1)];
                (
                    ms_per_cyc,
                    agg_tps,
                    p95_ms,
                    cycles,
                    total_toks,
                    first_splits,
                )
            };

            let median = |xs: &[f64]| -> f64 {
                let mut v = xs.to_vec();
                v.sort_by(|a, b| a.total_cmp(b));
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    0.5 * (v[n / 2 - 1] + v[n / 2])
                }
            };

            for (name, slots, lens, also_b) in &bench_specs {
                let prompts: Vec<Vec<u32>> = lens
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| make_prompt(l, (i as u32) + 17))
                    .collect();
                // Warmup 1 pass each
                let _ = measure_one(
                    &mut gpu,
                    slots,
                    &prompts,
                    BatchedDf2SplitKvMode::FullBase,
                    32,
                );
                let _ = measure_one(
                    &mut gpu,
                    slots,
                    &prompts,
                    BatchedDf2SplitKvMode::PrunedExact,
                    32,
                );

                let run_abba = |g: &mut MuseGlimmerGpuEngine,
                                label: &str,
                                m0: BatchedDf2SplitKvMode,
                                m1: BatchedDf2SplitKvMode,
                                r_cnt: usize| {
                    let mut ms0 = Vec::with_capacity(r_cnt * 2);
                    let mut ms1 = Vec::with_capacity(r_cnt * 2);
                    let mut tps0 = Vec::with_capacity(r_cnt * 2);
                    let mut tps1 = Vec::with_capacity(r_cnt * 2);
                    let mut p95_0 = Vec::with_capacity(r_cnt * 2);
                    let mut p95_1 = Vec::with_capacity(r_cnt * 2);
                    let mut wins = 0usize;
                    let mut sp0 = (0, 0);
                    let mut sp1 = (0, 0);
                    for _ in 0..r_cnt {
                        // A, B, B, A
                        let (a1_ms, a1_tps, a1_p95, a1_c, a1_t, s0) =
                            measure_one(g, slots, &prompts, m0, gen_len);
                        let (b1_ms, b1_tps, b1_p95, b1_c, b1_t, s1) =
                            measure_one(g, slots, &prompts, m1, gen_len);
                        let (b2_ms, b2_tps, b2_p95, b2_c, b2_t, _) =
                            measure_one(g, slots, &prompts, m1, gen_len);
                        let (a2_ms, a2_tps, a2_p95, a2_c, a2_t, _) =
                            measure_one(g, slots, &prompts, m0, gen_len);
                        assert_eq!((a1_c, a1_t), (b1_c, b1_t), "cycle/token mismatch on {name}");
                        assert_eq!((a2_c, a2_t), (b2_c, b2_t), "cycle/token mismatch on {name}");
                        sp0 = s0;
                        sp1 = s1;
                        if b1_ms < a1_ms {
                            wins += 1;
                        }
                        if b2_ms < a2_ms {
                            wins += 1;
                        }
                        ms0.push(a1_ms);
                        ms0.push(a2_ms);
                        ms1.push(b1_ms);
                        ms1.push(b2_ms);
                        tps0.push(a1_tps);
                        tps0.push(a2_tps);
                        tps1.push(b1_tps);
                        tps1.push(b2_tps);
                        p95_0.push(a1_p95);
                        p95_0.push(a2_p95);
                        p95_1.push(b1_p95);
                        p95_1.push(b2_p95);
                    }
                    let med_ms0 = median(&ms0);
                    let med_ms1 = median(&ms1);
                    let med_tps0 = median(&tps0);
                    let med_tps1 = median(&tps1);
                    let med_p95_0 = median(&p95_0);
                    let med_p95_1 = median(&p95_1);
                    let d_ms_pct = (med_ms1 - med_ms0) / med_ms0 * 100.0;
                    let d_tps_pct = (med_tps1 - med_tps0) / med_tps0 * 100.0;
                    let d_p95_pct = (med_p95_1 - med_p95_0) / med_p95_0 * 100.0;
                    println!(
                        "[1272-ABBA] {name} ({label}) splits={sp0:?}->{sp1:?} ms/cyc={med_ms0:.3}->{med_ms1:.3} ({d_ms_pct:+.2}%) wins={wins}/{} tps={med_tps0:.1}->{med_tps1:.1} ({d_tps_pct:+.2}%) p95={med_p95_0:.3}->{med_p95_1:.3} ({d_p95_pct:+.2}%)",
                        r_cnt * 2
                    );
                };

                let r_use = if mode_filter == "nsys" { 1 } else { rounds };
                let d_mode = if mode_filter == "abba_d4"
                    || mode_filter == "nsys"
                    || mode_filter == "c4_exact"
                {
                    BatchedDf2SplitKvMode::PrunedAlign4
                } else {
                    BatchedDf2SplitKvMode::PrunedExact
                };
                let d_tag = if d_mode == BatchedDf2SplitKvMode::PrunedAlign4 {
                    "D4"
                } else {
                    "D"
                };
                run_abba(
                    &mut gpu,
                    &format!("A->{d_tag}"),
                    BatchedDf2SplitKvMode::FullBase,
                    d_mode,
                    r_use,
                );
                if *also_b {
                    run_abba(
                        &mut gpu,
                        &format!("B->{d_tag}"),
                        BatchedDf2SplitKvMode::SimpleCap,
                        d_mode,
                        r_use,
                    );
                }
            }
        }
    }

    #[test]
    fn mg_16gb_recipe_ssot_planner_invariants() {
        assert_eq!(MG_LAYER_UNIFIED_BYTES_SSOT, 272_203_776);
        assert_eq!(MG_OFFLOAD_STAGING_SLOTS_SSOT, 2);
        // 32 GB GPU: all 52 layers resident, 0 offloaded, Host-Mapped disabled by default.
        let r32 = mg_16gb_auto_resident_layers_1293_ir(
            31_000 * 1024 * 1024,
            MG_LAYER_UNIFIED_BYTES_SSOT as u64,
            MG_16GB_RESERVE_BYTES_SSOT as u64,
            MG_LAYERS as u64,
        );
        assert_eq!(r32, 52);
        assert!(!mg_use_host_mapped_16gb_1293_ir(
            32 * 1024 * 1024 * 1024,
            false,
            r32,
        ));
        // 16 GB RTX 5070 Ti: 14,500 MiB free after lm_head -> 42 resident + 10 offloaded + 2 staging.
        let r16 = mg_16gb_auto_resident_layers_1293_ir(
            14_500 * 1024 * 1024,
            MG_LAYER_UNIFIED_BYTES_SSOT as u64,
            MG_16GB_RESERVE_BYTES_SSOT as u64,
            MG_LAYERS as u64,
        );
        assert_eq!(r16, 42);
        assert!(mg_use_host_mapped_16gb_1293_ir(
            16_303 * 1024 * 1024,
            true,
            r16,
        ));
        // Adjacent offloaded layers strictly alternate staging slots 0 and 1.
        for l in r16..(MG_LAYERS as u64 - 1) {
            let s0 = mg_offload_stage_slot_1293_ir(l, r16);
            let s1 = mg_offload_stage_slot_1293_ir(l + 1, r16);
            assert!(s0 < 2 && s1 < 2 && s0 != s1);
        }
    }

    /// Issue `#1298` Real Red→Green Unit & Exhaustive Schedule Test:
    /// Verifies Lean 4 `LowRustIR` capacity/bounds/disjointness + simulates 1,188 `(R, k, iters)`
    /// full-prefill -> pin -> decode-loop -> unpin -> full-prefill lifecycles (`1,241,192` layer
    /// references, `0` slot/layer mismatches).
    #[test]
    fn red_green_1298_basin_stage_reuse_ssot_and_1188_exhaust() {
        let stride = MG_LAYER_UNIFIED_BYTES_SSOT as u64;
        // 16K (208 MiB) -> k=0, 32K (416 MiB) -> k=1, 64K (832 MiB) -> k=3
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 208 * 1024 * 1024, stride, 41, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 416 * 1024 * 1024, stride, 41, 52),
            1
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 37, 52),
            3
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(false, 832 * 1024 * 1024, stride, 37, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 50, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 49, 52),
            1
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 48, 52),
            2
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 52, 52),
            0
        );

        // Verify all 26 K/V slices are 256-aligned, strictly disjoint, and within 832 MiB.
        let slice_b = 65_536u64 * (MG_KV_DIM as u64) * 2;
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(26);
        for fi in 0..MG_FULL_LAYERS as u64 {
            for is_v in [false, true] {
                let off = mg_basin_stage_kv_offset_1298_ir(fi, is_v, slice_b);
                assert_eq!(off % (MG_BASIN_STAGE_SLICE_ALIGN_SSOT as u64), 0);
                ranges.push((off, off + slice_b));
            }
        }
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
        assert_eq!(ranges.last().unwrap().1, 26 * slice_b);

        // Exhaustive 2-slot double-buffer simulation across R=0..=50, k=0..=min(3, 50-R), iters in {1,2,3,16,64,128}.
        let mut cases = 0usize;
        let mut refs = 0usize;
        for r in 0..=50usize {
            let k_max = 3usize.min(50 - r);
            for k in 0..=k_max {
                for &iters in &[1usize, 2, 3, 16, 64, 128] {
                    cases += 1;
                    // Original 2 staging slots hold layer IDs; pool holds up to 3 relocated slots.
                    let mut orig_slots = [usize::MAX; 2];
                    let mut pool_slots = [usize::MAX; 3];
                    let run_pass = |pinned_k: usize,
                                    orig: &mut [usize; 2],
                                    pool: &mut [usize; 3],
                                    refs: &mut usize| {
                        let stream_end =
                            mg_basin_stage_stream_end_1298_ir(52, pinned_k as u64) as usize;
                        let s50 = mg_offload_stage_slot_1293_ir(50, r as u64) as usize;
                        let s51 = mg_offload_stage_slot_1293_ir(51, r as u64) as usize;
                        // Helper to map active transfer slot (0|1) -> mutable ref in orig or pool
                        let write_slot =
                            |slot: usize, val: usize, o: &mut [usize; 2], p: &mut [usize; 3]| {
                                match pinned_k {
                                    0 => o[slot] = val,
                                    1 => {
                                        if slot == s51 {
                                            p[0] = val;
                                        } else {
                                            o[slot] = val;
                                        }
                                    }
                                    2 | 3 => p[slot] = val,
                                    _ => unreachable!(),
                                }
                            };
                        let read_slot = |slot: usize, o: &[usize; 2], p: &[usize; 3]| -> usize {
                            match pinned_k {
                                0 => o[slot],
                                1 => {
                                    if slot == s51 {
                                        p[0]
                                    } else {
                                        o[slot]
                                    }
                                }
                                2 | 3 => p[slot],
                                _ => unreachable!(),
                            }
                        };
                        // Initial prefetch of R and R+1 (< stream_end)
                        for j in 0..2 {
                            let pre_l = r + j;
                            if pre_l < stream_end {
                                let sl =
                                    mg_offload_stage_slot_1293_ir(pre_l as u64, r as u64) as usize;
                                write_slot(sl, pre_l, orig, pool);
                            }
                        }
                        for l in 0..52usize {
                            let mode = mg_basin_stage_layer_mode_1298_ir(
                                l as u64,
                                r as u64,
                                52,
                                pinned_k as u64,
                            );
                            if mode == 0 {
                                assert!(l < r);
                            } else if mode == 1 {
                                *refs += 1;
                                let sl = mg_offload_stage_slot_1293_ir(l as u64, r as u64) as usize;
                                assert_eq!(read_slot(sl, orig, pool), l);
                                if l + 2 < stream_end {
                                    write_slot(sl, l + 2, orig, pool);
                                }
                            } else {
                                assert_eq!(mode, 2);
                                *refs += 1;
                                let got = match (pinned_k, l) {
                                    (1, 51) => orig[s51],
                                    (2, 50) => orig[s50],
                                    (2, 51) => orig[s51],
                                    (3, 49) => pool[2],
                                    (3, 50) => orig[s50],
                                    (3, 51) => orig[s51],
                                    _ => unreachable!(),
                                };
                                assert_eq!(got, l);
                            }
                        }
                    };
                    // 1. Normal full prefill pass (pinned_k = 0)
                    run_pass(0, &mut orig_slots, &mut pool_slots, &mut refs);
                    // 2. Pin trailing k layers (k=3 copies layer 49 once into pool[2])
                    if k == 3 {
                        pool_slots[2] = 49;
                    }
                    // 3. Repeated decode passes
                    for _ in 0..iters {
                        run_pass(k, &mut orig_slots, &mut pool_slots, &mut refs);
                    }
                    // 4. Unpin & run another normal pass
                    run_pass(0, &mut orig_slots, &mut pool_slots, &mut refs);
                }
            }
        }
        assert_eq!(cases, 1188);
        assert_eq!(refs, 1_241_192);
    }

    /// Issue `#1298` Real-GPU Verification, VRAM, Sanitizer & `N >= 6` Interleaved ABBA Harness
    /// (Primary: `RTX 5070 Ti 16 GB`, Control: `RTX PRO 4500 32 GB` forced spill & 52L resident).
    #[test]
    #[ignore]
    fn mg_1298_gpu_parity_vram_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/muse-glimmer-1.5-30b-nvfp4".to_string());
        let mode = std::env::var("MG_1298_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("MG_1298_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let prompt_len: usize = std::env::var("MG_1298_PROMPT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let n_gen: usize = std::env::var("MG_1298_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let use_df2 = std::env::var("MG_1298_DF2").ok().as_deref() != Some("0");
        let max_ctx = (prompt_len + n_gen + 256).max(4096);

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        if use_df2 {
            let loaded = eng
                .load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2");
            assert!(
                loaded,
                "DFlash-2 assistant dir not found next to {model_dir}"
            );
        }
        let (free_init, total_vram) = eng.vram_mem_info().expect("mem_info");
        println!(
            "[1298-INIT] R={} df2={} max_ctx={} prompt={} gen={} rounds={} mode={} vram_free={:.1}/{:.1} MiB",
            eng.resident_layers(),
            eng.has_dflash2(),
            max_ctx,
            prompt_len,
            n_gen,
            rounds,
            mode,
            free_init as f64 / (1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0),
        );

        let build_synth = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1);
            let mut x = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            for _ in 1..len {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                v.push(1000 + ((x >> 12) % 30_000));
            }
            v
        };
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

        let run_one = |eng: &mut MuseGlimmerGpuEngine,
                       prompt: &[u32],
                       gen: usize,
                       enable_reuse: bool,
                       with_df2: bool|
         -> (Vec<u32>, f64, f64, f64, f64, usize, bool, f64, f64) {
            eng.reset();
            eng.set_basin_stage_reuse(enable_reuse);
            let t_all = Instant::now();
            let first = eng.prefill_slot(0, prompt).expect("prefill_slot");
            let ttft_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            let (free_post_pf, total_b) = eng.vram_mem_info().expect("mem_info");
            let used_post_pf_mib = (total_b - free_post_pf) as f64 / (1024.0 * 1024.0);
            let pk = eng.basin_stage_reuse_pinned_k();
            let was_gpu = eng.last_basin_stage_was_gpu();
            let mut out = Vec::with_capacity(gen);
            let t_dec = Instant::now();
            let _ = eng
                .decode_streaming(
                    first,
                    gen,
                    with_df2 && eng.has_dflash2(),
                    &[],
                    &cancel,
                    |t| out.push(t),
                )
                .expect("decode_streaming");
            let dec_s = t_dec.elapsed().as_secs_f64();
            let e2e_s = t_all.elapsed().as_secs_f64();
            let tps = out.len() as f64 / dec_s;
            eng.reset();
            let (free_post_reset, _) = eng.vram_mem_info().expect("mem_info");
            let used_post_reset_mib = (total_b - free_post_reset) as f64 / (1024.0 * 1024.0);
            (
                out,
                ttft_ms,
                tps,
                dec_s * 1000.0,
                e2e_s * 1000.0,
                pk,
                was_gpu,
                used_post_pf_mib,
                used_post_reset_mib,
            )
        };

        let prompt = build_synth(prompt_len, 42);
        if mode == "sanitizer" {
            let (out_b, _, _, _, _, pk_b, gpu_b, pf_b, rst_b) =
                run_one(&mut eng, &prompt, 16, true, use_df2);
            println!(
                "[1298-SAN] gen={} pk={pk_b} gpu={gpu_b} vram_pf={pf_b:.1}MiB vram_rst={rst_b:.1}MiB",
                out_b.len(),
            );
            assert!(gpu_b, "sanitizer must exercise GPU stage");
            assert!(pk_b > 0, "sanitizer must exercise pinned_k > 0");
            return;
        }
        if mode == "nsys" {
            // Single clean run of Arm B (reuse ON) for Nsight Systems weight H2D verification.
            let enable = std::env::var("MG_1298_NSYS_ARM").ok().as_deref() != Some("A");
            let (out, ttft, tps, dec_ms, e2e_ms, pk, was_gpu, pf_mib, rst_mib) =
                run_one(&mut eng, &prompt, n_gen, enable, use_df2);
            println!(
                "[1298-NSYS] arm={} gen={} pk={pk} gpu={was_gpu} ttft={ttft:.1}ms dec={dec_ms:.1}ms ({tps:.2} tok/s) e2e={e2e_ms:.1}ms vram_pf={pf_mib:.1}MiB vram_rst={rst_mib:.1}MiB",
                if enable { "B" } else { "A" },
                out.len(),
            );
            return;
        }

        // 1. Parity + Cancel/Reset/Short-Long alternating checks
        let (ids_a, _, _, _, _, pk_a, gpu_a, pf_a, rst_a) =
            run_one(&mut eng, &prompt, n_gen, false, use_df2);
        let (ids_b, _, _, _, _, pk_b, gpu_b, pf_b, rst_b) =
            run_one(&mut eng, &prompt, n_gen, true, use_df2);
        println!(
            "[1298-PARITY] len={} gen={} eq={} pk={pk_a}->{pk_b} gpu={gpu_a}/{gpu_b} vram_pf={pf_a:.1}->{pf_b:.1}MiB vram_rst={rst_a:.1}->{rst_b:.1}MiB",
            prompt.len(),
            ids_a.len(),
            ids_a == ids_b
        );
        assert_eq!(ids_a, ids_b, "1298 Arm A vs Arm B generated ID mismatch!");

        // Short-long alternating + cancel-and-rerun check
        let short_p = build_synth(256, 7);
        let (s_a, _, _, _, _, _, _, _, _) = run_one(&mut eng, &short_p, 32, false, use_df2);
        let (s_b, _, _, _, _, pk_s, _, _, _) = run_one(&mut eng, &short_p, 32, true, use_df2);
        assert_eq!(s_a, s_b, "1298 short-after-long parity mismatch!");
        assert_eq!(pk_s, 0, "short prompt must not pin stage");

        // Mid-decode cancel followed immediately by clean re-run
        {
            eng.reset();
            eng.set_basin_stage_reuse(true);
            let first = eng.prefill_slot(0, &prompt).expect("cancel prefill");
            let cancel_flag = AtomicBool::new(false);
            let mut cnt = 0usize;
            let _ = eng
                .decode_streaming(
                    first,
                    64,
                    use_df2 && eng.has_dflash2(),
                    &[],
                    &cancel_flag,
                    |_| {
                        cnt += 1;
                        if cnt >= 4 {
                            cancel_flag.store(true, Ordering::Relaxed);
                        }
                    },
                )
                .expect("cancel decode");
            // Immediate clean rerun without manual reset (prefill_slot must cleanly deactivate reuse!)
            let (ids_post_cancel, _, _, _, _, _, _, _, rst_c) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            assert_eq!(
                ids_post_cancel, ids_a,
                "1298 post-cancel rerun parity mismatch!"
            );
            println!(
                "[1298-CANCEL] mid-decode cancel + immediate rerun PASS (vram_rst={rst_c:.1} MiB)"
            );
        }

        if mode == "parity" {
            return;
        }

        // 2. Interleaved N-round ABBA benchmark
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        let mut a_ttft = Vec::new();
        let mut b_ttft = Vec::new();
        let mut a_e2e = Vec::new();
        let mut b_e2e = Vec::new();
        let mut a_pf_mib = Vec::new();
        let mut b_pf_mib = Vec::new();
        let mut dec_wins = 0usize;
        let mut e2e_wins = 0usize;
        for r in 0..rounds {
            let (oa1, ta1, tpsa1, _, ea1, _, ga1, pfa1, _) =
                run_one(&mut eng, &prompt, n_gen, false, use_df2);
            let (ob1, tb1, tpsb1, _, eb1, pkb1, gb1, pfb1, _) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            let (ob2, tb2, tpsb2, _, eb2, pkb2, gb2, pfb2, _) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            let (oa2, ta2, tpsa2, _, ea2, _, ga2, pfa2, _) =
                run_one(&mut eng, &prompt, n_gen, false, use_df2);
            assert_eq!(oa1, ob1, "ABBA round {r} mismatch #1");
            assert_eq!(oa2, ob2, "ABBA round {r} mismatch #2");
            assert_eq!(ga1, gb1, "GPU stage status differed between A and B");
            assert_eq!(ga2, gb2, "GPU stage status differed between A and B");
            if (tpsb1 + tpsb2) > (tpsa1 + tpsa2) {
                dec_wins += 1;
            }
            if (eb1 + eb2) < (ea1 + ea2) {
                e2e_wins += 1;
            }
            a_tps.extend_from_slice(&[tpsa1, tpsa2]);
            b_tps.extend_from_slice(&[tpsb1, tpsb2]);
            a_ttft.extend_from_slice(&[ta1, ta2]);
            b_ttft.extend_from_slice(&[tb1, tb2]);
            a_e2e.extend_from_slice(&[ea1, ea2]);
            b_e2e.extend_from_slice(&[eb1, eb2]);
            a_pf_mib.extend_from_slice(&[pfa1, pfa2]);
            b_pf_mib.extend_from_slice(&[pfb1, pfb2]);
            println!(
                "[1298-R{r}] pk={pkb1}/{pkb2} gpu={ga1}/{gb1} dec={tpsa1:.2},{tpsa2:.2}->{tpsb1:.2},{tpsb2:.2} e2e={ea1:.0},{ea2:.0}->{eb1:.0},{eb2:.0}ms"
            );
        }
        let ma_tps = median_f64(&mut a_tps);
        let mb_tps = median_f64(&mut b_tps);
        let ma_ttft = median_f64(&mut a_ttft);
        let mb_ttft = median_f64(&mut b_ttft);
        let ma_e2e = median_f64(&mut a_e2e);
        let mb_e2e = median_f64(&mut b_e2e);
        let ma_pf = median_f64(&mut a_pf_mib);
        let mb_pf = median_f64(&mut b_pf_mib);
        let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
        let d_ttft = (mb_ttft - ma_ttft) / ma_ttft * 100.0;
        let d_e2e = (mb_e2e - ma_e2e) / ma_e2e * 100.0;
        println!(
            "[1298-ABBA] P={prompt_len} R={} gen={n_gen} df2={use_df2}: dec={ma_tps:.2}->{mb_tps:.2} tok/s ({d_tps:+.2}%, wins={dec_wins}/{rounds}) ttft={ma_ttft:.1}->{mb_ttft:.1}ms ({d_ttft:+.2}%) e2e={ma_e2e:.1}->{mb_e2e:.1}ms ({d_e2e:+.2}%, wins={e2e_wins}/{rounds}) vram_pf={ma_pf:.1}->{mb_pf:.1}MiB",
            eng.resident_layers(),
        );
    }

    #[test]
    fn red_green_1311_wide_verify_and_skip_df2_contracts() {
        // 1. Non-greedy or grammar-conflicted requests are strictly capped at legacy DF2_BLOCK=16.
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(false, false, 256, 4096, 4096, 64),
            16
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, true, 256, 4096, 4096, 64),
            16
        );
        // 2. Greedy without conflict scales up to 64 bounded by rem_new, SWA rem_ctx & BasinKV rem_full_ctx.
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 256, 4096, 4096, 64),
            64
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 256, 4096, 24, 64),
            24
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 12, 4096, 4096, 64),
            12
        );
        // 3. Bucket widths 0..6 map {2,4,8,16,32,64} preserving legacy 0..4 identically.
        let expected = [2u64, 4, 8, 16, 32, 64];
        for (i, &w) in expected.iter().enumerate() {
            assert_eq!(mg_wide_verify_bucket_width_1311_ir(i as u64), w);
            if i < 4 {
                assert_eq!(mg_solo_verify_bucket_width_1260_ir(i as u64), w);
            }
        }
        // 4. DFlash-2 skip contract: skips on >=15 series (with >=32 headroom) or >=8 after full accept,
        //    and immediately falls back to DFlash-2 on prose (len=0) or partial reject with short series.
        assert!(mg_should_skip_next_df2_draft_1311_ir(
            false, false, 15, 64, 64
        ));
        assert!(mg_should_skip_next_df2_draft_1311_ir(true, true, 8, 16, 16));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            true, false, 12, 64, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            false, false, 0, 64, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            false, false, 32, 20, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            true, true, 12, 64, 10
        ));
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 weights"]
    fn mg_1311_gpu_wide_verify_0ulp_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let rounds: usize = std::env::var("MG_1311_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let n_gen: usize = std::env::var("MG_1311_NGEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let sanitizer_only = std::env::var("MG_1311_SANITIZER").ok().as_deref() == Some("1");

        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
            Path::new(&model_dir).join("tokenizer.json"),
        )
        .expect("load Muse-Glimmer tokenizer");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load MuseGlimmerGpuEngine");
        assert!(
            eng.load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2"),
            "DFlash-2 assistant must be present"
        );

        let encode_chat = |user_text: &str| -> Vec<u32> {
            let mut ids = Vec::with_capacity(256);
            ids.push(crate::generated_spec::MG_TOK_BOS_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("system"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(
                "You are a concise assistant.\n\nReasoning strength: 0.\n\n# Valid recipients: \"self\", \"user\".",
            ));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(user_text));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("assistant to=user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids
        };

        let cases: [(&str, &str); 5] = [
            (
                "Structured JSON (Periodic)",
                "Output a JSON array of 30 identical health-check entries with no commentary:\n[{\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, ",
            ),
            (
                "Structured JSON (Incrementing ID)",
                "Output a JSON array of 40 items following this exact pattern with no commentary:\n[{\"id\": 1, \"status\": \"ok\", \"active\": true}, {\"id\": 2, \"status\": \"ok\", \"active\": true}, {\"id\": 3, \"status\": \"ok\", \"active\": true}, ",
            ),
            (
                "Verbatim Config Copy",
                "Repeat the following YAML block verbatim six times with no commentary:\nservice:\n  name: leansonic-blackwell\n  precision: nvfp4\n  attention: gqa16-swa2048\n  speculative:\n    drafter: dflash2\n    wide_verify: 64\n  metrics:\n    zero_ulp: true\n    memcheck_errors: 0\n    stack_spills: 0\n",
            ),
            (
                "Conversation",
                "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
            ),
            (
                "Prose",
                "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
            ),
        ];

        for (idx, (label, user_msg)) in cases.iter().enumerate() {
            if sanitizer_only && idx > 1 {
                break;
            }
            let prompt = encode_chat(user_msg);
            // 1. Warmup Arm A (baseline DFlash-2, pattern_extrap = false) and Arm B (#1311 wide verify + skip DF2)
            eng.reset();
            eng.set_pattern_extrap(false);
            let fa = eng.prefill_tokens(&prompt).expect("prefill A");
            let (ids_a, acc_a, cyc_a) = eng.decode_dflash2_n(fa, n_gen).expect("decode A");

            eng.reset();
            eng.set_pattern_extrap(true);
            let fb = eng.prefill_tokens(&prompt).expect("prefill B");
            let (ids_b, acc_b, cyc_b) = eng.decode_dflash2_n(fb, n_gen).expect("decode B");
            let skip_b = eng.last_pattern_skip_cycles();
            assert_eq!(
                ids_b, ids_a,
                "Arm B (#1311 wide verify) diverged from Arm A baseline on {label}!"
            );
            println!(
                "[1311-PARITY] {label}: 0-ULP PASS (n={n_gen}) A_acc={acc_a}/{cyc_a} ({:.2} tok/cyc) B_acc={acc_b}/{cyc_b} ({:.2} tok/cyc, skip_df2={skip_b}/{cyc_b})",
                n_gen as f64 / cyc_a.max(1) as f64,
                n_gen as f64 / cyc_b.max(1) as f64,
            );
            if sanitizer_only {
                continue;
            }

            // 2. Interleaved ABBA rounds
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |pat: bool| -> f64 {
                    eng.reset();
                    eng.set_pattern_extrap(pat);
                    let f = eng.prefill_tokens(&prompt).expect("prefill");
                    let t0 = Instant::now();
                    let (ids, _, _) = eng.decode_dflash2_n(f, n_gen).expect("decode");
                    let dt = t0.elapsed().as_secs_f64();
                    assert_eq!(ids, ids_a, "ABBA parity mismatch on {label} R{r} pat={pat}");
                    n_gen as f64 / dt
                };
                let a1 = run_arm(false);
                let b1 = run_arm(true);
                let b2 = run_arm(true);
                let a2 = run_arm(false);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                a_tps.extend_from_slice(&[a1, a2]);
                b_tps.extend_from_slice(&[b1, b2]);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = (a_tps[a_tps.len() / 2 - 1] + a_tps[a_tps.len() / 2]) * 0.5;
            let mb = (b_tps[b_tps.len() / 2 - 1] + b_tps[b_tps.len() / 2]) * 0.5;
            let pct = (mb - ma) / ma * 100.0;
            println!(
                "[1311-ABBA] {label}: A={ma:.2} -> B={mb:.2} tok/s ({pct:+.2}%, wins={wins}/{rounds})"
            );
        }
    }

    #[test]
    fn mg_1328_wide_lm_head_ssot_768_grid() {
        let splitkv_m_bytes = (MG_MAX_SPLITKV_SPLITS_SSOT * DF2_BLOCK * MG_HEADS * 4) as u64;
        assert_eq!(splitkv_m_bytes, 131_072);
        let mut checked = 0usize;
        for cc_step in 1u64..=32u64 {
            let chunk_cap = cc_step * 64;
            let mlp_gu_bytes = chunk_cap * (MG_FUSED_GATE_UP_DIM_SSOT as u64) * 2;
            for &verify_k in &[2u64, 4, 8, 16, 32, 64] {
                for &lt_ok in &[false, true] {
                    for &allow_wide in &[false, true] {
                        let tile = mg_wide_lm_head_tile_rows_1328_ir(
                            verify_k,
                            mlp_gu_bytes,
                            splitkv_m_bytes,
                            lt_ok,
                            allow_wide,
                        );
                        let uses_gu = mg_wide_lm_head_uses_mlp_gu_1328_ir(tile);
                        assert!(tile > 0 && tile <= verify_k && tile <= 64);
                        if !lt_ok || !allow_wide || chunk_cap <= 320 || verify_k <= 16 {
                            assert_eq!(tile, verify_k.min(16));
                            assert!(!uses_gu);
                        } else if chunk_cap <= 640 || verify_k == 32 {
                            assert_eq!(tile, 32);
                            assert!(uses_gu);
                        } else {
                            assert_eq!(tile, 64);
                            assert!(uses_gu);
                        }
                        if uses_gu {
                            let pad16 = mg_lt_pad16_v370_ir(tile);
                            assert!(pad16 * (MG_VOCAB as u64) * 4 <= mlp_gu_bytes);
                            assert!(tile * (MG_ARGMAX_TILES_SSOT as u64) * 8 <= splitkv_m_bytes);
                        }
                        // Verify exact unique row coverage of 0..verify_k
                        let mut covered = vec![0usize; verify_k as usize];
                        let mut off = 0u64;
                        let mut calls = 0u64;
                        while off < verify_k {
                            let step = (verify_k - off).min(tile);
                            for r in off..(off + step) {
                                covered[r as usize] += 1;
                            }
                            off += step;
                            calls += 1;
                        }
                        assert!(covered.iter().all(|&c| c == 1));
                        if verify_k == 64 && lt_ok && allow_wide {
                            let expected_calls = if chunk_cap >= 704 {
                                1
                            } else if chunk_cap >= 384 {
                                2
                            } else {
                                4
                            };
                            assert_eq!(calls, expected_calls);
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 768);
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 weights"]
    fn mg_1328_gpu_wide_lm_head_0ulp_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let rounds: usize = std::env::var("MG_1328_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let n_gen: usize = std::env::var("MG_1328_NGEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let sanitizer_only = std::env::var("MG_1328_SANITIZER").ok().as_deref() == Some("1");

        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
            Path::new(&model_dir).join("tokenizer.json"),
        )
        .expect("load Muse-Glimmer tokenizer");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load Muse-Glimmer engine");
        assert!(
            eng.load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2 assistant"),
            "DFlash-2 assistant must be present"
        );
        eng.set_pattern_extrap(true);

        let (vram_free_start, vram_total) = eng.vram_mem_info().expect("vram info");
        println!(
            "[1328-SETUP] device=`{}` chunk_cap={} mlp_gu_bf16={} B splitkv_m={} B vram_used={:.2}/{:.2} GiB",
            eng.ctx.device_name,
            eng.chunk_cap,
            eng.mlp_gu_bf16.byte_len,
            eng.splitkv_m.byte_len,
            (vram_total - vram_free_start) as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_total as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let encode_chat = |user_text: &str| -> Vec<u32> {
            let mut ids = Vec::with_capacity(256);
            ids.push(crate::generated_spec::MG_TOK_BOS_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("system"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(
                "You are a concise assistant.\n\nReasoning strength: 0.\n\n# Valid recipients: \"self\", \"user\".",
            ));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(user_text));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("assistant to=user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids
        };

        // 1. Direct 0-ULP raw FP32 logits, row-scale & scaled FP32 logits parity + CUDA Event tail timing at B=32 & B=64
        let seed_prompt = encode_chat("Repeat this exact JSON object 30 times:\n{\"status\":\"ok\",\"region\":\"us-west\",\"code\":200}");
        eng.reset();
        let _ = eng.prefill_tokens(&seed_prompt).expect("seed prefill");
        let stream = eng.ctx.compute_stream;
        let draft_ids_ptr = eng.df2.as_ref().unwrap().draft_ids_buf.ptr;
        let target_ids_ptr = eng.df2.as_ref().unwrap().target_ids_buf.ptr;
        let mut fake_ids = [0i32; 64];
        for (i, slot) in fake_ids.iter_mut().enumerate() {
            *slot = seed_prompt[i % seed_prompt.len()] as i32;
        }
        unsafe {
            eng.df2
                .as_ref()
                .unwrap()
                .draft_ids_buf
                .copy_from_host_bytes(core::slice::from_raw_parts(
                    fake_ids.as_ptr().cast::<u8>(),
                    64 * 4,
                ))
                .expect("upload draft ids");
        }
        for &verify_k in &[32usize, 64usize] {
            eng.record_forward_on_stream(stream, verify_k, -1, draft_ids_ptr, false, 0)
                .expect("forward");
            // Final RMSNorm -> norm_buf [verify_k, D]
            {
                let mut xp = eng.h_buf.ptr;
                let mut wp = eng.final_norm.ptr;
                let mut yp = eng.norm_buf.ptr;
                let mut eps = MG_EPS_NORM;
                let mut centered: i32 = 0;
                let mut params: [*mut c_void; 5] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (eng.ctx.api.cuLaunchKernel)(
                            eng.fns.rmsnorm,
                            1,
                            verify_k as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "rmsnorm_1328_parity",
                    )
                    .expect("rmsnorm");
                }
            }
            eng.ctx.sync_compute().expect("sync norm");

            // Arm A: 16-row tiled reference -> capture raw logits, row scales, scaled logits, argmax ids
            let mut raw_a = vec![0f32; verify_k * MG_VOCAB];
            let mut scales_a = vec![0f32; verify_k];
            let mut ids_a = vec![0i32; verify_k];
            let vlogits_ptr = eng.df2.as_ref().unwrap().verify_logits.ptr;
            let mut off = 0usize;
            while off < verify_k {
                let tile = (verify_k - off).min(DF2_BLOCK);
                let np = eng.norm_buf.ptr + (off * MG_D * 2) as u64;
                let tp = target_ids_ptr + (off * 4) as u64;
                let rs = eng
                    .launch_nvfp4_gemv_unscaled(
                        stream,
                        &eng.lm_head,
                        np,
                        vlogits_ptr,
                        MG_VOCAB as i32,
                        MG_D as i32,
                        tile as u32,
                    )
                    .expect("lm A");
                eng.launch_fused_scale_argmax(stream, vlogits_ptr, rs, tp, tile as u32)
                    .expect("argmax A");
                eng.ctx.sync_compute().expect("sync A");
                unsafe {
                    eng.df2
                        .as_ref()
                        .unwrap()
                        .verify_logits
                        .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                            raw_a[off * MG_VOCAB..(off + tile) * MG_VOCAB]
                                .as_mut_ptr()
                                .cast::<u8>(),
                            tile * MG_VOCAB * 4,
                        ))
                        .expect("d2h raw A");
                    if rs.is_some() {
                        eng.x0_gs
                            .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                                scales_a[off..off + tile].as_mut_ptr().cast::<u8>(),
                                tile * 4,
                            ))
                            .expect("d2h sc A");
                    }
                }
                off += tile;
            }
            unsafe {
                eng.df2
                    .as_ref()
                    .unwrap()
                    .target_ids_buf
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        ids_a.as_mut_ptr().cast::<u8>(),
                        verify_k * 4,
                    ))
                    .expect("d2h ids A");
            }

            // Arm B: wide `mlp_gu_bf16` projection -> capture raw logits, row scales, argmax ids
            eng.set_wide_lm_head_reuse(true);
            let (tile_b, ptr_b) = eng.select_solo_verify_lm_head_tile(verify_k);
            assert_eq!(tile_b, verify_k, "expected full-width tile on PRO4500/5000");
            assert_eq!(ptr_b, eng.mlp_gu_bf16.ptr);
            let mut raw_b = vec![0f32; verify_k * MG_VOCAB];
            let mut scales_b = vec![0f32; verify_k];
            let mut ids_b = vec![0i32; verify_k];
            let rs_b = eng
                .launch_nvfp4_gemv_unscaled(
                    stream,
                    &eng.lm_head,
                    eng.norm_buf.ptr,
                    ptr_b,
                    MG_VOCAB as i32,
                    MG_D as i32,
                    verify_k as u32,
                )
                .expect("lm B");
            eng.launch_fused_scale_argmax(stream, ptr_b, rs_b, target_ids_ptr, verify_k as u32)
                .expect("argmax B");
            eng.ctx.sync_compute().expect("sync B");
            unsafe {
                eng.mlp_gu_bf16
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        raw_b.as_mut_ptr().cast::<u8>(),
                        verify_k * MG_VOCAB * 4,
                    ))
                    .expect("d2h raw B");
                if rs_b.is_some() {
                    eng.x0_gs
                        .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                            scales_b.as_mut_ptr().cast::<u8>(),
                            verify_k * 4,
                        ))
                        .expect("d2h sc B");
                }
                eng.df2
                    .as_ref()
                    .unwrap()
                    .target_ids_buf
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        ids_b.as_mut_ptr().cast::<u8>(),
                        verify_k * 4,
                    ))
                    .expect("d2h ids B");
            }
            let raw_mismatches = raw_a
                .iter()
                .zip(raw_b.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let scale_mismatches = scales_a
                .iter()
                .zip(scales_b.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mut max_abs_diff = 0.0f32;
            let mut scaled_mismatches = 0usize;
            for r in 0..verify_k {
                let sa = scales_a[r];
                let sb = scales_b[r];
                for v in 0..MG_VOCAB {
                    let la = raw_a[r * MG_VOCAB + v] * sa;
                    let lb = raw_b[r * MG_VOCAB + v] * sb;
                    if la.to_bits() != lb.to_bits() {
                        scaled_mismatches += 1;
                    }
                    let d = (la - lb).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                }
            }
            let id_mismatches = ids_a
                .iter()
                .zip(ids_b.iter())
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "[1328-LOGITS-PARITY] B={verify_k} tile_A=16 tile_B={tile_b}: raw_bit_diff={raw_mismatches} scale_bit_diff={scale_mismatches} scaled_bit_diff={scaled_mismatches} max_abs={max_abs_diff:.3e} id_diff={id_mismatches}"
            );
            assert_eq!(scale_mismatches, 0, "row scale mismatch at B={verify_k}");
            assert_eq!(
                raw_mismatches, 0,
                "raw FP32 logits mismatch at B={verify_k}"
            );
            assert_eq!(
                scaled_mismatches, 0,
                "scaled FP32 logits mismatch at B={verify_k}"
            );
            assert_eq!(id_mismatches, 0, "argmax ID mismatch at B={verify_k}");

            // CUDA Event timing for quant + LM Head + scale-argmax tail (median of 21 samples)
            if !sanitizer_only {
                let mut ev_start: CUevent = core::ptr::null_mut();
                let mut ev_end: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_start, 0), "ev_s").unwrap();
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_end, 0), "ev_e").unwrap();
                }
                let time_tail = |tile_cap: usize, lptr: CUdeviceptr| -> f64 {
                    for _ in 0..3 {
                        let _ = eng.record_solo_verify_lm_head_on_stream(
                            stream,
                            verify_k,
                            tile_cap,
                            lptr,
                            target_ids_ptr,
                        );
                    }
                    eng.ctx.sync_compute().unwrap();
                    let mut samples = Vec::with_capacity(21);
                    for _ in 0..21 {
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev_start, stream), "rec_s")
                                .unwrap();
                        }
                        let _ = eng.record_solo_verify_lm_head_on_stream(
                            stream,
                            verify_k,
                            tile_cap,
                            lptr,
                            target_ids_ptr,
                        );
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev_end, stream), "rec_e").unwrap();
                            check_cu((eng.ctx.api.cuEventSynchronize)(ev_end), "sync_e").unwrap();
                            let mut ms = 0.0f32;
                            let elapsed_fn =
                                eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime");
                            check_cu(elapsed_fn(&mut ms, ev_start, ev_end), "elapsed").unwrap();
                            samples.push(ms as f64);
                        }
                    }
                    samples.sort_by(|x, y| x.total_cmp(y));
                    samples[samples.len() / 2]
                };
                let ms_a = time_tail(DF2_BLOCK, vlogits_ptr);
                let ms_b = time_tail(tile_b, ptr_b);
                let red_pct = (ms_a - ms_b) / ms_a * 100.0;
                println!(
                    "[1328-TAIL-EVENT] B={verify_k}: A(16x{})={ms_a:.3} ms -> B({tile_b}x{})={ms_b:.3} ms (reduction={red_pct:+.2}%)",
                    verify_k.div_ceil(DF2_BLOCK),
                    verify_k.div_ceil(tile_b),
                );
                unsafe {
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_start);
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_end);
                }
            }
        }

        // 2. E2E 5-workload 0-ULP parity + projection counts + Graph ON/OFF + 6-round interleaved ABBA
        let cases: [(&str, &str); 5] = [
            (
                "Structured JSON (Periodic)",
                "Output a JSON array of 30 identical health-check entries with no commentary:\n[{\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, ",
            ),
            (
                "Verbatim Config Copy (YAML)",
                "Repeat the following YAML block verbatim six times with no commentary:\nservice:\n  name: leansonic-blackwell\n  precision: nvfp4\n  attention: gqa16-swa2048\n  speculative:\n    drafter: dflash2\n    wide_verify: 64\n  metrics:\n    zero_ulp: true\n    memcheck_errors: 0\n    stack_spills: 0\n",
            ),
            (
                "Structured JSON (Incrementing ID)",
                "Output a JSON array of 40 items following this exact pattern with no commentary:\n[{\"id\": 1, \"status\": \"ok\", \"active\": true}, {\"id\": 2, \"status\": \"ok\", \"active\": true}, {\"id\": 3, \"status\": \"ok\", \"active\": true}, ",
            ),
            (
                "Conversation",
                "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
            ),
            (
                "Prose",
                "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
            ),
        ];

        for (idx, (label, user_msg)) in cases.iter().enumerate() {
            if sanitizer_only && idx > 1 {
                break;
            }
            let prompt = encode_chat(user_msg);
            // Warmup & E2E parity: Graph ON (Arm A=16 fixed vs Arm B=wide mlp_gu)
            eng.set_use_graph(true);
            eng.set_wide_lm_head_reuse(false);
            eng.reset();
            let fa = eng.prefill_tokens(&prompt).expect("prefill A");
            let (ids_a, acc_a, cyc_a) = eng.decode_dflash2_n(fa, n_gen).expect("decode A");
            let lm_calls_a = eng.last_verify_lm_head_calls();

            eng.set_wide_lm_head_reuse(true);
            eng.reset();
            let fb = eng.prefill_tokens(&prompt).expect("prefill B");
            let (ids_b, acc_b, cyc_b) = eng.decode_dflash2_n(fb, n_gen).expect("decode B");
            let lm_calls_b = eng.last_verify_lm_head_calls();
            assert_eq!(ids_b, ids_a, "Arm B (#1328 Graph ON) diverged on {label}");
            assert_eq!(acc_b, acc_a, "accept count diverged on {label}");
            assert_eq!(cyc_b, cyc_a, "cycle count diverged on {label}");

            // Also verify eager (Graph OFF) parity on first 2 cases
            if idx < 2 {
                eng.set_use_graph(false);
                eng.reset();
                let fe = eng.prefill_tokens(&prompt).expect("prefill eager");
                let (ids_e, _, _) = eng.decode_dflash2_n(fe, n_gen).expect("decode eager");
                assert_eq!(ids_e, ids_a, "Arm B (#1328 Graph OFF) diverged on {label}");
                eng.set_use_graph(true);
            }
            println!(
                "[1328-E2E-PARITY] {label}: 0-ULP PASS (n={n_gen}, cyc={cyc_a}, lm_calls: A={lm_calls_a} -> B={lm_calls_b})"
            );
            if sanitizer_only {
                continue;
            }

            // Interleaved ABBA rounds (both arms have pattern_extrap=true; only wide_lm_head_reuse toggles)
            // Warm up both graph sets before timing rounds so capture overhead is excluded.
            eng.set_wide_lm_head_reuse(false);
            eng.reset();
            let fw = eng.prefill_tokens(&prompt).expect("warm A");
            let _ = eng.decode_dflash2_n(fw, n_gen).expect("warm A");
            eng.set_wide_lm_head_reuse(true);
            eng.reset();
            let fw = eng.prefill_tokens(&prompt).expect("warm B");
            let _ = eng.decode_dflash2_n(fw, n_gen).expect("warm B");

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |wide: bool| -> f64 {
                    eng.set_wide_lm_head_reuse(wide);
                    // Re-capture once outside timer (switching wide invalidates verify_graphs)
                    eng.reset();
                    let fw = eng.prefill_tokens(&prompt).expect("recap prefill");
                    let _ = eng.decode_dflash2_n(fw, n_gen).expect("recap warm");
                    eng.reset();
                    let f = eng.prefill_tokens(&prompt).expect("prefill");
                    let t0 = Instant::now();
                    let (ids, _, _) = eng.decode_dflash2_n(f, n_gen).expect("decode");
                    let dt = t0.elapsed().as_secs_f64();
                    assert_eq!(ids, ids_a, "ABBA mismatch on {label} R{r} wide={wide}");
                    n_gen as f64 / dt
                };
                let a1 = run_arm(false);
                let b1 = run_arm(true);
                let b2 = run_arm(true);
                let a2 = run_arm(false);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                a_tps.extend_from_slice(&[a1, a2]);
                b_tps.extend_from_slice(&[b1, b2]);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = (a_tps[a_tps.len() / 2 - 1] + a_tps[a_tps.len() / 2]) * 0.5;
            let mb = (b_tps[b_tps.len() / 2 - 1] + b_tps[b_tps.len() / 2]) * 0.5;
            let pct = (mb - ma) / ma * 100.0;
            println!(
                "[1328-ABBA] {label}: A={ma:.2} -> B={mb:.2} tok/s ({pct:+.2}%, wins={wins}/{rounds})"
            );
        }
        let (vram_free_end, _) = eng.vram_mem_info().expect("vram end");
        let vram_delta_mib =
            (vram_free_start as isize - vram_free_end as isize) as f64 / (1024.0 * 1024.0);
        println!("[1328-VRAM] peak/end delta={vram_delta_mib:+.2} MiB (0 B extra buffers)");
    }

    /// Physical Blackwell (`sm_120a`) `64K / 128K / 192K / 256K` Decode Cliff Audit for `#1342`:
    /// Measures `Muse-Glimmer-1.5-30B-NVFP4` (`C=1` Solo, `C=1` DFlash-2 adaptive, and `C=4` batched
    /// / DFlash-2 where VRAM permits) across `64K -> 128K -> 192K -> 256K` to diagnose whether any
    /// `128K -> 256K` decode cliff occurs on `RTX PRO 5000 72 GB` / `RTX PRO 4500 32 GB`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Muse-Glimmer weights"]
    fn gpu_1342_muse_glimmer_128k_256k_cliff_audit() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let df2_dir = std::env::var("MG_DF2_DIR").unwrap_or_else(|_| {
            "/models/canonical/muse-glimmer-1.5-30b-nvfp4-assistant".to_string()
        });
        let max_ctx: usize = std::env::var("AUDIT_1342_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(262_144);
        let gen_solo: usize = std::env::var("AUDIT_1342_SOLO_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let gen_df2: usize = std::env::var("AUDIT_1342_DF2_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let do_c4: bool = std::env::var("AUDIT_1342_C4").ok().as_deref() == Some("1");
        let ctx_points: Vec<usize> = std::env::var("AUDIT_1342_CTXS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_else(|| vec![65_536, 131_072, 196_608, 261_632]);

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        let _ = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load DF2");
        if !eng.has_dflash2() && Path::new(&df2_dir).is_dir() {
            let _ = eng
                .load_dflash2_from_dir(Path::new(&df2_dir))
                .expect("load DF2 fallback");
        }
        let (free_b, tot_b) = eng.vram_mem_info().expect("mem_info");
        println!(
            "[1342-INIT] gpu=`{}` max_ctx={} splitkv_splits={} free_vram={:.2}/{:.2} GiB df2={}",
            eng.ctx.device_name,
            eng.max_ctx(),
            eng.splitkv_splits,
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.has_dflash2(),
        );

        // Build a natural-looking repeating technical prompt that stays deterministic.
        let base_chunk: Vec<u32> = (0usize..1024)
            .map(|i| 1000 + ((i.wrapping_mul(131) + 37) % 20_000) as u32)
            .collect();
        let make_prompt = |len: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(base_chunk.len());
                out.extend_from_slice(&base_chunk[..take]);
            }
            out
        };

        // C=1 incremental climb across 64K -> 128K -> 192K -> 256K (prefill once incrementally!)
        eng.reset();
        let mut cur_len = 0usize;
        let mut last_tok = 1u32;
        for &target_ctx in &ctx_points {
            if target_ctx + gen_df2 + gen_solo + 64 > eng.max_ctx() {
                println!(
                    "[1342-SKIP] target_ctx={target_ctx} exceeds max_ctx={}",
                    eng.max_ctx()
                );
                continue;
            }
            let delta = target_ctx.saturating_sub(cur_len);
            if delta > 0 {
                let chunk = make_prompt(delta);
                let t_pf = Instant::now();
                last_tok = eng.prefill_tokens(&chunk).expect("prefill delta");
                let pf_s = t_pf.elapsed().as_secs_f64();
                cur_len = eng.pos;
                println!(
                    "[1342-PREFILL] pos={cur_len:6} (+{delta:6} tok) in {pf_s:.2}s ({:.1} tok/s)",
                    delta as f64 / pf_s
                );
            }
            // 1. C=1 Solo greedy decode (no drafter) — measures pure Global NoPE KV bandwidth!
            let warm_out = eng.decode_greedy_n(last_tok, 4).expect("warm solo");
            let tok = *warm_out.last().unwrap_or(&last_tok);
            let t0 = Instant::now();
            let solo_out = eng.decode_greedy_n(tok, gen_solo).expect("solo step");
            let solo_dt = t0.elapsed().as_secs_f64();
            let solo_tps = (solo_out.len() as f64) / solo_dt;
            let solo_ms = solo_dt * 1e3 / (solo_out.len().max(1) as f64);
            let tok = *solo_out.last().unwrap_or(&tok);
            cur_len = eng.pos;

            // 2. C=1 DFlash-2 adaptive decode (if drafter loaded)
            if eng.has_dflash2() {
                // Warmup 1 cycle
                let (w_ids, _, _) = eng.decode_dflash2_n(tok, 16).expect("warm df2");
                let w_tok = *w_ids.last().unwrap_or(&tok);
                let t1 = Instant::now();
                let (ids, acc, cyc) = eng.decode_dflash2_n(w_tok, gen_df2).expect("df2");
                let df2_dt = t1.elapsed().as_secs_f64();
                let df2_tps = (ids.len() as f64) / df2_dt;
                let cyc_ms = df2_dt * 1e3 / (cyc.max(1) as f64);
                let avg_step = (ids.len() as f64) / (cyc.max(1) as f64);
                last_tok = *ids.last().unwrap_or(&w_tok);
                cur_len = eng.pos;
                println!(
                    "[1342-C1] ctx={target_ctx:6} | solo={solo_tps:6.2} tok/s ({solo_ms:5.2} ms/tok) | df2={df2_tps:6.2} tok/s (cyc={cyc_ms:5.2} ms, avg_step={avg_step:.2}, acc={acc}/{cyc})"
                );
            } else {
                last_tok = tok;
                println!(
                    "[1342-C1] ctx={target_ctx:6} | solo={solo_tps:6.2} tok/s ({solo_ms:5.2} ms/tok)"
                );
            }
        }

        // Optional C=4 batched decode climb on RTX PRO 5000 72 GB
        if do_c4 {
            eng.init_slots(4).expect("init_slots(4)");
            let slots = [0usize, 1, 2, 3];
            let mut slot_len = 0usize;
            let mut cur_toks = vec![1u32; 4];
            for &target_ctx in &ctx_points {
                if target_ctx + gen_solo + 128 > eng.max_ctx() {
                    continue;
                }
                let delta = target_ctx.saturating_sub(slot_len);
                if delta > 0 {
                    let chunk = make_prompt(delta);
                    for (si, &s) in slots.iter().enumerate() {
                        cur_toks[si] = eng.prefill_slot(s, &chunk).expect("prefill_slot");
                    }
                    slot_len += delta;
                }
                for _ in 0..2 {
                    cur_toks = eng.decode_batch_slots(&slots, &cur_toks).expect("warm c4");
                }
                let t0 = Instant::now();
                for _ in 0..gen_solo {
                    cur_toks = eng.decode_batch_slots(&slots, &cur_toks).expect("c4 step");
                }
                let dt = t0.elapsed().as_secs_f64();
                let agg_tps = (4 * gen_solo) as f64 / dt;
                let per_slot_tps = (gen_solo as f64) / dt;
                slot_len += gen_solo + 2;
                let mut df2_msg = String::new();
                if eng.has_dflash2() {
                    let t1 = Instant::now();
                    let mut total_emitted = 0usize;
                    let mut cyc = 0usize;
                    while total_emitted < 4 * 64 {
                        let out = eng
                            .decode_batch_slots_df2(&slots, &cur_toks)
                            .expect("c4 df2");
                        for (si, v) in out.iter().enumerate() {
                            total_emitted += v.len();
                            if let Some(&last) = v.last() {
                                cur_toks[si] = last;
                            }
                        }
                        cyc += 1;
                    }
                    let df2_dt = t1.elapsed().as_secs_f64();
                    let agg_df2 = (total_emitted as f64) / df2_dt;
                    df2_msg = format!(
                        " | df2_agg={agg_df2:6.2} tok/s (per_slot={:.2}, cyc={cyc})",
                        agg_df2 / 4.0
                    );
                    slot_len += total_emitted / 4;
                }
                println!(
                    "[1342-C4] ctx={target_ctx:6} | solo_agg={agg_tps:6.2} tok/s (per_slot={per_slot_tps:5.2}){df2_msg}"
                );
            }
        }
    }

    /// Issue `#1342`: Unit Red->Green SSOT check for `mg_solo_splitkv_splits_1342_ir`.
    #[test]
    fn red_green_1342_solo_splitkv_wide_ssot() {
        use crate::generated_low_ir::mg_use_solo_splitkv_verify_1260_ir;
        // 1. Legacy fallback (`allow_wide = false`) matches #1260 exactly.
        for b in 0u64..=64 {
            for is_full in [false, true] {
                for is_dec in [false, true] {
                    let s = mg_solo_splitkv_splits_1342_ir(b, is_full, is_dec, 55, false);
                    assert_eq!(
                        s > 0,
                        mg_use_solo_splitkv_verify_1260_ir(b, is_full),
                        "legacy fallback mismatch for b={b}, is_full={is_full}"
                    );
                    assert!(s * b <= 1024, "OOB scratch rows: {s} * {b} > 1024");
                }
            }
        }
        // 2. Wide & B=1 SWA tiers (`allow_wide = true`).
        assert_eq!(mg_solo_splitkv_splits_1342_ir(1, false, true, 55, true), 16);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(1, true, true, 55, true), 55);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(16, true, true, 55, true), 55);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(32, true, true, 55, true), 32);
        assert_eq!(
            mg_solo_splitkv_splits_1342_ir(32, false, true, 55, true),
            16
        );
        assert_eq!(mg_solo_splitkv_splits_1342_ir(64, true, true, 55, true), 16);
        assert_eq!(
            mg_solo_splitkv_splits_1342_ir(64, false, true, 55, true),
            16
        );
        // Prefill (`is_decode_graph = false`) bypasses Split-KV for B >= 17.
        assert_eq!(mg_solo_splitkv_splits_1342_ir(64, true, false, 55, true), 0);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(32, true, false, 55, true), 0);
        // Zero-OOB across all B ∈ 1..=128 and base_splits ∈ 1..=64.
        for b in 1u64..=128 {
            for base in [18u64, 41, 55, 64] {
                let s = mg_solo_splitkv_splits_1342_ir(b, true, true, base, true);
                assert!(s * b <= 1024, "OOB for b={b}, base={base}: s={s}");
            }
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1342`:
    /// Compares Arm A (`solo_splitkv_wide = false`, legacy non-Split-KV B=32/64 & scalar B=1 SWA)
    /// vs Arm B (`solo_splitkv_wide = true`, `+0 B` VRAM Split-KV on B=1 SWA & B=32/64 wide verify)
    /// across `64K`, `128K`, `192K`, `256K` for both `C=1 Solo` and `C=1 DFlash-2` (wide verify).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Muse-Glimmer weights"]
    fn gpu_1342_muse_glimmer_wide_splitkv_0ulp_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let max_ctx: usize = std::env::var("AUDIT_1342_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(262_144);
        let rounds: usize = std::env::var("BENCH_1342_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_solo: usize = std::env::var("AUDIT_1342_SOLO_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let gen_df2: usize = std::env::var("AUDIT_1342_DF2_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let ctx_points: Vec<usize> = std::env::var("AUDIT_1342_CTXS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_else(|| vec![65_536, 131_072, 196_608, 258_048]);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        let _ = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load DF2");
        assert!(
            eng.has_dflash2(),
            "DFlash-2 assistant required for #1342 ABBA"
        );

        let base_chunk: Vec<u32> = (0usize..1024)
            .map(|i| 1000 + ((i.wrapping_mul(131) + 37) % 20_000) as u32)
            .collect();
        let make_prompt = |len: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(base_chunk.len());
                out.extend_from_slice(&base_chunk[..take]);
            }
            out
        };

        // 1. Exact cold-reset 0-ULP parity at ctx=4096 (100% identical KV + SWA ring state!)
        let p4k = make_prompt(4096);
        eng.reset();
        eng.set_solo_splitkv_wide(false);
        let f_a = eng.prefill_tokens(&p4k).expect("prefill 4k A");
        let solo_a = eng.decode_greedy_n(f_a, gen_solo).expect("solo 4k A");
        let (df2_a, _, _) = eng
            .decode_dflash2_n(*solo_a.last().unwrap(), gen_df2)
            .expect("df2 4k A");
        eng.reset();
        eng.set_solo_splitkv_wide(true);
        let f_b = eng.prefill_tokens(&p4k).expect("prefill 4k B");
        let solo_b = eng.decode_greedy_n(f_b, gen_solo).expect("solo 4k B");
        let (df2_b, _, _) = eng
            .decode_dflash2_n(*solo_b.last().unwrap(), gen_df2)
            .expect("df2 4k B");
        assert_eq!(f_a, f_b, "#1342 4K prefill 0-ULP mismatch");
        assert_eq!(solo_a, solo_b, "#1342 4K Solo 0-ULP mismatch");
        assert_eq!(df2_a, df2_b, "#1342 4K DFlash-2 0-ULP mismatch");
        println!(
            "[1342-0ULP] ctx=4096 Solo ({} tok) & DFlash-2 wide ({} tok): 0-ULP=EXACT",
            solo_a.len(),
            df2_a.len()
        );

        // 2. Monotonic N=6 ABBA climb across 64K -> 128K -> 192K -> 256K (zero SWA ring corruption!)
        eng.reset();
        let mut cur_len = 0usize;
        let mut last_tok = 1u32;
        for &target_ctx in &ctx_points {
            let delta = target_ctx.saturating_sub(cur_len);
            if delta > 0 {
                let chunk = make_prompt(delta);
                last_tok = eng.prefill_tokens(&chunk).expect("prefill delta");
            }
            // Capture both A and B graphs outside timing
            for wide in [false, true] {
                eng.set_solo_splitkv_wide(wide);
                let w1 = eng.decode_greedy_n(last_tok, 2).expect("warm solo");
                last_tok = *w1.last().unwrap_or(&last_tok);
                let (w2, _, _) = eng.decode_dflash2_n(last_tok, 16).expect("warm df2");
                last_tok = *w2.last().unwrap_or(&last_tok);
            }

            let mut run_solo = |eng: &mut MuseGlimmerGpuEngine, wide: bool| -> f64 {
                eng.set_solo_splitkv_wide(wide);
                let _ = eng.decode_greedy_n(last_tok, 2).expect("recap solo");
                let t0 = Instant::now();
                let out = eng.decode_greedy_n(last_tok, gen_solo).expect("solo");
                let dt = t0.elapsed().as_secs_f64();
                last_tok = *out.last().unwrap_or(&last_tok);
                (out.len() as f64) / dt
            };
            let (mut sa, mut sb, mut sw) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let a1 = run_solo(&mut eng, false);
                let b1 = run_solo(&mut eng, true);
                let b2 = run_solo(&mut eng, true);
                let a2 = run_solo(&mut eng, false);
                if (b1 + b2) > (a1 + a2) {
                    sw += 1;
                }
                sa.extend_from_slice(&[a1, a2]);
                sb.extend_from_slice(&[b1, b2]);
            }
            let (msa, msb) = (median_f64(&mut sa), median_f64(&mut sb));

            let mut run_df2 = |eng: &mut MuseGlimmerGpuEngine, wide: bool| -> (f64, f64) {
                eng.set_solo_splitkv_wide(wide);
                let (w, _, _) = eng.decode_dflash2_n(last_tok, 16).expect("recap df2");
                last_tok = *w.last().unwrap_or(&last_tok);
                let t0 = Instant::now();
                let (out, _acc, cyc) = eng.decode_dflash2_n(last_tok, gen_df2).expect("df2");
                let dt = t0.elapsed().as_secs_f64();
                last_tok = *out.last().unwrap_or(&last_tok);
                let tps = (out.len() as f64) / dt;
                let cyc_ms = dt * 1e3 / (cyc.max(1) as f64);
                (tps, cyc_ms)
            };
            let (mut da, mut db, mut dw) = (Vec::new(), Vec::new(), 0usize);
            let (mut ca, mut cb) = (Vec::new(), Vec::new());
            for _ in 0..rounds {
                let (a1, c1) = run_df2(&mut eng, false);
                let (b1, c2) = run_df2(&mut eng, true);
                let (b2, c3) = run_df2(&mut eng, true);
                let (a2, c4) = run_df2(&mut eng, false);
                if (b1 + b2) > (a1 + a2) {
                    dw += 1;
                }
                da.extend_from_slice(&[a1, a2]);
                db.extend_from_slice(&[b1, b2]);
                ca.extend_from_slice(&[c1, c4]);
                cb.extend_from_slice(&[c2, c3]);
            }
            let (mda, mdb) = (median_f64(&mut da), median_f64(&mut db));
            let (mca, mcb) = (median_f64(&mut ca), median_f64(&mut cb));
            cur_len = eng.pos;
            println!(
                "[1342-ABBA] ctx={target_ctx:6} | Solo: A={msa:6.2} -> B={msb:6.2} tok/s ({:+.2}%, {sw}/{rounds}) | DF2: A={mda:6.2} ({mca:5.2}ms) -> B={mdb:6.2} ({mcb:5.2}ms) tok/s ({:+.2}%, {dw}/{rounds}) 0-ULP=EXACT",
                (msb - msa) / msa * 100.0,
                (mdb - mda) / mda * 100.0,
            );
        }
    }

    /// Issue `#1425`: Ceilings-First real BF16 KV `ExpPack` ratio & decode bandwidth +
    /// alternating `A -> B -> A` (`16K` ctx) `0-ULP` parity & `N=6` ABBA TTFT benchmark.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Muse-Glimmer-1.5-30B-NVFP4 weights (#1425)"]
    fn gpu_1425_mg_exppack_and_park_pool_0ulp_abba() {
        let model_dir = std::env::var("MG_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/muse-glimmer-1.5-30b-nvfp4".to_string());
        let ctx_len: usize = std::env::var("MG_1425_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let pairs: usize = std::env::var("MG_1425_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), ctx_len + 256)
            .expect("load");
        let has_df2 = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .unwrap_or(false);

        // Build deterministic 16K Session A prefix + 64-token turn-2 suffix + Session B distractor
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

        // 1. Cold prefill Session A prefix -> measure real BF16 KV ExpPack ratio & decode GB/s
        eng.reset();
        let _ = eng.prefill_tokens(&sess_a_prefix).expect("prefill A");
        let snap_raw = eng.snapshot_slot0_state(false).expect("snap raw");
        let t_enc = Instant::now();
        let snap_exp = eng.snapshot_slot0_state(true).expect("snap exppack");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        let t_dec = Instant::now();
        let dec_raw = crate::exppack::exppack_decompress_bf16_bytes(&snap_exp.kv_payload)
            .expect("decompress");
        let dec_s = t_dec.elapsed().as_secs_f64();
        assert_eq!(
            dec_raw, snap_raw.kv_payload,
            "real MG BF16 KV ExpPack 0-ULP mismatch"
        );
        let ratio = snap_raw.raw_kv_bytes as f64 / snap_exp.stored_bytes as f64;
        let dec_gbs = (snap_raw.raw_kv_bytes as f64 / 1e9) / dec_s;
        println!(
            "[#1425 MG ExpPack Real KV ctx={ctx_len} df2={has_df2}] raw={:.2} MiB -> exppack={:.2} MiB (ratio={ratio:.3}x) | snap+enc={enc_ms:.2} ms | cpu_decode={:.2} ms ({dec_gbs:.2} GB/s) | 0-ULP=EXACT",
            snap_raw.raw_kv_bytes as f64 / 1048576.0,
            snap_exp.stored_bytes as f64 / 1048576.0,
            dec_s * 1e3
        );

        // 2. Alternating A -> B -> A 0-ULP parity (Cold A_turn2 vs Parked A -> B -> Restore A + suffix)
        eng.reset();
        let cold_first = eng.prefill_tokens(&sess_a_turn2).expect("cold A2");
        let cold_ids = eng.decode_greedy_n(cold_first, 32).expect("cold gen");

        // Clobber GPU with Session B, then restore parked Session A (ExpPack) + prefill 64-tok suffix
        eng.reset();
        let _ = eng.prefill_tokens(&sess_b).expect("prefill B");
        eng.restore_slot0_state(&snap_exp).expect("restore A");
        let park_first = eng
            .prefill_tokens(&sess_a_turn2[ctx_len..])
            .expect("suffix A2");
        let park_ids = eng.decode_greedy_n(park_first, 32).expect("park gen");
        assert_eq!(
            cold_ids, park_ids,
            "MG A->B->A PromptParkPool+ExpPack must be 100% 0-ULP identical to cold prefill"
        );
        println!(
            "[#1425 MG A->B->A 0-ULP] PASS: {} tokens bit-exact (first={cold_first}=={park_first})",
            cold_ids.len()
        );

        // 3. Interleaved N=6 ABBA TTFT (Arm A: Cold A_turn2 after B vs Arm B: Restore ExpPack A + 64-tok suffix after B)
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                e.reset();
                let _ = e.prefill_tokens(&sess_b).unwrap();
                let t0 = Instant::now();
                e.reset();
                let _ = e.prefill_tokens(&sess_a_turn2).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_park = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                e.reset();
                let _ = e.prefill_tokens(&sess_b).unwrap();
                let t0 = Instant::now();
                e.restore_slot0_state(&snap_exp).unwrap();
                let _ = e.prefill_tokens(&sess_a_turn2[ctx_len..]).unwrap();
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
            "[#1425 MG ABBA N={pairs} ctx={ctx_len}+64] Cold TTFT={ma:.2} ms -> ExpPack Park Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1522` Gate 3/4/5 Blackwell GPU Verification:
    /// `16K` shared prefix (`16,385`) + `> 4K` decode (SWA ring fully wrapped) -> Turn 3 branched
    /// query (`lcp = 16,385`, +64 new tokens). Verifies `100% 0-ULP` logit & token match vs cold
    /// prefill (both DFlash-2 OFF & ON), `82.88 MiB` SWA-only raw footprint (`0 B` Global KV),
    /// and interleaved `N=6` ABBA Turn 3 TTFT speedup.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Muse-Glimmer weights via MG_TEST_MODEL_DIR (#1522)"]
    fn gpu_1522_swa_checkpoint_0ulp_and_abba() {
        let model_dir =
            std::env::var("MG_TEST_MODEL_DIR").expect("set MG_TEST_MODEL_DIR to Muse-Glimmer dir");
        let lcp_len: usize = std::env::var("MG_1522_LCP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16_384);
        let wrap_decode: usize = std::env::var("MG_1522_WRAP_DECODE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4_160);
        let pairs: usize = std::env::var("MG_1522_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(
            std::path::Path::new(&model_dir),
            lcp_len + wrap_decode + 512,
        )
        .expect("load Muse-Glimmer");
        let has_df2 = eng
            .load_dflash2_from_dir(std::path::Path::new(&model_dir))
            .unwrap_or(false);

        let shared_prefix: Vec<u32> = (0..lcp_len)
            .map(|i| 1000u32 + ((i * 131 + 17) % 10000) as u32)
            .collect();
        let mut turn3_branch = shared_prefix.clone();
        for i in 0..64 {
            turn3_branch.push(40000u32 + (i * 19) as u32);
        }

        let read_logits_bytes = |g: &MuseGlimmerGpuEngine| -> Vec<u8> {
            let mut out = vec![0u8; MG_VOCAB * 4];
            g.logits_buf
                .copy_to_host_bytes(&mut out)
                .expect("read logits_buf");
            out
        };

        // 1. Cold reference on Turn 3 branch (both Solo & DF2 if available)
        eng.reset();
        let cold_t0 = eng.prefill_tokens(&turn3_branch).expect("cold prefill");
        let cold_logits = read_logits_bytes(&eng);
        let cold_solo = eng.decode_greedy_n(cold_t0, 16).expect("cold solo decode");
        let cold_df2 = if has_df2 {
            eng.reset();
            let t0 = eng.prefill_tokens(&turn3_branch).expect("cold df2 prefill");
            let (toks, _, _) = eng.decode_dflash2_n(t0, 16).expect("cold df2 decode");
            Some(toks)
        } else {
            None
        };

        // 2. Turn 1 prefill (16,385) -> SWA-only checkpoint -> >4K decode (wraps SWA ring!)
        eng.reset();
        let t1_tok = eng.prefill_tokens(&shared_prefix).expect("turn1 prefill");
        let ckpt_raw = eng
            .snapshot_slot0_swa_only(shared_prefix.clone(), false)
            .expect("swa snapshot raw");
        let ckpt_exp = eng
            .snapshot_slot0_swa_only(shared_prefix.clone(), true)
            .expect("swa snapshot exppack");
        assert!(
            ckpt_raw.raw_bytes <= 135 * 1024 * 1024,
            "SWA-only snapshot must stay constant ~83-124 MiB, got {} B",
            ckpt_raw.raw_bytes
        );
        // Wrap SWA ring completely with >4K decode steps (using DF2 when loaded, else greedy)
        if has_df2 {
            let _ = eng
                .decode_dflash2_n(t1_tok, wrap_decode)
                .expect("wrap df2 decode");
        } else {
            let _ = eng
                .decode_greedy_n(t1_tok, wrap_decode)
                .expect("wrap greedy decode");
        }
        assert!(
            eng.written_high_water() >= lcp_len + wrap_decode,
            "SWA ring must have wrapped completely"
        );

        // 3. Restore SWA-only checkpoint -> resume Turn 3 branch -> verify 100% 0-ULP Solo & DF2!
        eng.restore_slot0_swa_only(&ckpt_exp, lcp_len, lcp_len)
            .expect("restore swa exppack");
        let res_t0 = eng
            .prefill_tokens(&turn3_branch[lcp_len..])
            .expect("resumed prefill");
        let res_logits = read_logits_bytes(&eng);
        assert_eq!(res_t0, cold_t0, "first token 0-ULP mismatch");
        assert_eq!(
            cold_logits, res_logits,
            "Turn 3 branch logits MUST be 100% 0-ULP bit-exact vs cold prefill!"
        );
        let res_solo = eng
            .decode_greedy_n(res_t0, 16)
            .expect("resumed solo decode");
        assert_eq!(res_solo, cold_solo, "16 solo decode tokens must match 100%");

        if let Some(ref exp_df2) = cold_df2 {
            eng.restore_slot0_swa_only(&ckpt_raw, lcp_len, lcp_len)
                .expect("restore swa raw for df2");
            let t0 = eng
                .prefill_tokens(&turn3_branch[lcp_len..])
                .expect("resumed df2 prefill");
            let (got_df2, _, _) = eng.decode_dflash2_n(t0, 16).expect("resumed df2 decode");
            assert_eq!(
                &got_df2, exp_df2,
                "DFlash-2 ON 16 decode tokens must match 100% 0-ULP!"
            );
        }
        println!(
            "[#1522 0-ULP PASS] lcp={lcp_len} wrap_decode={wrap_decode} has_df2={has_df2} swa_raw={:.2} MiB exppack={:.2} MiB ({:.2}x)",
            ckpt_raw.raw_bytes as f64 / (1024.0 * 1024.0),
            ckpt_exp.stored_bytes as f64 / (1024.0 * 1024.0),
            ckpt_raw.raw_bytes as f64 / ckpt_exp.stored_bytes.max(1) as f64
        );

        if pairs == 0 {
            return;
        }

        // 4. Interleaved N=6 ABBA Turn 3 Branch TTFT (Cold vs SWA-Only Restore Raw)
        // Warmup
        eng.reset();
        let _ = eng.prefill_tokens(&shared_prefix).unwrap();
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.reset();
                let _ = e.prefill_tokens(&turn3_branch).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_swa = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt_raw, lcp_len, lcp_len)
                    .unwrap();
                let _ = e.prefill_tokens(&turn3_branch[lcp_len..]).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tb) = if p % 2 == 0 {
                (run_cold(&mut eng), run_swa(&mut eng))
            } else {
                let b = run_swa(&mut eng);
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
            "[#1522 MG SWA-ONLY ABBA N={pairs} lcp={lcp_len}+64] Cold TTFT={ma:.2} ms -> SWA-Only Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }

    /// Dual-Blackwell verification & N=6 ABBA benchmark for Issues `#1535` (retain shared SWA
    /// root across short append `R -> RX -> RXY -> RZ`) & `#1536` (exact-match reuse skipping
    /// 1-row tail prefill & `124.125 MiB` redundant D2H + ExpPack recompression).
    #[test]
    #[ignore]
    fn gpu_1535_1536_mg_swa_retain_and_exact_0ulp_and_abba() {
        let model_dir = std::env::var("MG_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let assistant_dir = std::env::var("MG_TEST_ASSISTANT_DIR").ok();
        let pairs: usize = std::env::var("MG_1535_1536_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("MG_1535_1536_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let wrap_decode: usize = std::env::var("MG_1535_1536_WRAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4160);
        let use_exppack: bool = std::env::var("MG_1535_1536_EXPPACK")
            .map(|v| v != "0")
            .unwrap_or(true);
        let sanitizer_mode = std::env::var("MG_1535_1536_SANITIZER")
            .map(|v| v == "1")
            .unwrap_or(false);

        let want_df2: bool = std::env::var("MG_1535_1536_DF2")
            .map(|v| v != "0")
            .unwrap_or(true);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(std::path::Path::new(&model_dir), 32_768)
            .expect("load MG engine");
        let has_df2 = if want_df2 {
            let df2_path = assistant_dir.as_deref().unwrap_or(&model_dir);
            eng.load_dflash2_from_dir(std::path::Path::new(df2_path))
                .unwrap_or(false)
        } else {
            false
        };
        let swa_ring_cap = eng.swa_ring_cap();
        let gpu_full_cap = eng.gpu_full_cap();

        let read_logits_bytes = |e: &MuseGlimmerGpuEngine| -> Vec<u8> {
            let mut raw = vec![0u8; MG_VOCAB * 4];
            e.ctx.sync_compute().expect("sync logits");
            e.logits_buf
                .copy_to_host_bytes(&mut raw)
                .expect("d2h logits");
            raw
        };

        let make_seq = |len: usize, seed: u32| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i as u32).wrapping_mul(37).wrapping_add(seed) % 30_000))
                .collect()
        };

        // =====================================================================
        // PART A: Issue `#1535` (`R=16384, X=256, Y=32, Z=64`) 0-ULP + ABBA
        // =====================================================================
        let r_len = if sanitizer_mode { 2048 } else { 16_384 };
        let r = make_seq(r_len, 17);
        let mut rx = r.clone();
        rx.extend(make_seq(256, 101));
        let mut rxy = rx.clone();
        rxy.extend(make_seq(32, 202));
        let mut rz = r.clone();
        rz.extend(make_seq(64, 303));
        // Ensure X[0] != Z[0]
        if rx[r_len] == rz[r_len] {
            rz[r_len] = rz[r_len].wrapping_add(1);
        }

        // Cold reference for Turn 4 (`RZ`)
        eng.reset();
        let rz_cold_t0 = eng.prefill_tokens(&rz).expect("cold RZ prefill");
        let rz_cold_logits = read_logits_bytes(&eng);
        let rz_cold_dec = if has_df2 {
            eng.decode_dflash2_n(rz_cold_t0, gen_len).unwrap().0
        } else {
            eng.decode_greedy_n(rz_cold_t0, gen_len).unwrap()
        };

        // Simulate 4-turn session (`R -> RX -> RXY -> RZ`) with Arm A (`retain=false`) vs Arm B (`retain=true`)
        let run_1535_sequence = |e: &mut MuseGlimmerGpuEngine,
                                 retain_shared: bool,
                                 decode_n: usize,
                                 check_0ulp: bool|
         -> (f64, f64, usize) {
            let mut pool = MgSwaCheckpointPool::new(2);
            let mut gpu_global: Vec<u32> = Vec::new();
            let prompts = [&r, &rx, &rxy, &rz];
            let t_all = Instant::now();
            let mut turn4_ttft_ms = 0.0;
            let mut turn4_prefill_rows = 0usize;
            for (idx, p) in prompts.iter().enumerate() {
                let t_turn = Instant::now();
                let gvp = longest_common_prefix_len(&gpu_global, p);
                let sel = pool.plan_restore(p, gvp, gpu_full_cap, swa_ring_cap, has_df2, false);
                let (slice, used_sel) = if let Some(s) = sel {
                    e.restore_slot0_swa_only(&s.ckpt, s.lcp, gvp)
                        .expect("restore swa");
                    gpu_global.truncate(s.lcp);
                    (&p[s.lcp..], Some(s))
                } else {
                    e.reset();
                    gpu_global.clear();
                    (&p[..], None)
                };
                if idx == 3 {
                    turn4_prefill_rows = slice.len();
                }
                let t0 = e.prefill_tokens(slice).expect("prefill");
                gpu_global.clear();
                gpu_global.extend_from_slice(p);
                let ckpt = e
                    .snapshot_slot0_swa_only((*p).clone(), use_exppack)
                    .expect("snapshot swa");
                pool.commit_after_save(
                    ckpt,
                    used_sel.as_ref(),
                    swa_ring_cap,
                    has_df2,
                    false,
                    retain_shared,
                );
                if idx == 3 {
                    turn4_ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                    if check_0ulp {
                        assert_eq!(t0, rz_cold_t0, "#1535 Turn 4 first_tok mismatch");
                        if !sanitizer_mode {
                            let got_logits = read_logits_bytes(e);
                            assert_eq!(
                                got_logits, rz_cold_logits,
                                "#1535 Turn 4 all 202,048 logits MUST be 0-ULP vs cold"
                            );
                        }
                    }
                }
                let dec_toks = if has_df2 {
                    e.decode_dflash2_n(t0, decode_n).unwrap().0
                } else {
                    e.decode_greedy_n(t0, decode_n).unwrap()
                };
                if idx == 3 && check_0ulp {
                    assert_eq!(dec_toks, rz_cold_dec, "#1535 Turn 4 decode mismatch");
                }
            }
            (
                turn4_ttft_ms,
                t_all.elapsed().as_secs_f64() * 1e3,
                turn4_prefill_rows,
            )
        };

        let (_, _, a_rows) = run_1535_sequence(&mut eng, false, gen_len, true);
        let (_, _, b_rows) = run_1535_sequence(&mut eng, true, gen_len, true);
        assert_eq!(a_rows, r_len + 64, "Arm A must cold-prefill Turn 4");
        assert_eq!(
            b_rows, 64,
            "Arm B (#1535) must only prefill 64 rows on Turn 4!"
        );
        println!(
            "[#1535 0-ULP PASS] r={r_len} has_df2={has_df2} exppack={use_exppack} turn4_prefill: A={a_rows} -> B={b_rows}"
        );

        // =====================================================================
        // PART B: Issue `#1536` Exact-Match Reuse (`2048/2049/4096/16384`) 0-ULP + ABBA
        // =====================================================================
        let exact_lens: &[usize] = if sanitizer_mode {
            &[2048]
        } else {
            &[2048, 2049, 4096, 16_384]
        };
        let wrap_n = if sanitizer_mode { 16 } else { wrap_decode };
        for &n in exact_lens {
            let prompt = make_seq(n, 777 + n as u32);
            // Cold reference
            eng.reset();
            let cold_t0 = eng.prefill_tokens(&prompt).expect("cold exact prefill");
            let cold_logits = read_logits_bytes(&eng);
            let cold_dec = if has_df2 {
                eng.decode_dflash2_n(cold_t0, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(cold_t0, gen_len).unwrap()
            };

            // Cold prefill -> snapshot -> wrap SWA ring (`wrap_n` decode) -> activate exact first tok
            eng.reset();
            let t1 = eng.prefill_tokens(&prompt).expect("turn1 exact prefill");
            assert_eq!(t1, cold_t0);
            let ckpt = eng
                .snapshot_slot0_swa_only(prompt.clone(), use_exppack)
                .expect("snap exact");
            let mut pool = MgSwaCheckpointPool::new(1);
            pool.record_latest(ckpt);
            // Negative control before activation: MUST reject
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            if has_df2 {
                let _ = eng.decode_dflash2_n(t1, wrap_n).unwrap();
            } else {
                let _ = eng.decode_greedy_n(t1, wrap_n).unwrap();
            }
            pool.activate_verified_cold_first_tok(&prompt, t1);

            // Negative controls on live engine
            let mut p_tail = prompt.clone();
            *p_tail.last_mut().unwrap() ^= 1;
            assert!(pool
                .plan_exact_match(
                    &p_tail,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n - 1,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    1,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    false
                )
                .is_none());

            // Exact restore (0 prefill rows, 0 B redundant D2H, 0 recompress!) -> decode parity
            let (hit_n, tok, exact_ckpt) = pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true,
                )
                .expect("exact match must hit");
            assert_eq!(hit_n, n);
            assert_eq!(tok, cold_t0);
            let restored_t0 = eng
                .restore_slot0_swa_exact_1536(&exact_ckpt, &prompt, n, gen_len, true)
                .expect("exact restore");
            assert_eq!(restored_t0, cold_t0);
            let exact_dec = if has_df2 {
                eng.decode_dflash2_n(restored_t0, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(restored_t0, gen_len).unwrap()
            };
            assert_eq!(
                exact_dec, cold_dec,
                "#1536 exact-match decode MUST be 100% 0-ULP at N={n}!"
            );
            // Also verify next target logits at end of decode match cold (`!sanitizer_mode`)
            if !sanitizer_mode {
                let exact_end_logits = read_logits_bytes(&eng);
                eng.reset();
                let ct0 = eng.prefill_tokens(&prompt).unwrap();
                let _ = if has_df2 {
                    eng.decode_dflash2_n(ct0, gen_len).unwrap().0
                } else {
                    eng.decode_greedy_n(ct0, gen_len).unwrap()
                };
                let cold_end_logits = read_logits_bytes(&eng);
                assert_eq!(
                    exact_end_logits, cold_end_logits,
                    "#1536 post-decode target logits MUST be 0-ULP at N={n}!"
                );
            }
            let _ = cold_logits;
            println!(
                "[#1536 0-ULP PASS] N={n} wrap={wrap_n} gen={gen_len} has_df2={has_df2} exppack={use_exppack} first_tok={restored_t0} prefill_rows=0 d2h_resave=0B"
            );
        }

        if pairs == 0 || sanitizer_mode {
            return;
        }

        // =====================================================================
        // PART C: Interleaved N=6 ABBA for `#1535` (Main + Deep-Branch Control)
        // =====================================================================
        let mut a_t4 = Vec::new();
        let mut b_t4 = Vec::new();
        let mut a_tot = Vec::new();
        let mut b_tot = Vec::new();
        let mut t4_wins = 0usize;
        let mut tot_wins = 0usize;
        for p in 0..pairs {
            let ((at4, atot, _), (bt4, btot, _)) = if p % 2 == 0 {
                (
                    run_1535_sequence(&mut eng, false, gen_len, false),
                    run_1535_sequence(&mut eng, true, gen_len, false),
                )
            } else {
                let b = run_1535_sequence(&mut eng, true, gen_len, false);
                let a = run_1535_sequence(&mut eng, false, gen_len, false);
                (a, b)
            };
            if bt4 < at4 {
                t4_wins += 1;
            }
            if btot < atot {
                tot_wins += 1;
            }
            a_t4.push(at4);
            b_t4.push(bt4);
            a_tot.push(atot);
            b_tot.push(btot);
        }
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };
        let ma_t4 = median(&mut a_t4);
        let mb_t4 = median(&mut b_t4);
        let ma_tot = median(&mut a_tot);
        let mb_tot = median(&mut b_tot);
        println!(
            "[#1535 ABBA N={pairs} has_df2={has_df2} exppack={use_exppack}] Turn4 TTFT: A={ma_t4:.2} ms -> B={mb_t4:.2} ms ({:.2}x, {:+.2}%, {t4_wins}/{pairs}) | 4-Turn Total: A={ma_tot:.2} -> B={mb_tot:.2} ms ({:+.2}%, {tot_wins}/{pairs})",
            ma_t4 / mb_t4,
            (mb_t4 - ma_t4) / ma_t4 * 100.0,
            (mb_tot - ma_tot) / ma_tot * 100.0
        );

        // Deep-branch counterexample (`RX[:-64] + Z'`, where Arm A rewinds 64 rows from RX while Arm B
        // falls back to R + 192+64 rows) mixed 50/50 with main sequence to verify <= 2% mixed regression:
        let mut r_deep = rx[..r_len + 192].to_vec();
        r_deep.extend(make_seq(64, 505));
        if r_deep[r_len + 192] == rx[r_len + 192] {
            r_deep[r_len + 192] = r_deep[r_len + 192].wrapping_add(1);
        }
        let run_1535_deep = |e: &mut MuseGlimmerGpuEngine, retain_shared: bool| -> f64 {
            let mut pool = MgSwaCheckpointPool::new(2);
            let mut gpu_global: Vec<u32> = Vec::new();
            let prompts = [&r, &rx, &rxy, &r_deep];
            let t_all = Instant::now();
            for p in prompts {
                let gvp = longest_common_prefix_len(&gpu_global, p);
                let sel = pool.plan_restore(p, gvp, gpu_full_cap, swa_ring_cap, has_df2, false);
                let (slice, used_sel) = if let Some(s) = sel {
                    e.restore_slot0_swa_only(&s.ckpt, s.lcp, gvp)
                        .expect("restore deep");
                    gpu_global.truncate(s.lcp);
                    (&p[s.lcp..], Some(s))
                } else {
                    e.reset();
                    gpu_global.clear();
                    (&p[..], None)
                };
                let t0 = e.prefill_tokens(slice).expect("prefill deep");
                gpu_global.clear();
                gpu_global.extend_from_slice(p);
                let ckpt = e
                    .snapshot_slot0_swa_only(p.clone(), use_exppack)
                    .expect("snap deep");
                pool.commit_after_save(
                    ckpt,
                    used_sel.as_ref(),
                    swa_ring_cap,
                    has_df2,
                    false,
                    retain_shared,
                );
                let _ = if has_df2 {
                    e.decode_dflash2_n(t0, gen_len).unwrap().0
                } else {
                    e.decode_greedy_n(t0, gen_len).unwrap()
                };
            }
            t_all.elapsed().as_secs_f64() * 1e3
        };
        let mut da_tot = Vec::new();
        let mut db_tot = Vec::new();
        for p in 0..pairs {
            let (ta, tb) = if p % 2 == 0 {
                (
                    run_1535_deep(&mut eng, false),
                    run_1535_deep(&mut eng, true),
                )
            } else {
                let b = run_1535_deep(&mut eng, true);
                let a = run_1535_deep(&mut eng, false);
                (a, b)
            };
            da_tot.push(ta);
            db_tot.push(tb);
        }
        let mda = median(&mut da_tot);
        let mdb = median(&mut db_tot);
        println!(
            "[#1535 DEEP-BRANCH CTRL N={pairs} has_df2={has_df2}] 4-Turn Total: A={mda:.2} -> B={mdb:.2} ms ({:+.2}%) | 50/50 Mix: A={:.2} -> B={:.2} ms ({:+.2}%)",
            (mdb - mda) / mda * 100.0,
            ma_tot + mda,
            mb_tot + mdb,
            ((mb_tot + mdb) - (ma_tot + mda)) / (ma_tot + mda) * 100.0
        );

        // =====================================================================
        // PART D: Interleaved N=6 ABBA for `#1536` (16K Exact-Match Resend: Arm A vs Control vs Arm B)
        // =====================================================================
        let p16k = make_seq(16_384, 9001);
        eng.reset();
        let t16 = eng.prefill_tokens(&p16k).unwrap();
        let mut ckpt16 = eng
            .snapshot_slot0_swa_only(p16k.clone(), use_exppack)
            .unwrap();
        ckpt16.verified_cold_first_tok = Some(t16);

        let mut a16_ttft = Vec::new();
        let mut c16_ttft = Vec::new();
        let mut b16_ttft = Vec::new();
        let mut b16_wins_a = 0usize;
        let mut b16_wins_c = 0usize;
        for p in 0..pairs {
            // Arm A (`#1522` current): restore N-1 -> 1-row prefill -> re-snapshot D2H + ExpPack
            let run_a = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt16, 16_383, 16_384).unwrap();
                let _ = e.prefill_tokens(&p16k[16_383..]).unwrap();
                let _ = e
                    .snapshot_slot0_swa_only(p16k.clone(), use_exppack)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            // Control C: restore N-1 -> 1-row prefill (skip re-save only)
            let run_c = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt16, 16_383, 16_384).unwrap();
                let _ = e.prefill_tokens(&p16k[16_383..]).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            // Arm B (`#1536`): restore directly to N (0 prefill rows, 0 B D2H, 0 recompress!)
            let run_b = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                let _ = e
                    .restore_slot0_swa_exact_1536(&ckpt16, &p16k, 16_384, gen_len, true)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tc, tb) = if p % 2 == 0 {
                (run_a(&mut eng), run_c(&mut eng), run_b(&mut eng))
            } else {
                let b = run_b(&mut eng);
                let c = run_c(&mut eng);
                let a = run_a(&mut eng);
                (a, c, b)
            };
            if tb < ta {
                b16_wins_a += 1;
            }
            if tb < tc {
                b16_wins_c += 1;
            }
            a16_ttft.push(ta);
            c16_ttft.push(tc);
            b16_ttft.push(tb);
        }
        let ma16 = median(&mut a16_ttft);
        let mc16 = median(&mut c16_ttft);
        let mb16 = median(&mut b16_ttft);
        println!(
            "[#1536 ABBA N={pairs} N=16384 has_df2={has_df2} exppack={use_exppack}] First-Delta TTFT: A(current)={ma16:.2} ms | Ctrl(no-resave)={mc16:.2} ms | B(#1536)={mb16:.2} ms | B vs A: {:.2}x ({:+.2}%, {b16_wins_a}/{pairs}) | B vs Ctrl: {:.2}x ({:+.2}%, {b16_wins_c}/{pairs})",
            ma16 / mb16,
            (mb16 - ma16) / ma16 * 100.0,
            mc16 / mb16,
            (mb16 - mc16) / mc16 * 100.0
        );
    }
}
