//! Real `Inkling-2-Mini` (`19.5 GB` Official `safetensors`) Full-GPU Blackwell Engine.
//!
//! Wave 1 Optimized Architecture:
//! 1. Load-time 128B-aligned Planar `Q8_64` (`int8` codes + per-64 `f32` block scales) for all
//!    dense projections (`wq/wr/gate/sink`, `wk`, `wv`, `wo`) and `unembed` (`200,058 x 2,304`),
//!    cutting dense + head DRAM bytes by `46.9%` and freeing `~1.10 GiB` VRAM on 16GB GPUs!
//! 2. Fused `8,528 x 2,304` SWA `[wq; wr; gate; sink; wk; wv]` single-launch projection on
//!    `pass == 0` / Prelude / Coda visits (`24` visits reduced from 3 GEMVs to 1 GEMV).
//! 3. SMEM-staged 2-rows/warp `__dp4a` INT8 GEMV & SMEM-staged `Q8_16` `__dp4a` `NVFP4` MoE.
//! 4. Device-driven 48-visit CUDA Graph replay + Visit-Multiplicity-Weighted Spilled Mode.

use core::ffi::c_void;
use std::ffi::CString;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use self::dspark_adapter::{
    spec_copy_match, ContextCopyIndex, DsparkDrafterGpu, MtpKernelFns, SuffixDrafter,
};
use self::memt::{memt_slot_for_engine_slot, Inkling2MemTSidecarGpu, MemTMode};
use crate::blocks::spec::dflash2_compact_host::{
    find_dflash2, load_dflash2_kernels_from_src, Dflash2DrafterGpu, Dflash2KernelFns,
};
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUlaunchAttribute,
    CUlaunchConfig, CUmodule, CUstream, CapturedGraphExec, CudaContextHandle, DeviceBuf,
    PinnedHostBuf, CU_EVENT_DISABLE_TIMING,
};
use crate::inkling2_flist::{FlistExpertMatrixGpu, FlistRuntime};
use crate::safetensors::MappedSafeTensors;

pub const D: usize = crate::generated_spec::INK2_D_SSOT;
pub const N_LAYER: usize = crate::generated_spec::INK2_N_LAYER_SSOT;
pub const N_SLOT: usize = crate::generated_spec::INK2_N_SLOT_SSOT;
pub const N_HEAD: usize = crate::generated_spec::INK2_N_HEAD_SSOT;
pub const N_KV: usize = crate::generated_spec::INK2_N_KV_SSOT;
pub const HD: usize = crate::generated_spec::INK2_HD_SSOT;
pub const N_REL: usize = crate::generated_spec::INK2_N_REL_SSOT;
pub const EXTENT: usize = crate::generated_spec::INK2_EXTENT_SSOT;
pub const N_EXP: usize = crate::generated_spec::INK2_N_EXP_SSOT;
pub const TOP_K: usize = crate::generated_spec::INK2_TOP_K_SSOT;
pub const FF: usize = crate::generated_spec::INK2_FF_SSOT;
pub const RANK: usize = crate::generated_spec::INK2_RANK_SSOT;
pub const VOCAB: usize = crate::generated_spec::INK2_VOCAB_SSOT;
/// Largest engine (`LEANSONIC_SEQS`) that drafts with DFlash 2 (#317 Track 3): with BF16 K/V
/// rings (`43.2 MB/seq`), `>= 24 GiB` GPUs support up to `C = 64` concurrent sequences while
/// `16 GiB` SKUs auto-cap at `8` to preserve target MoE VRAM residency (`df2_auto_max_seqs`).
pub const DF2_MAX_SEQS: usize = crate::generated_spec::INK2_DF2_MAX_SEQS_SSOT;

/// VRAM-aware automatic DFlash 2 concurrency cap (#317 Track 3).
/// Returns `64` on `>= 24 GiB` SKUs, `8` on `< 24 GiB` SKUs, or `LEANSONIC_DF2_MAX_SEQS` if set.
pub fn df2_auto_max_seqs(total_vram_bytes: usize) -> usize {
    if let Ok(v) = std::env::var("LEANSONIC_DF2_MAX_SEQS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, DF2_MAX_SEQS);
        }
    }
    crate::generated_low_ir::ink2_df2_auto_max_seqs_1208_ir(total_vram_bytes as u64) as usize
}

/// Online drafter choice for one sequence when DFlash 2 and DSpark are both loaded (#177):
/// EMAs of each drafter's accepted tokens and verified draft rows per round estimate its
/// tokens per millisecond of a multi-sequence round (rows are cheap there: the measured C=4
/// rounds fit about `6 ms` per sequence plus `0.5 ms` per row, so accepted tokens dominate).
/// The better drafter drafts, with 5% hysteresis, and the other one is retried every 8
/// rounds until it has 12 samples, then every `EXPLORE` rounds. The choice only steers speculation: verified tokens are unchanged.
#[derive(Clone, Copy, Default)]
pub(crate) struct DraftSel {
    pub(crate) acc: [f32; 2],
    pub(crate) rows: [f32; 2],
    pub(crate) n: [u32; 2],
    pub(crate) best: usize,
    pub(crate) since_other: u32,
    /// `(drafter, drafted)` of the round in flight (0 = DFlash 2, 1 = DSpark).
    pub(crate) pending: Option<(usize, usize)>,
}

impl DraftSel {
    pub(crate) const DRAFT_MS: [f32; 2] = [0.9, 1.0];
    pub(crate) const BASE_MS: f32 = crate::generated_spec::INK2_BASE_MS_TENTHS_SSOT as f32 / 10.0;
    pub(crate) const ROW_MS: f32 = crate::generated_spec::INK2_ROW_MS_TENTHS_SSOT as f32 / 10.0;
    pub(crate) const EXPLORE: u32 = crate::generated_spec::INK2_DRAFT_SEL_EXPLORE_SSOT;
    pub(crate) const EMA: f32 = crate::generated_spec::INK2_EMA_BPS_SSOT as f32 / 10_000.0;

    pub(crate) fn score(&self, d: usize) -> f32 {
        (1.0 + self.acc[d]) / (Self::BASE_MS + Self::DRAFT_MS[d] + Self::ROW_MS * self.rows[d])
    }

    pub(crate) fn pick(&mut self) -> usize {
        // DFlash 2 first; DSpark once DFlash 2 has three rounds, then the better one.
        if crate::generated_low_ir::ink2_draft_sel_needs_warmup_1208_ir(self.n[0] as u64) {
            return 0;
        }
        if crate::generated_low_ir::ink2_draft_sel_needs_warmup_1208_ir(self.n[1] as u64) {
            return 1;
        }
        let other = 1 - self.best;
        if self.score(other) > 1.05 * self.score(self.best) {
            self.best = other;
        }
        // Retry the other drafter every 8 rounds until it has 12 samples, then every
        // `EXPLORE` rounds.
        let every = crate::generated_low_ir::ink2_draft_sel_explore_every_1208_ir(
            self.n[1 - self.best] as u64,
        ) as u32;
        debug_assert!(
            every == Self::EXPLORE
                || every == crate::generated_spec::INK2_DRAFT_SEL_FAST_EXPLORE_SSOT
        );
        if crate::generated_low_ir::ink2_draft_sel_should_explore_1208_ir(
            self.since_other as u64,
            every as u64,
        ) {
            self.since_other = 0;
            return 1 - self.best;
        }
        self.since_other += 1;
        self.best
    }

    pub(crate) fn record(&mut self, d: usize, drafted: usize, accepted: usize) {
        let (a, r) = (accepted as f32, drafted as f32);
        // Running mean over the first `1 / EMA` rounds, then an EMA.
        self.n[d] += 1;
        let w = (1.0 / self.n[d] as f32).max(Self::EMA);
        self.acc[d] += w * (a - self.acc[d]);
        self.rows[d] += w * (r - self.rows[d]);
    }
}
pub const PADDED_VOCAB: usize = crate::generated_spec::INK2_PADDED_VOCAB_SSOT;
pub const GLOBAL_LAYERS: [usize; 4] = crate::generated_spec::INK2_GLOBAL_LAYERS_SSOT;
/// #80: GPUs with at most this much VRAM (16 GB cards report ~15.5-15.9 GiB) default to INT8
/// global KV when `max_ctx > AUTO_INT8_KV_MIN_CTX` and `LEANSONIC_KV` is unset.
pub(crate) const AUTO_INT8_KV_MAX_VRAM: usize =
    crate::generated_spec::INK2_AUTO_INT8_KV_MAX_VRAM_SSOT;
pub(crate) const AUTO_INT8_KV_MIN_CTX: usize =
    crate::generated_spec::INK2_AUTO_INT8_KV_MIN_CTX_SSOT;
pub const MAX_BATCH_TOKENS: usize = crate::generated_spec::INK2_MAX_BATCH_TOKENS_SSOT;
/// Rows of one multi-sequence decode round (#107) when `LEANSONIC_SEQS` > 1.
pub const MAX_MS_ROWS: usize = crate::generated_spec::INK2_MAX_MS_ROWS_SSOT;
pub(crate) const NVFP4_LAYERS: usize = crate::generated_spec::INK2_NVFP4_LAYERS_SSOT;
pub(crate) const EXPERT_PAGE: usize = crate::generated_spec::INK2_EXPERT_PAGE_SSOT;
pub const MAX_SPEC_TOKENS: usize = crate::generated_spec::INK2_MAX_SPEC_TOKENS_SSOT;
pub const TAP_SLOTS: [usize; 3] = crate::generated_spec::INK2_TAP_SLOTS_SSOT;
pub(crate) const CONV_SEQ_STEPS: usize = crate::generated_spec::INK2_CONV_SEQ_STEPS_SSOT; // 19
pub(crate) const CONV_SEQ_SLOT_FLOATS: usize =
    crate::generated_spec::INK2_CONV_SEQ_SLOT_FLOATS_SSOT; // 6656 * 19 = 126,464
/// Verify-round `short_conv4` inputs per slot: `(1024 + 1024 + D + D) * MAX_MS_ROWS` floats.
pub(crate) const CONV_XREC_SLOT_FLOATS: usize =
    crate::generated_spec::INK2_CONV_XREC_SLOT_FLOATS_SSOT;
pub(crate) const QRGS_ROWS: usize = crate::generated_spec::INK2_QRGS_ROWS_SSOT; // 6552
pub(crate) const SWA_K_OFFSET: usize = crate::generated_spec::INK2_SWA_K_OFFSET_SSOT; // 6552
pub(crate) const SWA_V_OFFSET: usize = crate::generated_spec::INK2_SWA_V_OFFSET_SSOT; // 7576
pub(crate) const SWA_ALL_ROWS: usize = crate::generated_spec::INK2_SWA_ALL_ROWS_SSOT; // 8600
pub(crate) const SHORT_UNSPLIT_CTX: usize = crate::generated_spec::INK2_SHORT_UNSPLIT_CTX_SSOT;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchHeadMode {
    None,
    LastOnly,
    AllHeads,
}

pub(crate) enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(PinnedHostBuf),
}

impl TierBuf {
    pub(crate) fn ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostPinned(b) => b.dev_ptr,
        }
    }
}

pub use crate::cuda_ffi::PlanarQ8Gpu;

/// Tiered output vocabulary head (`Issue #329`): keeps exact `PlanarQ8Gpu` in GDDR7 on `32GB+`
/// GPUs, or demotes it to Zero-Copy `CU_MEMHOSTALLOC_DEVICEMAP` host memory on `16GB` GPUs once
/// the `257 MiB` `NVFP4` `CertifiedHeadGpu` proxy is calibrated (`-210 MiB` net GDDR7 saved).
pub enum TieredUnembedQ8 {
    Vram(PlanarQ8Gpu),
    HostPinned {
        codes: PinnedHostBuf,
        scales64: PinnedHostBuf,
        cols: i32,
    },
}

impl TieredUnembedQ8 {
    #[inline]
    pub fn codes_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(m) => m.codes.ptr,
            Self::HostPinned { codes, .. } => codes.dev_ptr,
        }
    }

    #[inline]
    pub fn scales64_ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(m) => m.scales64.ptr,
            Self::HostPinned { scales64, .. } => scales64.dev_ptr,
        }
    }

    #[inline]
    pub fn cols(&self) -> i32 {
        match self {
            Self::Vram(m) => m.cols,
            Self::HostPinned { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn is_vram(&self) -> bool {
        matches!(self, Self::Vram(_))
    }

    #[inline]
    pub fn ptrs_2(&self) -> (CUdeviceptr, CUdeviceptr) {
        (self.codes_ptr(), self.scales64_ptr())
    }

    #[inline]
    pub fn ptrs_3(&self) -> (CUdeviceptr, CUdeviceptr, i32) {
        (self.codes_ptr(), self.scales64_ptr(), self.cols())
    }

    pub fn demote_to_host_pinned(&mut self, ctx: &Arc<CudaContextHandle>) -> Result<bool, String> {
        let Self::Vram(m) = self else {
            return Ok(false);
        };
        ctx.sync_compute()?;
        let h_codes = PinnedHostBuf::alloc_uninit(ctx, m.codes.byte_len)?;
        let h_scales = PinnedHostBuf::alloc_uninit(ctx, m.scales64.byte_len)?;
        unsafe {
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(h_codes.host_ptr.cast(), m.codes.ptr, m.codes.byte_len),
                "DtoH(demote unembed_q8.codes)",
            )?;
            check_cu(
                (ctx.api.cuMemcpyDtoH_v2)(
                    h_scales.host_ptr.cast(),
                    m.scales64.ptr,
                    m.scales64.byte_len,
                ),
                "DtoH(demote unembed_q8.scales64)",
            )?;
        }
        let cols = m.cols;
        *self = Self::HostPinned {
            codes: h_codes,
            scales64: h_scales,
            cols,
        };
        Ok(true)
    }

    pub fn promote_to_vram(&mut self, ctx: &Arc<CudaContextHandle>) -> Result<bool, String> {
        let Self::HostPinned {
            codes,
            scales64,
            cols,
        } = self
        else {
            return Ok(false);
        };
        ctx.sync_compute()?;
        let codes_slice = unsafe { core::slice::from_raw_parts(codes.host_ptr, codes.byte_len) };
        let scales_slice =
            unsafe { core::slice::from_raw_parts(scales64.host_ptr, scales64.byte_len) };
        let d_codes = DeviceBuf::from_host_bytes(ctx, codes_slice)?;
        let d_scales = DeviceBuf::from_host_bytes(ctx, scales_slice)?;
        let c = *cols;
        *self = Self::Vram(PlanarQ8Gpu {
            codes: d_codes,
            scales64: d_scales,
            q16: None,
            cols: c,
        });
        Ok(true)
    }
}

pub(crate) enum NativeQ8Codes<'a> {
    Raw(&'a [u8]),
    Encoded(crate::mxfp8_rans::Matrix<'a>),
}

impl<'a> NativeQ8Codes<'a> {
    pub(crate) fn lookup(
        st: &'a MappedSafeTensors,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Self>, String> {
        match (st.get(name), st.get(&format!("{name}.rans_v1"))) {
            (None, None) => Ok(None),
            (Some(t), None)
                if t.dtype == "I8"
                    && t.shape == [rows, cols]
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.data.len() as u64,
                        (rows * cols) as u64,
                    ) =>
            {
                Ok(Some(Self::Raw(t.data)))
            }
            (None, Some(t))
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                crate::mxfp8_rans::Matrix::parse(t.data, rows * cols)
                    .map(|m| Some(Self::Encoded(m)))
                    .map_err(|e| format!("{name}: {e}"))
            }
            _ => Err(format!("invalid or conflicting native codes for {name}")),
        }
    }

    pub(crate) fn upload(&self, dst: &DeviceBuf, offset: usize) -> Result<(), String> {
        match self {
            Self::Raw(bytes) => dst.copy_from_host_at(offset, bytes),
            Self::Encoded(matrix) => {
                matrix.for_each_chunk(|pos, bytes| dst.copy_from_host_at(offset + pos, bytes))
            }
        }
    }
}

pub(crate) fn native_q8_scales<'a>(
    st: &'a MappedSafeTensors,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<std::borrow::Cow<'a, [u8]>>, String> {
    let blocks = cols / 64;
    match (st.get(name), st.get(&format!("{name}.dict_v1"))) {
        (None, None) => Ok(None),
        (Some(s), None)
            if s.dtype == "F32"
                && s.shape == [rows, blocks]
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    s.data.len() as u64,
                    (rows * blocks * 4) as u64,
                ) =>
        {
            Ok(Some(std::borrow::Cow::Borrowed(s.data)))
        }
        (None, Some(s))
            if s.dtype == "U8"
                && s.shape.len() == 1
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    s.shape[0] as u64,
                    s.data.len() as u64,
                ) =>
        {
            let raw = crate::quant_planes::q8_scales::unpack(s.data, rows * blocks)
                .map_err(|error| format!("{name}: {error}"))?;
            Ok(Some(std::borrow::Cow::Owned(raw)))
        }
        _ => Err(format!("invalid or conflicting Q8 scale planes for {name}")),
    }
}

pub(crate) fn load_output_head(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
) -> Result<PlanarQ8Gpu, String> {
    let dense = st.get("model.llm.unembed.weight");
    let codes = NativeQ8Codes::lookup(st, "leansonic.unembed_q8_64.codes", VOCAB, D)?;
    let scales = native_q8_scales(st, "leansonic.unembed_q8_64.scales", VOCAB, D)?;
    match (dense, codes, scales) {
        (Some(w), None, None)
            if w.dtype == "BF16"
                && w.shape == [PADDED_VOCAB, D]
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    w.data.len() as u64,
                    (PADDED_VOCAB * D * 2) as u64,
                ) =>
        {
            repack_bf16_to_planar_q8_64(ctx, &w.data[..VOCAB * D * 2], VOCAB, D)
        }
        (None, Some(c), Some(s)) => {
            let matrix = allocate_planar_q8(ctx, VOCAB, D)?;
            c.upload(&matrix.codes, 0)?;
            matrix.scales64.copy_from_host_bytes(&s)?;
            Ok(matrix)
        }
        _ => Err(
            "invalid Inkling output head: expected the BF16 weight or both native Q8_64 planes"
                .into(),
        ),
    }
}

/// Loads a prepacked `{prefix}.q8_64.codes` / `{prefix}.q8_64.scales` pair (raw or
/// entropy-coded planes) straight into a planar Q8_64 matrix. `Ok(None)` means
/// neither plane is present so the caller falls back to its BF16 source; a lone
/// or mis-shaped plane is an error.
pub(crate) fn load_native_planar_q8_64(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Option<PlanarQ8Gpu>, String> {
    let codes = NativeQ8Codes::lookup(st, &format!("{prefix}.q8_64.codes"), rows, cols)?;
    let scales = native_q8_scales(st, &format!("{prefix}.q8_64.scales"), rows, cols)?;
    match (codes, scales) {
        (None, None) => Ok(None),
        (Some(c), Some(s)) => {
            let matrix = allocate_planar_q8(ctx, rows, cols)?;
            c.upload(&matrix.codes, 0)?;
            matrix.scales64.copy_from_host_bytes(&s)?;
            Ok(Some(matrix))
        }
        _ => Err(format!("{prefix}: incomplete native Q8_64 pair")),
    }
}

// Components occupy successive rows of the GPU matrix in kernel ABI order.
pub(crate) fn load_attention_matrix(
    ctx: &Arc<CudaContextHandle>,
    st: &MappedSafeTensors,
    prefix: &str,
    parts: &[(&str, usize)],
    cols: usize,
    want_q16: bool,
) -> Result<PlanarQ8Gpu, String> {
    let total_rows = parts.iter().map(|(_, rows)| rows).sum();
    let has_bf16 = |name: &str| {
        st.get(name).is_some()
            || st.get(&format!("{name}.bf16planes_v1")).is_some()
            || st.get(&format!("{name}.bf16fields_v1")).is_some()
    };
    let with_q16 = want_q16
        && parts
            .iter()
            .all(|&(suffix, _)| has_bf16(&format!("{prefix}attn.{suffix}")));
    let result = allocate_planar_q8_with_q16(ctx, total_rows, cols, with_q16)?;
    let scale_stride = cols / 64 * 4;
    let mut row = 0;
    for &(suffix, rows) in parts {
        let name = format!("{prefix}attn.{suffix}");
        let codes = NativeQ8Codes::lookup(st, &format!("{name}.q8_64.codes"), rows, cols)?;
        let scales = native_q8_scales(st, &format!("{name}.q8_64.scales"), rows, cols)?;
        match (has_bf16(&name), codes, scales) {
            (true, None, None) => {
                let weight = read_bf16_weight(st, &name, &[rows, cols])?;
                upload_bf16_rows(&result, &weight, row, rows, cols)?;
            }
            (false, Some(c), Some(s)) => {
                c.upload(&result.codes, row * cols)?;
                result.scales64.copy_from_host_at(row * scale_stride, &s)?;
            }
            _ => {
                return Err(format!(
                "invalid Inkling projection {name}: expected BF16 or a complete native Q8_64 pair"
            ))
            }
        }
        row += rows;
    }
    Ok(result)
}

pub(crate) struct CtrlGpu {
    pub(crate) down: DeviceBuf,
    pub(crate) gain: DeviceBuf,
    pub(crate) forget: DeviceBuf,
}

pub(crate) enum ExpertScales {
    Nvfp4 {
        s13: ExpertScalePlane,
        a13: DeviceBuf,
        s2: ExpertScalePlane,
        a2: DeviceBuf,
    },
    Mxfp8 {
        s13: ExpertScalePlane,
        s2: ExpertScalePlane,
    },
    /// Issue #342: FLIST Quantization (`FWHT-128` × Weyl `INT8` Trellis × Shifter `span <= 3`).
    Flist {
        w13: FlistExpertMatrixGpu,
        w2: FlistExpertMatrixGpu,
    },
}

pub(crate) struct LayerGpu {
    pub(crate) global: bool,
    pub(crate) attn_query: Option<DeviceBuf>,
    pub(crate) mlp_query: DeviceBuf,
    pub(crate) norms_packed: DeviceBuf,
    /// On SWA layers: `[wq(3072); wr(384); gate(3072); sink(24); wk(1024); wv(1024)]` = `8,600` rows!
    pub(crate) wq_all_q8: PlanarQ8Gpu,
    pub(crate) wk_glob_q8: Option<PlanarQ8Gpu>,
    pub(crate) wv_glob_q8: Option<PlanarQ8Gpu>,
    pub(crate) wo_q8: PlanarQ8Gpu,
    pub(crate) q_clip: DeviceBuf,
    pub(crate) rel_clip: DeviceBuf,
    pub(crate) rel_proj: DeviceBuf,
    pub(crate) k_conv4: DeviceBuf,
    pub(crate) v_conv4: DeviceBuf,
    pub(crate) attn_conv4: DeviceBuf,
    pub(crate) mlp_conv4: DeviceBuf,
    pub(crate) mlp_norm: DeviceBuf,
    pub(crate) router_w: DeviceBuf,
    pub(crate) router_bias: DeviceBuf,
    pub(crate) ctrl3: Option<CtrlGpu>,
    pub(crate) ctrl_mlp: Option<CtrlGpu>,
    pub(crate) msg_query: Option<DeviceBuf>,
    pub(crate) expert_scales: ExpertScales,
}

pub(crate) struct SlotStateGpu {
    pub(crate) kv_cap: usize,
    pub(crate) is_global: bool,
    pub(crate) k_cache: DeviceBuf,
    pub(crate) v_cache: DeviceBuf,
    /// `[kv_cap, 8]` FP32 absmax scales when this slot stores INT8 KV (`LEANSONIC_KV=int8`).
    pub(crate) k_scale: Option<DeviceBuf>,
    pub(crate) v_scale: Option<DeviceBuf>,
    pub(crate) hist_k: CUdeviceptr,
    pub(crate) hist_v: CUdeviceptr,
    pub(crate) hist_attn: CUdeviceptr,
    pub(crate) hist_mlp: CUdeviceptr,
    /// Bytes between two sequences' K (or V) caches / scale planes / conv histories
    /// (`LEANSONIC_SEQS` > 1 stores one copy per sequence back to back).
    pub(crate) seq_kv_bytes: u64,
    pub(crate) seq_scale_bytes: u64,
    pub(crate) seq_hist_bytes: u64,
}

impl SlotStateGpu {
    /// `(k_scale, v_scale)` device pointers of sequence `seq`; `0` (kernel `nullptr`) selects
    /// FP16 KV.
    pub(crate) fn kv_scale_ptrs_at(&self, seq: usize) -> (CUdeviceptr, CUdeviceptr) {
        match (&self.k_scale, &self.v_scale) {
            (Some(k), Some(v)) => {
                let off = seq as u64 * self.seq_scale_bytes;
                (k.ptr + off, v.ptr + off)
            }
            _ => (0, 0),
        }
    }
    pub(crate) fn k_at(&self, seq: usize) -> CUdeviceptr {
        self.k_cache.ptr + seq as u64 * self.seq_kv_bytes
    }
    pub(crate) fn v_at(&self, seq: usize) -> CUdeviceptr {
        self.v_cache.ptr + seq as u64 * self.seq_kv_bytes
    }
    pub(crate) fn hist_k_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_k + seq as u64 * self.seq_hist_bytes
    }
    pub(crate) fn hist_v_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_v + seq as u64 * self.seq_hist_bytes
    }
    pub(crate) fn hist_attn_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_attn + seq as u64 * self.seq_hist_bytes
    }
    pub(crate) fn hist_mlp_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_mlp + seq as u64 * self.seq_hist_bytes
    }
}

pub(crate) struct Q8GroupKernel {
    pub(crate) function: CUfunction,
    pub(crate) columns_per_block: usize,
    pub(crate) threads: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertKernels {
    pub(crate) nvfp4_up_situ: Option<CUfunction>,
    pub(crate) nvfp4_down: CUfunction,
    pub(crate) nvfp4_dp4a_up_situ: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_up_half: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_up_half_q8: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_up_lut_q8: Option<CUfunction>,
    pub(crate) nvfp4_staged_up: Option<(CUfunction, CUfunction)>,
    pub(crate) nvfp4_dp4a_down: CUfunction,
    /// Expert-parallel decode MoE down (bit-identical to `nvfp4_dp4a_down`).
    pub(crate) nvfp4_dp4a_down_xw: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_down_xw_conv: Option<CUfunction>,
    pub(crate) ternary_up: Option<CUfunction>,
    pub(crate) ternary_down: Option<CUfunction>,
    pub(crate) ternary_down_conv: Option<CUfunction>,
    pub(crate) ternary_tc_up: Option<CUfunction>,
    pub(crate) ternary_tc_up_t160: Option<CUfunction>,
    pub(crate) ternary_tc_down: Option<CUfunction>,
    pub(crate) ternary_tc_down_t160: Option<CUfunction>,
    pub(crate) mxfp8_up_situ: CUfunction,
    pub(crate) mxfp8_up_situ_u4: Option<CUfunction>,
    pub(crate) mxfp8_down: CUfunction,
    pub(crate) mxfp8_down_xw: Option<CUfunction>,
    pub(crate) mxfp8_down_xw_conv: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_grouped_up_situ: CUfunction,
    pub(crate) nvfp4_dp4a_grouped_down: CUfunction,
    pub(crate) mxfp8_grouped_up_situ: CUfunction,
    pub(crate) mxfp8_grouped_down: CUfunction,
    pub(crate) nvfp4_dp4a_verify_up_half_q8: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_verify_up_lut_q8: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_verify_down: Option<CUfunction>,
    pub(crate) nvfp4_dp4a_verify_down_conv: Option<CUfunction>,
    pub(crate) ternary_verify_up: Option<CUfunction>,
    pub(crate) ternary_verify_down: Option<CUfunction>,
    pub(crate) ternary_verify_down_conv: Option<CUfunction>,
    pub(crate) mxfp8_verify_up_situ: Option<CUfunction>,
    pub(crate) mxfp8_verify_down: Option<CUfunction>,
    pub(crate) mxfp8_verify_down_conv: Option<CUfunction>,
    pub(crate) nvfp4_tc_up_situ: Option<CUfunction>,
    pub(crate) nvfp4_tc_up_stage: Option<CUfunction>,
    pub(crate) nvfp4_tc_down: Option<CUfunction>,
    pub(crate) nvfp4_tc_up_situ_t160: Option<CUfunction>,
    pub(crate) nvfp4_tc_down_t160: Option<CUfunction>,
    pub(crate) mxfp8_tc_up_situ: Option<CUfunction>,
    pub(crate) mxfp8_tc_down: Option<CUfunction>,
    pub(crate) mxfp8_tc_up_situ_t160: Option<CUfunction>,
    pub(crate) mxfp8_tc_down_t160: Option<CUfunction>,
}

pub(crate) struct ExpertScalePlane {
    pub(crate) buffer: DeviceBuf,
    pub(crate) kernels: ExpertKernels,
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertScaleSource<'a> {
    Raw(&'a [u8]),
    RangeV1(&'a [u8]),
    RansV1(&'a [u8]),
    NeighborV1(&'a [u8], usize),
    MeanV1(&'a [u8], usize),
}

impl<'a> ExpertScaleSource<'a> {
    pub(crate) fn read(
        st: &'a MappedSafeTensors,
        name: &str,
        dtype: &str,
        shape: &[usize],
    ) -> Result<Self, String> {
        let count: usize = shape.iter().product();
        let source = match (
            st.get(name),
            st.get(&format!("{name}.range_v1")),
            st.get(&format!("{name}.rans_v1")),
            st.get(&format!("{name}.neighbor_v1")),
            st.get(&format!("{name}.mean8_v1")),
        ) {
            (Some(t), None, None, None, None)
                if t.dtype == dtype
                    && t.shape == shape
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.data.len() as u64,
                        count as u64,
                    ) =>
            {
                ExpertScaleSource::Raw(t.data)
            }
            (None, Some(t), None, None, None)
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                ExpertScaleSource::RangeV1(t.data)
            }
            (None, None, Some(t), None, None)
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                ExpertScaleSource::RansV1(t.data)
            }
            (None, None, None, Some(t), None)
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                ExpertScaleSource::NeighborV1(t.data, shape[2])
            }
            (None, None, None, None, Some(t))
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                ExpertScaleSource::MeanV1(t.data, shape[2])
            }
            _ => {
                return Err(format!(
                    "missing, ambiguous or invalid Inkling expert scale {name}"
                ))
            }
        };
        Ok(source)
    }

    pub(crate) fn tiles(
        self,
        count: usize,
        mut emit: impl FnMut(usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        match self {
            Self::Raw(bytes) => {
                const TILE: usize = crate::generated_spec::INK2_UPLOAD_TILE_BYTES_SSOT;
                for (i, tile) in bytes
                    .chunks(crate::generated_spec::INK2_UPLOAD_TILE_BYTES_SSOT)
                    .enumerate()
                {
                    emit(i * TILE, tile)?;
                }
                Ok(())
            }
            Self::RangeV1(frame) => crate::quant_planes::scales::unpack_scales(frame, count, emit),
            Self::MeanV1(frame, width) => {
                crate::mxfp8_rans::Matrix::parse_mean_scales(frame, count, width)?
                    .for_each_chunk(emit)
            }
            Self::NeighborV1(frame, width) => {
                crate::mxfp8_rans::Matrix::parse_scales(frame, count, width)?.for_each_chunk(emit)
            }
            Self::RansV1(frame) => {
                crate::mxfp8_rans::Matrix::parse(frame, count)?.for_each_chunk(emit)
            }
        }
    }

    pub(crate) fn upload(
        self,
        ctx: &Arc<CudaContextHandle>,
        count: usize,
        nvfp4: bool,
        fns: &KernelFns,
    ) -> Result<ExpertScalePlane, String> {
        if let Some(kernels) = fns.packed_experts {
            let width = if nvfp4 { 6 } else { 3 };
            // The scale reader uses a pair of aligned u32 loads, including at the final group.
            let buffer = DeviceBuf::alloc_zeroed(ctx, count / 8 * width + 4)?;
            let mut scratch = Vec::new();
            let mut fits = true;
            self.tiles(count, |offset, bytes| {
                if fits {
                    fits = if nvfp4 {
                        crate::quant_planes::scales::pack_gpu_tile::<6, 64>(bytes, &mut scratch)
                    } else {
                        crate::quant_planes::scales::pack_gpu_tile::<3, 112>(bytes, &mut scratch)
                    };
                    if fits {
                        buffer.copy_from_host_at(offset / 8 * width, &scratch)?;
                    }
                }
                Ok(())
            })?;
            if fits {
                return Ok(ExpertScalePlane { buffer, kernels });
            }
        }
        let buffer = match self {
            Self::Raw(bytes) => DeviceBuf::from_host_bytes(ctx, bytes)?,
            Self::RangeV1(_) | Self::RansV1(_) | Self::NeighborV1(_, _) | Self::MeanV1(_, _) => {
                let buffer = DeviceBuf::alloc_zeroed(ctx, count)?;
                self.tiles(count, |offset, bytes| {
                    buffer.copy_from_host_at(offset, bytes)
                })?;
                buffer
            }
        };
        Ok(ExpertScalePlane {
            buffer,
            kernels: fns.experts,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SingleGateKernels {
    pub(crate) decode: CUfunction,
    pub(crate) verify: CUfunction,
    pub(crate) grouped: CUfunction,
    pub(crate) wide: CUfunction,
}

pub(crate) struct KernelFns {
    pub(crate) single_gate: Option<SingleGateKernels>,
    pub(crate) pack_nvfp4_gate_stages: Option<CUfunction>,
    pub(crate) _module: CUmodule,
    pub(crate) experts: ExpertKernels,
    pub(crate) packed_experts: Option<ExpertKernels>,
    pub(crate) embed_rmsnorm: CUfunction,
    pub(crate) rmsnorm_d: CUfunction,
    pub(crate) rmsnorm_quant_q8_64: CUfunction,
    pub(crate) depth_mix: CUfunction,
    pub(crate) ctrl_down: CUfunction,
    pub(crate) ctrl_apply: CUfunction,
    pub(crate) bf16_gemv: CUfunction,
    pub(crate) quant_q8_64: CUfunction,
    pub(crate) quant_q8_16: Q8GroupKernel,
    pub(crate) q8_dp4a_gemv: CUfunction,
    pub(crate) q8_dp4a_gemv_c3072: Option<CUfunction>,
    pub(crate) q8_dp4a_gemv_c3072_r1: Option<CUfunction>,
    pub(crate) q8_dp4a_gemv_c2304: Option<CUfunction>,
    pub(crate) q8_dp4a_gemv_c2304_r1: Option<CUfunction>,
    pub(crate) short_conv4: CUfunction,
    pub(crate) prep_qkv_and_cache: CUfunction,
    pub(crate) gqa_rel_sink_attn: CUfunction,
    pub(crate) gqa_attn_split: Option<CUfunction>,
    pub(crate) gqa_attn_split_i8: Option<CUfunction>,
    pub(crate) gqa_attn_split_i8_u2: Option<CUfunction>,
    pub(crate) gqa_attn_split_dec: Option<CUfunction>,
    pub(crate) gqa_attn_combine: Option<CUfunction>,
    pub(crate) router_topk8: CUfunction,
    pub(crate) router_gemv_topk8: Option<CUfunction>,
    pub(crate) copy_d: CUfunction,
    pub(crate) argmax_and_inc_pos: CUfunction,
    pub(crate) inc_pos: CUfunction,
    // Batched multi-token kernels (up to the selected prefill capacity)
    pub(crate) embed_rmsnorm_b: CUfunction,
    pub(crate) rmsnorm_d_b: CUfunction,
    pub(crate) rmsnorm_quant_q8_64_b: CUfunction,
    pub(crate) quant_q8_64_b: CUfunction,
    pub(crate) depth_mix_b: CUfunction,
    pub(crate) ctrl_down_b: CUfunction,
    pub(crate) ctrl_down_r4_b: Option<CUfunction>,
    pub(crate) ctrl_down_r8_b: Option<CUfunction>,
    pub(crate) ctrl_down_r8_t2_b: Option<CUfunction>,
    pub(crate) ctrl_apply_b: CUfunction,
    pub(crate) ctrl_apply_t8_b: Option<CUfunction>,
    pub(crate) q8_dp4a_gemm_b: CUfunction,
    pub(crate) short_conv4_b: CUfunction,
    pub(crate) short_conv4_pair_b: Option<CUfunction>,
    pub(crate) prep_qkv_and_cache_b: CUfunction,
    pub(crate) gqa_rel_sink_attn_b: CUfunction,
    pub(crate) bf16_gemm_router_b: CUfunction,
    pub(crate) bf16_router_regx_b: Option<CUfunction>,
    pub(crate) bf16_gemv_router_b: Option<CUfunction>,
    pub(crate) router_topk8_b: CUfunction,
    pub(crate) build_expert_groups_b: CUfunction,
    pub(crate) build_expert_groups_wide_b: Option<CUfunction>,
    pub(crate) build_expert_groups_par_b: Option<CUfunction>,
    pub(crate) moe_combine_top8_b: CUfunction,
    pub(crate) inc_pos_by: CUfunction,
    /// Multi-sequence (#107) row-independent variants.
    pub(crate) prep_qkv_and_cache_ms: Option<CUfunction>,
    pub(crate) gqa_attn_split_dec_ms: Option<CUfunction>,
    pub(crate) gqa_attn_split_i8_ms: Option<CUfunction>,
    pub(crate) gqa_attn_split_i8_u2_ms: Option<CUfunction>,
    pub(crate) gqa_attn_combine_q8_dyn_ms: Option<CUfunction>,
    pub(crate) short_conv4_ms: Option<CUfunction>,
    pub(crate) short_conv4_save_ms: Option<CUfunction>,
    pub(crate) short_conv4_vms: Option<CUfunction>,
    pub(crate) short_conv4_save_vms: Option<CUfunction>,
    pub(crate) conv_commit_ms: Option<CUfunction>,
    pub(crate) argmax_b: CUfunction,
    pub(crate) conv_rewind: CUfunction,
    pub(crate) q8_dp4a_gemm_ktiled: CUfunction,
    pub(crate) mtp_tapmix: CUfunction,
    pub(crate) mtp_copy_anchor: CUfunction,
    pub(crate) mtp_ctx_store: CUfunction,
    pub(crate) mtp_init_draft: CUfunction,
    pub(crate) mtp_qk_norm_rope: CUfunction,
    pub(crate) mtp_attn: CUfunction,
    pub(crate) mtp_attn_split: Option<CUfunction>,
    pub(crate) mtp_attn_merge: Option<CUfunction>,
    pub(crate) mtp_add_inplace: CUfunction,
    pub(crate) mtp_silu_mul: CUfunction,
    pub(crate) mtp_concat_frnn: CUfunction,
    pub(crate) mtp_add_bias_rows: CUfunction,
    pub(crate) mtp_markov_raw: CUfunction,
    pub(crate) mtp_markov_step_q8: CUfunction,
    pub(crate) mtp_fold_mv_q8: CUfunction,
    pub(crate) mtp_fold_fin: CUfunction,
    /// DFlash 2 drafter kernels (#103); `None` with an older cubin.
    // v0.6.0 0-ULP fused glue & coalesced controller kernels (`Issue #11`)
    pub(crate) depth_mix_rmsnorm_quant_q8_64_b: Option<CUfunction>,
    pub(crate) depth_mix_rmsnorm_d_quant_q8_16_b: Option<CUfunction>,
    pub(crate) rmsnorm_d_quant_q8_16_b: Option<CUfunction>,
    pub(crate) ctrl_apply_coalesced_b: Option<CUfunction>,
    pub(crate) gqa_rel_sink_attn_q8_b: Option<CUfunction>,
    pub(crate) gqa_rel_sink_attn_q8_b_i8: Option<CUfunction>,
    pub(crate) gqa_rel_sink_attn_q8_decode: Option<CUfunction>,
    pub(crate) gqa_rel_sink_attn_q8_decode_i8: Option<CUfunction>,
    pub(crate) gqa_attn_combine_q8: Option<CUfunction>,
    pub(crate) gqa_attn_combine_q8_dyn: Option<CUfunction>,
    pub(crate) short_conv4_save: Option<CUfunction>,
    pub(crate) short_conv4_save_b: Option<CUfunction>,
    pub(crate) short_conv4_tiled: Option<(CUfunction, CUfunction)>,
    pub(crate) loop_pass_setup_b: Option<CUfunction>,
    pub(crate) q8_dp4a_qkv3_gemv: Option<CUfunction>,
    pub(crate) q8_dp4a_qkv3_gemv_r1: Option<CUfunction>,
    pub(crate) short_conv4_kv2: Option<CUfunction>,
    // v0.7.0 SM120a Wide Tensor Core Prefill Suite (`Issue #10`)
    pub(crate) short_conv4_save_par_b: Option<CUfunction>,
    pub(crate) short_conv4_save_par_vec4_b: Option<CUfunction>,
    pub(crate) short_conv4_commit_hist_b: Option<CUfunction>,
    pub(crate) q8_tc_gemm_b: Option<CUfunction>,
    pub(crate) q8_tc_qkv3_gemm_b: Option<CUfunction>,
    pub(crate) nvfp4_tc_up_stage_1term_k128: Option<CUfunction>,
    pub(crate) nvfp4_tc_up_situ_1term_k128: Option<CUfunction>,
    pub(crate) nvfp4_tc_down_1term_k128: Option<CUfunction>,
    pub(crate) quant_nvfp4_2term_b: Option<CUfunction>,
    pub(crate) gather_nvfp4_sorted_b: Option<CUfunction>,
    pub(crate) expand_mxfp8_indices: Option<CUfunction>,
    pub(crate) expand_ternary_nibbles: Option<CUfunction>,
    pub(crate) quant_mxfp8_b: Option<CUfunction>,
    pub(crate) flash_attn_tc_q8_b: Option<CUfunction>,
    pub(crate) flash_attn_tc_q8_b_i8: Option<CUfunction>,
    pub(crate) f32_to_bf16_b: Option<CUfunction>,
    pub(crate) ctrl_norm_bf16_b: Option<CUfunction>,
    pub(crate) bf16_tc_gemm_b: Option<CUfunction>,
    pub(crate) ctrl_apply_tc_b: Option<CUfunction>,
    pub(crate) moe_combine_top8_vec4_b: Option<CUfunction>,
    pub(crate) moe_combine_conv4_b: Option<CUfunction>,
    pub(crate) moe_combine_top8_f16_b: Option<CUfunction>,
    pub(crate) depth_mix_multi_b: Option<CUfunction>,
    // v0.8.0 V13 Prefill Suite (`Issue #79`)
    pub(crate) quant_nvfp4_2term_1p_b: Option<CUfunction>,
    pub(crate) flash_attn_tc_split_b: Option<CUfunction>,
    pub(crate) flash_attn_tc_split_b_i8: Option<CUfunction>,
    pub(crate) flash_attn_tc_split80_b: Option<CUfunction>,
    pub(crate) flash_attn_split_combine_q8_b: Option<CUfunction>,
    pub(crate) depth_mix_multi_ctrl_norm_bf16_b: Option<CUfunction>,
    // v0.8.0 Solo & Spec Decode PDL + Hoisted Kernels (`Issue #11` / `#104` / `#106`)
    pub(crate) depth_mix_inv: Option<CUfunction>,
    /// Present when every kernel in the cubin waits on `griddepcontrol.wait` before its first
    /// global access, so every launch may use programmatic dependent launch (#152 P0-B).
    pub(crate) pdl_all_marker: Option<CUfunction>,
    pub(crate) ctrl_down_r4_fast: Option<CUfunction>,
    pub(crate) q8_dp4a_gemm_b8_fast: Option<CUfunction>,
    pub(crate) q8_gemm_c2304_r8_b8: Option<CUfunction>,
    pub(crate) q8_gemm_c3072_r8_b8: Option<CUfunction>,
    pub(crate) q8_qkv3_r8_b8: Option<CUfunction>,
    pub(crate) wo_conv4_save_c3072_r8_b8: Option<CUfunction>,
    pub(crate) bf16_gemv_router_b8: Option<CUfunction>,
    pub(crate) router_topk8_groups_par_b: Option<CUfunction>,
    pub(crate) q8_dp4a_gemm_b_ms4: Option<CUfunction>,
    pub(crate) q8_dp4a_gemm_b_ms8: Option<CUfunction>,
    pub(crate) kv_conv4_prep_cache: Option<CUfunction>,
    pub(crate) wo_conv4_save_c3072: Option<CUfunction>,
    pub(crate) build_expert_groups_active_b: Option<CUfunction>,
    pub(crate) stage_cold_nvfp4_w13_b: Option<CUfunction>,
    pub(crate) router_topk8_groups_b: Option<CUfunction>,
    // v0.9.0 Solo Decode 220+ tok/s Breakthrough Kernels (`#152` / `#106`)
    pub(crate) router_topk8_par: Option<CUfunction>,
    pub(crate) router_topk8_par_b: Option<CUfunction>,
    pub(crate) gqa_attn_g1_q8_decode: Option<CUfunction>,
    pub(crate) gqa_attn_g1_q8_decode_i8: Option<CUfunction>,
    pub(crate) ctrl_down_r1_256_fast: Option<CUfunction>,
    pub(crate) sc_save_depth_mix_rmsnorm_d_quant_q8_16: Option<CUfunction>,
    pub(crate) sc_save_depth_mix_inv: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_dec: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_dec_i8: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_verify: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_verify_i8: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_verify_tc16: Option<CUfunction>,
    pub(crate) argmax_par_and_inc_pos: Option<CUfunction>,
    pub(crate) apply_bitset_mask_f32: Option<CUfunction>,
    pub(crate) argmax_par_b: Option<CUfunction>,
    pub(crate) depth_mix_rmsnorm_f32_quant_q8_64_b: Option<CUfunction>,
    // v0.11.0 32GB+ Precision-Max `W_q8_16 x X_2term` Attention Kernels (`#35` / `#235`)
    pub(crate) rmsnorm_quant_q8_16_2t_b: Option<CUfunction>,
    pub(crate) quant_q8_16_2t_b: Option<CUfunction>,
    pub(crate) depth_mix_rmsnorm_quant_q8_16_2t_b: Option<CUfunction>,
    pub(crate) q8_16_2t_gemv_c2304_r1: Option<CUfunction>,
    pub(crate) q8_16_2t_gemv_c3072_r1: Option<CUfunction>,
    pub(crate) q8_16_2t_qkv3_gemv_r1: Option<CUfunction>,
    pub(crate) wo_conv4_save_q8_16_2t_c3072_r1: Option<CUfunction>,
    pub(crate) q8_16_2t_gemm_c2304_r8_b8: Option<CUfunction>,
    pub(crate) q8_16_2t_gemm_c3072_r8_b8: Option<CUfunction>,
    pub(crate) q8_16_2t_qkv3_r8_b8: Option<CUfunction>,
    pub(crate) wo_conv4_save_q8_16_2t_c3072_r8_b8: Option<CUfunction>,
    pub(crate) gqa_attn_g1_q8_16_2t_decode: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_16_2t_dec: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_16_2t_verify: Option<CUfunction>,
    pub(crate) gqa_attn_split_fused_q8_16_2t_verify_tc16: Option<CUfunction>,
}

impl KernelFns {
    pub(crate) fn has_attn_q8_16_2t(&self) -> bool {
        self.rmsnorm_quant_q8_16_2t_b.is_some()
            && self.quant_q8_16_2t_b.is_some()
            && self.q8_16_2t_gemm_c2304_r8_b8.is_some()
            && self.q8_16_2t_gemm_c3072_r8_b8.is_some()
            && self.q8_16_2t_qkv3_r8_b8.is_some()
            && self.wo_conv4_save_q8_16_2t_c3072_r8_b8.is_some()
    }
}

unsafe impl Send for KernelFns {}
unsafe impl Sync for KernelFns {}

pub(crate) struct StageEvents {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) h2d_ready: [CUevent; 2],
    pub(crate) comp_done: [CUevent; 2],
}

impl Drop for StageEvents {
    fn drop(&mut self) {
        unsafe {
            for ev in self.h2d_ready.into_iter().chain(self.comp_done) {
                let _ = (self.ctx.api.cuEventDestroy_v2)(ev);
            }
        }
    }
}

unsafe impl Send for StageEvents {}
unsafe impl Sync for StageEvents {}

pub(crate) struct SpilledPrefetchBuf {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) buf: DeviceBuf,
    pub(crate) pf_exps: usize,
    pub(crate) ready_ev: CUevent,
    pub(crate) consumed_ev: CUevent,
}

impl Drop for SpilledPrefetchBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.ready_ev);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.consumed_ev);
        }
    }
}

unsafe impl Send for SpilledPrefetchBuf {}
unsafe impl Sync for SpilledPrefetchBuf {}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingHotPromo1711 {
    pub(crate) phase: u8,
    pub(crate) spilled_idx: usize,
    pub(crate) pool_slot: usize,
    pub(crate) new_expert: usize,
}

/// Issue `#1711`: Sub-layer Dual-Tier `NVFP4` `w13` Hot-Expert GDDR7 Pool + Coalesced Cold-Only PCIe Staging.
pub(crate) struct Ink2HotExpertPoolGpu {
    pub(crate) ctx: Arc<CudaContextHandle>,
    pub(crate) d_pool: DeviceBuf,
    pub(crate) d_own_cold_stage: Option<DeviceBuf>,
    pub(crate) d_slot_lut: DeviceBuf,
    pub(crate) d_hit_counts: DeviceBuf,
    pub(crate) h_slot_lut: Vec<i32>,
    pub(crate) layer_to_spilled: [Option<usize>; N_LAYER],
    pub(crate) spilled_layers: Vec<usize>,
    pub(crate) slot_owner: Vec<(usize, usize)>,
    pub(crate) freq: Vec<[u32; N_EXP]>,
    pub(crate) h_sample_hits: PinnedHostBuf,
    pub(crate) h_lut_stage: PinnedHostBuf,
    pub(crate) sample_in_flight: bool,
    pub(crate) sample_ev: CUevent,
    pub(crate) detach_ev: CUevent,
    pub(crate) upload_ev: CUevent,
    pub(crate) pending_promo: Option<PendingHotPromo1711>,
    pub(crate) step_counter: u64,
}

impl Ink2HotExpertPoolGpu {
    pub(crate) const COLD_STAGE_BYTES: usize =
        crate::generated_spec::INK2_HOT_POOL_COLD_STAGE_SLOTS_1711_SSOT
            * crate::generated_spec::INK2_EXP_W13_BYTES_1633_SSOT;

    #[inline]
    pub(crate) fn slot_lut_ptr(&self, spilled_idx: usize) -> CUdeviceptr {
        self.d_slot_lut.ptr + (spilled_idx * N_EXP * 4) as u64
    }

    #[inline]
    pub(crate) fn hit_counts_ptr(&self, spilled_idx: usize) -> CUdeviceptr {
        self.d_hit_counts.ptr + (spilled_idx * N_EXP * 4) as u64
    }

    #[inline]
    pub(crate) fn cold_stage_ptr(
        &self,
        pair_output: &ArenaSlice,
        capacity: usize,
    ) -> Result<CUdeviceptr, String> {
        if let Some(ref own) = self.d_own_cold_stage {
            return Ok(own.ptr);
        }
        let safe_off = align128_bytes(capacity * (D + N_EXP) * 4);
        if pair_output.byte_len >= safe_off + Self::COLD_STAGE_BYTES {
            Ok(pair_output.ptr + safe_off as u64)
        } else if pair_output.byte_len >= Self::COLD_STAGE_BYTES {
            Ok(pair_output.ptr)
        } else {
            Err("Ink2HotExpertPoolGpu cold_stage buffer smaller than 16 expert slots".into())
        }
    }
}

impl Drop for Ink2HotExpertPoolGpu {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream);
            let _ = (self.ctx.api.cuStreamSynchronize)(self.ctx.h2d_stream);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.sample_ev);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.detach_ev);
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.upload_ev);
        }
    }
}

unsafe impl Send for Ink2HotExpertPoolGpu {}
unsafe impl Sync for Ink2HotExpertPoolGpu {}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ArenaSlice {
    pub(crate) ptr: CUdeviceptr,
    pub(crate) byte_len: usize,
}

#[inline]
pub(crate) const fn align128_bytes(n: usize) -> usize {
    (n + 127) & !127
}

#[derive(Clone, Debug)]
pub(crate) struct PrefillArenaPlan {
    pub(crate) total_bytes: usize,
    pub(crate) bytes_per_row: usize,
    pub(crate) off_taps: Option<(usize, usize)>,
    pub(crate) off_pb0: (usize, usize),
    pub(crate) off_px: (usize, usize),
    pub(crate) off_cur: (usize, usize),
    pub(crate) off_blocks: (usize, usize),
    pub(crate) off_bank: (usize, usize),
    pub(crate) off_msgs_small: (usize, usize),
    pub(crate) off_msgs_wide: (usize, usize),
    pub(crate) off_act_codes: (usize, usize),
    pub(crate) off_act_scales: (usize, usize),
    pub(crate) off_layer_ws: (usize, usize),
    pub(crate) off_ctrl_g: (usize, usize),
    pub(crate) off_part_ml: (usize, usize),
    pub(crate) off_part_o: (usize, usize),
    pub(crate) off_acts: (usize, usize),
    pub(crate) off_sel_wts: (usize, usize),
    pub(crate) off_sel_ids: (usize, usize),
    pub(crate) off_exp_toks: (usize, usize),
    pub(crate) off_exp_pairs: (usize, usize),
}

// One compute stream uses this memory in order: attention, MLP hidden +
// router logits, then expert down-projection output. Each phase's simultaneous
// inputs/outputs have disjoint ranges.
pub(crate) struct LayerWorkspace {
    pub(crate) pair_output: ArenaSlice,
    pub(crate) attn_x_in: CUdeviceptr,
    pub(crate) mlp_hidden: CUdeviceptr,
    pub(crate) router_logits: CUdeviceptr,
    pub(crate) qrgs: CUdeviceptr,
    pub(crate) k_raw: CUdeviceptr,
    pub(crate) v_raw: CUdeviceptr,
    pub(crate) k_conv: CUdeviceptr,
    pub(crate) v_conv: CUdeviceptr,
    pub(crate) attn_out: CUdeviceptr,
    pub(crate) wo_out: CUdeviceptr,
}

impl LayerWorkspace {
    pub(crate) fn new(pair_output: ArenaSlice, capacity: usize) -> Self {
        const ATTENTION_FLOATS: usize = SWA_ALL_ROWS
            + 2 * (crate::generated_spec::INK2_GLOBAL_KV_ROWS_SSOT as usize)
            + 2 * N_KV * HD
            + N_HEAD * HD
            + D;
        const {
            assert!(
                ATTENTION_FLOATS <= crate::generated_spec::INK2_ATTN_FLOATS_BUDGET_SSOT
                    && D + N_EXP <= crate::generated_spec::INK2_ATTN_FLOATS_BUDGET_SSOT
            )
        };
        const {
            assert!(
                (D + N_EXP) * 4 + 3 * (2 * D) * 2 <= 38_912 && 38_912 + 3 * D * 4 <= TOP_K * D * 4
            )
        };
        let mut next = pair_output.ptr;
        let mut slice = |cols: usize| {
            let ptr = next;
            next += (capacity * cols * size_of::<f32>()) as u64;
            debug_assert!(next - pair_output.ptr <= pair_output.byte_len as u64);
            ptr
        };
        let attn_x_in = pair_output.ptr + (align128_bytes(capacity * 38_912)) as u64;
        Self {
            qrgs: slice(SWA_ALL_ROWS),
            k_raw: slice(1056),
            v_raw: slice(1056),
            k_conv: slice(N_KV * HD),
            v_conv: slice(N_KV * HD),
            attn_out: slice(N_HEAD * HD),
            wo_out: slice(D),
            attn_x_in,
            mlp_hidden: pair_output.ptr,
            router_logits: pair_output.ptr + (capacity * D * size_of::<f32>()) as u64,
            pair_output,
        }
    }
}

// Unified 128B-aligned `PrefillScratch` arena (`#328`, formally verified non-interfering in
// `spec/LeanSonic/Proofs/Ink2PrefillArena.lean`).
pub(crate) struct PrefillBuffers {
    pub(crate) _arena: DeviceBuf,
    pub(crate) capacity: usize,
    pub(crate) allocated_bytes: usize,
    pub(crate) bytes_per_row: usize,
    pub(crate) aliased_arena: bool,
    pub(crate) d_taps: Option<ArenaSlice>,
    pub(crate) d_attn_part_ml: ArenaSlice,
    pub(crate) d_attn_part_o: ArenaSlice,
    pub(crate) d_b_cur: ArenaSlice,
    pub(crate) d_b_prelude_x: ArenaSlice,
    pub(crate) d_b_blocks: ArenaSlice,
    pub(crate) d_b_prelude_block0: ArenaSlice,
    pub(crate) d_b_bank: ArenaSlice,
    pub(crate) d_b_msgs: ArenaSlice,
    pub(crate) d_b_msgs_wide: ArenaSlice,
    pub(crate) d_b_ctrl_g: ArenaSlice,
    pub(crate) d_b_sel_ids: ArenaSlice,
    pub(crate) d_b_sel_wts: ArenaSlice,
    pub(crate) d_b_exp_toks: ArenaSlice,
    pub(crate) d_b_exp_pairs: ArenaSlice,
    pub(crate) d_b_activations: ArenaSlice,
    pub(crate) layer_workspace: LayerWorkspace,
    pub(crate) d_b_act_codes: ArenaSlice,
    pub(crate) d_b_act_scales: ArenaSlice,
}

impl PrefillBuffers {
    pub(crate) fn plan_layout(
        capacity: usize,
        splits: usize,
        has_flash_tc: bool,
        has_drafter: bool,
        multi_seq: bool,
        aliased: bool,
    ) -> PrefillArenaPlan {
        const ARENA_SMALL_SPEC: usize = crate::generated_spec::INK2_ARENA_SMALL_SPEC_1738_SSOT;
        let bd_bytes = align128_bytes(capacity * D * 4);
        let msg_small_rows = if multi_seq {
            48 * MAX_MS_ROWS.min(capacity).max(ARENA_SMALL_SPEC)
        } else {
            48 * ARENA_SMALL_SPEC
        };
        let split_rows = if has_flash_tc && !multi_seq {
            capacity.min(32)
        } else {
            capacity
        };
        let part_ml_bytes = align128_bytes((split_rows * N_HEAD * splits * 2 * 4).max(4));
        let part_o_bytes = align128_bytes((split_rows * N_HEAD * splits * HD * 4).max(4));
        let act_codes_bytes = align128_bytes(
            (capacity * (TOP_K * FF).max(3 * N_HEAD * HD))
                .max(3 * ARENA_SMALL_SPEC * 2 * N_HEAD * HD),
        );
        let act_scales_bytes = align128_bytes(
            (capacity * (TOP_K * (FF / 16)).max(3 * N_HEAD * HD / 64) * 4)
                .max(3 * ARENA_SMALL_SPEC * 2 * (N_HEAD * HD / 16) * 4),
        );
        let layer_ws_bytes = align128_bytes(capacity * TOP_K * D * 4);
        let msgs_wide_bytes = align128_bytes(4 * capacity * D * 4);
        let ctrl_g_bytes = align128_bytes(3 * capacity * RANK * 4);
        let acts_bytes = align128_bytes(capacity * TOP_K * FF * 4);
        let sel_ids_bytes = align128_bytes(capacity * TOP_K * 4);
        let sel_wts_bytes = align128_bytes(capacity * TOP_K * 4);
        let exp_toks_bytes = align128_bytes(N_EXP * capacity * 4);
        let exp_pairs_bytes = align128_bytes(N_EXP * capacity * 4);

        if !aliased {
            let mut cur = 0usize;
            let mut next = |len: usize| {
                let off = cur;
                cur += align128_bytes(len);
                (off, len)
            };
            let off_taps = has_drafter.then(|| next(4 * bd_bytes));
            let off_part_ml = next(part_ml_bytes);
            let off_part_o = next(part_o_bytes);
            let off_cur = next(bd_bytes);
            let off_px = next(bd_bytes);
            let off_blocks = next(4 * bd_bytes);
            let off_pb0 = next(bd_bytes);
            let off_bank = next(2 * bd_bytes);
            let msgs_unaliased = next(align128_bytes(msg_small_rows.max(4 * capacity) * D * 4));
            let off_ctrl_g = next(ctrl_g_bytes);
            let off_sel_ids = next(sel_ids_bytes);
            let off_sel_wts = next(sel_wts_bytes);
            let off_exp_toks = next(exp_toks_bytes);
            let off_exp_pairs = next(exp_pairs_bytes);
            let off_acts = next(acts_bytes);
            let off_layer_ws = next(layer_ws_bytes);
            let off_act_codes = next(act_codes_bytes);
            let off_act_scales = next(act_scales_bytes);
            let fixed_part = if has_flash_tc && !multi_seq {
                part_ml_bytes + part_o_bytes
            } else {
                0
            };
            let fixed_msg = align128_bytes(msg_small_rows.saturating_sub(4 * capacity) * D * 4);
            let bytes_per_row = cur.saturating_sub(fixed_part + fixed_msg) / capacity;
            return PrefillArenaPlan {
                total_bytes: cur,
                bytes_per_row,
                off_taps,
                off_pb0,
                off_px,
                off_cur,
                off_blocks,
                off_bank,
                off_msgs_small: msgs_unaliased,
                off_msgs_wide: msgs_unaliased,
                off_act_codes,
                off_act_scales,
                off_layer_ws,
                off_ctrl_g,
                off_part_ml,
                off_part_o,
                off_acts,
                off_sel_wts,
                off_sel_ids,
                off_exp_toks,
                off_exp_pairs,
            };
        }

        // Exact layout verified in `spec/LeanSonic/Proofs/Ink2PrefillArena.lean` (`buildInk2PrefillArena`):
        let off_taps0 = 0usize;
        let off_pb0_start = if has_drafter {
            off_taps0 + 2 * bd_bytes
        } else {
            0
        };
        let off_px_start = off_pb0_start + bd_bytes;
        let after_taps_prelude = off_px_start + bd_bytes;

        let off_cur_start = after_taps_prelude;
        let off_blocks_start = off_cur_start + bd_bytes;
        let off_bank_start = off_blocks_start + 4 * bd_bytes;
        let msg_small_bytes = align128_bytes(msg_small_rows * D * 4);
        let off_msg_small_start = off_bank_start + 2 * bd_bytes;

        let off_act_codes_start = off_msg_small_start + msg_small_bytes;
        let off_act_scales_start = off_act_codes_start + act_codes_bytes;
        let off_layer_ws_start = off_act_scales_start + act_scales_bytes;

        let off_pool_d = off_layer_ws_start + layer_ws_bytes;
        let off_msgs_wide_start = off_pool_d;
        let off_half1_sub = off_msgs_wide_start + msgs_wide_bytes;
        let off_ctrl_g_start = off_half1_sub;
        let off_part_ml_start = off_half1_sub;
        let off_part_o_start = off_part_ml_start + part_ml_bytes;
        let half1_bytes = msgs_wide_bytes + ctrl_g_bytes.max(part_ml_bytes + part_o_bytes);

        let off_acts_start = off_pool_d;
        let off_sel_wts_start = off_acts_start + acts_bytes;
        let off_sel_ids_start = off_sel_wts_start + sel_wts_bytes;
        let off_exp_toks_start = off_sel_ids_start + sel_ids_bytes;
        let off_exp_pairs_start = off_exp_toks_start + exp_toks_bytes;
        let half2_bytes =
            acts_bytes + sel_wts_bytes + sel_ids_bytes + exp_toks_bytes + exp_pairs_bytes;

        let total_bytes = off_pool_d + half1_bytes.max(half2_bytes);
        // Exact asymptotic row slope (`capacity >= 2048`): Regions A..C + max(Half1_linear, Half2_linear)
        let taps_prelude_row = if has_drafter { 4 * D * 4 } else { 2 * D * 4 };
        let pool_d_row = if has_flash_tc && !multi_seq {
            (4 * D * 4 + 3 * RANK * 4).max(TOP_K * FF * 4 + 2 * TOP_K * 4 + 2 * N_EXP * 4)
        } else {
            (4 * D * 4 + N_HEAD * splits * (2 + HD) * 4)
                .max(TOP_K * FF * 4 + 2 * TOP_K * 4 + 2 * N_EXP * 4)
        };
        let bytes_per_row = taps_prelude_row
            + (1 + 4 + 2) * D * 4
            + TOP_K * FF
            + TOP_K * (FF / 16) * 4
            + TOP_K * D * 4
            + pool_d_row;

        PrefillArenaPlan {
            total_bytes,
            bytes_per_row,
            off_taps: has_drafter.then_some((off_taps0, 4 * bd_bytes)),
            off_pb0: (off_pb0_start, bd_bytes),
            off_px: (off_px_start, bd_bytes),
            off_cur: (off_cur_start, bd_bytes),
            off_blocks: (off_blocks_start, 4 * bd_bytes),
            off_bank: (off_bank_start, 2 * bd_bytes),
            off_msgs_small: (off_msg_small_start, msg_small_bytes),
            off_msgs_wide: (off_msgs_wide_start, msgs_wide_bytes),
            off_act_codes: (off_act_codes_start, act_codes_bytes),
            off_act_scales: (off_act_scales_start, act_scales_bytes),
            off_layer_ws: (off_layer_ws_start, layer_ws_bytes),
            off_ctrl_g: (off_ctrl_g_start, ctrl_g_bytes),
            off_part_ml: (off_part_ml_start, part_ml_bytes),
            off_part_o: (off_part_o_start, part_o_bytes),
            off_acts: (off_acts_start, acts_bytes),
            off_sel_wts: (off_sel_wts_start, sel_wts_bytes),
            off_sel_ids: (off_sel_ids_start, sel_ids_bytes),
            off_exp_toks: (off_exp_toks_start, exp_toks_bytes),
            off_exp_pairs: (off_exp_pairs_start, exp_pairs_bytes),
        }
    }

    pub(crate) fn new(
        ctx: &Arc<CudaContextHandle>,
        capacity: usize,
        splits: usize,
        has_flash_tc: bool,
        has_drafter: bool,
    ) -> Result<Self, String> {
        Self::new_with_red_shrink(ctx, capacity, splits, has_flash_tc, has_drafter, 0)
    }

    pub(crate) fn new_with_red_shrink(
        ctx: &Arc<CudaContextHandle>,
        capacity: usize,
        splits: usize,
        has_flash_tc: bool,
        has_drafter: bool,
        red_shrink_bytes: usize,
    ) -> Result<Self, String> {
        // Multi-sequence rounds (#107) run up to `MAX_MS_ROWS` decode-style rows per pass: every
        // row may take the split-KV path and precomputes all 48 control messages.
        let multi_seq = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n > 1);
        let aliased = std::env::var("LEANSONIC_PREFILL_ARENA")
            .map(|v| v != "0")
            .unwrap_or(true);
        let plan = Self::plan_layout(
            capacity,
            splits,
            has_flash_tc,
            has_drafter,
            multi_seq,
            aliased,
        );
        let alloc_bytes = plan.total_bytes.saturating_sub(red_shrink_bytes).max(128);
        let arena = DeviceBuf::alloc_zeroed(ctx, alloc_bytes)?;
        let base = arena.ptr;
        let sl = |(off, len): (usize, usize)| ArenaSlice {
            ptr: base + off as u64,
            byte_len: len,
        };
        Ok(Self {
            capacity,
            allocated_bytes: plan.total_bytes,
            bytes_per_row: plan.bytes_per_row,
            aliased_arena: aliased,
            d_taps: plan.off_taps.map(sl),
            d_attn_part_ml: sl(plan.off_part_ml),
            d_attn_part_o: sl(plan.off_part_o),
            d_b_cur: sl(plan.off_cur),
            d_b_prelude_x: sl(plan.off_px),
            d_b_blocks: sl(plan.off_blocks),
            d_b_prelude_block0: sl(plan.off_pb0),
            d_b_bank: sl(plan.off_bank),
            d_b_msgs: sl(plan.off_msgs_small),
            d_b_msgs_wide: sl(plan.off_msgs_wide),
            d_b_ctrl_g: sl(plan.off_ctrl_g),
            d_b_sel_ids: sl(plan.off_sel_ids),
            d_b_sel_wts: sl(plan.off_sel_wts),
            d_b_exp_toks: sl(plan.off_exp_toks),
            d_b_exp_pairs: sl(plan.off_exp_pairs),
            d_b_activations: sl(plan.off_acts),
            layer_workspace: LayerWorkspace::new(sl(plan.off_layer_ws), capacity),
            d_b_act_codes: sl(plan.off_act_codes),
            d_b_act_scales: sl(plan.off_act_scales),
            _arena: arena,
        })
    }
}

pub(crate) struct BasinKvRuntime {
    pub(crate) cfg: crate::basin_kv::BasinKvConfig,
    pub(crate) n_global: usize,
    pub(crate) slot_to_basin: [Option<usize>; N_SLOT],
    /// Per-sequence, per-global-slot Host RAM stores: indexed as `seq * n_global + b_idx`.
    pub(crate) stores: Vec<crate::basin_kv::BasinKvHostSlot>,
    /// Effective GPU Global KV write position per sequence (`<= W + 2048`).
    pub(crate) global_eff_pos: Vec<usize>,
    pub(crate) stage_k: Vec<u16>,
    pub(crate) stage_v: Vec<u16>,
    pub(crate) q_stage: Vec<f32>,
    /// Per-sequence, per-global-slot trailing query averages: indexed as `seq * n_global + b_idx`.
    pub(crate) last_q_per_kv_head: Vec<Vec<Vec<f32>>>,
    pub(crate) sel_blocks: Vec<usize>,
}

impl BasinKvRuntime {
    pub(crate) fn new(
        cfg: crate::basin_kv::BasinKvConfig,
        slots: &[SlotStateGpu],
        n_seqs: usize,
    ) -> Self {
        let mut slot_to_basin = [None; N_SLOT];
        let mut n_global = 0usize;
        for (s_idx, st) in slots.iter().enumerate() {
            if st.is_global {
                slot_to_basin[s_idx] = Some(n_global);
                n_global += 1;
            }
        }
        let mut stores = Vec::with_capacity(n_seqs * n_global);
        for _ in 0..(n_seqs * n_global) {
            // Inkling-2-Mini Global far-attention (`dist >= 1024`) is pure NoPE (`rope_dim = 0`).
            stores.push(crate::basin_kv::BasinKvHostSlot::new(cfg, N_KV, HD, 0));
        }
        let max_stage_rows = cfg.working_set.max(2048);
        Self {
            cfg,
            n_global,
            slot_to_basin,
            stores,
            global_eff_pos: vec![0; n_seqs],
            stage_k: vec![0u16; max_stage_rows * N_KV * HD],
            stage_v: vec![0u16; max_stage_rows * N_KV * HD],
            q_stage: vec![0.0f32; N_HEAD * HD],
            last_q_per_kv_head: vec![vec![vec![0.0f32; HD]; N_KV]; n_seqs * n_global],
            sel_blocks: Vec::with_capacity(cfg.sparse_blocks()),
        }
    }

    pub(crate) fn reset_seq(&mut self, seq: usize) {
        if crate::generated_low_ir::ink2_df2_select_seq_valid_1208_ir(
            seq as u64,
            self.global_eff_pos.len() as u64,
        ) {
            self.global_eff_pos[seq] = 0;
            let base = seq * self.n_global;
            for st in &mut self.stores[base..base + self.n_global] {
                st.reset();
            }
        }
    }

    pub(crate) fn set_authority_spans(&mut self, seq: usize, spans: &[crate::basin_kv::RoleSpan]) {
        if crate::generated_low_ir::ink2_df2_select_seq_valid_1208_ir(
            seq as u64,
            self.global_eff_pos.len() as u64,
        ) {
            let base = seq * self.n_global;
            for st in &mut self.stores[base..base + self.n_global] {
                st.set_authority_role_spans(spans);
            }
        }
    }
}

/// Load-time cache of hot-path Inkling-2 per-layer environment toggles (`#1224`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ink2HotEnv {
    pub q8_r8_b8: bool,
    pub conv_pair: bool,
    pub long_splits: Option<u32>,
    pub wo_conv_b8: bool,
    pub router_gemv: bool,
    pub router_b8: bool,
    pub router_regx: bool,
    pub topk_groups: bool,
    pub topk_groups_par: bool,
    pub verify_down_conv: Option<bool>,
    pub nvfp4_prefill_1term: bool,
    pub combine_conv: bool,
    pub draft_batch_unembed: bool,
    pub single_sweep_min_ctx: Option<usize>,
    pub no_verify_tc16: bool,
    pub split_i8_u2: bool,
}

impl Ink2HotEnv {
    pub fn from_env() -> Self {
        let on = |k: &str| std::env::var(k).map_or(true, |v| v != "0");
        Self {
            q8_r8_b8: on("LEANSONIC_Q8_R8_B8"),
            conv_pair: on("LEANSONIC_CONV_PAIR"),
            long_splits: std::env::var("LEANSONIC_LONG_SPLITS")
                .ok()
                .and_then(|v| v.parse().ok()),
            wo_conv_b8: on("LEANSONIC_WO_CONV_B8"),
            router_gemv: on("LEANSONIC_ROUTER_GEMV"),
            router_b8: on("LEANSONIC_ROUTER_B8"),
            router_regx: on("LEANSONIC_ROUTER_REGX"),
            topk_groups: on("LEANSONIC_TOPK_GROUPS"),
            topk_groups_par: on("LEANSONIC_TOPK_GROUPS_PAR"),
            verify_down_conv: std::env::var("LEANSONIC_VERIFY_DOWN_CONV")
                .ok()
                .map(|v| v != "0"),
            nvfp4_prefill_1term: on("LEANSONIC_NVFP4_PREFILL_1TERM"),
            combine_conv: on("LEANSONIC_COMBINE_CONV"),
            draft_batch_unembed: on("LEANSONIC_DRAFT_BATCH_UNEMBED"),
            single_sweep_min_ctx: std::env::var("LEANSONIC_SINGLE_SWEEP_MIN_CTX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok()),
            no_verify_tc16: std::env::var("LEANSONIC_NO_VERIFY_TC16").is_ok_and(|v| v == "1"),
            split_i8_u2: std::env::var("LEANSONIC_INK2_SPLIT_I8_U2").ok().as_deref() == Some("1"),
        }
    }
}

pub struct Inkling2GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    pub(crate) fns: KernelFns,
    pub(crate) embed: TierBuf,
    pub(crate) embed_norm: DeviceBuf,
    pub(crate) final_norm: DeviceBuf,
    pub(crate) unembed_q8: TieredUnembedQ8,
    pub(crate) output_query: DeviceBuf,
    pub(crate) d_all_msg_queries: DeviceBuf,
    pub(crate) layers: Vec<LayerGpu>,
    pub(crate) expert_weights: Vec<[TierBuf; 2]>,
    pub(crate) gate_stage_cache: [Option<DeviceBuf>; NVFP4_LAYERS],
    pub(crate) ternary_up_scratch: Option<DeviceBuf>,
    pub(crate) ternary_down_scratch: Option<DeviceBuf>,
    pub(crate) ternary_down_layers: [bool; NVFP4_LAYERS],
    pub(crate) device_codebook_scratch: Option<DeviceBuf>,
    pub(crate) direct_device_up: bool,
    pub(crate) direct_device_tc: bool,
    pub(crate) slots: Vec<SlotStateGpu>,
    pub(crate) conv_history: DeviceBuf,
    /// Number of independent sequences with their own state (`LEANSONIC_SEQS`, default 1).
    pub n_seqs: usize,
    /// Sequence the single-sequence paths (prefill, decode, verify) operate on.
    pub(crate) cur_seq: usize,
    /// Host positions of the sequences that are not current (`seq_pos[cur_seq]` is stale;
    /// `host_pos` holds the current one).
    pub(crate) seq_pos: Vec<usize>,
    /// `[MAX_SPEC_TOKENS] x {pos, seq}` rows of the multi-sequence round in flight, and the
    /// device pointer the batched visit reads them from while it runs (`0` = single sequence).
    pub(crate) d_ms_rows: DeviceBuf,
    pub(crate) d_ms_global_rows: DeviceBuf,
    pub(crate) d_ms_tokens: DeviceBuf,
    pub(crate) ms_rows: std::cell::Cell<CUdeviceptr>,
    /// Verify rounds (#107 stage 3): row index inside its sequence, kept-prefix runs, and the
    /// recorded `short_conv4` inputs (`[N_SLOT][6656 * MAX_MS_ROWS]`, allocated on first use).
    pub(crate) d_ms_j: DeviceBuf,
    pub(crate) d_ms_runs: DeviceBuf,
    pub(crate) d_ms_xrec: Option<DeviceBuf>,
    pub(crate) ms_xrec: std::cell::Cell<CUdeviceptr>,
    pub(crate) ms_verify_runs: Vec<(usize, usize)>,
    /// Streams and start event for concurrent per-sequence drafts (`draft_for_seqs`).
    pub(crate) draft_streams: Vec<CUstream>,
    pub(crate) draft_ready: CUevent,
    /// Batched drafter unembed (#107 stage 3e): per-draft-stream "front done" events, the
    /// "base logits ready" event and the shared `[7 n, D]` inputs / `[7 n, VOCAB]` base logits.
    pub(crate) draft_front_done: Vec<CUevent>,
    pub(crate) draft_base_ready: CUevent,
    pub(crate) draft_batch_bufs: Option<(usize, DeviceBuf, DeviceBuf, DeviceBuf)>,
    /// Captured decode rounds per row count (captured on a row count's second use).
    pub(crate) ms_graphs: std::collections::HashMap<usize, CapturedGraphExec>,
    pub(crate) ms_round_hits: std::collections::HashMap<usize, u32>,
    pub(crate) ms_verify_graphs: std::collections::HashMap<usize, CapturedGraphExec>,
    pub(crate) ms_verify_hits: std::collections::HashMap<usize, u32>,
    /// `LEANSONIC_MS_GRAPH=0` launches every multi-sequence round directly (A/B).
    pub(crate) ms_graph: bool,
    pub resident_expert_layers: usize,
    pub spilled_expert_layers: usize,
    pub max_ctx: usize,
    pub(crate) use_moe_dp4a: bool,
    pub(crate) stage_host_up: bool,
    /// `LEANSONIC_MOE_DOWN_XW`: 0 = off, 1 = VRAM-resident layers (default), 2 = all layers.
    pub(crate) moe_down_xw: u8,
    /// Multi-sequence dense GEMMs use the token-tiled kernels (`LEANSONIC_MS_GEMM=0` keeps
    /// `ink2_q8_dp4a_gemm_b`).
    pub(crate) ms_gemm_tiles: bool,
    pub(crate) verify_moe: bool,
    pub(crate) solo_conv_fuse: bool,
    pub(crate) kv_conv_prep: bool,
    pub(crate) fuse_router: bool,
    pub(crate) c3072_r1: bool,
    pub(crate) tc_q8: bool,
    pub(crate) tc_attn: bool,
    pub(crate) tc_nvfp4: bool,
    pub(crate) tc_mxfp8: bool,
    pub(crate) tc_bf16: bool,
    pub(crate) par_conv: bool,
    pub(crate) pdl: bool,
    /// Launch every kernel with PDL, not only the single-sequence decode chain.
    pub(crate) pdl_all: bool,
    pub(crate) par_topk: bool,
    pub(crate) g1_attn: bool,
    pub(crate) short_unsplit_attn: bool,
    pub(crate) split_fused_attn: bool,
    pub single_sweep_verify_gqa: bool,
    pub(crate) par_argmax: bool,
    pub(crate) ctrl_r1: bool,
    pub(crate) sc_save_fuse: bool,
    pub(crate) down_conv_fuse: bool,
    pub(crate) attn_q8_16: bool,
    pub(crate) solo_wo_conv_q16: bool,
    pub(crate) flash_split96: bool,
    pub(crate) nvfp4_t160_min: usize,
    pub(crate) max_prefill_chunk: usize,
    // Persistent device scratch buffers
    pub(crate) d_sync_counters: DeviceBuf,
    pub(crate) d_token_in: DeviceBuf,
    pub(crate) d_prefill_tokens: DeviceBuf,
    pub(crate) d_token_out: DeviceBuf,
    pub(crate) d_pos: DeviceBuf,
    pub(crate) d_global_pos: DeviceBuf,
    pub(crate) h_pos_stage: PinnedHostBuf,
    pub(crate) pos_stage_idx: std::cell::Cell<usize>,
    pub(crate) hot_env: Ink2HotEnv,
    pub(crate) basin_kv: Option<std::cell::RefCell<BasinKvRuntime>>,
    pub(crate) bkv_fns: Option<bounded_kv::Ink2BoundedKvFns>,
    pub(crate) bounded_kv: Option<std::cell::RefCell<bounded_kv::Ink2BoundedKvRuntime>>,
    pub(crate) d_cur: DeviceBuf,
    pub(crate) d_prelude_x: DeviceBuf,
    pub(crate) d_blocks: DeviceBuf,
    pub(crate) d_prelude_block0: DeviceBuf,
    pub(crate) d_bank: DeviceBuf,
    pub(crate) d_msgs: DeviceBuf,
    pub(crate) d_inputs: DeviceBuf,
    pub(crate) d_ctrl_g: DeviceBuf,
    pub(crate) d_ctrl_inv_cur: DeviceBuf,
    pub(crate) d_ctrl_inv_msgs: DeviceBuf,
    /// `[8600]` floats: `[0..6552)` = `q,r,gate,sink`, `[6552..7576)` = `k_swa`, `[7576..8600)` = `v_swa`
    pub(crate) d_qrgs: DeviceBuf,
    pub(crate) d_k_raw: DeviceBuf,
    pub(crate) d_v_raw: DeviceBuf,
    pub(crate) d_k_conv: DeviceBuf,
    pub(crate) d_v_conv: DeviceBuf,
    pub(crate) d_attn_out: DeviceBuf,
    /// Split-KV GQA attention (`LEANSONIC_ATTN_SPLIT=G`, `0` = legacy 24-CTA kernel).
    pub(crate) attn_split_g: usize,
    /// Split count for decode / DSpark verify rows (`b_len <= MAX_SPEC_TOKENS`,
    /// `LEANSONIC_ATTN_SPLIT_DECODE`, defaults to `attn_split_g`). Decode and verify always share
    /// it, so `--spec 0` and `--spec K` stay token-identical; prefill chunks keep `attn_split_g`.
    pub(crate) attn_split_g_decode: usize,
    /// Decode / verify split count of the 4 full-attention (global) layers
    /// (`LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL`, default `max(attn_split_g_decode, 32)`): their
    /// single row scans the whole context, and 8 x 16 CTAs leave most SMs idle at 32K-128K.
    pub(crate) attn_split_g_decode_global: usize,
    pub(crate) d_dec_part_ml: DeviceBuf,
    pub(crate) d_dec_part_o: DeviceBuf,
    pub(crate) d_wo_out: DeviceBuf,
    pub(crate) d_mlp_h: DeviceBuf,
    pub(crate) d_router_logits: DeviceBuf,
    pub(crate) d_router_done: DeviceBuf,
    pub(crate) d_sel_ids: DeviceBuf,
    pub(crate) d_sel_wts: DeviceBuf,
    pub(crate) d_moe_act: DeviceBuf,
    pub(crate) d_moe_y: DeviceBuf,
    pub(crate) d_logits: DeviceBuf,
    // Quantized activation scratch buffers (`Q8_64` up to 3 vectors & `Q8_16` up to 8 vectors)
    pub(crate) d_act_q8_64: DeviceBuf,      // 3 * 3072 B
    pub(crate) d_act_sc_64: DeviceBuf,      // 3 * 48 * 4 B
    pub(crate) d_act_q8_16: DeviceBuf,      // max 8 * 1152 B
    pub(crate) d_act_sc_16: DeviceBuf,      // max 8 * 72 * 4 B
    pub(crate) d_moe_q8_16: DeviceBuf, // 8 * 1152 B (disjoint from `d_act_q8_16` for fused `up_half_q8`)
    pub(crate) d_moe_sc_16: DeviceBuf, // 8 * 72 * 4 B
    pub(crate) h_token_ring: PinnedHostBuf, // 65 * 4 B pinned token ring for zero-pageable GPU-chained decode
    // Multi-token batch scratch buffers (up to the selected prefill capacity) + Speculative verify buffers (`B <= 8`)
    pub(crate) prefill: PrefillBuffers,
    pub(crate) d_b_exp_counts: DeviceBuf,
    pub(crate) d_b_active_exps: DeviceBuf,
    pub(crate) d_spec_logits: DeviceBuf,
    pub(crate) d_spec_tokens_out: DeviceBuf,
    pub(crate) d_conv_seq: DeviceBuf,
    pub(crate) d_conv_hist_ptrs: DeviceBuf,
    pub drafter: Option<DsparkDrafterGpu>,
    /// DFlash 2 block drafter (#103), preferred over DSpark for solo speculative rounds.
    pub dflash2: Option<Dflash2DrafterGpu>,
    pub flist_rt: Option<FlistRuntime>,
    /// Per-sequence drafter choice when both drafters are loaded (multi-sequence engines).
    pub(crate) draft_sel: Vec<DraftSel>,
    /// Issue `#809`: Per-slot `<|content_thinking|>` (`200_008`) forbid flag for heterogeneous
    /// continuous-batch serving (`enable_thinking=false` or closed `ReasoningBudgetGuard`).
    /// `0%` overhead / `0-ULP` no-op when `false` or when greedy argmax != `TOK_CONTENT_THINKING`.
    pub(crate) seq_forbid_thinking: Vec<bool>,
    pub spec_k: usize,
    pub spec_drafted_total: usize,
    pub spec_accepted_total: usize,
    /// Verify rounds whose draft was a context copy (`LEANSONIC_SPEC_COPY`).
    pub spec_copy_rounds: usize,
    /// Issue `#1349`: Greedy pattern extrapolation (`#1297`) toggle & telemetry (`0 B` extra VRAM).
    pub(crate) pattern_extrap: bool,
    pub decimal_table_1675: Option<Arc<crate::pattern_extrap::DecimalTokenTable1675>>,
    pub spec_pattern_rounds: usize,
    pub spec_pattern_accepted: usize,
    pub spec_verify_steps: usize,
    pub(crate) host_pos: usize,
    pub(crate) decode_graph: Option<CapturedGraphExec>,
    pub(crate) decode_graph_short: Option<CapturedGraphExec>,
    pub(crate) prefill_graph: Option<CapturedGraphExec>,
    pub(crate) stage_events: StageEvents,
    pub(crate) d_w13_prefetch: Option<SpilledPrefetchBuf>,
    pub(crate) hot_expert_pool: Option<std::cell::RefCell<Ink2HotExpertPoolGpu>>,
    pub(crate) final_norm_hint: Vec<f32>,
    pub(crate) cert_head: Option<crate::certified_head::CertifiedHeadGpu>,
    pub(crate) logits_dirty: std::cell::Cell<bool>,
    pub enable_cuda_graph: bool,
    /// Optional Per-Expert Hessian-LDLQ-H calibration capture buffer (`None` during normal inference).
    pub moe_calib_capture: std::cell::RefCell<Option<crate::flist_quant::FlistCalibData>>,
    /// Optional Native MIT MemT Persistent Memory Sidecar (`#258`, `None` => `0-ULP` bypass).
    pub memt: Option<Inkling2MemTSidecarGpu>,
}

unsafe impl Send for Inkling2GpuEngine {}

#[inline]
pub(crate) fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub(crate) fn f32_to_bf16_rn(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

pub(crate) fn read_bf16_weight<'a>(
    st: &'a MappedSafeTensors,
    name: &str,
    shape: &[usize],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let count = shape.iter().product::<usize>();
    match (
        st.get(name),
        st.get(&format!("{name}.bf16planes_v1")),
        st.get(&format!("{name}.bf16fields_v1")),
    ) {
        (Some(t), None, None)
            if t.dtype == "BF16"
                && t.shape == shape
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    t.data.len() as u64,
                    (count * 2) as u64,
                ) =>
        {
            Ok(std::borrow::Cow::Borrowed(t.data))
        }
        (Some(t), None, None)
            if t.dtype == "F32"
                && t.shape == shape
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    t.data.len() as u64,
                    (count * 4) as u64,
                ) =>
        {
            let mut out = Vec::with_capacity(count * 2);
            let (chunks, _) = t.data.as_chunks::<4>();
            for &chunk in chunks {
                let bits = u32::from_le_bytes(chunk);
                let bf = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7fff + lsb);
                    (rounded >> 16) as u16
                };
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(std::borrow::Cow::Owned(out))
        }
        (None, Some(t), None)
            if t.dtype == "U8"
                && t.shape.len() == 1
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    t.shape[0] as u64,
                    t.data.len() as u64,
                ) =>
        {
            crate::quant_planes::bf16_planes::unpack(t.data, count)
                .map(std::borrow::Cow::Owned)
                .map_err(|e| format!("{name}: {e}"))
        }
        (None, None, Some(t))
            if t.dtype == "U8"
                && t.shape.len() == 1
                && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                    t.shape[0] as u64,
                    t.data.len() as u64,
                ) =>
        {
            crate::quant_planes::bf16_planes::unpack_fields(t.data, count)
                .map(std::borrow::Cow::Owned)
                .map_err(|e| format!("{name}: {e}"))
        }
        _ => Err(format!("missing, ambiguous or invalid BF16 weight {name}")),
    }
}

pub(crate) fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

/// By-value arguments of one `ink2_short_conv4_b` launch (`Conv4BArgs` in the kernel source).
#[repr(C)]
pub(crate) struct Conv4BArgs {
    pub(crate) cur_base: CUdeviceptr,
    pub(crate) w_conv4: CUdeviceptr,
    pub(crate) dyn_base: CUdeviceptr,
    pub(crate) hist3: CUdeviceptr,
    pub(crate) out_base: CUdeviceptr,
    pub(crate) res_base: CUdeviceptr,
    pub(crate) seq_out: CUdeviceptr,
    pub(crate) in_stride: i32,
    pub(crate) dyn_f4_stride: i32,
    pub(crate) out_stride: i32,
    pub(crate) res_stride: i32,
    pub(crate) channels: i32,
    pub(crate) b: i32,
    pub(crate) has_dyn: i32,
    pub(crate) do_res_add: i32,
}

/// `LEANSONIC_PDL_ALL=0` (or `LEANSONIC_PDL=0`) keeps PDL on the single-sequence decode chain only.
/// Otherwise every launch uses PDL when the cubin carries `ink2_pdl_all_marker`, i.e. every
/// kernel executes `griddepcontrol.wait` before touching global memory (#152 P0-B).
pub(crate) fn pdl_all_enabled(ctx: &CudaContextHandle, marker: Option<CUfunction>) -> bool {
    let on = |k: &str| std::env::var(k).map(|v| v != "0").unwrap_or(true);
    on("LEANSONIC_PDL")
        && on("LEANSONIC_PDL_ALL")
        && ctx.api.cuLaunchKernelEx.is_some()
        && marker.is_some()
}

pub(crate) use crate::cuda_ffi::{
    allocate_planar_q8, allocate_planar_q8_with_q16, upload_bf16_rows,
};
pub use crate::cuda_ffi::{pack_q8_16_bf16_rows, pack_q8_rows, repack_bf16_to_planar_q8_64};

#[derive(Clone, Copy)]
pub(crate) enum ExpertCoding {
    Byte,
    Nvfp4,
    Nvfp4Trim,
}

#[derive(Clone, Copy)]
pub(crate) enum ScaleFormat {
    Split,
    Direct,
    FourBanks,
}

#[derive(Clone, Copy)]
pub(crate) enum ExpertMatrix<'a> {
    Raw(&'a [u8]),
    MxScale {
        bytes: &'a [u8],
        scales: ExpertScaleSource<'a>,
        count: usize,
    },
    ScaleSplit {
        ternary: bool,
        format: ScaleFormat,
        bytes: &'a [u8],
        scale_frame: &'a [u8],
        count: usize,
        scale_width: usize,
    },
    Packed {
        bytes: &'a [u8],
        count: usize,
        coding: ExpertCoding,
    },
}

impl<'a> ExpertMatrix<'a> {
    pub(crate) fn read(
        st: &'a MappedSafeTensors,
        name: &str,
        dtype: &str,
        shape: &[usize],
    ) -> Result<Self, String> {
        let count = shape.iter().product();
        let mxscale = st.get(&format!("{name}.mxscale_codes_v1"));
        let plain = st.get(&format!("{name}.rans_v1"));
        let uses_mxscale = mxscale.is_some();
        if uses_mxscale && plain.is_some() {
            return Err(format!("ambiguous MXFP8 code frames for {name}"));
        }
        let direct = st.get(&format!("{name}.nvscale_direct_v1"));
        let four_banks = st.get(&format!("{name}.nvscale_four_v1"));
        if direct.is_some() && four_banks.is_some() {
            return Err(format!("ambiguous scale-conditioned expert matrix {name}"));
        }
        let format = if four_banks.is_some() {
            ScaleFormat::FourBanks
        } else if direct.is_some() {
            ScaleFormat::Direct
        } else {
            ScaleFormat::Split
        };
        match (
            st.get(name),
            plain.or(mxscale),
            st.get(&format!("{name}.nvctx_v1")),
            st.get(&format!("{name}.nvctx_trim_v1")),
            st.get(&format!("{name}.nvscale_split_v1")),
            direct.or(four_banks),
        ) {
            (Some(t), None, None, None, None, None)
                if t.dtype == dtype && t.shape == shape && t.data.len() == count =>
            {
                Ok(Self::Raw(t.data))
            }
            (None, Some(t), None, None, None, None) if uses_mxscale => {
                if dtype != "F8_E4M3"
                    || t.dtype != "U8"
                    || t.shape != [t.data.len()]
                    || shape.len() != 3
                    || shape[0] != N_EXP
                    || !shape[2].is_multiple_of(32)
                {
                    return Err(format!("invalid scale-conditioned MXFP8 matrix {name}"));
                }
                let scales = ExpertScaleSource::read(
                    st,
                    &format!("{name}_scale"),
                    "U8",
                    &[shape[0], shape[1], shape[2] / 32],
                )?;
                Ok(Self::MxScale {
                    bytes: t.data,
                    scales,
                    count,
                })
            }
            (None, Some(t), None, None, None, None)
                if t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                Ok(Self::Packed {
                    bytes: t.data,
                    count,
                    coding: ExpertCoding::Byte,
                })
            }
            (None, None, Some(t), None, None, None)
                if dtype == "U8"
                    && t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                Ok(Self::Packed {
                    bytes: t.data,
                    count,
                    coding: ExpertCoding::Nvfp4,
                })
            }
            (None, None, None, Some(t), None, None)
                if dtype == "U8"
                    && t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    ) =>
            {
                Ok(Self::Packed {
                    bytes: t.data,
                    count,
                    coding: ExpertCoding::Nvfp4Trim,
                })
            }
            (None, None, None, None, Some(t), None) | (None, None, None, None, None, Some(t))
                if dtype == "U8"
                    && t.dtype == "U8"
                    && t.shape.len() == 1
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        t.shape[0] as u64,
                        t.data.len() as u64,
                    )
                    && shape.len() == 3
                    && crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        shape[0] as u64,
                        N_EXP as u64,
                    )
                    && shape[2].is_multiple_of(8) =>
            {
                let scale = st
                    .get(&format!("{name}_scale.mean8_v1"))
                    .ok_or_else(|| format!("missing companion mean scale frame for {name}"))?;
                if scale.dtype != "U8"
                    || scale.shape.len() != 1
                    || !crate::generated_low_ir::ink2_shape_eq_1208_ir(
                        scale.shape[0] as u64,
                        scale.data.len() as u64,
                    )
                {
                    return Err(format!("invalid companion mean scale frame for {name}"));
                }
                Ok(Self::ScaleSplit {
                    ternary: false,
                    format,
                    bytes: t.data,
                    scale_frame: scale.data,
                    count,
                    scale_width: shape[2] / 8,
                })
            }
            _ => Err(format!(
                "missing, ambiguous or invalid {dtype} expert matrix {name}"
            )),
        }
    }
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Raw(bytes) => bytes.len(),
            Self::ScaleSplit {
                count,
                ternary: true,
                ..
            } => *count / 2,
            Self::Packed { count, .. }
            | Self::ScaleSplit { count, .. }
            | Self::MxScale { count, .. } => *count,
        }
    }
    // A standard byte-rANS frame lists exactly the symbols its decoder may emit.
    // Store the lookup table and the two indices per byte together, aligned to 16 bytes.
    pub(crate) fn device_codebook(self) -> Result<Vec<u8>, String> {
        let count = self.len();
        let (matrix, tables) = match self {
            Self::Packed {
                bytes,
                count,
                coding: ExpertCoding::Byte,
            } => (
                crate::mxfp8_rans::Matrix::parse(bytes, count)?,
                &bytes[..512],
            ),
            Self::MxScale {
                bytes,
                scales,
                count,
            } => Self::mxscale_matrix(bytes, scales, count)?,
            _ => return Err("device codebooks require rANS MXFP8 frames".into()),
        };
        let mut result = Vec::with_capacity(16 + count / 2);
        let mut index = [0u8; 256];
        for symbol in 0..crate::generated_spec::INK2_DF2_RANK_SSOT {
            if tables
                .as_chunks::<{ crate::generated_spec::INK2_MXFP8_TABLE_BYTES_SSOT }>()
                .0
                .iter()
                .any(|t| t[2 * symbol..2 * symbol + 2] != [0, 0])
            {
                if !crate::generated_low_ir::ink2_mxfp8_codebook_fits_1208_ir(
                    (result.len() + 1) as u64,
                ) {
                    return Err("MXFP8 frame exceeds the 16-symbol device codebook limit".into());
                }
                index[symbol] = result.len() as u8;
                result.push(symbol as u8);
            }
        }
        result.resize(16, 0);
        result.resize(16 + count / 2, 0);
        matrix.write_mxfp8_indices(&index, &mut result[16..])?;
        Ok(result)
    }

    pub(crate) fn mxscale_matrix(
        bytes: &'a [u8],
        scales: ExpertScaleSource<'a>,
        count: usize,
    ) -> Result<(crate::mxfp8_rans::Matrix<'a>, &'a [u8]), String> {
        let mut side = Vec::with_capacity(count / 32);
        scales.tiles(count / 32, |_, tile| {
            side.extend_from_slice(tile);
            Ok(())
        })?;
        crate::mxfp8_rans::Matrix::parse_mxscale(bytes, count, side)
    }

    pub(crate) fn place(
        self,
        ctx: &Arc<CudaContextHandle>,
        on_device: bool,
    ) -> Result<TierBuf, String> {
        let count = self.len();
        let matrix = match self {
            Self::MxScale {
                bytes,
                scales,
                count,
            } => Self::mxscale_matrix(bytes, scales, count)?.0,
            Self::Raw(bytes) => {
                if on_device {
                    if let Ok(buf) = DeviceBuf::from_host_bytes(ctx, bytes) {
                        return Ok(TierBuf::Vram(buf));
                    }
                }
                return Ok(TierBuf::HostPinned(PinnedHostBuf::from_bytes(ctx, bytes)?));
            }
            Self::ScaleSplit {
                ternary,
                format,
                bytes,
                scale_frame,
                count,
                scale_width,
            } => {
                let scales = crate::mxfp8_rans::unpack_mean8_scale_codes(
                    scale_frame,
                    count / 8,
                    scale_width,
                )?;
                use crate::mxfp8_rans::Matrix;
                let matrix = match format {
                    ScaleFormat::Split => {
                        let raw = crate::mxfp8_rans::unpack_scale_split(bytes, &scales)
                            .map_err(|e| e.to_string())?;
                        return ExpertMatrix::Raw(&raw).place(ctx, on_device);
                    }
                    ScaleFormat::Direct => Matrix::parse_scale_direct(bytes, count, scales)?,
                    ScaleFormat::FourBanks => Matrix::parse_four_scale_banks(bytes, count, scales)?,
                };
                if ternary {
                    let packed = matrix.pack_ternary_weights()?;
                    return ExpertMatrix::Raw(&packed).place(ctx, on_device);
                }
                matrix
            }
            Self::Packed {
                bytes,
                count,
                coding,
            } => {
                use crate::mxfp8_rans::Matrix;
                match coding {
                    ExpertCoding::Byte => Matrix::parse(bytes, count)?,
                    ExpertCoding::Nvfp4 => Matrix::parse_nvfp4(bytes, count)?,
                    ExpertCoding::Nvfp4Trim => Matrix::parse_nvfp4_trim(bytes, count)?,
                }
            }
        };
        if on_device {
            match DeviceBuf::alloc_zeroed(ctx, count) {
                Ok(buf) => {
                    let copy = |offset, bytes: &[u8]| buf.copy_from_host_at(offset, bytes);
                    if matches!(
                        self,
                        Self::Packed {
                            coding: ExpertCoding::Nvfp4 | ExpertCoding::Nvfp4Trim,
                            ..
                        }
                    ) {
                        matrix.stream_context_plane(copy)?;
                    } else {
                        matrix.for_each_chunk(copy)?;
                    }
                    return Ok(TierBuf::Vram(buf));
                }
                Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => {}
                Err(e) => return Err(e),
            }
        }
        let pinned = PinnedHostBuf::alloc_uninit(ctx, count)?;
        // The pinned allocation is private until decode_at initializes every byte.
        let dst = unsafe { std::slice::from_raw_parts_mut(pinned.host_ptr.cast(), count) };
        matrix.decode_at(0, dst)?;
        Ok(TierBuf::HostPinned(pinned))
    }
}

// Keep the thrice-visited layers resident first. Among single-visit layers the
// grouped MXFP8 kernels incur the largest penalty when reading weights over PCIe.
pub(crate) fn plan_expert_placement(
    expert_views: &[[ExpertMatrix<'_>; 2]],
    budget: usize,
) -> [[bool; 2]; N_LAYER] {
    extend_expert_placement(expert_views, budget, [[false; 2]; N_LAYER])
}

pub(crate) fn extend_expert_placement(
    expert_views: &[[ExpertMatrix<'_>; 2]],
    budget: usize,
    mut resident: [[bool; 2]; N_LAYER],
) -> [[bool; 2]; N_LAYER] {
    let mut ledger = crate::vram_admission::VramBudgetLedger::new(budget);
    let mut place = |layer: usize, matrix: usize| {
        let bytes = expert_views[layer][matrix].len();
        if !resident[layer][matrix] && ledger.try_reserve("ink2_expert_plane", bytes).is_ok() {
            resident[layer][matrix] = true;
        }
    };
    for layer in (crate::generated_spec::INK2_LOOP_PRELUDE_END_SSOT
        ..crate::generated_spec::INK2_LOOP_BODY_END_SSOT)
        .chain(
            crate::generated_spec::INK2_NVFP4_LAYERS_SSOT..crate::generated_spec::INK2_N_LAYER_SSOT,
        )
    {
        place(layer, 0);
        place(layer, 1);
    }
    // The smaller NVFP4 down matrices fit independently of their gate/up matrices.
    for matrix in [1, 0] {
        for layer in (0..crate::generated_spec::INK2_LOOP_PRELUDE_END_SSOT).chain(
            crate::generated_spec::INK2_LOOP_BODY_END_SSOT
                ..crate::generated_spec::INK2_NVFP4_LAYERS_SSOT,
        ) {
            place(layer, matrix);
        }
    }
    resident
}

pub(crate) fn known_prompt_limit(tokens: usize) -> usize {
    tokens
        .clamp(EXPERT_PAGE, MAX_BATCH_TOKENS)
        .next_power_of_two()
}

/// Resolves a 2-tier hardware pack directory (`16GB Target Pack` vs `32GB+ Target Pack`, `#235`)
/// from `model_dir` given GPU `total_vram_bytes` and `pack_mode` (`LEANSONIC_PACK`:
/// `"auto"` default, `"16g"`, `"32g"`, or `"exact"`).
///
/// - In `"auto"` mode, if `model_dir` is a bundle root without a direct shard file, selects
///   `<model_dir>/16g` when `total_vram_bytes < 24 GiB` and `<model_dir>/32g` otherwise, leaving
///   explicit single-pack directories untouched.
/// - In explicit `"16g"` or `"32g"` mode, checks `<model_dir>/<tier>` as well as sibling
///   `<name>_<tier>` / `<name>-<tier>` directories before falling back to `model_dir`.
pub fn resolve_pack_weights_dir_with_mode(
    model_dir: &Path,
    total_vram_bytes: usize,
    pack_mode: &str,
) -> Result<std::path::PathBuf, String> {
    const SHARD: &str = crate::generated_spec::SAFETENSORS_SINGLE_SHARD_FILE_1668_SSOT;
    if pack_mode == "exact" {
        return Ok(model_dir.to_path_buf());
    }
    let want_16g = match pack_mode {
        "16g" => true,
        "32g" => false,
        "auto" => crate::generated_low_ir::ink2_pack_is_16g_vram_1208_ir(total_vram_bytes as u64),
        other => {
            return Err(format!(
                "LEANSONIC_PACK must be auto, 16g, 32g or exact, got {other}"
            ))
        }
    };
    let tier = if want_16g { "16g" } else { "32g" };
    if pack_mode == "auto" {
        if !model_dir.join(SHARD).is_file() {
            let sub = model_dir.join(tier);
            if sub.join(SHARD).is_file() {
                return Ok(sub);
            }
        }
        return Ok(model_dir.to_path_buf());
    }
    let mut candidates = vec![model_dir.join(tier)];
    if let (Some(parent), Some(name)) = (
        model_dir.parent(),
        model_dir.file_name().and_then(|s| s.to_str()),
    ) {
        let base = name
            .strip_suffix("_16g")
            .or_else(|| name.strip_suffix("-16g"))
            .or_else(|| name.strip_suffix("_32g"))
            .or_else(|| name.strip_suffix("-32g"))
            .unwrap_or(name);
        candidates.push(parent.join(format!("{base}_{tier}")));
        candidates.push(parent.join(format!("{base}-{tier}")));
    }
    for cand in candidates {
        if cand.join(SHARD).is_file() {
            return Ok(cand);
        }
    }
    Ok(model_dir.to_path_buf())
}

pub(crate) fn mxfp8_rans_fits_u4_codebook(data: &[u8]) -> bool {
    crate::generated_low_ir::ink2_mxfp8_frames_fit_1208_ir(0, data.len() as u64)
        && crate::generated_low_ir::ink2_mxfp8_codebook_fits_1208_ir(
            data[..crate::generated_spec::INK2_MXFP8_TABLE_BYTES_SSOT]
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|&&freq| freq != [0, 0])
                .count() as u64,
        )
}

pub(crate) fn mxfp8_mxscale_fits_u4_codebook(data: &[u8]) -> bool {
    let Some((header, frames)) = data.split_first_chunk::<8>() else {
        return false;
    };
    let n = usize::from(header[0]);
    if !crate::generated_low_ir::ink2_mxfp8_frames_fit_1208_ir(n as u64, frames.len() as u64)
        || header[1..=n].windows(2).any(|p| p[0] >= p[1])
        || header[n + 1..].iter().any(|&b| b != 0)
    {
        return false;
    }
    let tables_bytes = (n + 1) * crate::generated_spec::INK2_MXFP8_TABLE_BYTES_SSOT;
    let mut used = [false; 256];
    for bank in frames[..tables_bytes]
        .as_chunks::<{ crate::generated_spec::INK2_MXFP8_TABLE_BYTES_SSOT }>()
        .0
    {
        for (sym, &freq) in bank.as_chunks::<2>().0.iter().enumerate() {
            if freq != [0, 0] {
                used[sym] = true;
            }
        }
    }
    crate::generated_low_ir::ink2_mxfp8_codebook_fits_1208_ir(
        used.into_iter().filter(|&u| u).count() as u64,
    )
}

pub(crate) mod batch_step;
pub(crate) mod batch_visit;
pub(crate) mod bounded_kv;
pub(crate) mod decode;
pub mod dspark_adapter;
pub(crate) mod load;
pub mod memt;
pub(crate) mod multiseq;
pub(crate) mod prefill;

/// Encodes the exclusive expert-slice upper bound for `ink2_moe_nvfp4_tc_*` kernels.
///
/// Negative `exp_end` signals the 1-term activation quantization layout produced by
/// `quant_nvfp4_2term_1p_b(cols = -K)` / `gather_nvfp4_sorted_b(src | 1)` when `b_len >= 512`.
/// Must be applied uniformly to resident, host-pingpong, and host-staged expert slices (#460).
#[inline]
pub(crate) fn encode_nvfp4_exp_end(exp_end: usize, nvfp4_1term: bool) -> i32 {
    if nvfp4_1term {
        -(exp_end as i32)
    } else {
        exp_end as i32
    }
}

/// Decides whether `CertHeadPolicy::Auto` should demote exact `unembed_q8` (`467 MiB`) to
/// host-pinned PCIe zero-copy on `<= 16 GiB` GPUs (#453).
///
/// Official NVFP4 models are VRAM-bound on 16 GB cards (`~15.4 GiB`), so saving `210 MiB`
/// avoids spilling an extra expert layer. FLIST 16GB models already fit `24/24` experts in
/// `~12.5 GiB` VRAM (`~3 GiB` free), so keeping `unembed_q8` in GDDR7 avoids `18–45 ms/tok`
/// PCIe fallback stalls at 72K–128K when logit margins narrow.
#[cfg(test)]
#[inline]
pub(crate) fn should_auto_demote_unembed_for_cert_head(
    total_vram_bytes: usize,
    is_flist_model: bool,
) -> bool {
    crate::generated_low_ir::ink2_should_auto_demote_unembed_1208_ir(
        total_vram_bytes as u64,
        is_flist_model,
    )
}
