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

use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUevent, CUfunction, CUlaunchAttribute,
    CUlaunchConfig, CUmodule, CUstream, CapturedGraphExec, CudaContextHandle, DeviceBuf,
    PinnedHostBuf, CU_EVENT_DISABLE_TIMING,
};
use crate::inkling2_dflash2::{
    find_dflash2, load_dflash2_kernels, Dflash2DrafterGpu, Dflash2KernelFns,
};
use crate::inkling2_flist::{FlistExpertMatrixGpu, FlistRuntime};
use crate::inkling2_memt::{memt_slot_for_engine_slot, Inkling2MemTSidecarGpu, MemTMode};
use crate::inkling2_mtp::{
    spec_copy_match, ContextCopyIndex, DsparkDrafterGpu, MtpKernelFns, SuffixDrafter,
};
use crate::safetensors::MappedSafeTensors;

const CUDA_KERNEL_SRC: &str = include_str!("../../../../kernels/inkling2_sm120.cu");

pub const D: usize = 2304;
pub const N_LAYER: usize = 24;
pub const N_SLOT: usize = 48;
pub const N_HEAD: usize = 24;
pub const N_KV: usize = 8;
pub const HD: usize = 128;
pub const N_REL: usize = 16;
pub const EXTENT: usize = 1024;
pub const N_EXP: usize = 128;
pub const TOP_K: usize = 8;
pub const FF: usize = 1152;
pub const RANK: usize = 64;
pub const VOCAB: usize = 200_058;
/// Largest engine (`LEANSONIC_SEQS`) that drafts with DFlash 2 (#317 Track 3): with BF16 K/V
/// rings (`43.2 MB/seq`), `>= 24 GiB` GPUs support up to `C = 64` concurrent sequences while
/// `16 GiB` SKUs auto-cap at `8` to preserve target MoE VRAM residency (`df2_auto_max_seqs`).
pub const DF2_MAX_SEQS: usize = 64;

/// VRAM-aware automatic DFlash 2 concurrency cap (#317 Track 3).
/// Returns `64` on `>= 24 GiB` SKUs, `8` on `< 24 GiB` SKUs, or `LEANSONIC_DF2_MAX_SEQS` if set.
pub fn df2_auto_max_seqs(total_vram_bytes: usize) -> usize {
    if let Ok(v) = std::env::var("LEANSONIC_DF2_MAX_SEQS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, DF2_MAX_SEQS);
        }
    }
    if total_vram_bytes >= (24usize << 30) {
        DF2_MAX_SEQS
    } else {
        8
    }
}

/// Online drafter choice for one sequence when DFlash 2 and DSpark are both loaded (#177):
/// EMAs of each drafter's accepted tokens and verified draft rows per round estimate its
/// tokens per millisecond of a multi-sequence round (rows are cheap there: the measured C=4
/// rounds fit about `6 ms` per sequence plus `0.5 ms` per row, so accepted tokens dominate).
/// The better drafter drafts, with 5% hysteresis, and the other one is retried every 8
/// rounds until it has 12 samples, then every `EXPLORE` rounds. The choice only steers speculation: verified tokens are unchanged.
#[derive(Clone, Copy, Default)]
struct DraftSel {
    acc: [f32; 2],
    rows: [f32; 2],
    n: [u32; 2],
    best: usize,
    since_other: u32,
    /// `(drafter, drafted)` of the round in flight (0 = DFlash 2, 1 = DSpark).
    pending: Option<(usize, usize)>,
}

impl DraftSel {
    const DRAFT_MS: [f32; 2] = [0.9, 1.0];
    const BASE_MS: f32 = 6.0;
    const ROW_MS: f32 = 0.5;
    const EXPLORE: u32 = 32;
    const EMA: f32 = 0.05;

    fn score(&self, d: usize) -> f32 {
        (1.0 + self.acc[d]) / (Self::BASE_MS + Self::DRAFT_MS[d] + Self::ROW_MS * self.rows[d])
    }

    fn pick(&mut self) -> usize {
        // DFlash 2 first; DSpark once DFlash 2 has three rounds, then the better one.
        if self.n[0] < 4 {
            return 0;
        }
        if self.n[1] < 4 {
            return 1;
        }
        let other = 1 - self.best;
        if self.score(other) > 1.05 * self.score(self.best) {
            self.best = other;
        }
        // Retry the other drafter every 8 rounds until it has 12 samples, then every
        // `EXPLORE` rounds.
        let every = if self.n[1 - self.best] < 12 {
            8
        } else {
            Self::EXPLORE
        };
        if self.since_other >= every {
            self.since_other = 0;
            return 1 - self.best;
        }
        self.since_other += 1;
        self.best
    }

    fn record(&mut self, d: usize, drafted: usize, accepted: usize) {
        let (a, r) = (accepted as f32, drafted as f32);
        // Running mean over the first `1 / EMA` rounds, then an EMA.
        self.n[d] += 1;
        let w = (1.0 / self.n[d] as f32).max(Self::EMA);
        self.acc[d] += w * (a - self.acc[d]);
        self.rows[d] += w * (r - self.rows[d]);
    }
}
pub const PADDED_VOCAB: usize = 201_024;
pub const GLOBAL_LAYERS: [usize; 4] = [5, 11, 17, 23];
/// #80: GPUs with at most this much VRAM (16 GB cards report ~15.5-15.9 GiB) default to INT8
/// global KV when `max_ctx > AUTO_INT8_KV_MIN_CTX` and `LEANSONIC_KV` is unset.
const AUTO_INT8_KV_MAX_VRAM: usize = 16_896 << 20; // 16.5 GiB
const AUTO_INT8_KV_MIN_CTX: usize = 8_192;
pub const MAX_BATCH_TOKENS: usize = 16384;
/// Rows of one multi-sequence decode round (#107) when `LEANSONIC_SEQS` > 1.
pub const MAX_MS_ROWS: usize = 64;
const NVFP4_LAYERS: usize = 20;
const EXPERT_PAGE: usize = 64;
pub const MAX_SPEC_TOKENS: usize = 16;
pub const TAP_SLOTS: [usize; 3] = [4, 28, 46];
const CONV_SEQ_STEPS: usize = MAX_SPEC_TOKENS + 3; // 19
const CONV_SEQ_SLOT_FLOATS: usize = (1024 + 1024 + D + D) * CONV_SEQ_STEPS; // 6656 * 19 = 126,464
/// Verify-round `short_conv4` inputs per slot: `(1024 + 1024 + D + D) * MAX_MS_ROWS` floats.
const CONV_XREC_SLOT_FLOATS: usize = (1024 + 1024 + D + D) * MAX_MS_ROWS;
const QRGS_ROWS: usize = N_HEAD * HD + N_REL * N_HEAD + N_HEAD * HD + N_HEAD; // 6552
const SWA_K_OFFSET: usize = QRGS_ROWS; // 6552
const SWA_V_OFFSET: usize = QRGS_ROWS + N_KV * HD; // 7576
const SWA_ALL_ROWS: usize = QRGS_ROWS + 2 * N_KV * HD; // 8600
const SHORT_UNSPLIT_CTX: usize = 2048;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchHeadMode {
    None,
    LastOnly,
    AllHeads,
}

enum TierBuf {
    Vram(DeviceBuf),
    HostPinned(PinnedHostBuf),
}

impl TierBuf {
    fn ptr(&self) -> CUdeviceptr {
        match self {
            Self::Vram(b) => b.ptr,
            Self::HostPinned(b) => b.dev_ptr,
        }
    }
}

pub struct PlanarQ8Gpu {
    pub codes: DeviceBuf,
    pub scales64: DeviceBuf,
    /// Optional block-16 `W_q8_16` (`codes16: [rows, cols] i8`, `scales16_bf16: [rows, cols / 16] u16`)
    /// for `32GB+ Precision-Max` attention (`LEANSONIC_ATTN_Q8_16`, `#35` / `#235`).
    pub q16: Option<(DeviceBuf, DeviceBuf)>,
    pub cols: i32,
}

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

enum NativeQ8Codes<'a> {
    Raw(&'a [u8]),
    Encoded(crate::inkling_mxfp8::Matrix<'a>),
}

impl<'a> NativeQ8Codes<'a> {
    fn lookup(
        st: &'a MappedSafeTensors,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Self>, String> {
        match (st.get(name), st.get(&format!("{name}.rans_v1"))) {
            (None, None) => Ok(None),
            (Some(t), None)
                if t.dtype == "I8" && t.shape == [rows, cols] && t.data.len() == rows * cols =>
            {
                Ok(Some(Self::Raw(t.data)))
            }
            (None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                crate::inkling_mxfp8::Matrix::parse(t.data, rows * cols)
                    .map(|m| Some(Self::Encoded(m)))
                    .map_err(|e| format!("{name}: {e}"))
            }
            _ => Err(format!("invalid or conflicting native codes for {name}")),
        }
    }

    fn upload(&self, dst: &DeviceBuf, offset: usize) -> Result<(), String> {
        match self {
            Self::Raw(bytes) => dst.copy_from_host_at(offset, bytes),
            Self::Encoded(matrix) => {
                matrix.for_each_chunk(|pos, bytes| dst.copy_from_host_at(offset + pos, bytes))
            }
        }
    }
}

fn native_q8_scales<'a>(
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
                && s.data.len() == rows * blocks * 4 =>
        {
            Ok(Some(std::borrow::Cow::Borrowed(s.data)))
        }
        (None, Some(s)) if s.dtype == "U8" && s.shape == [s.data.len()] => {
            let raw = crate::inkling_q8_scales::unpack(s.data, rows * blocks)
                .map_err(|error| format!("{name}: {error}"))?;
            Ok(Some(std::borrow::Cow::Owned(raw)))
        }
        _ => Err(format!("invalid or conflicting Q8 scale planes for {name}")),
    }
}

fn load_output_head(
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
                && w.data.len() == PADDED_VOCAB * D * 2 =>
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
fn load_attention_matrix(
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

struct CtrlGpu {
    down: DeviceBuf,
    gain: DeviceBuf,
    forget: DeviceBuf,
}

enum ExpertScales {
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

struct LayerGpu {
    global: bool,
    attn_query: Option<DeviceBuf>,
    mlp_query: DeviceBuf,
    norms_packed: DeviceBuf,
    /// On SWA layers: `[wq(3072); wr(384); gate(3072); sink(24); wk(1024); wv(1024)]` = `8,600` rows!
    wq_all_q8: PlanarQ8Gpu,
    wk_glob_q8: Option<PlanarQ8Gpu>,
    wv_glob_q8: Option<PlanarQ8Gpu>,
    wo_q8: PlanarQ8Gpu,
    q_clip: DeviceBuf,
    rel_clip: DeviceBuf,
    rel_proj: DeviceBuf,
    k_conv4: DeviceBuf,
    v_conv4: DeviceBuf,
    attn_conv4: DeviceBuf,
    mlp_conv4: DeviceBuf,
    mlp_norm: DeviceBuf,
    router_w: DeviceBuf,
    router_bias: DeviceBuf,
    ctrl3: Option<CtrlGpu>,
    ctrl_mlp: Option<CtrlGpu>,
    msg_query: Option<DeviceBuf>,
    expert_scales: ExpertScales,
}

struct SlotStateGpu {
    kv_cap: usize,
    is_global: bool,
    k_cache: DeviceBuf,
    v_cache: DeviceBuf,
    /// `[kv_cap, 8]` FP32 absmax scales when this slot stores INT8 KV (`LEANSONIC_KV=int8`).
    k_scale: Option<DeviceBuf>,
    v_scale: Option<DeviceBuf>,
    hist_k: CUdeviceptr,
    hist_v: CUdeviceptr,
    hist_attn: CUdeviceptr,
    hist_mlp: CUdeviceptr,
    /// Bytes between two sequences' K (or V) caches / scale planes / conv histories
    /// (`LEANSONIC_SEQS` > 1 stores one copy per sequence back to back).
    seq_kv_bytes: u64,
    seq_scale_bytes: u64,
    seq_hist_bytes: u64,
}

impl SlotStateGpu {
    /// `(k_scale, v_scale)` device pointers of sequence `seq`; `0` (kernel `nullptr`) selects
    /// FP16 KV.
    fn kv_scale_ptrs_at(&self, seq: usize) -> (CUdeviceptr, CUdeviceptr) {
        match (&self.k_scale, &self.v_scale) {
            (Some(k), Some(v)) => {
                let off = seq as u64 * self.seq_scale_bytes;
                (k.ptr + off, v.ptr + off)
            }
            _ => (0, 0),
        }
    }
    fn k_at(&self, seq: usize) -> CUdeviceptr {
        self.k_cache.ptr + seq as u64 * self.seq_kv_bytes
    }
    fn v_at(&self, seq: usize) -> CUdeviceptr {
        self.v_cache.ptr + seq as u64 * self.seq_kv_bytes
    }
    fn hist_k_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_k + seq as u64 * self.seq_hist_bytes
    }
    fn hist_v_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_v + seq as u64 * self.seq_hist_bytes
    }
    fn hist_attn_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_attn + seq as u64 * self.seq_hist_bytes
    }
    fn hist_mlp_at(&self, seq: usize) -> CUdeviceptr {
        self.hist_mlp + seq as u64 * self.seq_hist_bytes
    }
}

struct Q8GroupKernel {
    function: CUfunction,
    columns_per_block: usize,
    threads: u32,
}

#[derive(Clone, Copy)]
struct ExpertKernels {
    nvfp4_up_situ: Option<CUfunction>,
    nvfp4_down: CUfunction,
    nvfp4_dp4a_up_situ: Option<CUfunction>,
    nvfp4_dp4a_up_half: Option<CUfunction>,
    nvfp4_dp4a_up_half_q8: Option<CUfunction>,
    nvfp4_staged_up: Option<(CUfunction, CUfunction)>,
    nvfp4_dp4a_down: CUfunction,
    /// Expert-parallel decode MoE down (bit-identical to `nvfp4_dp4a_down`).
    nvfp4_dp4a_down_xw: Option<CUfunction>,
    nvfp4_dp4a_down_xw_conv: Option<CUfunction>,
    ternary_up: Option<CUfunction>,
    ternary_down: Option<CUfunction>,
    ternary_down_conv: Option<CUfunction>,
    ternary_tc_up: Option<CUfunction>,
    ternary_tc_up_t160: Option<CUfunction>,
    ternary_tc_down: Option<CUfunction>,
    ternary_tc_down_t160: Option<CUfunction>,
    mxfp8_up_situ: CUfunction,
    mxfp8_up_situ_u4: Option<CUfunction>,
    mxfp8_down: CUfunction,
    mxfp8_down_xw: Option<CUfunction>,
    mxfp8_down_xw_conv: Option<CUfunction>,
    nvfp4_dp4a_grouped_up_situ: CUfunction,
    nvfp4_dp4a_grouped_down: CUfunction,
    mxfp8_grouped_up_situ: CUfunction,
    mxfp8_grouped_down: CUfunction,
    nvfp4_dp4a_verify_up_half_q8: Option<CUfunction>,
    nvfp4_dp4a_verify_down: Option<CUfunction>,
    nvfp4_dp4a_verify_down_conv: Option<CUfunction>,
    ternary_verify_up: Option<CUfunction>,
    ternary_verify_down: Option<CUfunction>,
    ternary_verify_down_conv: Option<CUfunction>,
    mxfp8_verify_up_situ: Option<CUfunction>,
    mxfp8_verify_down: Option<CUfunction>,
    mxfp8_verify_down_conv: Option<CUfunction>,
    nvfp4_tc_up_situ: Option<CUfunction>,
    nvfp4_tc_up_stage: Option<CUfunction>,
    nvfp4_tc_down: Option<CUfunction>,
    nvfp4_tc_up_situ_t160: Option<CUfunction>,
    nvfp4_tc_down_t160: Option<CUfunction>,
    mxfp8_tc_up_situ: Option<CUfunction>,
    mxfp8_tc_down: Option<CUfunction>,
    mxfp8_tc_up_situ_t160: Option<CUfunction>,
    mxfp8_tc_down_t160: Option<CUfunction>,
}

struct ExpertScalePlane {
    buffer: DeviceBuf,
    kernels: ExpertKernels,
}

#[derive(Clone, Copy)]
enum ExpertScaleSource<'a> {
    Raw(&'a [u8]),
    RangeV1(&'a [u8]),
    RansV1(&'a [u8]),
    NeighborV1(&'a [u8], usize),
    MeanV1(&'a [u8], usize),
}

impl<'a> ExpertScaleSource<'a> {
    fn read(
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
                if t.dtype == dtype && t.shape == shape && t.data.len() == count =>
            {
                ExpertScaleSource::Raw(t.data)
            }
            (None, Some(t), None, None, None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                ExpertScaleSource::RangeV1(t.data)
            }
            (None, None, Some(t), None, None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                ExpertScaleSource::RansV1(t.data)
            }
            (None, None, None, Some(t), None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                ExpertScaleSource::NeighborV1(t.data, shape[2])
            }
            (None, None, None, None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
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

    fn tiles(
        self,
        count: usize,
        mut emit: impl FnMut(usize, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        match self {
            Self::Raw(bytes) => {
                const TILE: usize = 1 << 20;
                for (i, tile) in bytes.chunks(TILE).enumerate() {
                    emit(i * TILE, tile)?;
                }
                Ok(())
            }
            Self::RangeV1(frame) => crate::inkling_scales::unpack_scales(frame, count, emit),
            Self::MeanV1(frame, width) => {
                crate::inkling_mxfp8::Matrix::parse_mean_scales(frame, count, width)?
                    .for_each_chunk(emit)
            }
            Self::NeighborV1(frame, width) => {
                crate::inkling_mxfp8::Matrix::parse_scales(frame, count, width)?
                    .for_each_chunk(emit)
            }
            Self::RansV1(frame) => {
                crate::inkling_mxfp8::Matrix::parse(frame, count)?.for_each_chunk(emit)
            }
        }
    }

    fn upload(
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
                        crate::inkling_scales::pack_gpu_tile::<6, 64>(bytes, &mut scratch)
                    } else {
                        crate::inkling_scales::pack_gpu_tile::<3, 112>(bytes, &mut scratch)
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
struct SingleGateKernels {
    decode: CUfunction,
    verify: CUfunction,
    grouped: CUfunction,
    wide: CUfunction,
}

struct KernelFns {
    single_gate: Option<SingleGateKernels>,
    pack_nvfp4_gate_stages: Option<CUfunction>,
    _module: CUmodule,
    experts: ExpertKernels,
    packed_experts: Option<ExpertKernels>,
    embed_rmsnorm: CUfunction,
    rmsnorm_d: CUfunction,
    rmsnorm_quant_q8_64: CUfunction,
    depth_mix: CUfunction,
    ctrl_down: CUfunction,
    ctrl_apply: CUfunction,
    bf16_gemv: CUfunction,
    quant_q8_64: CUfunction,
    quant_q8_16: Q8GroupKernel,
    q8_dp4a_gemv: CUfunction,
    q8_dp4a_gemv_c3072: Option<CUfunction>,
    q8_dp4a_gemv_c3072_r1: Option<CUfunction>,
    q8_dp4a_gemv_c2304: Option<CUfunction>,
    q8_dp4a_gemv_c2304_r1: Option<CUfunction>,
    short_conv4: CUfunction,
    prep_qkv_and_cache: CUfunction,
    gqa_rel_sink_attn: CUfunction,
    gqa_attn_split: Option<CUfunction>,
    gqa_attn_split_i8: Option<CUfunction>,
    gqa_attn_split_dec: Option<CUfunction>,
    gqa_attn_combine: Option<CUfunction>,
    router_topk8: CUfunction,
    router_gemv_topk8: Option<CUfunction>,
    copy_d: CUfunction,
    argmax_and_inc_pos: CUfunction,
    inc_pos: CUfunction,
    // Batched multi-token kernels (up to the selected prefill capacity)
    embed_rmsnorm_b: CUfunction,
    rmsnorm_d_b: CUfunction,
    rmsnorm_quant_q8_64_b: CUfunction,
    quant_q8_64_b: CUfunction,
    depth_mix_b: CUfunction,
    ctrl_down_b: CUfunction,
    ctrl_down_r4_b: Option<CUfunction>,
    ctrl_down_r8_b: Option<CUfunction>,
    ctrl_down_r8_t2_b: Option<CUfunction>,
    ctrl_apply_b: CUfunction,
    ctrl_apply_t8_b: Option<CUfunction>,
    q8_dp4a_gemm_b: CUfunction,
    short_conv4_b: CUfunction,
    short_conv4_pair_b: Option<CUfunction>,
    prep_qkv_and_cache_b: CUfunction,
    gqa_rel_sink_attn_b: CUfunction,
    bf16_gemm_router_b: CUfunction,
    bf16_router_regx_b: Option<CUfunction>,
    bf16_gemv_router_b: Option<CUfunction>,
    router_topk8_b: CUfunction,
    build_expert_groups_b: CUfunction,
    build_expert_groups_wide_b: Option<CUfunction>,
    build_expert_groups_par_b: Option<CUfunction>,
    moe_combine_top8_b: CUfunction,
    inc_pos_by: CUfunction,
    /// Multi-sequence (#107) row-independent variants.
    prep_qkv_and_cache_ms: Option<CUfunction>,
    gqa_attn_split_dec_ms: Option<CUfunction>,
    gqa_attn_split_i8_ms: Option<CUfunction>,
    gqa_attn_combine_q8_dyn_ms: Option<CUfunction>,
    short_conv4_ms: Option<CUfunction>,
    short_conv4_save_ms: Option<CUfunction>,
    short_conv4_vms: Option<CUfunction>,
    short_conv4_save_vms: Option<CUfunction>,
    conv_commit_ms: Option<CUfunction>,
    argmax_b: CUfunction,
    conv_rewind: CUfunction,
    q8_dp4a_gemm_ktiled: CUfunction,
    mtp_tapmix: CUfunction,
    mtp_copy_anchor: CUfunction,
    mtp_ctx_store: CUfunction,
    mtp_init_draft: CUfunction,
    mtp_qk_norm_rope: CUfunction,
    mtp_attn: CUfunction,
    mtp_attn_split: Option<CUfunction>,
    mtp_attn_merge: Option<CUfunction>,
    mtp_add_inplace: CUfunction,
    mtp_silu_mul: CUfunction,
    mtp_concat_frnn: CUfunction,
    mtp_add_bias_rows: CUfunction,
    mtp_markov_raw: CUfunction,
    mtp_markov_step_q8: CUfunction,
    mtp_fold_mv_q8: CUfunction,
    mtp_fold_fin: CUfunction,
    /// DFlash 2 drafter kernels (#103); `None` with an older cubin.
    // v0.6.0 0-ULP fused glue & coalesced controller kernels (`Issue #11`)
    depth_mix_rmsnorm_quant_q8_64_b: Option<CUfunction>,
    depth_mix_rmsnorm_d_quant_q8_16_b: Option<CUfunction>,
    rmsnorm_d_quant_q8_16_b: Option<CUfunction>,
    ctrl_apply_coalesced_b: Option<CUfunction>,
    gqa_rel_sink_attn_q8_b: Option<CUfunction>,
    gqa_rel_sink_attn_q8_b_i8: Option<CUfunction>,
    gqa_rel_sink_attn_q8_decode: Option<CUfunction>,
    gqa_rel_sink_attn_q8_decode_i8: Option<CUfunction>,
    gqa_attn_combine_q8: Option<CUfunction>,
    gqa_attn_combine_q8_dyn: Option<CUfunction>,
    short_conv4_save: Option<CUfunction>,
    short_conv4_save_b: Option<CUfunction>,
    short_conv4_tiled: Option<(CUfunction, CUfunction)>,
    loop_pass_setup_b: Option<CUfunction>,
    q8_dp4a_qkv3_gemv: Option<CUfunction>,
    q8_dp4a_qkv3_gemv_r1: Option<CUfunction>,
    short_conv4_kv2: Option<CUfunction>,
    // v0.7.0 SM120a Wide Tensor Core Prefill Suite (`Issue #10`)
    short_conv4_save_par_b: Option<CUfunction>,
    short_conv4_save_par_vec4_b: Option<CUfunction>,
    short_conv4_commit_hist_b: Option<CUfunction>,
    q8_tc_gemm_b: Option<CUfunction>,
    q8_tc_qkv3_gemm_b: Option<CUfunction>,
    nvfp4_tc_up_stage_1term_k128: Option<CUfunction>,
    nvfp4_tc_up_situ_1term_k128: Option<CUfunction>,
    nvfp4_tc_down_1term_k128: Option<CUfunction>,
    quant_nvfp4_2term_b: Option<CUfunction>,
    gather_nvfp4_sorted_b: Option<CUfunction>,
    expand_mxfp8_indices: Option<CUfunction>,
    expand_ternary_nibbles: Option<CUfunction>,
    quant_mxfp8_b: Option<CUfunction>,
    flash_attn_tc_q8_b: Option<CUfunction>,
    flash_attn_tc_q8_b_i8: Option<CUfunction>,
    f32_to_bf16_b: Option<CUfunction>,
    ctrl_norm_bf16_b: Option<CUfunction>,
    bf16_tc_gemm_b: Option<CUfunction>,
    ctrl_apply_tc_b: Option<CUfunction>,
    moe_combine_top8_vec4_b: Option<CUfunction>,
    moe_combine_conv4_b: Option<CUfunction>,
    moe_combine_top8_f16_b: Option<CUfunction>,
    depth_mix_multi_b: Option<CUfunction>,
    // v0.8.0 V13 Prefill Suite (`Issue #79`)
    quant_nvfp4_2term_1p_b: Option<CUfunction>,
    flash_attn_tc_split_b: Option<CUfunction>,
    flash_attn_tc_split_b_i8: Option<CUfunction>,
    flash_attn_tc_split80_b: Option<CUfunction>,
    flash_attn_split_combine_q8_b: Option<CUfunction>,
    depth_mix_multi_ctrl_norm_bf16_b: Option<CUfunction>,
    // v0.8.0 Solo & Spec Decode PDL + Hoisted Kernels (`Issue #11` / `#104` / `#106`)
    depth_mix_inv: Option<CUfunction>,
    /// Present when every kernel in the cubin waits on `griddepcontrol.wait` before its first
    /// global access, so every launch may use programmatic dependent launch (#152 P0-B).
    pdl_all_marker: Option<CUfunction>,
    ctrl_down_r4_fast: Option<CUfunction>,
    q8_dp4a_gemm_b8_fast: Option<CUfunction>,
    q8_gemm_c2304_r8_b8: Option<CUfunction>,
    q8_gemm_c3072_r8_b8: Option<CUfunction>,
    q8_qkv3_r8_b8: Option<CUfunction>,
    wo_conv4_save_c3072_r8_b8: Option<CUfunction>,
    bf16_gemv_router_b8: Option<CUfunction>,
    router_topk8_groups_par_b: Option<CUfunction>,
    q8_dp4a_gemm_b_ms4: Option<CUfunction>,
    q8_dp4a_gemm_b_ms8: Option<CUfunction>,
    kv_conv4_prep_cache: Option<CUfunction>,
    wo_conv4_save_c3072: Option<CUfunction>,
    build_expert_groups_active_b: Option<CUfunction>,
    router_topk8_groups_b: Option<CUfunction>,
    // v0.9.0 Solo Decode 220+ tok/s Breakthrough Kernels (`#152` / `#106`)
    router_topk8_par: Option<CUfunction>,
    router_topk8_par_b: Option<CUfunction>,
    gqa_attn_g1_q8_decode: Option<CUfunction>,
    gqa_attn_g1_q8_decode_i8: Option<CUfunction>,
    ctrl_down_r1_256_fast: Option<CUfunction>,
    sc_save_depth_mix_rmsnorm_d_quant_q8_16: Option<CUfunction>,
    sc_save_depth_mix_inv: Option<CUfunction>,
    gqa_attn_split_fused_q8_dec: Option<CUfunction>,
    gqa_attn_split_fused_q8_dec_i8: Option<CUfunction>,
    gqa_attn_split_fused_q8_verify: Option<CUfunction>,
    gqa_attn_split_fused_q8_verify_i8: Option<CUfunction>,
    gqa_attn_split_fused_q8_verify_tc16: Option<CUfunction>,
    argmax_par_and_inc_pos: Option<CUfunction>,
    apply_bitset_mask_f32: Option<CUfunction>,
    argmax_par_b: Option<CUfunction>,
    depth_mix_rmsnorm_f32_quant_q8_64_b: Option<CUfunction>,
    // v0.11.0 32GB+ Precision-Max `W_q8_16 x X_2term` Attention Kernels (`#35` / `#235`)
    rmsnorm_quant_q8_16_2t_b: Option<CUfunction>,
    quant_q8_16_2t_b: Option<CUfunction>,
    depth_mix_rmsnorm_quant_q8_16_2t_b: Option<CUfunction>,
    q8_16_2t_gemv_c2304_r1: Option<CUfunction>,
    q8_16_2t_gemv_c3072_r1: Option<CUfunction>,
    q8_16_2t_qkv3_gemv_r1: Option<CUfunction>,
    wo_conv4_save_q8_16_2t_c3072_r1: Option<CUfunction>,
    q8_16_2t_gemm_c2304_r8_b8: Option<CUfunction>,
    q8_16_2t_gemm_c3072_r8_b8: Option<CUfunction>,
    q8_16_2t_qkv3_r8_b8: Option<CUfunction>,
    wo_conv4_save_q8_16_2t_c3072_r8_b8: Option<CUfunction>,
    gqa_attn_g1_q8_16_2t_decode: Option<CUfunction>,
    gqa_attn_split_fused_q8_16_2t_dec: Option<CUfunction>,
    gqa_attn_split_fused_q8_16_2t_verify: Option<CUfunction>,
    gqa_attn_split_fused_q8_16_2t_verify_tc16: Option<CUfunction>,
}

impl KernelFns {
    fn has_attn_q8_16_2t(&self) -> bool {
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

struct StageEvents {
    ctx: Arc<CudaContextHandle>,
    h2d_ready: [CUevent; 2],
    comp_done: [CUevent; 2],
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

struct SpilledPrefetchBuf {
    ctx: Arc<CudaContextHandle>,
    buf: DeviceBuf,
    pf_exps: usize,
    ready_ev: CUevent,
    consumed_ev: CUevent,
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
struct ArenaSlice {
    ptr: CUdeviceptr,
    byte_len: usize,
}

#[inline]
const fn align128_bytes(n: usize) -> usize {
    (n + 127) & !127
}

#[derive(Clone, Debug)]
struct PrefillArenaPlan {
    total_bytes: usize,
    bytes_per_row: usize,
    off_taps: Option<(usize, usize)>,
    off_pb0: (usize, usize),
    off_px: (usize, usize),
    off_cur: (usize, usize),
    off_blocks: (usize, usize),
    off_bank: (usize, usize),
    off_msgs_small: (usize, usize),
    off_msgs_wide: (usize, usize),
    off_act_codes: (usize, usize),
    off_act_scales: (usize, usize),
    off_layer_ws: (usize, usize),
    off_ctrl_g: (usize, usize),
    off_part_ml: (usize, usize),
    off_part_o: (usize, usize),
    off_acts: (usize, usize),
    off_sel_wts: (usize, usize),
    off_sel_ids: (usize, usize),
    off_exp_toks: (usize, usize),
    off_exp_pairs: (usize, usize),
}

// One compute stream uses this memory in order: attention, MLP hidden +
// router logits, then expert down-projection output. Each phase's simultaneous
// inputs/outputs have disjoint ranges.
struct LayerWorkspace {
    pair_output: ArenaSlice,
    attn_x_in: CUdeviceptr,
    mlp_hidden: CUdeviceptr,
    router_logits: CUdeviceptr,
    qrgs: CUdeviceptr,
    k_raw: CUdeviceptr,
    v_raw: CUdeviceptr,
    k_conv: CUdeviceptr,
    v_conv: CUdeviceptr,
    attn_out: CUdeviceptr,
    wo_out: CUdeviceptr,
}

impl LayerWorkspace {
    fn new(pair_output: ArenaSlice, capacity: usize) -> Self {
        const ATTENTION_FLOATS: usize = SWA_ALL_ROWS + 2 * 1056 + 2 * N_KV * HD + N_HEAD * HD + D;
        const { assert!(ATTENTION_FLOATS <= TOP_K * D && D + N_EXP <= TOP_K * D) };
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
struct PrefillBuffers {
    _arena: DeviceBuf,
    capacity: usize,
    allocated_bytes: usize,
    bytes_per_row: usize,
    aliased_arena: bool,
    d_taps: Option<ArenaSlice>,
    d_attn_part_ml: ArenaSlice,
    d_attn_part_o: ArenaSlice,
    d_b_cur: ArenaSlice,
    d_b_prelude_x: ArenaSlice,
    d_b_blocks: ArenaSlice,
    d_b_prelude_block0: ArenaSlice,
    d_b_bank: ArenaSlice,
    d_b_msgs: ArenaSlice,
    d_b_msgs_wide: ArenaSlice,
    d_b_ctrl_g: ArenaSlice,
    d_b_sel_ids: ArenaSlice,
    d_b_sel_wts: ArenaSlice,
    d_b_exp_toks: ArenaSlice,
    d_b_exp_pairs: ArenaSlice,
    d_b_activations: ArenaSlice,
    layer_workspace: LayerWorkspace,
    d_b_act_codes: ArenaSlice,
    d_b_act_scales: ArenaSlice,
}

impl PrefillBuffers {
    fn plan_layout(
        capacity: usize,
        splits: usize,
        has_flash_tc: bool,
        has_drafter: bool,
        multi_seq: bool,
        aliased: bool,
    ) -> PrefillArenaPlan {
        let bd_bytes = align128_bytes(capacity * D * 4);
        let msg_small_rows = if multi_seq {
            48 * MAX_MS_ROWS.min(capacity).max(MAX_SPEC_TOKENS)
        } else {
            48 * MAX_SPEC_TOKENS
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
                .max(3 * MAX_SPEC_TOKENS * 2 * N_HEAD * HD),
        );
        let act_scales_bytes = align128_bytes(
            (capacity * (TOP_K * (FF / 16)).max(3 * N_HEAD * HD / 64) * 4)
                .max(3 * MAX_SPEC_TOKENS * 2 * (N_HEAD * HD / 16) * 4),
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

    fn new(
        ctx: &Arc<CudaContextHandle>,
        capacity: usize,
        splits: usize,
        has_flash_tc: bool,
        has_drafter: bool,
    ) -> Result<Self, String> {
        Self::new_with_red_shrink(ctx, capacity, splits, has_flash_tc, has_drafter, 0)
    }

    fn new_with_red_shrink(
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

struct BasinKvRuntime {
    cfg: crate::basin_kv::BasinKvConfig,
    n_global: usize,
    slot_to_basin: [Option<usize>; N_SLOT],
    /// Per-sequence, per-global-slot Host RAM stores: indexed as `seq * n_global + b_idx`.
    stores: Vec<crate::basin_kv::BasinKvHostSlot>,
    /// Effective GPU Global KV write position per sequence (`<= W + 2048`).
    global_eff_pos: Vec<usize>,
    stage_k: Vec<u16>,
    stage_v: Vec<u16>,
    q_stage: Vec<f32>,
    /// Per-sequence, per-global-slot trailing query averages: indexed as `seq * n_global + b_idx`.
    last_q_per_kv_head: Vec<Vec<Vec<f32>>>,
    sel_blocks: Vec<usize>,
}

impl BasinKvRuntime {
    fn new(cfg: crate::basin_kv::BasinKvConfig, slots: &[SlotStateGpu], n_seqs: usize) -> Self {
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

    fn reset_seq(&mut self, seq: usize) {
        if seq < self.global_eff_pos.len() {
            self.global_eff_pos[seq] = 0;
            let base = seq * self.n_global;
            for st in &mut self.stores[base..base + self.n_global] {
                st.reset();
            }
        }
    }
}

pub struct Inkling2GpuEngine {
    pub ctx: Arc<CudaContextHandle>,
    fns: KernelFns,
    embed: TierBuf,
    embed_norm: DeviceBuf,
    final_norm: DeviceBuf,
    unembed_q8: TieredUnembedQ8,
    output_query: DeviceBuf,
    d_all_msg_queries: DeviceBuf,
    layers: Vec<LayerGpu>,
    expert_weights: Vec<[TierBuf; 2]>,
    gate_stage_cache: [Option<DeviceBuf>; NVFP4_LAYERS],
    ternary_up_scratch: Option<DeviceBuf>,
    ternary_down_scratch: Option<DeviceBuf>,
    ternary_down_layers: [bool; NVFP4_LAYERS],
    device_codebook_scratch: Option<DeviceBuf>,
    direct_device_up: bool,
    direct_device_tc: bool,
    slots: Vec<SlotStateGpu>,
    conv_history: DeviceBuf,
    /// Number of independent sequences with their own state (`LEANSONIC_SEQS`, default 1).
    pub n_seqs: usize,
    /// Sequence the single-sequence paths (prefill, decode, verify) operate on.
    cur_seq: usize,
    /// Host positions of the sequences that are not current (`seq_pos[cur_seq]` is stale;
    /// `host_pos` holds the current one).
    seq_pos: Vec<usize>,
    /// `[MAX_SPEC_TOKENS] x {pos, seq}` rows of the multi-sequence round in flight, and the
    /// device pointer the batched visit reads them from while it runs (`0` = single sequence).
    d_ms_rows: DeviceBuf,
    d_ms_global_rows: DeviceBuf,
    d_ms_tokens: DeviceBuf,
    ms_rows: std::cell::Cell<CUdeviceptr>,
    /// Verify rounds (#107 stage 3): row index inside its sequence, kept-prefix runs, and the
    /// recorded `short_conv4` inputs (`[N_SLOT][6656 * MAX_MS_ROWS]`, allocated on first use).
    d_ms_j: DeviceBuf,
    d_ms_runs: DeviceBuf,
    d_ms_xrec: Option<DeviceBuf>,
    ms_xrec: std::cell::Cell<CUdeviceptr>,
    ms_verify_runs: Vec<(usize, usize)>,
    /// Streams and start event for concurrent per-sequence drafts (`draft_for_seqs`).
    draft_streams: Vec<CUstream>,
    draft_ready: CUevent,
    /// Batched drafter unembed (#107 stage 3e): per-draft-stream "front done" events, the
    /// "base logits ready" event and the shared `[7 n, D]` inputs / `[7 n, VOCAB]` base logits.
    draft_front_done: Vec<CUevent>,
    draft_base_ready: CUevent,
    draft_batch_bufs: Option<(usize, DeviceBuf, DeviceBuf, DeviceBuf)>,
    /// Captured decode rounds per row count (captured on a row count's second use).
    ms_graphs: std::collections::HashMap<usize, CapturedGraphExec>,
    ms_round_hits: std::collections::HashMap<usize, u32>,
    /// `LEANSONIC_MS_GRAPH=0` launches every multi-sequence round directly (A/B).
    ms_graph: bool,
    pub resident_expert_layers: usize,
    pub spilled_expert_layers: usize,
    pub max_ctx: usize,
    use_moe_dp4a: bool,
    stage_host_up: bool,
    /// `LEANSONIC_MOE_DOWN_XW`: 0 = off, 1 = VRAM-resident layers (default), 2 = all layers.
    moe_down_xw: u8,
    /// Multi-sequence dense GEMMs use the token-tiled kernels (`LEANSONIC_MS_GEMM=0` keeps
    /// `ink2_q8_dp4a_gemm_b`).
    ms_gemm_tiles: bool,
    verify_moe: bool,
    solo_conv_fuse: bool,
    kv_conv_prep: bool,
    fuse_router: bool,
    c3072_r1: bool,
    tc_q8: bool,
    tc_attn: bool,
    tc_nvfp4: bool,
    tc_mxfp8: bool,
    tc_bf16: bool,
    par_conv: bool,
    pdl: bool,
    /// Launch every kernel with PDL, not only the single-sequence decode chain.
    pdl_all: bool,
    par_topk: bool,
    g1_attn: bool,
    short_unsplit_attn: bool,
    split_fused_attn: bool,
    pub single_sweep_verify_gqa: bool,
    par_argmax: bool,
    ctrl_r1: bool,
    sc_save_fuse: bool,
    down_conv_fuse: bool,
    attn_q8_16: bool,
    solo_wo_conv_q16: bool,
    flash_split96: bool,
    nvfp4_t160_min: usize,
    max_prefill_chunk: usize,
    // Persistent device scratch buffers
    d_sync_counters: DeviceBuf,
    d_token_in: DeviceBuf,
    d_prefill_tokens: DeviceBuf,
    d_token_out: DeviceBuf,
    d_pos: DeviceBuf,
    d_global_pos: DeviceBuf,
    basin_kv: Option<std::cell::RefCell<BasinKvRuntime>>,
    d_cur: DeviceBuf,
    d_prelude_x: DeviceBuf,
    d_blocks: DeviceBuf,
    d_prelude_block0: DeviceBuf,
    d_bank: DeviceBuf,
    d_msgs: DeviceBuf,
    d_inputs: DeviceBuf,
    d_ctrl_g: DeviceBuf,
    d_ctrl_inv_cur: DeviceBuf,
    d_ctrl_inv_msgs: DeviceBuf,
    /// `[8600]` floats: `[0..6552)` = `q,r,gate,sink`, `[6552..7576)` = `k_swa`, `[7576..8600)` = `v_swa`
    d_qrgs: DeviceBuf,
    d_k_raw: DeviceBuf,
    d_v_raw: DeviceBuf,
    d_k_conv: DeviceBuf,
    d_v_conv: DeviceBuf,
    d_attn_out: DeviceBuf,
    /// Split-KV GQA attention (`LEANSONIC_ATTN_SPLIT=G`, `0` = legacy 24-CTA kernel).
    attn_split_g: usize,
    /// Split count for decode / DSpark verify rows (`b_len <= MAX_SPEC_TOKENS`,
    /// `LEANSONIC_ATTN_SPLIT_DECODE`, defaults to `attn_split_g`). Decode and verify always share
    /// it, so `--spec 0` and `--spec K` stay token-identical; prefill chunks keep `attn_split_g`.
    attn_split_g_decode: usize,
    /// Decode / verify split count of the 4 full-attention (global) layers
    /// (`LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL`, default `max(attn_split_g_decode, 32)`): their
    /// single row scans the whole context, and 8 x 16 CTAs leave most SMs idle at 32K-128K.
    attn_split_g_decode_global: usize,
    d_dec_part_ml: DeviceBuf,
    d_dec_part_o: DeviceBuf,
    d_wo_out: DeviceBuf,
    d_mlp_h: DeviceBuf,
    d_router_logits: DeviceBuf,
    d_router_done: DeviceBuf,
    d_sel_ids: DeviceBuf,
    d_sel_wts: DeviceBuf,
    d_moe_act: DeviceBuf,
    d_moe_y: DeviceBuf,
    d_logits: DeviceBuf,
    // Quantized activation scratch buffers (`Q8_64` up to 3 vectors & `Q8_16` up to 8 vectors)
    d_act_q8_64: DeviceBuf,      // 3 * 3072 B
    d_act_sc_64: DeviceBuf,      // 3 * 48 * 4 B
    d_act_q8_16: DeviceBuf,      // max 8 * 1152 B
    d_act_sc_16: DeviceBuf,      // max 8 * 72 * 4 B
    d_moe_q8_16: DeviceBuf,      // 8 * 1152 B (disjoint from `d_act_q8_16` for fused `up_half_q8`)
    d_moe_sc_16: DeviceBuf,      // 8 * 72 * 4 B
    h_token_ring: PinnedHostBuf, // 65 * 4 B pinned token ring for zero-pageable GPU-chained decode
    // Multi-token batch scratch buffers (up to the selected prefill capacity) + Speculative verify buffers (`B <= 8`)
    prefill: PrefillBuffers,
    d_b_exp_counts: DeviceBuf,
    d_b_active_exps: DeviceBuf,
    d_spec_logits: DeviceBuf,
    d_spec_tokens_out: DeviceBuf,
    d_conv_seq: DeviceBuf,
    d_conv_hist_ptrs: DeviceBuf,
    pub drafter: Option<DsparkDrafterGpu>,
    /// DFlash 2 block drafter (#103), preferred over DSpark for solo speculative rounds.
    pub dflash2: Option<Dflash2DrafterGpu>,
    pub flist_rt: Option<FlistRuntime>,
    /// Per-sequence drafter choice when both drafters are loaded (multi-sequence engines).
    draft_sel: Vec<DraftSel>,
    pub spec_k: usize,
    pub spec_drafted_total: usize,
    pub spec_accepted_total: usize,
    /// Verify rounds whose draft was a context copy (`LEANSONIC_SPEC_COPY`).
    pub spec_copy_rounds: usize,
    pub spec_verify_steps: usize,
    host_pos: usize,
    decode_graph: Option<CapturedGraphExec>,
    decode_graph_short: Option<CapturedGraphExec>,
    prefill_graph: Option<CapturedGraphExec>,
    stage_events: StageEvents,
    d_w13_prefetch: Option<SpilledPrefetchBuf>,
    final_norm_hint: Vec<f32>,
    cert_head: Option<crate::certified_head::CertifiedHeadGpu>,
    logits_dirty: std::cell::Cell<bool>,
    pub enable_cuda_graph: bool,
    /// Optional Per-Expert Hessian-LDLQ-H calibration capture buffer (`None` during normal inference).
    pub moe_calib_capture: std::cell::RefCell<Option<crate::flist_quant::FlistCalibData>>,
    /// Optional Native MIT MemT Persistent Memory Sidecar (`#258`, `None` => `0-ULP` bypass).
    pub memt: Option<Inkling2MemTSidecarGpu>,
}

unsafe impl Send for Inkling2GpuEngine {}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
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
            if t.dtype == "BF16" && t.shape == shape && t.data.len() == count * 2 =>
        {
            Ok(std::borrow::Cow::Borrowed(t.data))
        }
        (Some(t), None, None)
            if t.dtype == "F32" && t.shape == shape && t.data.len() == count * 4 =>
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
        (None, Some(t), None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
            crate::inkling_bf16_planes::unpack(t.data, count)
                .map(std::borrow::Cow::Owned)
                .map_err(|e| format!("{name}: {e}"))
        }
        (None, None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
            crate::inkling_bf16_planes::unpack_fields(t.data, count)
                .map(std::borrow::Cow::Owned)
                .map_err(|e| format!("{name}: {e}"))
        }
        _ => Err(format!("missing, ambiguous or invalid BF16 weight {name}")),
    }
}

fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

/// By-value arguments of one `ink2_short_conv4_b` launch (`Conv4BArgs` in the kernel source).
#[repr(C)]
struct Conv4BArgs {
    cur_base: CUdeviceptr,
    w_conv4: CUdeviceptr,
    dyn_base: CUdeviceptr,
    hist3: CUdeviceptr,
    out_base: CUdeviceptr,
    res_base: CUdeviceptr,
    seq_out: CUdeviceptr,
    in_stride: i32,
    dyn_f4_stride: i32,
    out_stride: i32,
    res_stride: i32,
    channels: i32,
    b: i32,
    has_dyn: i32,
    do_res_add: i32,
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

/// Programmatic dependent launch: the kernel may be scheduled while its stream predecessor drains.
pub(crate) fn launch_pdl_3d(
    ctx: &CudaContextHandle,
    stream: CUstream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: u32,
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<(), String> {
    let launch_ex = ctx
        .api
        .cuLaunchKernelEx
        .ok_or_else(|| "cuLaunchKernelEx unavailable".to_string())?;
    let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
    let cfg = CUlaunchConfig {
        gridDimX: grid.0,
        gridDimY: grid.1,
        gridDimZ: grid.2,
        blockDimX: block,
        blockDimY: 1,
        blockDimZ: 1,
        sharedMemBytes: shared_mem_bytes,
        _pad0: 0,
        hStream: stream,
        attrs: &mut attr,
        numAttrs: 1,
        _pad1: 0,
    };
    unsafe {
        check_cu(
            launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
            &format!("cuLaunchKernelEx(grid={grid:?}, block={block}, smem={shared_mem_bytes})"),
        )
    }
}

/// Multi-threaded load-time repack of row-major `BF16 [rows, cols]` (`cols % 64 == 0`)
/// into Planar `Q8_64` (`codes [rows, cols] i8` + `scales [rows, cols / 64] f32`).
pub fn repack_bf16_to_planar_q8_64(
    ctx: &Arc<CudaContextHandle>,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    assert_eq!(cols % 64, 0);
    assert_eq!(bf16_bytes.len(), rows * cols * 2);
    let result = allocate_planar_q8(ctx, rows, cols)?;
    upload_bf16_rows(&result, bf16_bytes, 0, rows, cols)?;
    Ok(result)
}

fn allocate_planar_q8(
    ctx: &Arc<CudaContextHandle>,
    rows: usize,
    cols: usize,
) -> Result<PlanarQ8Gpu, String> {
    allocate_planar_q8_with_q16(ctx, rows, cols, false)
}

fn allocate_planar_q8_with_q16(
    ctx: &Arc<CudaContextHandle>,
    rows: usize,
    cols: usize,
    with_q16: bool,
) -> Result<PlanarQ8Gpu, String> {
    Ok(PlanarQ8Gpu {
        codes: DeviceBuf::alloc_zeroed(ctx, rows * cols)?,
        scales64: DeviceBuf::alloc_zeroed(ctx, rows * (cols / 64) * 4)?,
        q16: if with_q16 {
            Some((
                DeviceBuf::alloc_zeroed(ctx, rows * cols)?,
                DeviceBuf::alloc_zeroed(ctx, rows * (cols / 16) * 2)?,
            ))
        } else {
            None
        },
        cols: cols as i32,
    })
}

fn upload_bf16_rows(
    result: &PlanarQ8Gpu,
    bf16_bytes: &[u8],
    row_offset: usize,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let scale_stride = (cols / 64) * 4;
    let q16_scale_stride = (cols / 16) * 2;
    let bytes_per_row = if result.q16.is_some() {
        cols + scale_stride + cols + q16_scale_stride
    } else {
        cols + scale_stride
    };
    // Keep the host staging area bounded while packing the vocabulary projection.
    const STAGING_BYTES: usize = 32 * 1024 * 1024;
    let tile_rows = (STAGING_BYTES / bytes_per_row).clamp(1, rows);
    let mut codes = vec![0u8; tile_rows * cols];
    let mut scales = vec![0u8; tile_rows * scale_stride];
    let mut codes16 = if result.q16.is_some() {
        vec![0u8; tile_rows * cols]
    } else {
        Vec::new()
    };
    let mut scales16 = if result.q16.is_some() {
        vec![0u8; tile_rows * q16_scale_stride]
    } else {
        Vec::new()
    };
    for first in (0..rows).step_by(tile_rows) {
        let count = tile_rows.min(rows - first);
        let src_slice = &bf16_bytes[first * cols * 2..(first + count) * cols * 2];
        let tile_codes = &mut codes[..count * cols];
        let tile_scales = &mut scales[..count * scale_stride];
        pack_q8_rows(src_slice, cols, tile_codes, tile_scales);
        result
            .codes
            .copy_from_host_at((row_offset + first) * cols, tile_codes)?;
        result
            .scales64
            .copy_from_host_at((row_offset + first) * scale_stride, tile_scales)?;
        if let Some((ref dst_c16, ref dst_s16)) = result.q16 {
            let tile_c16 = &mut codes16[..count * cols];
            let tile_s16 = &mut scales16[..count * q16_scale_stride];
            pack_q8_16_bf16_rows(src_slice, cols, tile_c16, tile_s16);
            dst_c16.copy_from_host_at((row_offset + first) * cols, tile_c16)?;
            dst_s16.copy_from_host_at((row_offset + first) * q16_scale_stride, tile_s16)?;
        }
    }
    Ok(())
}

/// Pack complete BF16 rows into signed block-16 `Q8_16` codes and little-endian BF16 scales.
/// Quantizes against the exact BF16-rounded scale `bf16_to_f32(sc_bf16)` to eliminate BF16 scale bias.
pub fn pack_q8_16_bf16_rows(
    bf16_bytes: &[u8],
    cols: usize,
    codes: &mut [u8],
    scales_bf16_bytes: &mut [u8],
) {
    assert!(cols > 0 && cols.is_multiple_of(16));
    assert!(codes.len().is_multiple_of(cols));
    assert_eq!(bf16_bytes.len(), codes.len() * 2);
    assert_eq!(scales_bf16_bytes.len(), (codes.len() / 16) * 2);
    let rows = codes.len() / cols;
    let cols16 = cols / 16;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let rows_per_thread = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let mut code_rest = codes;
        let mut scale_rest = scales_bf16_bytes;
        let mut row_start = 0usize;
        while row_start < rows {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols16 * 2);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols16 * 2..(r + 1) * cols16 * 2];
                    for b in 0..cols16 {
                        let sub = &w_row[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        let mut fvals = [0.0f32; 16];
                        for (i, &bytes) in sub.as_chunks::<2>().0.iter().enumerate() {
                            let fv = bf16_to_f32(u16::from_le_bytes(bytes));
                            fvals[i] = fv;
                            let av = fv.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let sc_bf16 = f32_to_bf16_rn(amax * (1.0 / 127.0));
                        let sc_actual = bf16_to_f32(sc_bf16);
                        let inv = if sc_actual > 0.0 {
                            1.0 / sc_actual
                        } else {
                            0.0
                        };
                        dst_s[b * 2..(b + 1) * 2].copy_from_slice(&sc_bf16.to_le_bytes());
                        for (i, &fv) in fvals.iter().enumerate() {
                            let q = (fv * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                            dst_c[b * 16 + i] = q as u8;
                        }
                    }
                }
            });
        }
    });
}

/// Pack complete BF16 rows into signed Q8 codes and little-endian FP32 scales.
pub fn pack_q8_rows(bf16_bytes: &[u8], cols: usize, codes: &mut [u8], scales_bytes: &mut [u8]) {
    assert!(cols > 0 && cols.is_multiple_of(64));
    assert!(codes.len().is_multiple_of(cols));
    assert_eq!(bf16_bytes.len(), codes.len() * 2);
    assert_eq!(scales_bytes.len(), codes.len() / 64 * 4);
    let rows = codes.len() / cols;
    let cols64 = cols / 64;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(8);
    let rows_per_thread = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let mut code_rest = codes;
        let mut scale_rest = scales_bytes;
        let mut row_start = 0usize;
        while row_start < rows {
            let chunk_rows = rows_per_thread.min(rows - row_start);
            let (c_chunk, c_tail) = code_rest.split_at_mut(chunk_rows * cols);
            let (s_chunk, s_tail) = scale_rest.split_at_mut(chunk_rows * cols64 * 4);
            let src_chunk = &bf16_bytes[row_start * cols * 2..(row_start + chunk_rows) * cols * 2];
            code_rest = c_tail;
            scale_rest = s_tail;
            row_start += chunk_rows;

            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &src_chunk[r * cols * 2..(r + 1) * cols * 2];
                    let dst_c = &mut c_chunk[r * cols..(r + 1) * cols];
                    let dst_s = &mut s_chunk[r * cols64 * 4..(r + 1) * cols64 * 4];
                    for b in 0..cols64 {
                        let sub = &w_row[b * 128..(b + 1) * 128];
                        let mut amax = 0.0f32;
                        let mut fvals = [0.0f32; 64];
                        for (i, &bytes) in sub.as_chunks::<2>().0.iter().enumerate() {
                            let fv = bf16_to_f32(u16::from_le_bytes(bytes));
                            fvals[i] = fv;
                            let av = fv.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let sc = amax * (1.0 / 127.0);
                        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        dst_s[b * 4..(b + 1) * 4].copy_from_slice(&sc.to_le_bytes());
                        for (i, &fv) in fvals.iter().enumerate() {
                            let q = (fv * inv).round().clamp(-127.0, 127.0) as i8;
                            dst_c[b * 64 + i] = q as u8;
                        }
                    }
                }
            });
        }
    });
}

#[derive(Clone, Copy)]
enum ExpertCoding {
    Byte,
    Nvfp4,
    Nvfp4Trim,
}

#[derive(Clone, Copy)]
enum ScaleFormat {
    Split,
    Direct,
    FourBanks,
}

#[derive(Clone, Copy)]
enum ExpertMatrix<'a> {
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
    fn read(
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
                if t.dtype == "U8" && t.shape == [t.data.len()] =>
            {
                Ok(Self::Packed {
                    bytes: t.data,
                    count,
                    coding: ExpertCoding::Byte,
                })
            }
            (None, None, Some(t), None, None, None)
                if dtype == "U8" && t.dtype == "U8" && t.shape == [t.data.len()] =>
            {
                Ok(Self::Packed {
                    bytes: t.data,
                    count,
                    coding: ExpertCoding::Nvfp4,
                })
            }
            (None, None, None, Some(t), None, None)
                if dtype == "U8" && t.dtype == "U8" && t.shape == [t.data.len()] =>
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
                    && t.shape == [t.data.len()]
                    && shape.len() == 3
                    && shape[0] == N_EXP
                    && shape[2].is_multiple_of(8) =>
            {
                let scale = st
                    .get(&format!("{name}_scale.mean8_v1"))
                    .ok_or_else(|| format!("missing companion mean scale frame for {name}"))?;
                if scale.dtype != "U8" || scale.shape != [scale.data.len()] {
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
    fn len(&self) -> usize {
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
    fn device_codebook(self) -> Result<Vec<u8>, String> {
        let count = self.len();
        let (matrix, tables) = match self {
            Self::Packed {
                bytes,
                count,
                coding: ExpertCoding::Byte,
            } => (
                crate::inkling_mxfp8::Matrix::parse(bytes, count)?,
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
        for symbol in 0..256 {
            if tables
                .as_chunks::<512>()
                .0
                .iter()
                .any(|t| t[2 * symbol..2 * symbol + 2] != [0, 0])
            {
                if result.len() == 16 {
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

    fn mxscale_matrix(
        bytes: &'a [u8],
        scales: ExpertScaleSource<'a>,
        count: usize,
    ) -> Result<(crate::inkling_mxfp8::Matrix<'a>, &'a [u8]), String> {
        let mut side = Vec::with_capacity(count / 32);
        scales.tiles(count / 32, |_, tile| {
            side.extend_from_slice(tile);
            Ok(())
        })?;
        crate::inkling_mxfp8::Matrix::parse_mxscale(bytes, count, side)
    }

    fn place(self, ctx: &Arc<CudaContextHandle>, on_device: bool) -> Result<TierBuf, String> {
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
                let scales = crate::inkling_mxfp8::unpack_mean8_scale_codes(
                    scale_frame,
                    count / 8,
                    scale_width,
                )?;
                use crate::inkling_mxfp8::Matrix;
                let matrix = match format {
                    ScaleFormat::Split => {
                        let raw = crate::inkling_mxfp8::unpack_scale_split(bytes, &scales)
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
                use crate::inkling_mxfp8::Matrix;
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
fn plan_expert_placement(
    expert_views: &[[ExpertMatrix<'_>; 2]],
    budget: usize,
) -> [[bool; 2]; N_LAYER] {
    extend_expert_placement(expert_views, budget, [[false; 2]; N_LAYER])
}

fn extend_expert_placement(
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
    for layer in (6..18).chain(NVFP4_LAYERS..N_LAYER) {
        place(layer, 0);
        place(layer, 1);
    }
    // The smaller NVFP4 down matrices fit independently of their gate/up matrices.
    for matrix in [1, 0] {
        for layer in (0..6).chain(18..NVFP4_LAYERS) {
            place(layer, matrix);
        }
    }
    resident
}

fn known_prompt_limit(tokens: usize) -> usize {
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
    const SHARD: &str = "model-00001-of-00001.safetensors";
    if pack_mode == "exact" {
        return Ok(model_dir.to_path_buf());
    }
    let want_16g = match pack_mode {
        "16g" => true,
        "32g" => false,
        "auto" => total_vram_bytes < (24usize << 30),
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

fn mxfp8_rans_fits_u4_codebook(data: &[u8]) -> bool {
    data.len() >= 512
        && data[..512]
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|&&freq| freq != [0, 0])
            .count()
            <= 16
}

fn mxfp8_mxscale_fits_u4_codebook(data: &[u8]) -> bool {
    let Some((header, frames)) = data.split_first_chunk::<8>() else {
        return false;
    };
    let n = usize::from(header[0]);
    if n >= 8
        || header[1..=n].windows(2).any(|p| p[0] >= p[1])
        || header[n + 1..].iter().any(|&b| b != 0)
    {
        return false;
    }
    let tables_bytes = (n + 1) * 512;
    if frames.len() < tables_bytes {
        return false;
    }
    let mut used = [false; 256];
    for bank in frames[..tables_bytes].as_chunks::<512>().0 {
        for (sym, &freq) in bank.as_chunks::<2>().0.iter().enumerate() {
            if freq != [0, 0] {
                used[sym] = true;
            }
        }
    }
    used.into_iter().filter(|&u| u).count() <= 16
}

mod batch_step;
mod batch_visit;
mod decode;
mod load;
mod multiseq;
mod prefill;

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
    total_vram_bytes <= AUTO_INT8_KV_MAX_VRAM && !is_flist_model
}

#[cfg(test)]
#[path = "tests_unit.rs"]
mod tests;
