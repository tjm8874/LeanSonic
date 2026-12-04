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

const CUDA_KERNEL_SRC: &str = include_str!("../../../kernels/inkling2_sm120.cu");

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

impl Inkling2GpuEngine {
    pub fn load_from_dir(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
    ) -> Result<Self, String> {
        let default_spec_k = std::env::var("LEANSONIC_SPEC_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        Self::load_from_dir_with_spec(model_dir, max_ctx, enable_cuda_graph, default_spec_k)
    }

    pub fn load_from_dir_with_spec(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
    ) -> Result<Self, String> {
        Self::load_model_path(
            model_dir.as_ref(),
            max_ctx,
            enable_cuda_graph,
            spec_k,
            MAX_BATCH_TOKENS,
        )
    }

    /// Size the prefill workspace for a prompt already tokenized by the caller.
    pub fn load_for_prompt(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
        prompt_tokens: usize,
    ) -> Result<Self, String> {
        Self::load_model_path(
            model_dir.as_ref(),
            max_ctx,
            enable_cuda_graph,
            spec_k,
            known_prompt_limit(prompt_tokens),
        )
    }

    // Share the loader across callers passing different path types.
    fn load_model_path(
        model_dir: &Path,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
        prompt_limit: usize,
    ) -> Result<Self, String> {
        let spec_k = spec_k.min(MAX_SPEC_TOKENS - 1);
        let user_reserve = match std::env::var("LEANSONIC_VRAM_RESERVE_MIB") {
            Ok(raw) => raw
                .parse::<usize>()
                .ok()
                .and_then(|mib| mib.checked_mul(1024 * 1024))
                .ok_or("LEANSONIC_VRAM_RESERVE_MIB must be a nonnegative whole number of MiB that fits in bytes")?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(e) => return Err(e.to_string()),
        };
        let t_load = Instant::now();
        let ctx = CudaContextHandle::init(0)?;
        ctx.bind_current()?;
        // `LEANSONIC_ATTN_SPLIT=G` (`1..=64`) enables Split-KV + GQA-grouped attention across
        // BOTH Solo Decode (`B=1`) and `DSpark` Verify / Prefill (`B>=1`) for `0-ULP` spec parity!
        let attn_split_explicit = std::env::var("LEANSONIC_ATTN_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let use_moe_dp4a = std::env::var("LEANSONIC_MOE_DP4A")
            .map(|v| v != "0")
            .unwrap_or(true);
        let use_tc_prefill = std::env::var("LEANSONIC_TC_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(true);
        let env_flag = |k: &str| std::env::var(k).map(|v| v != "0").unwrap_or(use_tc_prefill);
        let tc_q8 = env_flag("LEANSONIC_TC_Q8");
        let tc_attn = env_flag("LEANSONIC_TC_ATTN");
        let tc_nvfp4 = env_flag("LEANSONIC_TC_NVFP4");
        let tc_mxfp8 = env_flag("LEANSONIC_TC_MXFP8");
        let tc_bf16 = env_flag("LEANSONIC_TC_BF16");
        let par_conv = env_flag("LEANSONIC_PAR_CONV");

        let module_image = if let Ok(cubin_path) = std::env::var("LEANSONIC_CUBIN_PATH") {
            std::fs::read(&cubin_path).map_err(|e| format!("read {cubin_path}: {e}"))?
        } else {
            compile_cuda_to_ptx_nvrtc(
                &crate::certified_head::inline_cuda(CUDA_KERNEL_SRC),
                "compute_120",
            )?
        };

        let pack_gpu_scales = match std::env::var("LEANSONIC_GPU_SCALES").as_deref() {
            Ok("packed") | Err(std::env::VarError::NotPresent) => true,
            Ok("raw") => false,
            _ => return Err("LEANSONIC_GPU_SCALES must be raw or packed".into()),
        };

        let orig_model_dir = model_dir;
        let (_, total_vram_for_pack) = ctx.mem_info()?;
        let pack_mode = std::env::var("LEANSONIC_PACK").unwrap_or_else(|_| "auto".into());
        let resolved_model_dir =
            resolve_pack_weights_dir_with_mode(orig_model_dir, total_vram_for_pack, &pack_mode)?;
        if resolved_model_dir != orig_model_dir {
            eprintln!(
                "[LeanSonic Pack] Selected {} pack: {} (GPU VRAM: {:.2} GiB)",
                if total_vram_for_pack < (24usize << 30) || pack_mode == "16g" {
                    "16g"
                } else {
                    "32g"
                },
                resolved_model_dir.display(),
                total_vram_for_pack as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        let model_dir = resolved_model_dir.as_path();
        let st_path = model_dir.join("model-00001-of-00001.safetensors");
        let st = MappedSafeTensors::open(&st_path)
            .map_err(|e| format!("open {}: {e}", st_path.display()))?;

        let auto_mxfp8_u4 = (NVFP4_LAYERS..N_LAYER).all(|il| {
            ["w13_weight", "w2_weight"].into_iter().all(|w| {
                let pfx = format!("model.llm.layers.{il}.mlp.experts.{w}");
                match (
                    st.get(&format!("{pfx}.rans_v1")),
                    st.get(&format!("{pfx}.mxscale_codes_v1")),
                ) {
                    (Some(t), None) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                        mxfp8_rans_fits_u4_codebook(t.data)
                    }
                    (None, Some(t)) if t.dtype == "U8" && t.shape == [t.data.len()] => {
                        mxfp8_mxscale_fits_u4_codebook(t.data)
                    }
                    _ => false,
                }
            })
        });
        let (device_u4, u4_was_auto) = match std::env::var("LEANSONIC_MXFP8_DEVICE_U4").as_deref() {
            Ok("1") => (true, false),
            Ok("0") => (false, false),
            Ok("auto") | Err(std::env::VarError::NotPresent) => (auto_mxfp8_u4, auto_mxfp8_u4),
            _ => (false, false),
        };
        let direct_all = device_u4
            && match std::env::var("LEANSONIC_MXFP8_DIRECT_ALL").as_deref() {
                Ok("1") | Ok("auto") => true,
                Ok("0") => false,
                Err(std::env::VarError::NotPresent) => u4_was_auto,
                _ => false,
            };
        let direct_device_tc = direct_all
            || (device_u4 && std::env::var("LEANSONIC_MXFP8_LOOKUP_PREFILL").as_deref() == Ok("1"));
        let fns = Self::load_module_functions(
            &ctx,
            &module_image,
            pack_gpu_scales,
            direct_device_tc,
            direct_all,
        )?;
        let has_split_attn = fns.gqa_attn_split.is_some() && fns.gqa_attn_combine.is_some();
        let attn_split_g = match attn_split_explicit {
            Some(g) => {
                if g > 0 && !has_split_attn {
                    return Err(
                        "LEANSONIC_ATTN_SPLIT>0 requested, but loaded cubin lacks ink2_gqa_attn_split/combine"
                            .into(),
                    );
                }
                g.min(64)
            }
            None => {
                if has_split_attn {
                    16
                } else {
                    0
                }
            }
        };
        // Decode-style rows per pass: DSpark verify, or a multi-sequence round (#107).
        let multi_seq = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| n > 1);
        // Long contexts want more splits for the single decode row than prefill chunks do
        // (prefill already has `b_len` rows of parallelism). At short single-sequence contexts
        // (`max_ctx <= 4096`), unsplit `gqa_rel_sink_attn_q8_decode` (`G = 0`) eliminates all 48
        // `gqa_attn_combine_q8_dyn` launches and `part_o` round-trips while keeping `spec 0 == spec K`.
        let default_dec_split = if !multi_seq && max_ctx <= 4096 {
            0
        } else {
            attn_split_g
        };
        let attn_split_g_decode = if attn_split_g > 0 {
            std::env::var("LEANSONIC_ATTN_SPLIT_DECODE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_dec_split)
                .min(64)
        } else {
            0
        };
        // `G = 26` (`8 * 26 = 208` CTAs for Solo `B=1` at `3 CTAs/SM`; `16 * 26 = 416` CTAs for
        // Shared-KV Verify `B=8` at `2 CTAs/SM`) aligns wave counts across 36/70/84/110-SM
        // Blackwell SKUs without straggler tail waves at ultra-long contexts (`max_ctx > 49152`,
        // where global KV exceeds `2 * L2`), while keeping `G = 32` for `16K..48K` (`0-ULP`
        // `spec 0 == spec K` preserved in every regime).
        let default_global_dec_split = if max_ctx > 49152 {
            attn_split_g_decode.max(26)
        } else if max_ctx > 16384 {
            attn_split_g_decode.max(32)
        } else {
            attn_split_g_decode
        };
        let attn_split_g_decode_global = if attn_split_g > 0 {
            std::env::var("LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_global_dec_split)
                .min(64)
        } else {
            0
        };
        let dec_split_max = attn_split_g_decode.max(attn_split_g_decode_global).max(32);
        let dec_rows = if multi_seq {
            MAX_MS_ROWS.max(MAX_SPEC_TOKENS)
        } else {
            MAX_SPEC_TOKENS
        };

        let rank = st.get("model.llm.embed.weight.rank_v1");
        let is_rank = rank.is_some();
        let embed = match (
            st.get("model.llm.embed.weight"),
            st.get("model.llm.embed.weight.prefix_v1"),
            rank,
        ) {
            (Some(raw), None, None)
                if raw.dtype == "BF16"
                    && raw.shape == [PADDED_VOCAB, D]
                    && raw.data.len() == PADDED_VOCAB * D * 2 =>
            {
                PinnedHostBuf::from_bytes(&ctx, raw.data)?
            }
            (None, Some(packed), None) | (None, None, Some(packed))
                if packed.dtype == "U8" && packed.shape == [packed.data.len()] =>
            {
                let buf = PinnedHostBuf::alloc_uninit(&ctx, PADDED_VOCAB * D * 2)?;
                // This allocation is exclusively owned until all tiles decode.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        buf.host_ptr.cast::<std::mem::MaybeUninit<u8>>(),
                        buf.byte_len,
                    )
                };
                if is_rank {
                    crate::inkling_embedding::unpack_rank_embedding(packed.data, dst)?;
                } else {
                    crate::inkling_embedding::unpack_embedding(packed.data, dst)?;
                }
                buf
            }
            _ => return Err("invalid or ambiguous Inkling input embedding".into()),
        };
        let embed = TierBuf::HostPinned(embed);
        st.discard_resident_pages();
        let embed_norm = DeviceBuf::from_host_bytes(
            &ctx,
            st.require("model.llm.embed_norm.weight", "BF16", &[D]).data,
        )?;
        let final_norm_t = st.require("model.llm.norm.weight", "BF16", &[D]);
        let final_norm_hint: Vec<f32> = final_norm_t
            .as_u16_slice()
            .iter()
            .map(|&b| bf16_to_f32(b))
            .collect();
        let final_norm = DeviceBuf::from_host_bytes(&ctx, final_norm_t.data)?;
        let unembed_q8 = load_output_head(&ctx, &st)?;
        let output_query = DeviceBuf::from_host_bytes(
            &ctx,
            st.require("model.llm.attn_res.output_query", "F32", &[D])
                .data,
        )?;

        // Three prior FP32 samples per channel for each of the four convolutions.
        let kv_history_bytes = 3 * N_KV * HD * size_of::<f32>();
        let residual_history_bytes = 3 * D * size_of::<f32>();
        let slot_history_bytes = 2 * kv_history_bytes + 2 * residual_history_bytes;
        // `LEANSONIC_SEQS=C` keeps per-sequence state (KV, rings, conv histories) for C
        // independent sequences (#12 / #107 multi-sequence decode). Default 1 is unchanged.
        let n_seqs = std::env::var("LEANSONIC_SEQS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1);
        let seq_hist_bytes = N_SLOT * slot_history_bytes;
        let conv_history = DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_hist_bytes)?;
        // `LEANSONIC_KV=int8` stores Full-attention (global) KV as int8 + per-(row, head) FP32
        // absmax scales (#14). Default FP16 is unchanged bit-for-bit.
        // `LEANSONIC_KV=int8-all` also stores the sliding-window rings as INT8 (same kernels:
        // each slot picks the INT8 path from its own scale buffers).
        // #80: on 16 GB cards a long context's FP16 global KV (up to ~2 GiB at 128K) pushes
        // expert layers out of VRAM, so with `LEANSONIC_KV` unset and `max_ctx > 8,192` they
        // start with INT8 global KV. Standard contexts keep FP16 (bit-identical on all GPUs).
        let (free_vram_at_load, total_vram_at_load) = ctx.mem_info()?;
        let is_flist_model =
            FlistExpertMatrixGpu::exists_in(&st, "model.llm.layers.0.mlp.experts.w13_weight");
        let kv_env = std::env::var("LEANSONIC_KV").ok();
        let kv_auto = kv_env.is_none()
            && total_vram_at_load <= AUTO_INT8_KV_MAX_VRAM
            && max_ctx > AUTO_INT8_KV_MIN_CTX;
        let basin_cfg = crate::basin_kv::BasinKvConfig::from_env_ink2();
        let use_basin_kv = basin_cfg.enabled && max_ctx > basin_cfg.working_set;
        let global_kv_cap = if use_basin_kv {
            basin_cfg.working_set + 2048
        } else {
            max_ctx
        };
        // #107: C sequences keep C copies of every KV cache and ring. When their FP16 bytes
        // would not fit next to the resident model (~17.5 GiB with workspaces), store all
        // layers as INT8 instead (e.g. PRO 4500: C = 64 x ctx 4096 needs ~19.8 GiB in FP16).
        let ms_fp16_kv_bytes = n_seqs
            * (8 * global_kv_cap + (N_SLOT - 8) * max_ctx.min(EXTENT + EXPERT_PAGE))
            * N_KV
            * HD
            * 2
            * 2;
        let kv_auto_ms = kv_env.is_none()
            && n_seqs > 1
            && ms_fp16_kv_bytes + (17_920usize << 20) > free_vram_at_load;
        let kv_mode = if kv_auto_ms {
            "int8-all".to_string()
        } else if kv_auto {
            "int8".to_string()
        } else {
            kv_env.unwrap_or_default().to_ascii_lowercase()
        };
        let kv_int8 = kv_mode == "int8" || kv_mode == "int8-all";
        let kv_int8_swa = kv_mode == "int8-all";

        // Lean 4 Unified VRAM Admission (#464): pre-flight check against actual measured
        // `free_vram_at_load` (including OS/display reservations) to decide `unembed_q8` tier
        // and fail closed cleanly before any CUDA OOM on impossible `(n_seqs, max_ctx)` configs.
        let sample_layer_bytes = if is_flist_model {
            FlistExpertMatrixGpu::byte_len(&st, "model.llm.layers.0.mlp.experts.w13_weight")
                .unwrap_or(0)
                .saturating_add(
                    FlistExpertMatrixGpu::byte_len(&st, "model.llm.layers.0.mlp.experts.w2_weight")
                        .unwrap_or(0),
                )
        } else {
            560 * 1024 * 1024
        };
        let admission_kv_mode = if use_basin_kv {
            crate::vram_admission::KvMode::BasinKv
        } else if kv_int8 {
            crate::vram_admission::KvMode::DenseInt8
        } else {
            crate::vram_admission::KvMode::DenseFp16
        };
        let admission_fp = crate::vram_admission::ModelFootprint {
            fixed_weights_bytes: 2_600 * 1024 * 1024,
            expert_layers: N_LAYER,
            bytes_per_expert_layer: sample_layer_bytes,
            unembed_bytes: 467 * 1024 * 1024,
            cert_head_proxy_bytes: 257 * 1024 * 1024,
            kv_bytes_per_token_fp16: 8 * N_KV * HD * 4,
            kv_bytes_per_token_int8: 8 * N_KV * HD * 2,
            basin_kv_bytes_per_seq: 128 * 1024 * 1024,
            peak_scratch_bytes: 256 * 1024 * 1024,
            reserve_bytes: 128 * 1024 * 1024,
            is_flist: is_flist_model,
        };
        let vram_admission_plan = match crate::vram_admission::solve_vram_plan(
            free_vram_at_load,
            &admission_fp,
            max_ctx,
            n_seqs,
            admission_kv_mode,
        ) {
            crate::vram_admission::AdmissionResult::Admitted(plan) => plan,
            crate::vram_admission::AdmissionResult::Rejected {
                min_required_bytes,
                free_vram_bytes,
            } => {
                return Err(format!(
                    "VRAM admission rejected (#464): free={:.2} GiB < required_min={:.2} GiB (n_seqs={n_seqs}, max_ctx={max_ctx}, kv={kv_mode}); reduce --slots/--ctx or enable --sparse-kv",
                    free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    min_required_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                ));
            }
        };
        let mut slots = Vec::with_capacity(N_SLOT);
        for s_idx in 0..N_SLOT {
            let hist_k = conv_history.ptr + (s_idx * slot_history_bytes) as u64;
            let hist_v = hist_k + kv_history_bytes as u64;
            let hist_attn = hist_v + kv_history_bytes as u64;
            let hist_mlp = hist_attn + residual_history_bytes as u64;
            let il = if s_idx < N_LAYER {
                s_idx
            } else {
                6 + ((s_idx - N_LAYER) % 12)
            };
            let is_global = GLOBAL_LAYERS.contains(&il);
            // A short context ends before the ring wraps. For longer contexts the
            // extra batch protects earlier rows while a whole chunk writes its KV.
            // With opt-in BasinKV (`--sparse-kv`), Global slots stay bounded at O(1)
            // `W + 2048` tokens (fixed 128 MiB across all 8 Global slots for 72K-256K+).
            let kv_cap = if is_global {
                if use_basin_kv {
                    basin_cfg.working_set + 2048
                } else {
                    max_ctx
                }
            } else {
                max_ctx.min(EXTENT + EXPERT_PAGE)
            };
            // Opt-in INT8 KV (`1 + 4/128` B/value vs `2`): Full-attention layers, and with
            // `int8-all` the sliding-window rings too. BasinKV keeps its tiny O(1) GPU working
            // set in FP16 while offloading historical blocks to Host RAM in INT8 / WHT-INT4.
            let int8 = if is_global && use_basin_kv {
                false
            } else {
                kv_int8 && (is_global || kv_int8_swa)
            };
            let kv_bytes_per_value = if int8 { 1 } else { 2 };
            let seq_kv_bytes = kv_cap * N_KV * HD * kv_bytes_per_value;
            let seq_scale_bytes = kv_cap * N_KV * 4;
            slots.push(SlotStateGpu {
                kv_cap,
                is_global,
                k_cache: DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_kv_bytes)?,
                v_cache: DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_kv_bytes)?,
                k_scale: if int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_scale_bytes)?)
                } else {
                    None
                },
                v_scale: if int8 {
                    Some(DeviceBuf::alloc_zeroed(&ctx, n_seqs * seq_scale_bytes)?)
                } else {
                    None
                },
                hist_k,
                hist_v,
                hist_attn,
                hist_mlp,
                seq_kv_bytes: seq_kv_bytes as u64,
                seq_scale_bytes: seq_scale_bytes as u64,
                seq_hist_bytes: seq_hist_bytes as u64,
            });
        }

        // One `[N_SLOT, 4]` pointer table per sequence.
        let mut hist_ptr_bytes = Vec::with_capacity(n_seqs * N_SLOT * 4 * 8);
        for q in 0..n_seqs {
            for s in &slots {
                for p in [
                    s.hist_k_at(q),
                    s.hist_v_at(q),
                    s.hist_attn_at(q),
                    s.hist_mlp_at(q),
                ] {
                    hist_ptr_bytes.extend_from_slice(&p.to_le_bytes());
                }
            }
        }
        let d_conv_hist_ptrs = DeviceBuf::from_host_bytes(&ctx, &hist_ptr_bytes)?;
        let d_conv_seq = if spec_k > 0 {
            DeviceBuf::alloc_zeroed(&ctx, N_SLOT * CONV_SEQ_SLOT_FLOATS * 4)?
        } else {
            DeviceBuf::alloc_zeroed(&ctx, 4)?
        };

        // Load the optional drafter before budgeting memory for tiered expert weights.
        let mtp_path = if model_dir.join("mtp.safetensors").exists() {
            model_dir.join("mtp.safetensors")
        } else {
            orig_model_dir.join("mtp.safetensors")
        };
        // Drafter choice (#103 / #177 / #204): `LEANSONIC_DRAFTER=auto` (default) prefers DFlash 2
        // when its checkpoint is found for engines of up to `DF2_MAX_SEQS` sequences; multi-seq
        // engines (`2 <= LEANSONIC_SEQS <= DF2_MAX_SEQS`) load both DFlash 2 and DSpark and pick
        // per sequence online (`DraftSel`), while 16 GB spilled runs release optional neural
        // drafters below if they would evict target expert layers to PCIe. `dflash2` / `dspark`
        // force the respective neural drafter, and `suffix` forces zero-VRAM context-copy drafting.
        let drafter_choice = std::env::var("LEANSONIC_DRAFTER").unwrap_or_else(|_| "auto".into());
        if !matches!(
            drafter_choice.as_str(),
            "auto" | "dflash2" | "dspark" | "suffix"
        ) {
            return Err(format!(
                "LEANSONIC_DRAFTER must be auto, dflash2, dspark or suffix, got {drafter_choice}"
            ));
        }
        let df2_cap = df2_auto_max_seqs(total_vram_at_load);
        let df2_path = if spec_k > 0
            && !matches!(drafter_choice.as_str(), "dspark" | "suffix")
            && n_seqs <= df2_cap
        {
            find_dflash2(model_dir).or_else(|| find_dflash2(orig_model_dir))
        } else {
            None
        };
        if spec_k > 0 && df2_path.is_none() {
            if drafter_choice == "dflash2" {
                return Err(if n_seqs > df2_cap {
                    format!("LEANSONIC_DRAFTER=dflash2 drafts engines of at most {df2_cap} sequences on this VRAM tier (LEANSONIC_SEQS={n_seqs})")
                } else {
                    "LEANSONIC_DRAFTER=dflash2 but no DFlash 2 checkpoint was found (set LEANSONIC_DFLASH2_DIR=/path/to/Inkling-2-Mini-DFlash2)".to_string()
                });
            } else if std::env::var_os("LEANSONIC_DFLASH2_DIR").is_some()
                || std::env::var_os("LEANSONIC_DFLASH2").is_some()
            {
                eprintln!(
                    "[DFlash2] warning: LEANSONIC_DFLASH2_DIR / LEANSONIC_DFLASH2 was set, but no DFlash 2 safetensors checkpoint was found"
                );
            }
        }
        // Multi-sequence engines (`2..=8`) with both checkpoints load both drafters and pick one
        // per sequence online (`DraftSel`): DFlash 2 wins on chat turns, DSpark on long raw-code
        // continuations. High-concurrency engines (`n_seqs > 8`, `C = 16..64`) run pure
        // `BatchDFlash2` (#317 Track 3) to preserve VRAM and eliminate dual-drafter overhead.
        let drafter = if spec_k > 0
            && drafter_choice != "suffix"
            && mtp_path.exists()
            && (df2_path.is_none() || (n_seqs > 1 && n_seqs <= 8 && drafter_choice == "auto"))
        {
            let mtp_fns = MtpKernelFns {
                rmsnorm_d_b: fns.rmsnorm_d_b,
                rmsnorm_quant_q8_64_b: fns.rmsnorm_quant_q8_64_b,
                quant_q8_64_b: fns.quant_q8_64_b,
                q8_dp4a_gemm_b: fns.q8_dp4a_gemm_b,
                q8_dp4a_gemm_b8_fast: fns.q8_dp4a_gemm_b8_fast,
                q8_dp4a_gemv: fns.q8_dp4a_gemv,
                q8_dp4a_gemm_ktiled: fns.q8_dp4a_gemm_ktiled,
                tapmix: fns.mtp_tapmix,
                copy_anchor: fns.mtp_copy_anchor,
                ctx_store: fns.mtp_ctx_store,
                init_draft: fns.mtp_init_draft,
                qk_norm_rope: fns.mtp_qk_norm_rope,
                attn: fns.mtp_attn,
                attn_split: fns.mtp_attn_split.zip(fns.mtp_attn_merge),
                add_inplace: fns.mtp_add_inplace,
                silu_mul: fns.mtp_silu_mul,
                concat_frnn: fns.mtp_concat_frnn,
                add_bias_rows: fns.mtp_add_bias_rows,
                markov_raw: fns.mtp_markov_raw,
                markov_step_q8: fns.mtp_markov_step_q8,
                fold_mv_q8: fns.mtp_fold_mv_q8,
                fold_fin: fns.mtp_fold_fin,
                pdl_all: pdl_all_enabled(&ctx, fns.pdl_all_marker),
            };
            Some(DsparkDrafterGpu::load_from_file(
                &ctx,
                mtp_fns,
                &mtp_path,
                &unembed_q8,
                max_ctx,
            )?)
        } else {
            None
        };
        let dflash2 = match df2_path {
            Some(path) => {
                let m = load_dflash2_kernels(&ctx)?;
                Some(Dflash2DrafterGpu::load_from_file(
                    &ctx,
                    Dflash2KernelFns {
                        pdl_all: pdl_all_enabled(&ctx, fns.pdl_all_marker),
                        q8_gemm_ktiled: fns.q8_dp4a_gemm_ktiled,
                        q8_gemm_b8_fast: fns.q8_dp4a_gemm_b8_fast,
                        m,
                    },
                    &path,
                    &unembed_q8,
                    n_seqs,
                )?)
            }
            None => None,
        };
        let mut unembed_q8 = TieredUnembedQ8::Vram(unembed_q8);
        let ch_policy = crate::certified_head::CertHeadPolicy::from_env();
        let cert_max_m = (MAX_SPEC_TOKENS + 1).min(crate::certified_head::CERT_HEAD_MAX_M);
        let mut early_cert_head = None;
        if n_seqs == 1
            && drafter.is_none()
            && (ch_policy == crate::certified_head::CertHeadPolicy::Tiered
                || (ch_policy == crate::certified_head::CertHeadPolicy::Auto
                    && vram_admission_plan.unembed_tier
                        == crate::vram_admission::UnembedTier::HostPinned))
        {
            early_cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
                &ctx,
                fns._module,
                crate::certified_head::CertHeadMode::Ink2PlanarQ8,
                unembed_q8.codes_ptr(),
                unembed_q8.scales64_ptr(),
                0,
                Some(&final_norm_hint),
                VOCAB,
                D,
                cert_max_m,
                30.0,
                0,
                32 << 20,
            )?;
            if early_cert_head.is_some() {
                unembed_q8.demote_to_host_pinned(&ctx)?;
                if std::env::var("LEANSONIC_CERT_HEAD_DEBUG").as_deref() == Ok("1") {
                    eprintln!(
                        "[CertHead] Demoted exact unembed_q8_64 (467.0 MiB) to Zero-Copy DEVICEMAP (-210.0 MiB net GDDR7)"
                    );
                }
            }
        }

        let cross_q = st
            .require("model.llm.middle_cycle_cross_pass_queries", "F32", &[24, D])
            .as_f32_slice();
        let cross_kvq = st
            .require(
                "model.llm.middle_cycle_cross_pass_kv_queries",
                "F32",
                &[24, D],
            )
            .as_f32_slice();

        let mut all_mq_bytes = Vec::with_capacity(12 * 4 * D * 4);
        for j in 0..12 {
            let rows = [
                &cross_q[2 * j * D..(2 * j + 1) * D],
                &cross_kvq[2 * j * D..(2 * j + 1) * D],
                &cross_kvq[(2 * j + 1) * D..(2 * j + 2) * D],
                &cross_q[(2 * j + 1) * D..(2 * j + 2) * D],
            ];
            for r in rows {
                for &f in r {
                    all_mq_bytes.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        let d_all_msg_queries = DeviceBuf::from_host_bytes(&ctx, &all_mq_bytes)?;

        // `LEANSONIC_ATTN_Q8_16=auto|1|0` (`#35` / `#235`): on `>= 24 GiB` GPUs (`32GB+` Precision-Max),
        // stores an auxiliary `W_q8_16` (`BF16` scales, `+0.50 GiB`) plane alongside `Q8_64` for dense BF16
        // attention matrices and executes `W_q8_16 x X_2term` (`Q8_16_2T`) on `B <= 8` Decode + Verify,
        // leaving Wide Tensor Core Prefill (`b_len > 8`), `multi_seq`, `kv_int8`, and `< 24 GiB` `16GB` packs untouched.
        let want_attn_q8_16 = match std::env::var("LEANSONIC_ATTN_Q8_16").as_deref() {
            Ok("1") => fns.has_attn_q8_16_2t() && !multi_seq && !kv_int8,
            Ok("0") => false,
            Ok("auto") | Err(std::env::VarError::NotPresent) => {
                fns.has_attn_q8_16_2t()
                    && !multi_seq
                    && !kv_int8
                    && total_vram_at_load >= (24usize << 30)
            }
            Ok(other) => {
                return Err(format!(
                    "LEANSONIC_ATTN_Q8_16 must be auto, 1 or 0, got {other}"
                ))
            }
            Err(e) => return Err(e.to_string()),
        };
        // Default `0x00FC_8FC8` (`14/24` layers: all `6` Global layers `{3,7,11,15,19,23}` +
        // LoopLM Core Block 1 `{6..11}` + Output Block 3 `{18..23}`, `+426 MiB`) hits 100-chunk
        // `mean_kld = 0.002989 <= 0.0030` (`p99 = 0.02965`, `top1 = 97.682%`) while preserving
        // `216 tok/s` (`PRO 5000`) / `166.4 tok/s` (`PRO 4500`) Solo Decode; `0x00FF_FFFF` selects all 24 layers.
        let attn_q8_16_mask: u32 = match std::env::var("LEANSONIC_ATTN_Q8_16_MASK") {
            Err(std::env::VarError::NotPresent) => 0x00FC_8FC8,
            Ok(s) => {
                let trimmed = s.trim();
                let parsed = if let Some(hex) = trimmed
                    .strip_prefix("0x")
                    .or_else(|| trimmed.strip_prefix("0X"))
                {
                    u32::from_str_radix(hex, 16)
                } else {
                    trimmed.parse::<u32>()
                };
                parsed.map_err(|_| format!("invalid LEANSONIC_ATTN_Q8_16_MASK: {s}"))? & 0x00FF_FFFF
            }
            Err(e) => return Err(e.to_string()),
        };

        let mut layers = Vec::with_capacity(N_LAYER);
        let mut expert_views = Vec::with_capacity(N_LAYER);
        let (free_before_flist, _) = ctx.mem_info()?;
        let mut flist_vram_ledger = crate::vram_admission::VramBudgetLedger::new(
            free_before_flist.saturating_sub(crate::vram_admission::DEFAULT_VRAM_RESERVE_BYTES),
        );
        for il in 0..N_LAYER {
            let global = GLOBAL_LAYERS.contains(&il);
            let layer_q16 = want_attn_q8_16 && ((attn_q8_16_mask >> il) & 1 != 0);
            let pfx = format!("model.llm.layers.{il}.");
            let in_core = (6..18).contains(&il);

            let attn_query = if il > 0 {
                let qname = format!("model.llm.attn_res.attn_queries.{}", il - 1);
                let shape: &[usize] = if global { &[3, D] } else { &[D] };
                Some(DeviceBuf::from_host_bytes(
                    &ctx,
                    st.require(&qname, "F32", shape).data,
                )?)
            } else {
                None
            };
            let mlp_query = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("model.llm.attn_res.mlp_queries.{il}"), "F32", &[D])
                    .data,
            )?;

            let norms_packed = if global {
                let nq = st
                    .require(&format!("{pfx}q_input_norm.weight"), "BF16", &[D])
                    .data;
                let nk = st
                    .require(&format!("{pfx}k_input_norm.weight"), "BF16", &[D])
                    .data;
                let nv = st
                    .require(&format!("{pfx}v_input_norm.weight"), "BF16", &[D])
                    .data;
                DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[nq, nk, nv]))?
            } else {
                let raw = st
                    .require(&format!("{pfx}attn_norm.weight"), "BF16", &[D])
                    .data;
                DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[raw, raw, raw]))?
            };

            let q = ("wq_du.weight", N_HEAD * HD);
            let r = ("wr_du.weight", N_REL * N_HEAD);
            let gate = ("gate_attn.weight", N_HEAD * HD);
            let sink = ("attn_sink_proj.weight", N_HEAD);
            let k = ("wk_dv.weight", N_KV * HD);
            let v = ("wv_dv.weight", N_KV * HD);
            let projection = |parts: &[(&str, usize)]| {
                load_attention_matrix(&ctx, &st, &pfx, parts, D, layer_q16)
            };
            let (wq_all_q8, wk_glob_q8, wv_glob_q8) = if global {
                (
                    projection(&[q, r, gate, sink])?,
                    Some(projection(&[k, ("k_sconv.weight_proj", 4 * N_KV)])?),
                    Some(projection(&[v, ("v_sconv.weight_proj", 4 * N_KV)])?),
                )
            } else {
                (projection(&[q, r, gate, sink, k, v])?, None, None)
            };
            let wo_q8 = load_attention_matrix(
                &ctx,
                &st,
                &pfx,
                &[("wo_ud.weight", D)],
                N_HEAD * HD,
                layer_q16,
            )?;

            let q_clip = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}attn.q_l2_clip.scale"), "BF16", &[N_HEAD, HD])
                    .data,
            )?;
            let rel_clip = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(
                    &format!("{pfx}attn.rel_l2_clip.scale"),
                    "BF16",
                    &[N_HEAD, N_REL],
                )
                .data,
            )?;
            let rel_proj = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(
                    &format!("{pfx}attn.rel_logits_proj.proj"),
                    "BF16",
                    &[N_REL, EXTENT],
                )
                .data,
            )?;

            let conv_to_f32_bytes = |name: &str, ch: usize| -> Vec<u8> {
                let tv = st
                    .get(name)
                    .unwrap_or_else(|| panic!("missing required tensor `{name}`"));
                assert_eq!(tv.shape, [ch, 1, 4], "tensor `{name}` shape mismatch");
                if tv.dtype == "F32" {
                    tv.data.to_vec()
                } else {
                    assert_eq!(tv.dtype, "BF16", "tensor `{name}` dtype mismatch");
                    let u16s = tv.as_u16_slice();
                    let mut out = Vec::with_capacity(ch * 16);
                    for &u in u16s {
                        out.extend_from_slice(&bf16_to_f32(u).to_le_bytes());
                    }
                    out
                }
            };
            let static_conv_to_f32_bytes = |name: &str, ch: usize| -> Vec<u8> {
                let tv = st
                    .get(name)
                    .unwrap_or_else(|| panic!("missing required tensor `{name}`"));
                assert_eq!(tv.shape, [4, ch], "tensor `{name}` shape mismatch");
                let mut out = Vec::with_capacity(ch * 16);
                if tv.dtype == "F32" {
                    for c in 0..ch {
                        for &lag in &[3usize, 2, 1, 0] {
                            let off = (lag * ch + c) * 4;
                            out.extend_from_slice(&tv.data[off..off + 4]);
                        }
                    }
                } else {
                    assert_eq!(tv.dtype, "BF16", "tensor `{name}` dtype mismatch");
                    let u16s = tv.as_u16_slice();
                    for c in 0..ch {
                        for &lag in &[3usize, 2, 1, 0] {
                            out.extend_from_slice(&bf16_to_f32(u16s[lag * ch + c]).to_le_bytes());
                        }
                    }
                }
                out
            };

            let (k_conv4, v_conv4) = if global {
                (
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &static_conv_to_f32_bytes(
                            &format!("{pfx}attn.k_sconv.static_w"),
                            N_KV * HD,
                        ),
                    )?,
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &static_conv_to_f32_bytes(
                            &format!("{pfx}attn.v_sconv.static_w"),
                            N_KV * HD,
                        ),
                    )?,
                )
            } else {
                (
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &conv_to_f32_bytes(&format!("{pfx}attn.k_sconv.weight"), N_KV * HD),
                    )?,
                    DeviceBuf::from_host_bytes(
                        &ctx,
                        &conv_to_f32_bytes(&format!("{pfx}attn.v_sconv.weight"), N_KV * HD),
                    )?,
                )
            };
            let attn_conv4 = DeviceBuf::from_host_bytes(
                &ctx,
                &conv_to_f32_bytes(&format!("{pfx}attn_sconv.weight"), D),
            )?;
            let mlp_conv4 = DeviceBuf::from_host_bytes(
                &ctx,
                &conv_to_f32_bytes(&format!("{pfx}mlp_sconv.weight"), D),
            )?;

            let mlp_norm = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}mlp_norm.weight"), "BF16", &[D])
                    .data,
            )?;
            // Keep tiny router (`128 x 2304 = 576 KB`) in exact BF16 to prevent top-8 router tie flips!
            let router_w = DeviceBuf::from_host_bytes(
                &ctx,
                &read_bf16_weight(&st, &format!("{pfx}mlp.gate.weight"), &[N_EXP, D])?,
            )?;
            let router_bias = DeviceBuf::from_host_bytes(
                &ctx,
                st.require(&format!("{pfx}mlp.gate.bias"), "F32", &[N_EXP])
                    .data,
            )?;

            let ctrl_slices = |cname: &str| {
                let prefix = format!("{pfx}controllers.{cname}.");
                Ok::<_, String>([
                    read_bf16_weight(&st, &format!("{prefix}down_weight"), &[RANK, 2 * D])?,
                    read_bf16_weight(&st, &format!("{prefix}gain_weight"), &[D, RANK])?,
                    read_bf16_weight(&st, &format!("{prefix}forget_weight"), &[D, RANK])?,
                ])
            };

            let (ctrl3, ctrl_mlp) = if in_core {
                let [da, ga, fa] = ctrl_slices("attn")?;
                let [dk, gk, fk] = ctrl_slices("k")?;
                let [dv, gv, fv] = ctrl_slices("v")?;
                let [dm, gm, fm] = ctrl_slices("mlp")?;
                (
                    Some(CtrlGpu {
                        down: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&da, &dk, &dv]))?,
                        gain: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&ga, &gk, &gv]))?,
                        forget: DeviceBuf::from_host_bytes(&ctx, &concat_slices(&[&fa, &fk, &fv]))?,
                    }),
                    Some(CtrlGpu {
                        down: DeviceBuf::from_host_bytes(&ctx, &dm)?,
                        gain: DeviceBuf::from_host_bytes(&ctx, &gm)?,
                        forget: DeviceBuf::from_host_bytes(&ctx, &fm)?,
                    }),
                )
            } else {
                (None, None)
            };

            let msg_query = if in_core {
                let j = il - 6;
                let rows = [
                    &cross_q[2 * j * D..(2 * j + 1) * D],
                    &cross_kvq[2 * j * D..(2 * j + 1) * D],
                    &cross_kvq[(2 * j + 1) * D..(2 * j + 2) * D],
                    &cross_q[(2 * j + 1) * D..(2 * j + 2) * D],
                ];
                let mut bytes = Vec::with_capacity(4 * D * 4);
                for r in rows {
                    for &f in r {
                        bytes.extend_from_slice(&f.to_le_bytes());
                    }
                }
                Some(DeviceBuf::from_host_bytes(&ctx, &bytes)?)
            } else {
                None
            };

            let load_scale = |name: &str, dtype: &str, shape: &[usize]| {
                let count = shape.iter().product();
                let source = ExpertScaleSource::read(&st, name, dtype, shape)?;
                source
                    .upload(&ctx, count, il < NVFP4_LAYERS, &fns)
                    .map_err(|e| format!("{name}: {e}"))
            };
            let w13_key = format!("{pfx}mlp.experts.w13_weight");
            let w2_key = format!("{pfx}mlp.experts.w2_weight");
            let expert_scales = if FlistExpertMatrixGpu::exists_in(&st, &w13_key)
                && FlistExpertMatrixGpu::exists_in(&st, &w2_key)
            {
                expert_views.push([ExpertMatrix::Raw(&[]), ExpertMatrix::Raw(&[])]);
                let layer_bytes = FlistExpertMatrixGpu::byte_len(&st, &w13_key)?
                    .saturating_add(FlistExpertMatrixGpu::byte_len(&st, &w2_key)?);
                let host_pinned = flist_vram_ledger
                    .try_reserve("ink2_flist_layer", layer_bytes)
                    .is_err();
                ExpertScales::Flist {
                    w13: FlistExpertMatrixGpu::load_with_tier(
                        &ctx,
                        &st,
                        &w13_key,
                        N_EXP,
                        2 * FF,
                        D,
                        host_pinned,
                    )?,
                    w2: FlistExpertMatrixGpu::load_with_tier(
                        &ctx,
                        &st,
                        &w2_key,
                        N_EXP,
                        D,
                        FF,
                        host_pinned,
                    )?,
                }
            } else {
                let (dtype, codes_per_byte) = if il < NVFP4_LAYERS {
                    ("U8", 2)
                } else {
                    ("F8_E4M3", 1)
                };
                expert_views.push([
                    ExpertMatrix::read(&st, &w13_key, dtype, &[N_EXP, 2 * FF, D / codes_per_byte])?,
                    ExpertMatrix::read(&st, &w2_key, dtype, &[N_EXP, D, FF / codes_per_byte])?,
                ]);
                if il < NVFP4_LAYERS {
                    ExpertScales::Nvfp4 {
                        s13: load_scale(
                            &format!("{pfx}mlp.experts.w13_weight_scale"),
                            "F8_E4M3",
                            &[N_EXP, 2 * FF, D / 16],
                        )?,
                        a13: DeviceBuf::from_host_bytes(
                            &ctx,
                            st.require(
                                &format!("{pfx}mlp.experts.w13_weight_amax"),
                                "F32",
                                &[N_EXP],
                            )
                            .data,
                        )?,
                        s2: load_scale(
                            &format!("{pfx}mlp.experts.w2_weight_scale"),
                            "F8_E4M3",
                            &[N_EXP, D, FF / 16],
                        )?,
                        a2: DeviceBuf::from_host_bytes(
                            &ctx,
                            st.require(
                                &format!("{pfx}mlp.experts.w2_weight_amax"),
                                "F32",
                                &[N_EXP],
                            )
                            .data,
                        )?,
                    }
                } else {
                    ExpertScales::Mxfp8 {
                        s13: load_scale(
                            &format!("{pfx}mlp.experts.w13_weight_scale"),
                            "U8",
                            &[N_EXP, 2 * FF, D / 32],
                        )?,
                        s2: load_scale(
                            &format!("{pfx}mlp.experts.w2_weight_scale"),
                            "U8",
                            &[N_EXP, D, FF / 32],
                        )?,
                    }
                }
            };

            layers.push(LayerGpu {
                global,
                attn_query,
                mlp_query,
                norms_packed,
                wq_all_q8,
                wk_glob_q8,
                wv_glob_q8,
                wo_q8,
                q_clip,
                rel_clip,
                rel_proj,
                k_conv4,
                v_conv4,
                attn_conv4,
                mlp_conv4,
                mlp_norm,
                router_w,
                router_bias,
                ctrl3,
                ctrl_mlp,
                msg_query,
                expert_scales,
            });
        }

        let saved_scale_bytes = if pack_gpu_scales {
            let mut packed = 0;
            let mut saved = 0;
            for layer in &layers {
                let (up, down, group) = match &layer.expert_scales {
                    ExpertScales::Nvfp4 { s13, s2, .. } => (s13, s2, 16),
                    ExpertScales::Mxfp8 { s13, s2 } => (s13, s2, 32),
                    ExpertScales::Flist { .. } => continue,
                };
                for (plane, raw_bytes) in [
                    (up, 2 * N_EXP * D * FF / group),
                    (down, N_EXP * D * FF / group),
                ] {
                    if plane.buffer.byte_len < raw_bytes {
                        packed += 1;
                        saved += raw_bytes - plane.buffer.byte_len;
                    }
                }
            }
            eprintln!(
                "[LeanSonic GPU] Packed {packed} expert scale planes, saving {saved} device bytes"
            );
            saved
        } else {
            0
        };
        let make_ev = || -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(stage)",
                )?;
            }
            Ok(ev)
        };
        let stage_events = StageEvents {
            ctx: Arc::clone(&ctx),
            h2d_ready: [make_ev()?, make_ev()?],
            comp_done: [make_ev()?, make_ev()?],
        };
        let has_flash_tc = tc_attn
            && fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || fns.flash_attn_tc_q8_b_i8.is_some());
        let pdl = std::env::var("LEANSONIC_PDL")
            .map(|v| v != "0")
            .unwrap_or(true)
            && ctx.api.cuLaunchKernelEx.is_some()
            && fns.depth_mix_inv.is_some();
        let pdl_all = pdl && pdl_all_enabled(&ctx, fns.pdl_all_marker);
        let d_ms_rows = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 8)?;
        let d_ms_global_rows = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 8)?;
        let d_ms_j = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 4)?;
        let d_ms_runs = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 16)?;
        let d_ms_tokens = DeviceBuf::alloc_zeroed(&ctx, MAX_MS_ROWS * 4)?;
        // Older modules and grouped/verify paths can still read full-width nibbles.
        let mut ternary_scratch = |slot: usize, setting: &str, bytes: usize| -> Result<_, String> {
            let mode = std::env::var(setting).unwrap_or_else(|_| {
                if slot == 1 && total_vram_for_pack < (24usize << 30) {
                    "auto".into()
                } else {
                    String::new()
                }
            });
            let auto = slot == 1 && mode == "auto";
            if mode != "1" && !auto {
                return Ok(None);
            }
            let mut packed_planes = 0usize;
            for pair in &mut expert_views[..NVFP4_LAYERS] {
                match &mut pair[slot] {
                    ExpertMatrix::ScaleSplit {
                        format: format @ (ScaleFormat::Direct | ScaleFormat::FourBanks),
                        bytes: frame,
                        ternary,
                        ..
                    } => {
                        *ternary = !auto
                            || crate::inkling_mxfp8::ternary_scale_tables(
                                frame,
                                matches!(format, ScaleFormat::FourBanks),
                            )?;
                        packed_planes += usize::from(*ternary);
                    }
                    _ if auto => {}
                    _ => {
                        return Err(format!(
                            "{setting} requires direct or four-bank scale-coded NVFP4 weights"
                        ))
                    }
                }
            }
            if auto {
                eprintln!("[LeanSonic GPU] Selected {packed_planes}/{NVFP4_LAYERS} NVFP4 down planes for two-bit weights");
            }
            if packed_planes == 0 {
                return Ok(None);
            }
            if fns.expand_ternary_nibbles.is_none() {
                return Err("missing ternary expansion kernel in the selected CUDA module".into());
            }
            Ok(Some(DeviceBuf::alloc_zeroed(&ctx, bytes)?))
        };
        let ternary_up_scratch = ternary_scratch(0, "LEANSONIC_TERNARY_UP", N_EXP * D * FF)?;
        let ternary_down_scratch =
            ternary_scratch(1, "LEANSONIC_TERNARY_DOWN", N_EXP * D * FF / 2)?;
        let ternary_down_layers = std::array::from_fn(|i| {
            matches!(
                expert_views[i][1],
                ExpertMatrix::ScaleSplit { ternary: true, .. }
            )
        });
        let mut device_codebooks = Vec::new();
        let device_codebook_scratch = if device_u4 {
            if !direct_all && fns.expand_mxfp8_indices.is_none() {
                return Err("missing ink2_expand_mxfp8_indices in the selected CUDA module".into());
            }
            for &[up, down] in &expert_views[NVFP4_LAYERS..] {
                device_codebooks.push([up.device_codebook()?, down.device_codebook()?]);
            }
            let largest = expert_views[NVFP4_LAYERS..]
                .iter()
                .flatten()
                .map(ExpertMatrix::len)
                .max()
                .ok_or("missing MXFP8 layers")?;
            for (views, packed) in expert_views[NVFP4_LAYERS..]
                .iter_mut()
                .zip(&device_codebooks)
            {
                *views = [ExpertMatrix::Raw(&packed[0]), ExpertMatrix::Raw(&packed[1])];
            }
            if direct_all {
                None
            } else {
                Some(DeviceBuf::alloc_zeroed(&ctx, largest)?)
            }
        } else {
            None
        };

        // Multi-sequence verify rounds record every conv input row (`N_SLOT x 64` rows,
        // 82 MB). Allocate it before expert placement so the plan (and the spilled-layer
        // prefetch buffer, which takes all but 48 MiB of what is left) leaves room for it:
        // allocated lazily, the first C = 8 round on a 16 GB card failed in cuMemAlloc.
        let d_ms_xrec = if n_seqs > 1 {
            Some(DeviceBuf::alloc_zeroed(
                &ctx,
                N_SLOT * CONV_XREC_SLOT_FLOATS * 4,
            )?)
        } else {
            None
        };
        let attn_q8_16 = want_attn_q8_16
            && layers.iter().any(|l| l.wo_q8.q16.is_some())
            && layers.iter().all(|l| {
                let has = l.wo_q8.q16.is_some();
                (l.wq_all_q8.q16.is_some() == has)
                    && l.wk_glob_q8.as_ref().is_none_or(|w| w.q16.is_some() == has)
                    && l.wv_glob_q8.as_ref().is_none_or(|w| w.q16.is_some() == has)
            });
        let basin_kv = if use_basin_kv {
            Some(std::cell::RefCell::new(BasinKvRuntime::new(
                basin_cfg, &slots, n_seqs,
            )))
        } else {
            None
        };
        let mut eng = Self {
            d_token_in: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_prefill_tokens: DeviceBuf::alloc_zeroed(&ctx, max_ctx * 4)?,
            d_token_out: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_pos: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_global_pos: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            basin_kv,
            d_cur: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_prelude_x: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_blocks: DeviceBuf::alloc_zeroed(&ctx, 6 * D * 4)?,
            d_prelude_block0: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_bank: DeviceBuf::alloc_zeroed(&ctx, 2 * D * 4)?,
            d_msgs: DeviceBuf::alloc_zeroed(&ctx, 48 * D * 4)?,
            d_inputs: DeviceBuf::alloc_zeroed(&ctx, 3 * D * 4)?,
            d_ctrl_g: DeviceBuf::alloc_zeroed(&ctx, 3 * RANK * 4)?,
            d_ctrl_inv_cur: DeviceBuf::alloc_zeroed(&ctx, 3 * 4)?,
            d_ctrl_inv_msgs: DeviceBuf::alloc_zeroed(&ctx, 48 * 4)?,
            d_qrgs: DeviceBuf::alloc_zeroed(&ctx, SWA_ALL_ROWS * 4)?,
            d_k_raw: DeviceBuf::alloc_zeroed(&ctx, 1056 * 4)?,
            d_v_raw: DeviceBuf::alloc_zeroed(&ctx, 1056 * 4)?,
            d_k_conv: DeviceBuf::alloc_zeroed(&ctx, 1024 * 4)?,
            d_v_conv: DeviceBuf::alloc_zeroed(&ctx, 1024 * 4)?,
            d_attn_out: DeviceBuf::alloc_zeroed(&ctx, 3072 * 4)?,
            attn_split_g,
            attn_split_g_decode,
            attn_split_g_decode_global,
            d_dec_part_ml: DeviceBuf::alloc_zeroed(
                &ctx,
                (dec_rows * N_HEAD * dec_split_max * 2 * 4).max(4),
            )?,
            d_dec_part_o: DeviceBuf::alloc_zeroed(
                &ctx,
                (dec_rows * N_HEAD * dec_split_max * HD * 4).max(4),
            )?,
            d_wo_out: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_mlp_h: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_router_logits: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_sel_ids: DeviceBuf::alloc_zeroed(&ctx, TOP_K * 4)?,
            d_sel_wts: DeviceBuf::alloc_zeroed(&ctx, TOP_K * 4)?,
            d_moe_act: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF * 4)?,
            d_moe_y: DeviceBuf::alloc_zeroed(&ctx, D * 4)?,
            d_logits: DeviceBuf::alloc_zeroed(&ctx, VOCAB * 4)?,
            d_router_done: DeviceBuf::alloc_zeroed(&ctx, 4)?,
            d_sync_counters: DeviceBuf::alloc_zeroed(&ctx, 24576)?,
            d_act_q8_64: DeviceBuf::alloc_zeroed(&ctx, 3 * 2 * 3072)?,
            d_act_sc_64: DeviceBuf::alloc_zeroed(&ctx, 3 * 2 * (3072 / 16) * 4)?,
            d_act_q8_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF)?,
            d_act_sc_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * (FF / 16) * 4)?,
            d_moe_q8_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * FF)?,
            d_moe_sc_16: DeviceBuf::alloc_zeroed(&ctx, TOP_K * (FF / 16) * 4)?,
            h_token_ring: PinnedHostBuf::alloc_zeroed(&ctx, 65 * 4)?,
            prefill: PrefillBuffers::new(
                &ctx,
                EXPERT_PAGE,
                attn_split_g,
                has_flash_tc,
                drafter.is_some() || dflash2.is_some(),
            )?,
            d_b_exp_counts: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_b_active_exps: DeviceBuf::alloc_zeroed(&ctx, N_EXP * 4)?,
            d_spec_logits: DeviceBuf::alloc_zeroed(&ctx, dec_rows * VOCAB * 4)?,
            d_spec_tokens_out: DeviceBuf::alloc_zeroed(&ctx, dec_rows * 4)?,
            d_conv_seq,
            d_conv_hist_ptrs,
            drafter,
            dflash2,
            flist_rt: if layers
                .iter()
                .any(|l| matches!(l.expert_scales, ExpertScales::Flist { .. }))
            {
                Some(FlistRuntime::new(&ctx, 1024)?)
            } else {
                None
            },
            draft_sel: vec![DraftSel::default(); n_seqs],
            spec_k,
            spec_drafted_total: 0,
            spec_accepted_total: 0,
            spec_copy_rounds: 0,
            spec_verify_steps: 0,
            ctx,
            fns,
            conv_history,
            n_seqs,
            cur_seq: 0,
            seq_pos: vec![0; n_seqs],
            d_ms_rows,
            d_ms_global_rows,
            d_ms_tokens,
            ms_rows: std::cell::Cell::new(0),
            d_ms_j,
            d_ms_runs,
            d_ms_xrec,
            ms_xrec: std::cell::Cell::new(0),
            ms_verify_runs: Vec::new(),
            draft_streams: Vec::new(),
            draft_ready: core::ptr::null_mut(),
            draft_front_done: Vec::new(),
            draft_base_ready: core::ptr::null_mut(),
            draft_batch_bufs: None,
            ms_graphs: std::collections::HashMap::new(),
            ms_round_hits: std::collections::HashMap::new(),
            ms_graph: std::env::var("LEANSONIC_MS_GRAPH").map_or(true, |v| v != "0"),
            embed,
            embed_norm,
            final_norm,
            unembed_q8,
            output_query,
            d_all_msg_queries,
            layers,
            slots,
            expert_weights: Vec::with_capacity(N_LAYER),
            gate_stage_cache: std::array::from_fn(|_| None),
            direct_device_tc,
            direct_device_up: direct_all
                || (device_u4 && std::env::var("LEANSONIC_MXFP8_LOOKUP_UP").as_deref() == Ok("1")),
            ternary_up_scratch,
            ternary_down_scratch,
            ternary_down_layers,
            device_codebook_scratch,
            resident_expert_layers: 0,
            spilled_expert_layers: 0,
            max_ctx,
            use_moe_dp4a,
            stage_host_up: false,
            ms_gemm_tiles: std::env::var("LEANSONIC_MS_GEMM").map_or(true, |v| v != "0"),
            moe_down_xw: std::env::var("LEANSONIC_MOE_DOWN_XW")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            verify_moe: std::env::var("LEANSONIC_VERIFY_MOE")
                .map(|v| v != "0")
                .unwrap_or(true),
            solo_conv_fuse: std::env::var("LEANSONIC_SOLO_CONV_FUSE")
                .map(|v| v == "1")
                .unwrap_or(false),
            kv_conv_prep: std::env::var("LEANSONIC_KV_CONV_PREP")
                .map(|v| v == "1")
                .unwrap_or(false),
            fuse_router: std::env::var("LEANSONIC_FUSE_ROUTER")
                .map(|v| v == "1")
                .unwrap_or(false),
            c3072_r1: std::env::var("LEANSONIC_C3072_R1")
                .map(|v| v != "0")
                .unwrap_or(true),
            tc_q8,
            tc_attn,
            tc_nvfp4,
            tc_mxfp8,
            tc_bf16,
            par_conv,
            pdl,
            pdl_all,
            par_topk: std::env::var("LEANSONIC_PAR_TOPK")
                .map(|v| v != "0")
                .unwrap_or(true),
            g1_attn: std::env::var("LEANSONIC_G1_ATTN")
                .map(|v| v != "0")
                .unwrap_or(true),
            short_unsplit_attn: !multi_seq
                && std::env::var("LEANSONIC_ATTN_SPLIT_DECODE").is_err()
                && std::env::var("LEANSONIC_ATTN_SPLIT_DECODE_GLOBAL").is_err()
                && std::env::var("LEANSONIC_SHORT_ATTN")
                    .map(|v| v == "1")
                    .unwrap_or(false),
            split_fused_attn: std::env::var("LEANSONIC_SPLIT_FUSED_ATTN")
                .map(|v| v != "0")
                .unwrap_or(true),
            single_sweep_verify_gqa: std::env::var("LEANSONIC_SINGLE_SWEEP_VERIFY_GQA")
                .map(|v| v != "0")
                .unwrap_or(true),
            par_argmax: std::env::var("LEANSONIC_PAR_ARGMAX")
                .map(|v| v != "0")
                .unwrap_or(true),
            ctrl_r1: std::env::var("LEANSONIC_CTRL_R1")
                .map(|v| v == "1")
                .unwrap_or(false),
            sc_save_fuse: std::env::var("LEANSONIC_SC_SAVE_FUSE")
                .map(|v| v == "1")
                .unwrap_or(false),
            down_conv_fuse: std::env::var("LEANSONIC_DOWN_CONV_FUSE")
                .map(|v| v != "0")
                .unwrap_or(true),
            attn_q8_16,
            solo_wo_conv_q16: std::env::var("LEANSONIC_WO_CONV_SOLO")
                .map(|v| v == "1")
                .unwrap_or(false),
            flash_split96: std::env::var("LEANSONIC_FLASH_SPLIT96").map_or(true, |v| v != "0"),
            nvfp4_t160_min: std::env::var("LEANSONIC_NVFP4_T160_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            max_prefill_chunk: EXPERT_PAGE,
            host_pos: 0,
            decode_graph: None,
            decode_graph_short: None,
            prefill_graph: None,
            stage_events,
            d_w13_prefetch: None,
            final_norm_hint,
            cert_head: early_cert_head,
            logits_dirty: std::cell::Cell::new(false),
            enable_cuda_graph,
            moe_calib_capture: std::cell::RefCell::new(None),
            memt: None,
        };

        // Scales, dense weights, KV, drafting state and scratch are already allocated.
        // The two graph executions consumed 8 MiB in the 16 GB Blackwell measurements.
        // The reserve only limits optional expert, workspace and prefetch allocations.
        // Model state and the mandatory minimum workspace have already been allocated.
        let (free, _) = eng.ctx.mem_info()?;
        let graph_reserve = if enable_cuda_graph {
            16 * 1024 * 1024
        } else {
            0
        };
        let placement_reserve = user_reserve.saturating_add(graph_reserve);
        let mut budget = free.saturating_sub(placement_reserve);
        let mut resident = plan_expert_placement(&expert_views, budget);
        let mut all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
        // First give back the DFlash 2 Q4 head copy (0.24 GiB): drafting then reads the
        // target's Q8 head, which costs far less than a spilled MoE layer (5070 Ti, 32K ctx:
        // 23/24 -> 24/24, conv / struct 160 / 199 -> 204 / 262 tok/s). An explicit
        // `LEANSONIC_DF2_HEAD=q4` keeps the copy.
        if !all_experts_resident
            && eng.unembed_q8.is_vram()
            && eng.dflash2.as_mut().is_some_and(|d| d.release_q4_head())
        {
            let (now_free, _) = eng.ctx.mem_info()?;
            budget = now_free.saturating_sub(placement_reserve);
            resident = plan_expert_placement(&expert_views, budget);
            all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
            eprintln!(
                "[LeanSonic GPU] DFlash 2 drafts with the target Q8 head to keep MoE layers resident (LEANSONIC_DF2_HEAD=q4 keeps the Q4 copy)"
            );
        }
        if drafter_choice == "auto"
            && !all_experts_resident
            && (eng.dflash2.is_some() || eng.drafter.is_some())
        {
            // On 16 GB VRAM-oversubscribed runs, a 0.50–0.95 GiB neural drafter evicts 1–2 extra
            // target MoE layers to PCIe (+3.26 ms/tok per spilled layer on Gen4 x4), making
            // speculative decode slower than --spec 0 solo. Release the optional neural drafter in
            // `auto` mode so target MoE residency matches --spec 0 and draft with O(1) context copy.
            eng.dflash2 = None;
            eng.drafter = None;
            if eng.prefill.d_taps.take().is_some() {
                let saved_per_row = if eng.prefill.aliased_arena {
                    2 * D * 4
                } else {
                    4 * D * 4
                };
                eng.prefill.bytes_per_row = eng.prefill.bytes_per_row.saturating_sub(saved_per_row);
            }
            let (now_free, _) = eng.ctx.mem_info()?;
            budget = now_free.saturating_sub(placement_reserve);
            resident = plan_expert_placement(&expert_views, budget);
            all_experts_resident = resident.iter().all(|pair| *pair == [true, true]);
            eprintln!(
                "[LeanSonic GPU] LEANSONIC_DRAFTER=auto released neural drafter to preserve target MoE VRAM residency (set LEANSONIC_DRAFTER=dflash2 or dspark to force)"
            );
        }
        let explicit_chunk = match std::env::var("LEANSONIC_PREFILL_CHUNK") {
            Ok(s) => Some(
                s.parse::<usize>()
                    .ok()
                    .filter(|n| (EXPERT_PAGE..=MAX_BATCH_TOKENS).contains(n) && n.is_power_of_two())
                    .ok_or("LEANSONIC_PREFILL_CHUNK must be 64, 128, 256, 512, 1024, 2048, 4096, 8192 or 16384")?,
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.to_string()),
        };
        let limit = explicit_chunk.unwrap_or(prompt_limit);
        let _ = saved_scale_bytes;
        if eng.fns.build_expert_groups_wide_b.is_some() {
            if all_experts_resident {
                let expert_bytes: usize = expert_views
                    .iter()
                    .zip(&resident)
                    .flat_map(|(views, selected)| views.iter().zip(selected))
                    .filter(|(_, selected)| **selected)
                    .map(|(view, _)| view.len())
                    .sum();
                let headroom = budget - expert_bytes;
                let auto_cap = if explicit_chunk.is_some() {
                    MAX_BATCH_TOKENS
                } else if eng.n_seqs > 1 {
                    // #429: eager `resize_prefill` for `n_seqs > 1` allocates `40 * n_seqs` SWA
                    // rings of `EXTENT + width` tokens. Capping default multi-seq prefill chunk
                    // to `512` (`C >= 4`) / `1024` (`C = 2..3`) prevents +5..13 GiB SWA inflation
                    // while keeping Blackwell prefill saturated. Override with LEANSONIC_PREFILL_CHUNK.
                    if eng.n_seqs >= 4 {
                        512
                    } else {
                        1024
                    }
                } else if headroom >= (8 << 30) {
                    16384
                } else if headroom >= (4 << 30) {
                    8192
                } else {
                    4096 // `4096 * 8 * 2592 B = 84.9 MB <= 96 MiB` L2 cache!
                };
                for width in [16384, 8192, 4096, 2048, 1024, 512, 256, 128] {
                    if width > auto_cap || width > limit || width > max_ctx {
                        continue;
                    }
                    let extra = (width - EXPERT_PAGE) * eng.prefill.bytes_per_row;
                    if extra > headroom {
                        continue;
                    }
                    // Lazy growth has to hold both workspaces and both sets of
                    // sliding-window rings. If that peak would no longer fit
                    // after uploading the experts, widen first and verify placement.
                    if explicit_chunk.is_none()
                        && eng.n_seqs == 1
                        && eng.prefill_resize_bytes(width) <= headroom
                    {
                        eng.max_prefill_chunk = width;
                        break;
                    }
                    match eng.resize_prefill(width) {
                        Ok(()) => {}
                        Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => continue,
                        Err(e) => return Err(e),
                    }
                    let (now_free, _) = eng.ctx.mem_info()?;
                    if plan_expert_placement(
                        &expert_views,
                        now_free.saturating_sub(placement_reserve),
                    ) == resident
                    {
                        eng.max_prefill_chunk = width;
                        break;
                    }
                    eng.resize_prefill(EXPERT_PAGE)?;
                }
            } else {
                // Spilled 16 GB Mode: keep Tier-1 mandatory matrices (`12` thrice-visited Loop Core +
                // `4` MXFP8 Coda + all `8` remaining `w2` matrices) 100% resident FIRST, secure up to
                // `prompt_limit.min(1024)` so Copy-Engine HtoD transfers drop by `16x` (`64 -> 1024`),
                // and then extend placement with as many optional single-visit `w13` matrices as fit!
                let mut tier1_bytes = 0usize;
                for layer in (6..18).chain(NVFP4_LAYERS..N_LAYER) {
                    tier1_bytes += expert_views[layer][0].len() + expert_views[layer][1].len();
                }
                for layer in (0..6).chain(18..NVFP4_LAYERS) {
                    tier1_bytes += expert_views[layer][1].len();
                }
                if tier1_bytes <= budget {
                    let tier1 = plan_expert_placement(&expert_views, tier1_bytes);
                    let spilled_cap = explicit_chunk.unwrap_or_else(|| prompt_limit.min(1024));
                    let headroom = budget - tier1_bytes;
                    for width in [2048, 1024, 512, 256, 128] {
                        if width > spilled_cap || width > limit || width > max_ctx {
                            continue;
                        }
                        let extra = (width - EXPERT_PAGE) * eng.prefill.bytes_per_row;
                        if extra > headroom {
                            continue;
                        }
                        match eng.resize_prefill(width) {
                            Ok(()) => {}
                            Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => continue,
                            Err(e) => return Err(e),
                        }
                        let (now_free, _) = eng.ctx.mem_info()?;
                        let available = now_free.saturating_sub(placement_reserve);
                        if available >= tier1_bytes {
                            resident = extend_expert_placement(
                                &expert_views,
                                available - tier1_bytes,
                                tier1,
                            );
                            eng.max_prefill_chunk = width;
                            break;
                        }
                        eng.resize_prefill(EXPERT_PAGE)?;
                    }
                }
            }
        }
        // The dense tensors now live in their final buffers. Release their source pages
        // before copying the larger expert matrices into VRAM or pinned host memory.
        st.discard_resident_pages();
        let mut mixed_layers = 0;
        for ([mut up, down], [up_on_device, down_on_device]) in
            expert_views.into_iter().zip(resident)
        {
            // PCIe staging and cross-layer prefetch copy full-width host offsets.
            if !up_on_device {
                if let ExpertMatrix::ScaleSplit { ternary, .. } = &mut up {
                    *ternary = false;
                }
            }
            let pair = [
                up.place(&eng.ctx, up_on_device)?,
                down.place(&eng.ctx, down_on_device)?,
            ];
            match &pair {
                [TierBuf::Vram(_), TierBuf::Vram(_)] => eng.resident_expert_layers += 1,
                [TierBuf::HostPinned(_), TierBuf::HostPinned(_)] => eng.spilled_expert_layers += 1,
                _ => {
                    mixed_layers += 1;
                    eng.spilled_expert_layers += 1;
                }
            }
            eng.expert_weights.push(pair);
            st.discard_resident_pages();
        }

        drop(device_codebooks);
        if eng.cert_head.is_none() {
            eng.init_cert_head(placement_reserve)?;
        }
        let use_single_layout = match std::env::var("LEANSONIC_GATE_SINGLE_LAYOUT").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => std::env::var_os("LEANSONIC_GATE_CACHE_MIB").is_none(),
        };
        if use_single_layout {
            eng.reorder_resident_gates()?;
        } else {
            eng.cache_gate_weights(placement_reserve)?;
        }
        eng.stage_host_up = eng.select_host_up_staging()?;
        if eng.stage_host_up {
            eprintln!("[LeanSonic GPU] Staging selected host-backed NVFP4 gate/up weights");
        }
        if enable_cuda_graph {
            eng.recapture_cuda_graphs()?;
        }

        if eng.spilled_expert_layers > 0 {
            const EXP_W13_BYTES: usize = 2 * FF * (D / 2);
            let (free_pre, _) = eng.ctx.mem_info()?;
            let pf_exps = (free_pre.saturating_sub(user_reserve.saturating_add(48 * 1024 * 1024))
                / EXP_W13_BYTES)
                .min(N_EXP);
            if pf_exps >= 8 {
                if let Ok(buf) = DeviceBuf::alloc_zeroed(&eng.ctx, pf_exps * EXP_W13_BYTES) {
                    let mut ready_ev: CUevent = core::ptr::null_mut();
                    let mut consumed_ev: CUevent = core::ptr::null_mut();
                    unsafe {
                        check_cu(
                            (eng.ctx.api.cuEventCreate)(&mut ready_ev, CU_EVENT_DISABLE_TIMING),
                            "cuEventCreate(pf_ready)",
                        )?;
                        check_cu(
                            (eng.ctx.api.cuEventCreate)(&mut consumed_ev, CU_EVENT_DISABLE_TIMING),
                            "cuEventCreate(pf_consumed)",
                        )?;
                        check_cu(
                            (eng.ctx.api.cuEventRecord)(consumed_ev, eng.ctx.compute_stream),
                            "cuEventRecord(pf_init_consumed)",
                        )?;
                    }
                    eng.d_w13_prefetch = Some(SpilledPrefetchBuf {
                        ctx: Arc::clone(&eng.ctx),
                        buf,
                        pf_exps,
                        ready_ev,
                        consumed_ev,
                    });
                }
            }
        }

        let (free_after, total_vram) = eng.ctx.mem_info()?;
        let drafter_tag = if eng.dflash2.is_some() && eng.drafter.is_some() {
            format!("DFlash2|DSpark per sequence(K={spec_k})")
        } else if eng.dflash2.is_some() {
            format!("DFlash2(K={spec_k})")
        } else if eng.drafter.is_some() {
            format!("DSpark(K={spec_k})")
        } else if spec_k > 0 {
            format!("Suffix(K={spec_k})")
        } else {
            "off".to_string()
        };
        if let Some(rt) = &eng.flist_rt {
            eng.max_prefill_chunk = eng.max_prefill_chunk.min(rt.max_batch);
        }
        if let Some(ref bkv) = eng.basin_kv {
            eng.max_prefill_chunk = eng.max_prefill_chunk.min(2048);
            let b = bkv.borrow();
            let n_glob = b.stores.len();
            let sparse_mib = (n_glob * (b.cfg.working_set + 2048) * N_KV * HD * 4) / (1024 * 1024);
            let dense_mib = (n_glob * max_ctx * N_KV * HD * 4) / (1024 * 1024);
            eprintln!(
                "[LeanSonic GPU] BasinKV O(1) Sparse KV: W={} (Sinks={} Sparse={} Local={}) | alpha={:.2} | host={:?} | Global KV VRAM: {} MiB (vs {} MiB dense, saved {} MiB)",
                b.cfg.working_set,
                b.cfg.sinks,
                b.cfg.sparse_blocks() * b.cfg.block_size,
                b.cfg.local_window,
                b.cfg.alpha,
                b.cfg.host_format,
                sparse_mib,
                dense_mib,
                dense_mib.saturating_sub(sparse_mib)
            );
        }
        let chunk_tag = if eng.max_prefill_chunk > eng.prefill.capacity {
            format!("{}..{}", eng.prefill.capacity, eng.max_prefill_chunk)
        } else {
            format!("{}", eng.prefill.capacity)
        };
        eprintln!(
            "[LeanSonic GPU] {} | VRAM used: {:.2} GiB / {:.2} GiB | Resident expert layers: {}/24 (Spilled: {}) | Mixed VRAM/host layers: {} | Spec: {} | KV: {} | Prefill chunk: {} | Loaded in {:.2}s",
            eng.ctx.device_name,
            (total_vram - free_after) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.resident_expert_layers,
            eng.spilled_expert_layers,
            mixed_layers,
            drafter_tag,
            if eng.slots.iter().all(|st| st.k_scale.is_some()) {
                "int8 (all layers)"
            } else if kv_auto {
                "int8 (auto, <=16GB ctx>8192; set LEANSONIC_KV=fp16 to override)"
            } else if eng.slots.iter().any(|st| st.k_scale.is_some()) {
                "int8 (global layers)"
            } else {
                "fp16"
            },
            chunk_tag,
            t_load.elapsed().as_secs_f64()
        );
        Ok(eng)
    }

    /// Make `seq` the sequence that prefill / decode / verify operate on (`LEANSONIC_SEQS` > 1).
    /// The other sequences keep their KV, rings, conv histories and positions untouched.
    pub fn select_seq(&mut self, seq: usize) -> Result<(), String> {
        if seq >= self.n_seqs {
            return Err(format!("sequence {seq} >= LEANSONIC_SEQS={}", self.n_seqs));
        }
        if seq == self.cur_seq {
            return Ok(());
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.seq_pos[self.cur_seq] = self.host_pos;
        self.cur_seq = seq;
        self.host_pos = self.seq_pos[seq];
        if let Some(d) = &mut self.drafter {
            d.select_seq(seq)?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.select_seq(seq)?;
        }
        let pos = self.host_pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(self.d_pos.ptr, (&pos as *const i32).cast(), 4),
                "HtoD(pos)",
            )?;
        }
        if let Some(ref bkv) = self.basin_kv {
            let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        self.d_global_pos.ptr,
                        (&gpos as *const i32).cast(),
                        4,
                    ),
                    "HtoD(global_pos)",
                )?;
            }
        }
        // Graphs bake the state pointers of the sequence they were captured for. Multi-sequence
        // decoding goes through `decode_round`, so single steps of a switched sequence simply
        // run without the graph.
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        if self.enable_cuda_graph && std::env::var("LEANSONIC_SEQ_GRAPH").is_ok_and(|v| v == "1") {
            let ctx_clone = Arc::clone(&self.ctx);
            let d_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, false, false)
            })?;
            self.decode_graph = Some(d_graph);
        }
        Ok(())
    }

    fn recapture_cuda_graphs(&mut self) -> Result<(), String> {
        if !self.enable_cuda_graph {
            return Ok(());
        }
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        let ctx_clone = Arc::clone(&self.ctx);
        let d_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
            self.enqueue_step_impl(stream, false, false)
        })?;
        self.decode_graph = Some(d_graph);
        if self.short_unsplit_attn
            && (self.attn_split_g_decode > 0 || self.attn_split_g_decode_global > 0)
        {
            self.decode_graph_short = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, false, true)
            })
            .ok();
        }
        if std::env::var("LEANSONIC_SERIAL_PREFILL")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            let p_graph = CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_step_impl(stream, true, false)
            })?;
            self.prefill_graph = Some(p_graph);
        }
        self.reset()
    }

    fn ensure_prefill_capacity(&mut self, prompt_len: usize) -> Result<(), String> {
        if self.host_pos != 0
            || self.n_seqs > 1
            || prompt_len <= self.prefill.capacity
            || self.prefill.capacity >= self.max_prefill_chunk
        {
            return Ok(());
        }
        let target = prompt_len
            .next_power_of_two()
            .clamp(EXPERT_PAGE, self.max_prefill_chunk);
        if target <= self.prefill.capacity {
            return Ok(());
        }
        let mut width = target;
        let mut released_cache = false;
        while width > self.prefill.capacity {
            match self.resize_prefill(width) {
                Ok(()) => {
                    return self.recapture_cuda_graphs();
                }
                Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => {
                    // A failed resize leaves the original workspace and KV rings intact.
                    // Reclaim optional prefill copies before reducing the requested width.
                    if let Some(il) = Self::gate_cache_priority()
                        .rev()
                        .find(|&il| self.gate_stage_cache[il].is_some())
                    {
                        self.ctx.sync_compute()?;
                        self.gate_stage_cache[il] = None;
                        released_cache = true;
                        eprintln!("[LeanSonic GPU] Released gate/up cache for layer {il} to retry {width}-row prefill");
                    } else {
                        width /= 2;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        if released_cache {
            self.recapture_cuda_graphs()
        } else {
            Ok(())
        }
    }

    fn gate_cache_priority() -> impl DoubleEndedIterator<Item = usize> {
        // Recurrent layers get three visits per prompt.
        (6..18).chain(0..6).chain(18..NVFP4_LAYERS)
    }

    /// Replace the resident row-major bytes in place before capturing any graphs.
    /// The scale plane owns its kernel table, so host-backed layers keep their original readers.
    fn reorder_resident_gates(&mut self) -> Result<(), String> {
        let (Some(pack), Some(readers)) = (self.fns.pack_nvfp4_gate_stages, self.fns.single_gate)
        else {
            return Ok(());
        };
        if !self.use_moe_dp4a || self.ternary_up_scratch.is_some() {
            return Ok(());
        }
        const EXPERT_BYTES: usize = D * FF;
        let scratch = &self.prefill.layer_workspace.pair_output;
        let batch = (scratch.byte_len / EXPERT_BYTES).min(N_EXP);
        if batch == 0 {
            return Ok(());
        }
        let scratch_ptr = scratch.ptr;
        let stream = self.ctx.compute_stream;
        let mut reordered = 0;
        self.ctx.sync_compute()?;
        for il in 0..NVFP4_LAYERS {
            let ExpertScales::Nvfp4 { s13, .. } = &self.layers[il].expert_scales else {
                continue;
            };
            let Some(prefill) = s13.kernels.nvfp4_tc_up_stage else {
                continue;
            };
            let TierBuf::Vram(buf) = &self.expert_weights[il][0] else {
                continue;
            };
            if buf.byte_len != N_EXP * EXPERT_BYTES {
                continue;
            }
            for first in (0..N_EXP).step_by(batch) {
                let count = batch.min(N_EXP - first);
                let mut src = buf.ptr + (first * EXPERT_BYTES) as u64;
                let mut dst = scratch_ptr;
                let mut args = [
                    (&mut src as *mut _) as *mut c_void,
                    (&mut dst as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    pack,
                    (((2 * FF / 256) * (D / 64)) as u32, count as u32),
                    512,
                    &mut args,
                )?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(src, dst, count * EXPERT_BYTES, stream),
                        "cuMemcpyDtoDAsync_v2(stage-major resident gate)",
                    )?;
                }
            }
            if let ExpertScales::Nvfp4 { s13, .. } = &mut self.layers[il].expert_scales {
                // After overwriting the original bytes, no row-major fallback is valid.
                s13.kernels.nvfp4_up_situ = None;
                s13.kernels.nvfp4_dp4a_up_situ = None;
                s13.kernels.nvfp4_dp4a_up_half = None;
                s13.kernels.nvfp4_staged_up = None;
                s13.kernels.nvfp4_tc_up_situ = Some(prefill);
                s13.kernels.nvfp4_tc_up_situ_t160 = Some(readers.wide);
                s13.kernels.nvfp4_dp4a_up_half_q8 = Some(readers.decode);
                s13.kernels.nvfp4_dp4a_verify_up_half_q8 = Some(readers.verify);
                s13.kernels.nvfp4_dp4a_grouped_up_situ = readers.grouped;
            }
            reordered += 1;
        }
        self.ctx.sync_compute()?;
        eprintln!("[LeanSonic GPU] Reordered {reordered} resident gate/up planes in place");
        Ok(())
    }

    fn cache_gate_weights(&mut self, reserve: usize) -> Result<(), String> {
        let Ok(setting) = std::env::var("LEANSONIC_GATE_CACHE_MIB") else {
            return Ok(());
        };
        let mib = setting
            .parse::<usize>()
            .map_err(|_| "LEANSONIC_GATE_CACHE_MIB must be a nonnegative integer")?;
        let Some(pack) = self.fns.pack_nvfp4_gate_stages else {
            return Ok(());
        };
        if mib == 0 || self.spilled_expert_layers != 0 {
            return Ok(());
        }
        let growth = if self.max_prefill_chunk > self.prefill.capacity {
            self.prefill_resize_bytes(self.max_prefill_chunk)
        } else {
            0
        };
        let (free, _) = self.ctx.mem_info()?;
        let mut budget = mib
            .saturating_mul(1 << 20)
            .min(free.saturating_sub(reserve.saturating_add(growth)));
        const BYTES: usize = N_EXP * FF * D;
        let mut cached = 0;
        // Complete any queued weight decoding before the independent startup pack launches.
        self.ctx.sync_compute()?;
        for il in Self::gate_cache_priority() {
            if budget < BYTES {
                break;
            }
            let ExpertScales::Nvfp4 { s13, .. } = &self.layers[il].expert_scales else {
                continue;
            };
            let TierBuf::Vram(raw) = &self.expert_weights[il][0] else {
                continue;
            };
            if s13.kernels.nvfp4_tc_up_stage.is_none() || raw.byte_len != BYTES {
                continue;
            }
            let buf = match DeviceBuf::alloc_uninit(&self.ctx, BYTES) {
                Ok(buf) => buf,
                Err(e) if e.starts_with("CUDA error 2 in `cuMemAlloc_v2`") => break,
                Err(e) => return Err(e),
            };
            let (mut src, mut dst) = (raw.ptr, buf.ptr);
            let mut args = [
                (&mut src as *mut _) as *mut c_void,
                (&mut dst as *mut _) as *mut c_void,
            ];
            self.launch(
                self.ctx.compute_stream,
                pack,
                (((2 * FF / 256) * (D / 64)) as u32, N_EXP as u32),
                512,
                &mut args,
            )?;
            self.gate_stage_cache[il] = Some(buf);
            budget -= BYTES;
            cached += 1;
        }
        if cached != 0 {
            self.ctx.sync_compute()?;
            eprintln!(
                "[LeanSonic GPU] Cached {cached} stage-major NVFP4 gate/up planes ({} bytes)",
                cached * BYTES
            );
        }
        Ok(())
    }

    fn prefill_resize_bytes(&self, capacity: usize) -> usize {
        let kv_int8 = self.slots.iter().any(|st| st.k_scale.is_some());
        let has_flash_tc = self.tc_attn
            && self.fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || self.fns.flash_attn_tc_q8_b_i8.is_some());
        let multi_seq = self.n_seqs > 1;
        let new_arena = PrefillBuffers::plan_layout(
            capacity,
            self.attn_split_g,
            has_flash_tc,
            self.has_neural_drafter(),
            multi_seq,
            self.prefill.aliased_arena,
        )
        .total_bytes;
        let arena_delta = new_arena.saturating_sub(self.prefill.allocated_bytes);
        let cap = self.max_ctx.min(EXTENT + capacity);
        let mut ring_delta = 0usize;
        let mut single_slot_peak = 0usize;
        for slot in &self.slots {
            if slot.is_global || slot.kv_cap == cap {
                continue;
            }
            let int8 = slot.k_scale.is_some();
            let bpt_kv = N_KV * HD * if int8 { 1 } else { 2 };
            let bpt_sc = if int8 { N_KV * 4 } else { 0 };
            let bpt_total = self.n_seqs * 2 * (bpt_kv + bpt_sc);
            let old_bytes = slot.kv_cap * bpt_total;
            let new_bytes = cap * bpt_total;
            ring_delta += new_bytes.saturating_sub(old_bytes);
            single_slot_peak = single_slot_peak.max(new_bytes);
        }
        // Peak 1: `new_arena` allocated while `old_arena` is still alive (`extra = new_arena`).
        // Peak 2: `old_arena` dropped (`extra = arena_delta`), then SWA slots resized 1-by-1
        // (`extra <= arena_delta + ring_delta + single_slot_peak`).
        new_arena.max(arena_delta + ring_delta + single_slot_peak)
    }

    fn resize_prefill(&mut self, capacity: usize) -> Result<(), String> {
        let kv_int8 = self.slots.iter().any(|st| st.k_scale.is_some());
        let has_flash_tc = self.tc_attn
            && self.fns.flash_attn_tc_q8_b.is_some()
            && (!kv_int8 || self.fns.flash_attn_tc_q8_b_i8.is_some());
        let old_prefill_cap = self.prefill.capacity;
        let buffers = PrefillBuffers::new(
            &self.ctx,
            capacity,
            self.attn_split_g,
            has_flash_tc,
            self.has_neural_drafter(),
        )?;
        // Drop old `self.prefill` immediately before resizing SWA rings one-by-one so the two
        // arenas and all 36 SWA rings never double-stack in GDDR7! If any SWA slot fails to
        // allocate, restore `old_prefill_cap` and all previously widened SWA slots cleanly.
        self.prefill = buffers;

        type SlotAlloc = (DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>);
        let cap = self.max_ctx.min(EXTENT + capacity);
        let mut updated_slots: Vec<(usize, usize)> = Vec::new();
        let alloc_slot = |slot_cap: usize, int8: bool| -> Result<SlotAlloc, String> {
            let bytes = slot_cap * N_KV * HD * if int8 { 1 } else { 2 };
            let k = DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * bytes)?;
            let v = DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * bytes)?;
            let scales = if int8 {
                Some((
                    DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * slot_cap * N_KV * 4)?,
                    DeviceBuf::alloc_zeroed(&self.ctx, self.n_seqs * slot_cap * N_KV * 4)?,
                ))
            } else {
                None
            };
            Ok((k, v, scales))
        };

        for index in 0..self.slots.len() {
            if self.slots[index].is_global || self.slots[index].kv_cap == cap {
                continue;
            }
            let old_kv_cap = self.slots[index].kv_cap;
            let int8 = self.slots[index].k_scale.is_some();
            match alloc_slot(cap, int8) {
                Ok((k, v, scales)) => {
                    self.slots[index].kv_cap = cap;
                    self.slots[index].seq_kv_bytes =
                        (cap * N_KV * HD * if int8 { 1 } else { 2 }) as u64;
                    self.slots[index].seq_scale_bytes = (cap * N_KV * 4) as u64;
                    self.slots[index].k_cache = k;
                    self.slots[index].v_cache = v;
                    if let Some((ks, vs)) = scales {
                        self.slots[index].k_scale = Some(ks);
                        self.slots[index].v_scale = Some(vs);
                    }
                    updated_slots.push((index, old_kv_cap));
                }
                Err(err) => {
                    // Roll back `self.prefill` first (frees `(capacity - old_prefill_cap)` bytes!)
                    // and then restore every widened SWA slot back to `old_kv_cap`.
                    self.prefill = PrefillBuffers::new(
                        &self.ctx,
                        old_prefill_cap,
                        self.attn_split_g,
                        has_flash_tc,
                        self.has_neural_drafter(),
                    )?;
                    for (prev_i, prev_cap) in updated_slots.into_iter().rev() {
                        let p_int8 = self.slots[prev_i].k_scale.is_some();
                        let (rk, rv, rsc) = alloc_slot(prev_cap, p_int8)?;
                        self.slots[prev_i].kv_cap = prev_cap;
                        self.slots[prev_i].seq_kv_bytes =
                            (prev_cap * N_KV * HD * if p_int8 { 1 } else { 2 }) as u64;
                        self.slots[prev_i].seq_scale_bytes = (prev_cap * N_KV * 4) as u64;
                        self.slots[prev_i].k_cache = rk;
                        self.slots[prev_i].v_cache = rv;
                        if let Some((ks, vs)) = rsc {
                            self.slots[prev_i].k_scale = Some(ks);
                            self.slots[prev_i].v_scale = Some(vs);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn load_module_functions(
        ctx: &Arc<CudaContextHandle>,
        image: &[u8],
        pack_gpu_scales: bool,
        direct_device_tc: bool,
        direct_all: bool,
    ) -> Result<KernelFns, String> {
        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, image.as_ptr().cast()),
                "cuModuleLoadData",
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
        let set_dyn_smem =
            |opt_f: Option<CUfunction>, bytes: i32| -> Result<Option<CUfunction>, String> {
                if let Some(f) = opt_f {
                    unsafe {
                        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
                        check_cu(
                            (ctx.api.cuFuncSetAttribute)(f, 8, bytes),
                            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                        )?;
                    }
                }
                Ok(opt_f)
            };
        let expert_kernels = |suffix: &str| -> Result<ExpertKernels, String> {
            let load = |name| get_fn(&format!("ink2_moe_{name}{suffix}"));
            let scalar_variant = if direct_all { "_u4" } else { "" };
            let load_scalar =
                |name| get_fn(&format!("ink2_moe_mxfp8_{name}{scalar_variant}{suffix}"));
            let tc_variant = if direct_device_tc { "_u4" } else { "" };
            let load_mxfp8_tc = |name, bytes| {
                let kernel = get_fn(&format!("ink2_moe_mxfp8_tc_{name}{tc_variant}{suffix}"));
                set_dyn_smem(kernel.ok(), bytes)
            };
            Ok(ExpertKernels {
                nvfp4_up_situ: Some(load("nvfp4_up_situ")?),
                nvfp4_down: load("nvfp4_down")?,
                nvfp4_dp4a_up_situ: Some(load("nvfp4_dp4a_up_situ")?),
                nvfp4_dp4a_up_half: load("nvfp4_dp4a_up_half").ok(),
                nvfp4_dp4a_up_half_q8: load("nvfp4_dp4a_up_half_q8").ok(),
                nvfp4_staged_up: get_fn("ink2_gather_nvfp4_up_192")
                    .ok()
                    .zip(load("nvfp4_dp4a_up_half_staged").ok()),
                nvfp4_dp4a_down: load("nvfp4_dp4a_down")?,
                nvfp4_dp4a_down_xw: load("nvfp4_dp4a_down_xw").ok(),
                ternary_up: load("ternary_dp4a_up_half_q8").ok(),
                ternary_down: load("ternary_dp4a_down_xw").ok(),
                ternary_down_conv: load("ternary_dp4a_down_xw_conv").ok(),
                ternary_tc_up: set_dyn_smem(load("ternary_tc_up_situ").ok(), 62_976)?,
                ternary_tc_up_t160: set_dyn_smem(load("ternary_tc_up_situ_t160").ok(), 58_112)?,
                ternary_tc_down: set_dyn_smem(load("ternary_tc_down").ok(), 62_976)?,
                ternary_tc_down_t160: set_dyn_smem(load("ternary_tc_down_t160").ok(), 58_112)?,
                nvfp4_dp4a_down_xw_conv: load("nvfp4_dp4a_down_xw_conv").ok(),
                mxfp8_up_situ: load("mxfp8_up_situ")?,
                mxfp8_up_situ_u4: load("mxfp8_up_situ_u4").ok(),
                mxfp8_down: load_scalar("down")?,
                mxfp8_down_xw: load_scalar("down_xw").ok(),
                mxfp8_down_xw_conv: load_scalar("down_xw_conv").ok(),
                nvfp4_dp4a_grouped_up_situ: load("nvfp4_dp4a_grouped_up_situ")?,
                nvfp4_dp4a_grouped_down: load("nvfp4_dp4a_grouped_down")?,
                mxfp8_grouped_up_situ: load_scalar("grouped_up_situ")?,
                mxfp8_grouped_down: load_scalar("grouped_down")?,
                nvfp4_dp4a_verify_up_half_q8: load("nvfp4_dp4a_verify_up_half_q8").ok(),
                nvfp4_dp4a_verify_down: load("nvfp4_dp4a_verify_down").ok(),
                nvfp4_dp4a_verify_down_conv: load("nvfp4_dp4a_verify_down_conv").ok(),
                ternary_verify_up: load("ternary_dp4a_verify_up_half_q8").ok(),
                ternary_verify_down: load("ternary_dp4a_verify_down").ok(),
                ternary_verify_down_conv: load("ternary_dp4a_verify_down_conv").ok(),
                mxfp8_verify_up_situ: load_scalar("verify_up_situ").ok(),
                mxfp8_verify_down: load_scalar("verify_down").ok(),
                mxfp8_verify_down_conv: load_scalar("verify_down_conv").ok(),
                nvfp4_tc_up_stage: set_dyn_smem(load("nvfp4_tc_up_stage").ok(), 62_976)?,
                nvfp4_tc_up_situ: set_dyn_smem(load("nvfp4_tc_up_situ").ok(), 62_976)?,
                nvfp4_tc_down: set_dyn_smem(load("nvfp4_tc_down").ok(), 62_976)?,
                nvfp4_tc_up_situ_t160: set_dyn_smem(load("nvfp4_tc_up_situ_t160").ok(), 58_112)?,
                nvfp4_tc_down_t160: set_dyn_smem(load("nvfp4_tc_down_t160").ok(), 58_112)?,
                mxfp8_tc_up_situ: load_mxfp8_tc("up_situ", 78_336)?,
                mxfp8_tc_down: load_mxfp8_tc("down", 78_336)?,
                mxfp8_tc_up_situ_t160: load_mxfp8_tc("up_situ_t160", 88_064)?,
                mxfp8_tc_down_t160: load_mxfp8_tc("down_t160", 88_064)?,
            })
        };
        let packed_experts = if pack_gpu_scales {
            expert_kernels("_packed_scales").ok()
        } else {
            None
        };
        let q8_tc_gemm_b = set_dyn_smem(get_fn("ink2_q8_tc_gemm_b").ok(), 64_512)?;
        let q8_tc_qkv3_gemm_b = set_dyn_smem(get_fn("ink2_q8_tc_qkv3_gemm_b").ok(), 64_512)?;
        let nvfp4_tc_up_stage_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_up_stage_1term_k128").ok(), 62_976)?;
        let nvfp4_tc_up_situ_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_up_situ_1term_k128").ok(), 62_976)?;
        let nvfp4_tc_down_1term_k128 =
            set_dyn_smem(get_fn("ink2_moe_nvfp4_tc_down_1term_k128").ok(), 62_976)?;
        let flash_attn_tc_q8_b = set_dyn_smem(get_fn("ink2_flash_attn_tc_q8_b").ok(), 64_512)?;
        let flash_attn_tc_q8_b_i8 =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_q8_b_i8").ok(), 64_512)?;
        let flash_attn_tc_split_b =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split_b").ok(), 64_512)?;
        let flash_attn_tc_split_b_i8 =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split_b_i8").ok(), 64_512)?;
        let flash_attn_tc_split80_b =
            set_dyn_smem(get_fn("ink2_flash_attn_tc_split80_b").ok(), 100_352)?;
        let wide = set_dyn_smem(
            get_fn("ink2_moe_nvfp4_tc_up_stage_t160_packed_scales").ok(),
            58_112,
        )?;
        let single_gate = (|| {
            Some(SingleGateKernels {
                decode: get_fn("ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales").ok()?,
                verify: get_fn("ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales").ok()?,
                grouped: get_fn("ink2_moe_nvfp4_dp4a_grouped_up_stage_packed_scales").ok()?,
                wide: wide?,
            })
        })();
        Ok(KernelFns {
            single_gate,
            pack_nvfp4_gate_stages: get_fn("ink2_pack_nvfp4_gate_stages").ok(),
            _module: module,
            experts: expert_kernels("")?,
            packed_experts,
            embed_rmsnorm: get_fn("ink2_embed_rmsnorm")?,
            rmsnorm_d: get_fn("ink2_rmsnorm_d")?,
            rmsnorm_quant_q8_64: get_fn("ink2_rmsnorm_quant_q8_64")?,
            depth_mix: get_fn("ink2_depth_mix")?,
            ctrl_down: get_fn("ink2_ctrl_down")?,
            ctrl_apply: get_fn("ink2_ctrl_apply")?,
            bf16_gemv: get_fn("ink2_bf16_gemv")?,
            quant_q8_64: get_fn("ink2_quant_q8_64")?,
            // The original v0.3 external cubin launches one warp per 16 columns.
            quant_q8_16: match get_fn("ink2_quant_q8_16_packed") {
                Ok(function) => Q8GroupKernel {
                    function,
                    columns_per_block: 128,
                    threads: 128,
                },
                Err(_) => Q8GroupKernel {
                    function: get_fn("ink2_quant_q8_16")?,
                    columns_per_block: 16,
                    threads: 32,
                },
            },
            q8_dp4a_gemv: get_fn("ink2_q8_dp4a_gemv")?,
            q8_dp4a_gemv_c3072: get_fn("ink2_q8_dp4a_gemv_c3072").ok(),
            q8_dp4a_gemv_c3072_r1: get_fn("ink2_q8_dp4a_gemv_c3072_r1").ok(),
            q8_dp4a_gemv_c2304: get_fn("ink2_q8_dp4a_gemv_c2304").ok(),
            q8_dp4a_gemv_c2304_r1: get_fn("ink2_q8_dp4a_gemv_c2304_r1").ok(),
            short_conv4: get_fn("ink2_short_conv4")?,
            prep_qkv_and_cache: get_fn("ink2_prep_qkv_and_cache")?,
            gqa_rel_sink_attn: get_fn("ink2_gqa_rel_sink_attn")?,
            gqa_attn_split: get_fn("ink2_gqa_attn_split").ok(),
            gqa_attn_split_i8: get_fn("ink2_gqa_attn_split_i8").ok(),
            gqa_attn_split_dec: get_fn("ink2_gqa_attn_split_dec").ok(),
            gqa_attn_combine: get_fn("ink2_gqa_attn_combine").ok(),
            router_topk8: get_fn("ink2_router_topk8")?,
            router_gemv_topk8: get_fn("ink2_router_gemv_topk8").ok(),
            copy_d: get_fn("ink2_copy_d")?,
            argmax_and_inc_pos: get_fn("ink2_argmax_and_inc_pos")?,
            inc_pos: get_fn("ink2_inc_pos")?,
            embed_rmsnorm_b: get_fn("ink2_embed_rmsnorm_b")?,
            rmsnorm_d_b: get_fn("ink2_rmsnorm_d_b")?,
            rmsnorm_quant_q8_64_b: get_fn("ink2_rmsnorm_quant_q8_64_b")?,
            quant_q8_64_b: get_fn("ink2_quant_q8_64_b")?,
            depth_mix_b: get_fn("ink2_depth_mix_b")?,
            ctrl_down_b: get_fn("ink2_ctrl_down_b")?,
            ctrl_down_r4_b: get_fn("ink2_ctrl_down_r4_b").ok(),
            ctrl_down_r8_t2_b: get_fn("ink2_ctrl_down_r8_t2_b").ok(),
            ctrl_down_r8_b: get_fn("ink2_ctrl_down_r8_b").ok(),
            ctrl_apply_b: get_fn("ink2_ctrl_apply_b")?,
            ctrl_apply_t8_b: get_fn("ink2_ctrl_apply_t8_b").ok(),
            q8_dp4a_gemm_b: get_fn("ink2_q8_dp4a_gemm_b")?,
            short_conv4_b: get_fn("ink2_short_conv4_b")?,
            short_conv4_pair_b: get_fn("ink2_short_conv4_pair_b").ok(),
            prep_qkv_and_cache_b: get_fn("ink2_prep_qkv_and_cache_b")?,
            gqa_rel_sink_attn_b: get_fn("ink2_gqa_rel_sink_attn_b")?,
            bf16_gemm_router_b: get_fn("ink2_bf16_gemm_router_b")?,
            bf16_router_regx_b: get_fn("ink2_bf16_router_regx_b").ok(),
            bf16_gemv_router_b: get_fn("ink2_bf16_gemv_router_b").ok(),
            router_topk8_b: get_fn("ink2_router_topk8_b")?,
            build_expert_groups_b: get_fn("ink2_build_expert_groups_b")?,
            build_expert_groups_wide_b: get_fn("ink2_build_expert_groups_wide_b").ok(),
            build_expert_groups_par_b: get_fn("ink2_build_expert_groups_par_b").ok(),
            moe_combine_top8_b: get_fn("ink2_moe_combine_top8_b")?,
            inc_pos_by: get_fn("ink2_inc_pos_by")?,
            prep_qkv_and_cache_ms: get_fn("ink2_prep_qkv_and_cache_ms").ok(),
            gqa_attn_split_dec_ms: get_fn("ink2_gqa_attn_split_dec_ms").ok(),
            gqa_attn_split_i8_ms: get_fn("ink2_gqa_attn_split_i8_ms").ok(),
            gqa_attn_combine_q8_dyn_ms: get_fn("ink2_gqa_attn_combine_q8_dyn_ms").ok(),
            short_conv4_ms: get_fn("ink2_short_conv4_ms").ok(),
            short_conv4_save_ms: get_fn("ink2_short_conv4_save_ms").ok(),
            short_conv4_vms: get_fn("ink2_short_conv4_vms").ok(),
            short_conv4_save_vms: get_fn("ink2_short_conv4_save_vms").ok(),
            conv_commit_ms: get_fn("ink2_conv_commit_ms").ok(),
            argmax_b: get_fn("ink2_argmax_b")?,
            conv_rewind: get_fn("ink2_conv_rewind")?,
            q8_dp4a_gemm_ktiled: get_fn("ink2_q8_dp4a_gemm_ktiled")?,
            mtp_tapmix: get_fn("mtp_tapmix")?,
            mtp_copy_anchor: get_fn("mtp_copy_anchor")?,
            mtp_ctx_store: get_fn("mtp_ctx_store")?,
            mtp_init_draft: get_fn("mtp_init_draft")?,
            mtp_qk_norm_rope: get_fn("mtp_qk_norm_rope")?,
            mtp_attn: get_fn("mtp_attn")?,
            mtp_attn_split: get_fn("mtp_attn_split").ok(),
            mtp_attn_merge: get_fn("mtp_attn_merge").ok(),
            mtp_add_inplace: get_fn("mtp_add_inplace")?,
            mtp_silu_mul: get_fn("mtp_silu_mul")?,
            mtp_concat_frnn: get_fn("mtp_concat_frnn")?,
            mtp_add_bias_rows: get_fn("mtp_add_bias_rows")?,
            mtp_markov_raw: get_fn("mtp_markov_raw")?,
            mtp_markov_step_q8: get_fn("mtp_markov_step_q8")?,
            mtp_fold_mv_q8: get_fn("mtp_fold_mv_q8")?,
            mtp_fold_fin: get_fn("mtp_fold_fin")?,
            depth_mix_rmsnorm_quant_q8_64_b: get_fn("ink2_depth_mix_rmsnorm_quant_q8_64_b").ok(),
            depth_mix_rmsnorm_d_quant_q8_16_b: get_fn("ink2_depth_mix_rmsnorm_d_quant_q8_16_b")
                .ok(),
            rmsnorm_d_quant_q8_16_b: get_fn("ink2_rmsnorm_d_quant_q8_16_b").ok(),
            ctrl_apply_coalesced_b: get_fn("ink2_ctrl_apply_coalesced_b").ok(),
            gqa_rel_sink_attn_q8_b: get_fn("ink2_gqa_rel_sink_attn_q8_b").ok(),
            gqa_rel_sink_attn_q8_b_i8: get_fn("ink2_gqa_rel_sink_attn_q8_b_i8").ok(),
            gqa_rel_sink_attn_q8_decode: get_fn("ink2_gqa_rel_sink_attn_q8_decode").ok(),
            gqa_rel_sink_attn_q8_decode_i8: get_fn("ink2_gqa_rel_sink_attn_q8_decode_i8").ok(),
            gqa_attn_combine_q8: get_fn("ink2_gqa_attn_combine_q8").ok(),
            gqa_attn_combine_q8_dyn: get_fn("ink2_gqa_attn_combine_q8_dyn").ok(),
            short_conv4_save: get_fn("ink2_short_conv4_save").ok(),
            short_conv4_save_b: get_fn("ink2_short_conv4_save_b").ok(),
            short_conv4_tiled: get_fn("ink2_short_conv4_tiled_b")
                .ok()
                .zip(get_fn("ink2_short_conv4_tiled_save_b").ok()),
            loop_pass_setup_b: get_fn("ink2_loop_pass_setup_b").ok(),
            q8_dp4a_qkv3_gemv: get_fn("ink2_q8_dp4a_qkv3_gemv").ok(),
            q8_dp4a_qkv3_gemv_r1: get_fn("ink2_q8_dp4a_qkv3_gemv_r1").ok(),
            short_conv4_kv2: get_fn("ink2_short_conv4_kv2").ok(),
            short_conv4_save_par_b: get_fn("ink2_short_conv4_save_par_b").ok(),
            short_conv4_save_par_vec4_b: get_fn("ink2_short_conv4_save_par_vec4_b").ok(),
            short_conv4_commit_hist_b: get_fn("ink2_short_conv4_commit_hist_b").ok(),
            q8_tc_gemm_b,
            q8_tc_qkv3_gemm_b,
            nvfp4_tc_up_stage_1term_k128,
            nvfp4_tc_up_situ_1term_k128,
            nvfp4_tc_down_1term_k128,
            quant_nvfp4_2term_b: get_fn("ink2_quant_nvfp4_2term_b").ok(),
            gather_nvfp4_sorted_b: get_fn("ink2_gather_nvfp4_sorted_b").ok(),
            expand_ternary_nibbles: get_fn("ink2_expand_ternary_pair_selectors").ok(),
            expand_mxfp8_indices: get_fn("ink2_expand_mxfp8_indices").ok(),
            quant_mxfp8_b: get_fn("ink2_quant_mxfp8_b").ok(),
            flash_attn_tc_q8_b,
            flash_attn_tc_q8_b_i8,
            f32_to_bf16_b: get_fn("ink2_f32_to_bf16_b").ok(),
            ctrl_norm_bf16_b: get_fn("ink2_ctrl_norm_bf16_b").ok(),
            bf16_tc_gemm_b: get_fn("ink2_bf16_tc_gemm_b").ok(),
            ctrl_apply_tc_b: get_fn("ink2_ctrl_apply_tc_b").ok(),
            moe_combine_top8_vec4_b: get_fn("ink2_moe_combine_top8_vec4_b").ok(),
            moe_combine_conv4_b: get_fn("ink2_moe_combine_conv4_b").ok(),
            moe_combine_top8_f16_b: get_fn("ink2_moe_combine_top8_f16_b").ok(),
            depth_mix_multi_b: get_fn("ink2_depth_mix_multi_b").ok(),
            quant_nvfp4_2term_1p_b: get_fn("ink2_quant_nvfp4_2term_1p_b").ok(),
            flash_attn_tc_split_b,
            flash_attn_tc_split_b_i8,
            flash_attn_tc_split80_b,
            flash_attn_split_combine_q8_b: get_fn("ink2_flash_attn_split_combine_q8_b").ok(),
            depth_mix_multi_ctrl_norm_bf16_b: get_fn("ink2_depth_mix_multi_ctrl_norm_bf16_b").ok(),
            depth_mix_inv: get_fn("ink2_depth_mix_inv").ok(),
            pdl_all_marker: get_fn("ink2_pdl_all_marker").ok(),
            ctrl_down_r4_fast: get_fn("ink2_ctrl_down_r4_fast").ok(),
            q8_dp4a_gemm_b8_fast: get_fn("ink2_q8_dp4a_gemm_b8_fast").ok(),
            q8_gemm_c2304_r8_b8: get_fn("ink2_q8_gemm_c2304_r8_b8").ok(),
            q8_gemm_c3072_r8_b8: get_fn("ink2_q8_gemm_c3072_r8_b8").ok(),
            q8_qkv3_r8_b8: get_fn("ink2_q8_qkv3_r8_b8").ok(),
            wo_conv4_save_c3072_r8_b8: get_fn("ink2_wo_conv4_save_c3072_r8_b8").ok(),
            bf16_gemv_router_b8: get_fn("ink2_bf16_gemv_router_b8").ok(),
            router_topk8_groups_par_b: get_fn("ink2_router_topk8_groups_par_b").ok(),
            q8_dp4a_gemm_b_ms4: get_fn("ink2_q8_dp4a_gemm_b_ms4").ok(),
            q8_dp4a_gemm_b_ms8: get_fn("ink2_q8_dp4a_gemm_b_ms8").ok(),
            kv_conv4_prep_cache: get_fn("ink2_kv_conv4_prep_cache").ok(),
            wo_conv4_save_c3072: get_fn("ink2_wo_conv4_save_c3072").ok(),
            build_expert_groups_active_b: get_fn("ink2_build_expert_groups_active_b").ok(),
            router_topk8_groups_b: get_fn("ink2_router_topk8_groups_b").ok(),
            router_topk8_par: get_fn("ink2_router_topk8_par").ok(),
            router_topk8_par_b: get_fn("ink2_router_topk8_par_b").ok(),
            gqa_attn_g1_q8_decode: get_fn("ink2_gqa_attn_g1_q8_decode").ok(),
            gqa_attn_g1_q8_decode_i8: get_fn("ink2_gqa_attn_g1_q8_decode_i8").ok(),
            ctrl_down_r1_256_fast: get_fn("ink2_ctrl_down_r1_256_fast").ok(),
            sc_save_depth_mix_rmsnorm_d_quant_q8_16: get_fn(
                "ink2_sc_save_depth_mix_rmsnorm_d_quant_q8_16",
            )
            .ok(),
            sc_save_depth_mix_inv: get_fn("ink2_sc_save_depth_mix_inv").ok(),
            gqa_attn_split_fused_q8_dec: get_fn("ink2_gqa_attn_split_fused_q8_dec").ok(),
            gqa_attn_split_fused_q8_dec_i8: get_fn("ink2_gqa_attn_split_fused_q8_dec_i8").ok(),
            gqa_attn_split_fused_q8_verify: get_fn("ink2_gqa_attn_split_fused_q8_verify").ok(),
            gqa_attn_split_fused_q8_verify_i8: get_fn("ink2_gqa_attn_split_fused_q8_verify_i8")
                .ok(),
            gqa_attn_split_fused_q8_verify_tc16: get_fn("ink2_gqa_attn_split_fused_q8_verify_tc16")
                .ok(),
            argmax_par_and_inc_pos: get_fn("ink2_argmax_par_and_inc_pos").ok(),
            apply_bitset_mask_f32: get_fn("ink2_apply_bitset_mask_f32").ok(),
            argmax_par_b: get_fn("ink2_argmax_par_b").ok(),
            depth_mix_rmsnorm_f32_quant_q8_64_b: get_fn("ink2_depth_mix_rmsnorm_f32_quant_q8_64_b")
                .ok(),
            rmsnorm_quant_q8_16_2t_b: get_fn("ink2_rmsnorm_quant_q8_16_2t_b").ok(),
            quant_q8_16_2t_b: get_fn("ink2_quant_q8_16_2t_b").ok(),
            depth_mix_rmsnorm_quant_q8_16_2t_b: get_fn("ink2_depth_mix_rmsnorm_quant_q8_16_2t_b")
                .ok(),
            q8_16_2t_gemv_c2304_r1: get_fn("ink2_q8_16_2t_gemv_c2304_r1").ok(),
            q8_16_2t_gemv_c3072_r1: get_fn("ink2_q8_16_2t_gemv_c3072_r1").ok(),
            q8_16_2t_qkv3_gemv_r1: get_fn("ink2_q8_16_2t_qkv3_gemv_r1").ok(),
            wo_conv4_save_q8_16_2t_c3072_r1: get_fn("ink2_wo_conv4_save_q8_16_2t_c3072_r1").ok(),
            q8_16_2t_gemm_c2304_r8_b8: get_fn("ink2_q8_16_2t_gemm_c2304_r8_b8").ok(),
            q8_16_2t_gemm_c3072_r8_b8: get_fn("ink2_q8_16_2t_gemm_c3072_r8_b8").ok(),
            q8_16_2t_qkv3_r8_b8: get_fn("ink2_q8_16_2t_qkv3_r8_b8").ok(),
            wo_conv4_save_q8_16_2t_c3072_r8_b8: get_fn("ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8")
                .ok(),
            gqa_attn_g1_q8_16_2t_decode: get_fn("ink2_gqa_attn_g1_q8_16_2t_decode").ok(),
            gqa_attn_split_fused_q8_16_2t_dec: get_fn("ink2_gqa_attn_split_fused_q8_16_2t_dec")
                .ok(),
            gqa_attn_split_fused_q8_16_2t_verify: get_fn(
                "ink2_gqa_attn_split_fused_q8_16_2t_verify",
            )
            .ok(),
            gqa_attn_split_fused_q8_16_2t_verify_tc16: get_fn(
                "ink2_gqa_attn_split_fused_q8_16_2t_verify_tc16",
            )
            .ok(),
        })
    }

    /// Attach a Native MIT MemT Persistent Memory Sidecar (`inkling2-memt-*.safetensors`)
    /// and optionally load a portable `12.58 MB` `memory_state.safetensors` (`#258`, `v2.2.0`).
    pub fn attach_memt(
        &mut self,
        sidecar_path: &Path,
        state_path: Option<&Path>,
    ) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let mut sidecar = Inkling2MemTSidecarGpu::load(&self.ctx, sidecar_path)?;
        if let Some(sp) = state_path {
            if sp.exists() {
                sidecar.load_state_file(sp)?;
                sidecar.mode = MemTMode::Read;
            }
        }
        self.memt = Some(sidecar);
        // Invalidate any captured decode CUDA graphs so they recapture with MemT active.
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Zero all 8 persistent MemT states (`12.58 MB`) and disable readout until next commit/load.
    pub fn memt_reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        if let Some(memt) = self.memt.as_mut() {
            memt.reset_state()?;
            memt.mode = MemTMode::Off;
            self.decode_graph = None;
            self.decode_graph_short = None;
            self.prefill_graph = None;
        }
        Ok(())
    }

    /// Load a portable `memory_state.safetensors` into the attached MemT sidecar and enable Read mode.
    pub fn memt_load_state(&mut self, path: &Path) -> Result<(), String> {
        self.ctx.bind_current()?;
        let memt = self
            .memt
            .as_mut()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
        memt.load_state_file(path)?;
        memt.mode = MemTMode::Read;
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Save the current MemT persistent memory state to `memory_state.safetensors` (`12.58 MB`).
    pub fn memt_save_state(&self, path: &Path) -> Result<(), String> {
        self.ctx.bind_current()?;
        let memt = self
            .memt
            .as_ref()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
        memt.save_state_file(path)
    }

    /// Enable or disable MemT readout (`Read` vs `Off`) without losing stored state.
    pub fn memt_set_read_enabled(&mut self, enabled: bool) {
        if let Some(memt) = self.memt.as_mut() {
            let next_mode = if enabled && memt.has_state {
                MemTMode::Read
            } else {
                MemTMode::Off
            };
            if memt.mode != next_mode {
                memt.mode = next_mode;
                self.decode_graph = None;
                self.decode_graph_short = None;
                self.prefill_graph = None;
            }
        }
    }

    /// Commit `tokens` into all 8 MemT persistent memory states using `sleep_passes` (>= 1;
    /// `2` = 2-pass Sleep Consolidation: Pass 0 `Commit`, Pass 1..K-1 `CommitRead`), then
    /// clear KV cache (`reset()`) and switch to `MemTMode::Read` for pure Zero-History recall.
    pub fn memt_commit_tokens(
        &mut self,
        tokens: &[u32],
        sleep_passes: usize,
        reset_first: bool,
        max_decay: f32,
        max_head_norm: f32,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        {
            let memt = self
                .memt
                .as_mut()
                .ok_or_else(|| "MemT sidecar is not attached".to_string())?;
            if reset_first {
                memt.reset_state()?;
            }
            memt.max_decay = max_decay;
            memt.max_head_norm = max_head_norm;
        }
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;

        let passes = sleep_passes.max(1);
        for p in 0..passes {
            if let Some(memt) = self.memt.as_mut() {
                if p == 0 {
                    memt.mode = MemTMode::Commit;
                } else {
                    memt.has_state = true;
                    memt.mode = MemTMode::CommitRead;
                }
            }
            self.reset()?;
            let _ = self.prefill_tokens(tokens)?;
            self.ctx.sync_compute()?;
        }

        if let Some(memt) = self.memt.as_mut() {
            memt.has_state = true;
            memt.mode = MemTMode::Read;
            memt.max_decay = 1.0;
            memt.max_head_norm = 0.0;
        }
        self.reset()?;
        self.decode_graph = None;
        self.decode_graph_short = None;
        self.prefill_graph = None;
        Ok(())
    }

    /// Stage-1 Neural Write-Gate probe (`wg_max, wg_mean`) over `tokens[pre_len..pre_len+txt_len]`
    /// with zero delta-rule state mutation. Clears KV cache afterward.
    pub fn memt_probe_write_gate(
        &mut self,
        tokens: &[u32],
        pre_len: usize,
        txt_len: usize,
    ) -> Result<(f32, f32), String> {
        if tokens.is_empty() {
            return Ok((0.0, 0.0));
        }
        self.ctx.bind_current()?;
        let prev_mode = self
            .memt
            .as_ref()
            .ok_or_else(|| "MemT sidecar is not attached".to_string())?
            .mode;
        if let Some(memt) = self.memt.as_mut() {
            memt.mode = MemTMode::ProbeWg;
            memt.ensure_scratch(tokens.len())?;
        }
        self.reset()?;
        let _ = self.prefill_tokens(tokens)?;
        let scores = self
            .memt
            .as_ref()
            .unwrap()
            .read_wg_scores(tokens.len(), pre_len, txt_len)?;
        if let Some(memt) = self.memt.as_mut() {
            memt.mode = prev_mode;
        }
        self.reset()?;
        Ok(scores)
    }

    /// Apply a packed `uint32_t` grammar allow-bitset (`~25 KB`, 32x smaller than `f32[VOCAB]`)
    /// directly onto `d_logits` on GPU (`0-ULP` for allowed tokens, `-inf` for disallowed, `#454`).
    pub fn apply_grammar_bitset(&self, bitset: &crate::grammar::AllowBitset) -> Result<(), String> {
        let Some(f_mask) = self.fns.apply_bitset_mask_f32 else {
            return Err("ink2_apply_bitset_mask_f32 kernel not present in CUDA module".into());
        };
        let words = bitset.as_u32_slice();
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let d_bits = DeviceBuf::from_host_bytes(&self.ctx, bytes)?;
        let mut p_logits = self.d_logits.ptr;
        let mut p_bits = d_bits.ptr;
        let mut v_sz = bitset.n_vocab().min(VOCAB) as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_logits as *mut _) as *mut c_void,
            (&mut p_bits as *mut _) as *mut c_void,
            (&mut v_sz as *mut _) as *mut c_void,
        ];
        let gx = (v_sz as u32).div_ceil(256);
        self.launch(self.ctx.compute_stream, f_mask, (gx, 1), 256, &mut args)?;
        self.ctx.sync_compute()
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        self.host_pos = 0;
        self.logits_dirty.set(false);
        self.spec_drafted_total = 0;
        self.spec_accepted_total = 0;
        self.spec_copy_rounds = 0;
        self.spec_verify_steps = 0;
        if let Some(ref mut d) = self.drafter {
            d.reset();
        }
        if let Some(ref mut d) = self.dflash2 {
            d.reset();
        }
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().reset_seq(self.cur_seq);
        }
        self.draft_sel[self.cur_seq] = DraftSel::default();
        unsafe {
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(self.d_pos.ptr, 0, 4),
                "zero pos",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(self.d_global_pos.ptr, 0, 4),
                "zero global_pos",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(
                    self.d_sync_counters.ptr,
                    0,
                    self.d_sync_counters.byte_len,
                ),
                "zero sync counters",
            )?;
            check_cu(
                (self.ctx.api.cuMemsetD8_v2)(
                    self.conv_history.ptr
                        + (self.cur_seq * self.conv_history.byte_len / self.n_seqs) as u64,
                    0,
                    self.conv_history.byte_len / self.n_seqs,
                ),
                "zero convolution histories",
            )?;
            check_cu(
                (self.ctx.api.cuStreamSynchronize)(core::ptr::null_mut()),
                "sync default stream",
            )?;
        }
        self.ctx.sync_compute()
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_smem(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_smem_3d(
            stream,
            func,
            (grid.0, grid.1, 1),
            block,
            shared_mem_bytes,
            params,
        )
    }

    fn launch_smem_3d(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: u32,
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl_all {
            return launch_pdl_3d(
                &self.ctx,
                stream,
                func,
                grid,
                block,
                shared_mem_bytes,
                params,
            );
        }
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    shared_mem_bytes,
                    stream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                &format!("cuLaunchKernel(grid={grid:?}, block={block}, smem={shared_mem_bytes})"),
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_smem(stream, func, grid, block, 0, params)
    }

    // Uses the ordinary stream ordering at both scratch reuse boundaries. The next
    // projection can overwrite the buffer after its preceding consumer completes.
    fn mxfp8_weight_ptr(
        &self,
        stream: CUstream,
        weight: &TierBuf,
        expert_bytes: usize,
        selected: bool,
    ) -> Result<CUdeviceptr, String> {
        let Some(scratch) = &self.device_codebook_scratch else {
            return Ok(weight.ptr());
        };
        let mut src = weight.ptr();
        let mut dst = scratch.ptr;
        let mut ids = if selected { self.d_sel_ids.ptr } else { 0 };
        let mut words = (expert_bytes / 8) as u32;
        let mut args = [
            (&mut src as *mut _) as *mut c_void,
            (&mut dst as *mut _) as *mut c_void,
            (&mut ids as *mut _) as *mut c_void,
            (&mut words as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns
                .expand_mxfp8_indices
                .ok_or("missing device codebook kernel")?,
            (64, if selected { TOP_K } else { N_EXP } as u32),
            256,
            &mut args,
        )?;
        Ok(dst)
    }

    fn raw_nvfp4_down(
        &self,
        il: usize,
        stream: CUstream,
        weight: &TierBuf,
    ) -> Result<CUdeviceptr, String> {
        self.expand_nvfp4(
            stream,
            weight,
            self.ternary_down_scratch
                .as_ref()
                .filter(|_| self.ternary_down_layers[il]),
            N_EXP * D * FF / 16,
        )
    }

    fn raw_nvfp4_up(&self, stream: CUstream, weight: &TierBuf) -> Result<CUdeviceptr, String> {
        let scratch = self
            .ternary_up_scratch
            .as_ref()
            .filter(|_| matches!(weight, TierBuf::Vram(_)));
        self.expand_nvfp4(stream, weight, scratch, N_EXP * D * FF / 8)
    }

    fn expand_nvfp4(
        &self,
        stream: CUstream,
        weight: &TierBuf,
        scratch: Option<&DeviceBuf>,
        groups: usize,
    ) -> Result<CUdeviceptr, String> {
        let Some(scratch) = scratch else {
            return Ok(weight.ptr());
        };
        let mut src = weight.ptr();
        let mut dst = scratch.ptr;
        let mut count = groups as u32;
        let mut args = [
            (&mut src as *mut _) as *mut c_void,
            (&mut dst as *mut _) as *mut c_void,
            (&mut count as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns
                .expand_ternary_nibbles
                .ok_or("missing ternary expansion kernel")?,
            (4096, 1),
            256,
            &mut args,
        )?;
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_pdl(
        &self,
        stream: CUstream,
        func: CUfunction,
        grid: (u32, u32),
        block: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if self.pdl {
            if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
                let mut attr = CUlaunchAttribute::programmatic_stream_serialization();
                let cfg = CUlaunchConfig {
                    gridDimX: grid.0,
                    gridDimY: grid.1,
                    gridDimZ: 1,
                    blockDimX: block,
                    blockDimY: 1,
                    blockDimZ: 1,
                    sharedMemBytes: 0,
                    _pad0: 0,
                    hStream: stream,
                    attrs: &mut attr,
                    numAttrs: 1,
                    _pad1: 0,
                };
                return unsafe {
                    check_cu(
                        launch_ex(&cfg, func, params.as_mut_ptr(), core::ptr::null_mut()),
                        &format!("cuLaunchKernelEx(grid={grid:?}, block={block})"),
                    )
                };
            }
        }
        self.launch_smem(stream, func, grid, block, 0, params)
    }

    fn enqueue_copy_d(
        &self,
        stream: CUstream,
        src: CUdeviceptr,
        dst: CUdeviceptr,
    ) -> Result<(), String> {
        let mut p_src = src;
        let mut p_dst = dst;
        let mut n = D as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut _) as *mut c_void,
            (&mut p_dst as *mut _) as *mut c_void,
            (&mut n as *mut _) as *mut c_void,
        ];
        self.launch_pdl(stream, self.fns.copy_d, (9, 1), 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_ctrl_n(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        msg_ptr: CUdeviceptr,
        inv_cur_ptr: CUdeviceptr,
        inv_msg_ptr: CUdeviceptr,
        ctrl: &CtrlGpu,
        n_ctrls: u32,
    ) -> Result<(), String> {
        let mut p_cur = cur_ptr;
        let mut p_msg = msg_ptr;
        let mut p_down = ctrl.down.ptr;
        let mut p_g = self.d_ctrl_g.ptr;
        if let (true, Some(f_r1)) = (
            self.ctrl_r1 && inv_cur_ptr != 0 && inv_msg_ptr != 0,
            self.fns.ctrl_down_r1_256_fast,
        ) {
            let mut p_ic = inv_cur_ptr;
            let mut p_im = inv_msg_ptr;
            let mut args_r1: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_ic as *mut _) as *mut c_void,
                (&mut p_im as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_r1, (64, n_ctrls), 256, &mut args_r1)?;
        } else if let (true, Some(f_r4)) = (
            inv_cur_ptr != 0 && inv_msg_ptr != 0,
            self.fns.ctrl_down_r4_fast,
        ) {
            let mut p_ic = inv_cur_ptr;
            let mut p_im = inv_msg_ptr;
            let mut args_r4: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_ic as *mut _) as *mut c_void,
                (&mut p_im as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_r4, (16, n_ctrls), 256, &mut args_r4)?;
        } else {
            let mut args1: [*mut c_void; 4] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.ctrl_down, (64, n_ctrls), 256, &mut args1)?;
        }

        let mut p_gain = ctrl.gain.ptr;
        let mut p_forget = ctrl.forget.ptr;
        if let Some(f_coal) = self.fns.ctrl_apply_coalesced_b {
            let mut b_one = 1i32;
            let mut args2: [*mut c_void; 6] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_gain as *mut _) as *mut c_void,
                (&mut p_forget as *mut _) as *mut c_void,
                (&mut b_one as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_coal, (36, n_ctrls), 64, &mut args2)
        } else {
            let mut args2: [*mut c_void; 5] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut p_gain as *mut _) as *mut c_void,
                (&mut p_forget as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.ctrl_apply, (9, n_ctrls), 256, &mut args2)
        }
    }

    fn enqueue_rmsnorm_quant_q8_64(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        count: u32,
    ) -> Result<(), String> {
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = self.d_act_q8_64.ptr;
        let mut ps = self.d_act_sc_64.ptr;
        let mut args: [*mut c_void; 4] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
        ];
        self.launch_pdl(
            stream,
            self.fns.rmsnorm_quant_q8_64,
            (count, 1),
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_bf16_gemv(
        &self,
        stream: CUstream,
        w_ptr: CUdeviceptr,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        rows: i32,
        cols: i32,
        softcap: f32,
    ) -> Result<(), String> {
        let mut pw = w_ptr;
        let mut px = x_ptr;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = cols;
        let mut sc = softcap;
        let mut args: [*mut c_void; 6] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        // One warp per row either way (bit-identical). Small outputs such as the 128-row router
        // use one warp per CTA so the rows land on different SMs.
        let (grid_x, block) = if rows <= 1024 {
            (rows as u32, 32)
        } else {
            ((rows as u32).div_ceil(8), 256)
        };
        self.launch_pdl(stream, self.fns.bf16_gemv, (grid_x, 1), block, &mut args)
    }

    fn enqueue_quant_q8_64(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        cols: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let mut pq = self.d_act_q8_64.ptr;
        let mut ps = self.d_act_sc_64.ptr;
        let mut args: [*mut c_void; 3] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.quant_q8_64,
            ((cols / 64) as u32, 1),
            64,
            &mut args,
        )
    }

    fn enqueue_quant_q8_16(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.enqueue_quant_q8_groups(
            stream,
            x_ptr,
            self.d_act_q8_16.ptr,
            self.d_act_sc_16.ptr,
            n_vecs,
            cols,
        )
    }

    fn enqueue_quant_q8_groups(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        mut codes: CUdeviceptr,
        mut scales: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let kernel = &self.fns.quant_q8_16;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut codes as *mut _) as *mut c_void,
            (&mut scales as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        let grid = (
            cols.div_ceil(kernel.columns_per_block) as u32,
            n_vecs as u32,
        );
        if kernel.columns_per_block == 128 {
            self.launch_pdl(stream, kernel.function, grid, kernel.threads, &mut args)
        } else {
            self.launch(stream, kernel.function, grid, kernel.threads, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_gemv_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        y_ptr: CUdeviceptr,
        softcap: f32,
    ) -> Result<(), String> {
        self.enqueue_q8_gemv_ptrs(
            stream,
            w.codes.ptr,
            w.scales64.ptr,
            w.cols,
            row_offset,
            rows,
            act_slot,
            y_ptr,
            softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_gemv_ptrs(
        &self,
        stream: CUstream,
        w_codes_ptr: CUdeviceptr,
        w_scales_ptr: CUdeviceptr,
        w_cols: i32,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        y_ptr: CUdeviceptr,
        softcap: f32,
    ) -> Result<(), String> {
        let cols = w_cols as usize;
        assert!(
            cols > 0 && cols.is_multiple_of(64) && cols <= 3072,
            "ink2_q8_dp4a_gemv requires cols in 64..=3072 (multiple of 64), got {cols}"
        );
        let mut pw = w_codes_ptr + (row_offset * cols) as u64;
        let mut pws = w_scales_ptr + (row_offset * (cols / 64) * 4) as u64;
        let mut px = self.d_act_q8_64.ptr + (act_slot * cols) as u64;
        let mut pxs = self.d_act_sc_64.ptr + (act_slot * (cols / 64) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = w_cols;
        let mut sc = softcap;
        let mut args: [*mut c_void; 8] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        let grid_x_16 = (rows as u32).div_ceil(16);
        let grid_x_8 = (rows as u32).div_ceil(8);
        // `wo` (cols 3072) and `wq_all`/`unembed` (cols 2304) have load-hoisted + PDL twins with the same arithmetic.
        let r1_fn_3072 = if self.c3072_r1 {
            self.fns.q8_dp4a_gemv_c3072_r1
        } else {
            None
        };
        let r1_fn_2304 = if self.c3072_r1 && rows <= 16_384 {
            self.fns.q8_dp4a_gemv_c2304_r1
        } else {
            None
        };
        let (f, grid_x, use_pdl) = match (
            cols,
            r1_fn_3072,
            self.fns.q8_dp4a_gemv_c3072,
            r1_fn_2304,
            self.fns.q8_dp4a_gemv_c2304,
        ) {
            (3072, Some(f), _, _, _) => (f, grid_x_8, true),
            (3072, None, Some(f), _, _) => (f, grid_x_16, true),
            (2304, _, _, Some(f), _) => (f, grid_x_8, true),
            (2304, _, _, None, Some(f)) => (f, grid_x_16, true),
            _ => (self.fns.q8_dp4a_gemv, grid_x_16, false),
        };
        if use_pdl {
            self.launch_pdl(stream, f, (grid_x, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (grid_x, 1), 256, &mut args)
        }
    }

    /// Fused G=0 attention + Q8_64 epilogue for this slot's KV format (FP16 or opt-in INT8).
    /// `None` falls back to the unfused attention + separate quantization path.
    /// `staged`: the latency-staged variant for single-token decode and small verify batches
    /// (falls back to the plain kernel when the cubin lacks it).
    fn attn_q8_fn(&self, st: &SlotStateGpu, staged: bool) -> Option<CUfunction> {
        match (st.k_scale.is_some(), staged) {
            (false, false) => self.fns.gqa_rel_sink_attn_q8_b,
            (false, true) => self
                .fns
                .gqa_rel_sink_attn_q8_decode
                .or(self.fns.gqa_rel_sink_attn_q8_b),
            (true, false) => self.fns.gqa_rel_sink_attn_q8_b_i8,
            (true, true) => self
                .fns
                .gqa_rel_sink_attn_q8_decode_i8
                .or(self.fns.gqa_rel_sink_attn_q8_b_i8),
        }
    }

    fn attn_g1_q8_fn(&self, st: &SlotStateGpu) -> Option<CUfunction> {
        if !self.g1_attn {
            return None;
        }
        if st.k_scale.is_some() {
            self.fns.gqa_attn_g1_q8_decode_i8
        } else {
            self.fns.gqa_attn_g1_q8_decode
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_rmsnorm_quant_q8_16_2t_b(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc_ptr: CUdeviceptr,
        count: u32,
        b_len: usize,
        use_pdl: bool,
    ) -> Result<(), String> {
        let f = self
            .fns
            .rmsnorm_quant_q8_16_2t_b
            .ok_or("missing ink2_rmsnorm_quant_q8_16_2t_b")?;
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = out_q8_ptr;
        let mut ps = out_sc_ptr;
        let mut b_i32 = b_len as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (b_len as u32, count), 256, &mut args)
        } else {
            self.launch(stream, f, (b_len as u32, count), 256, &mut args)
        }
    }

    fn enqueue_quant_q8_16_2t_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc_ptr: CUdeviceptr,
        cols: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let f = self
            .fns
            .quant_q8_16_2t_b
            .ok_or("missing ink2_quant_q8_16_2t_b")?;
        let mut px = x_ptr;
        let mut pq = out_q8_ptr;
        let mut ps = out_sc_ptr;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        self.launch(stream, f, ((cols / 64) as u32, b_len as u32), 32, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_16_2t_gemm_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        act_codes_ptr: CUdeviceptr,
        act_scales_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        use_pdl: bool,
    ) -> Result<(), String> {
        let cols = w.cols as usize;
        let (ref codes16, ref scales16) = *w
            .q16
            .as_ref()
            .ok_or("PlanarQ8Gpu missing q16 plane for attn_q8_16")?;
        let f = match cols {
            2304 => self
                .fns
                .q8_16_2t_gemm_c2304_r8_b8
                .ok_or("missing ink2_q8_16_2t_gemm_c2304_r8_b8")?,
            3072 => self
                .fns
                .q8_16_2t_gemm_c3072_r8_b8
                .ok_or("missing ink2_q8_16_2t_gemm_c3072_r8_b8")?,
            _ => return Err(format!("unsupported q8_16_2t cols {cols}")),
        };
        let mut pw = codes16.ptr + (row_offset * cols) as u64;
        let mut pws = scales16.ptr + (row_offset * (cols / 16) * 2) as u64;
        let mut px = act_codes_ptr + (act_slot * b_len * 2 * cols) as u64;
        let mut pxs = act_scales_ptr + (act_slot * b_len * 2 * (cols / 16) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let gx = (rows as u32).div_ceil(8);
        if b_len == 1 {
            let r1_opt = match cols {
                2304 => self.fns.q8_16_2t_gemv_c2304_r1,
                3072 => self.fns.q8_16_2t_gemv_c3072_r1,
                _ => None,
            };
            if let Some(f_r1) = r1_opt {
                let mut args_r1: [*mut c_void; 6] = [
                    (&mut pw as *mut _) as *mut c_void,
                    (&mut pws as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut py as *mut _) as *mut c_void,
                    (&mut r as *mut _) as *mut c_void,
                ];
                return if use_pdl {
                    self.launch_pdl(stream, f_r1, (gx, 1), 256, &mut args_r1)
                } else {
                    self.launch(stream, f_r1, (gx, 1), 256, &mut args_r1)
                };
            }
        }
        let mut b_i32 = b_len as i32;
        let mut ys = y_stride;
        let mut args: [*mut c_void; 8] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
            (&mut ys as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (gx, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (gx, 1), 256, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_16_2t_qkv3(
        &self,
        stream: CUstream,
        l: &LayerGpu,
        act_codes_ptr: CUdeviceptr,
        act_scales_ptr: CUdeviceptr,
        y_q_ptr: CUdeviceptr,
        y_k_ptr: CUdeviceptr,
        y_v_ptr: CUdeviceptr,
        b_len: usize,
        use_pdl: bool,
    ) -> Result<(), String> {
        let f = self
            .fns
            .q8_16_2t_qkv3_r8_b8
            .ok_or("missing ink2_q8_16_2t_qkv3_r8_b8")?;
        let (ref wq_c16, ref wq_s16) = *l.wq_all_q8.q16.as_ref().unwrap();
        let (mut pwk, mut pwks, mut pwv, mut pwvs, kv_rows) = if l.global {
            let (ref kc, ref ks) = *l.wk_glob_q8.as_ref().unwrap().q16.as_ref().unwrap();
            let (ref vc, ref vs) = *l.wv_glob_q8.as_ref().unwrap().q16.as_ref().unwrap();
            (kc.ptr, ks.ptr, vc.ptr, vs.ptr, 1056i32)
        } else {
            (
                wq_c16.ptr + (SWA_K_OFFSET * D) as u64,
                wq_s16.ptr + (SWA_K_OFFSET * (D / 16) * 2) as u64,
                wq_c16.ptr + (SWA_V_OFFSET * D) as u64,
                wq_s16.ptr + (SWA_V_OFFSET * (D / 16) * 2) as u64,
                1024i32,
            )
        };
        let mut pwq = wq_c16.ptr;
        let mut pwqs = wq_s16.ptr;
        let mut px = act_codes_ptr;
        let mut pxs = act_scales_ptr;
        let mut pyq = y_q_ptr;
        let mut pyk = y_k_ptr;
        let mut pyv = y_v_ptr;
        let mut rq = QRGS_ROWS as i32;
        let mut rkv = kv_rows;
        let nb_q = (QRGS_ROWS as u32).div_ceil(8);
        let nb_kv = (kv_rows as u32).div_ceil(8);
        let gx = nb_q + 2 * nb_kv;
        if b_len == 1 {
            if let Some(f_r1) = self.fns.q8_16_2t_qkv3_gemv_r1 {
                let mut args_r1: [*mut c_void; 13] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                ];
                return if use_pdl {
                    self.launch_pdl(stream, f_r1, (gx, 1), 256, &mut args_r1)
                } else {
                    self.launch(stream, f_r1, (gx, 1), 256, &mut args_r1)
                };
            }
        }
        let mut yqs = SWA_ALL_ROWS as i32;
        let mut bi = b_len as i32;
        let mut args: [*mut c_void; 15] = [
            (&mut pwq as *mut _) as *mut c_void,
            (&mut pwqs as *mut _) as *mut c_void,
            (&mut pwk as *mut _) as *mut c_void,
            (&mut pwks as *mut _) as *mut c_void,
            (&mut pwv as *mut _) as *mut c_void,
            (&mut pwvs as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut pyq as *mut _) as *mut c_void,
            (&mut pyk as *mut _) as *mut c_void,
            (&mut pyv as *mut _) as *mut c_void,
            (&mut rq as *mut _) as *mut c_void,
            (&mut rkv as *mut _) as *mut c_void,
            (&mut yqs as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
        ];
        if use_pdl {
            self.launch_pdl(stream, f, (gx, 1), 256, &mut args)
        } else {
            self.launch(stream, f, (gx, 1), 256, &mut args)
        }
    }

    /// A GPU drafter (DSpark or DFlash 2) consumes the target taps, so the paths that capture
    /// them (tap buffers, unfused final norm) must stay on.
    pub fn has_neural_drafter(&self) -> bool {
        self.drafter.is_some() || self.dflash2.is_some()
    }

    fn has_short_decode_regime(&self) -> bool {
        self.short_unsplit_attn
            && self.ms_rows.get() == 0
            && ((self.attn_split_g_decode == 0 && self.attn_split_g_decode_global == 0)
                || !self.enable_cuda_graph
                || self.decode_graph_short.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_gqa_attn_split_impl(
        &self,
        stream: CUstream,
        qrgs_ptr: CUdeviceptr,
        qrgs_stride: i32,
        rel_proj_ptr: CUdeviceptr,
        k_cache_ptr: CUdeviceptr,
        v_cache_ptr: CUdeviceptr,
        kv_scale_ptrs: (CUdeviceptr, CUdeviceptr),
        kv_cap: i32,
        is_global: i32,
        attn_out_ptr: CUdeviceptr,
        out_q8_ptr: CUdeviceptr,
        out_sc64_ptr: CUdeviceptr,
        b_len: usize,
        ms_seq: Option<(u64, u64)>,
        use_q8_16_2t: bool,
        memt_read_active: bool,
    ) -> Result<(), String> {
        let mut pqrgs = qrgs_ptr;
        let mut qstride = qrgs_stride;
        let mut prp = rel_proj_ptr;
        let mut pkc = k_cache_ptr;
        let mut pvc = v_cache_ptr;
        let (mut pks, mut pvs) = kv_scale_ptrs;
        let mut ppos = self.pos_ptr_for_slot(is_global != 0);
        let mut cap = kv_cap;
        let mut ig = is_global;
        // Decode / verify rows may use their own split count (see `attn_split_g_decode` and
        // `attn_split_g_decode_global`); decode and verify always agree, so spec 0 == spec K.
        let g_dec = if is_global != 0 {
            self.attn_split_g_decode_global
        } else {
            self.attn_split_g_decode
        };
        let decode_rows = self.small_rows(b_len) && g_dec > 0 && g_dec != self.attn_split_g;
        let g_split = if decode_rows {
            g_dec
        } else {
            self.attn_split_g
        };
        let (mut pml, mut po) = if decode_rows {
            (self.d_dec_part_ml.ptr, self.d_dec_part_o.ptr)
        } else {
            (
                self.prefill.d_attn_part_ml.ptr,
                self.prefill.d_attn_part_o.ptr,
            )
        };
        let mut split_args: [*mut c_void; 12] = [
            (&mut pqrgs as *mut _) as *mut c_void,
            (&mut qstride as *mut _) as *mut c_void,
            (&mut prp as *mut _) as *mut c_void,
            (&mut pkc as *mut _) as *mut c_void,
            (&mut pvc as *mut _) as *mut c_void,
            (&mut pks as *mut _) as *mut c_void,
            (&mut pvs as *mut _) as *mut c_void,
            (&mut ppos as *mut _) as *mut c_void,
            (&mut cap as *mut _) as *mut c_void,
            (&mut ig as *mut _) as *mut c_void,
            (&mut pml as *mut _) as *mut c_void,
            (&mut po as *mut _) as *mut c_void,
        ];
        let g_u32 = g_split as u32;
        let split_fn = if pks != 0 {
            self.fns
                .gqa_attn_split_i8
                .ok_or("LEANSONIC_KV=int8 requires a cubin with ink2_gqa_attn_split_i8")?
        } else if b_len <= MAX_SPEC_TOKENS {
            // Decode / verify rows: pipelined FP16 loop (same arithmetic as the prefill kernel).
            self.fns
                .gqa_attn_split_dec
                .unwrap_or(self.fns.gqa_attn_split.unwrap())
        } else {
            self.fns.gqa_attn_split.unwrap()
        };
        if let Some((seq_kv_bytes, seq_scale_bytes)) = ms_seq {
            // Multi-sequence round (#107): per-row `{pos, seq}` table, caches of sequence 0.
            ppos = if is_global != 0 && self.basin_kv.is_some() {
                self.d_ms_global_rows.ptr
            } else {
                self.ms_rows.get()
            };
            let mut skb = seq_kv_bytes as i64;
            let mut ssf = (seq_scale_bytes / 4) as i32;
            let mut ms_args: [*mut c_void; 14] = [
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut prp as *mut _) as *mut c_void,
                (&mut pkc as *mut _) as *mut c_void,
                (&mut pvc as *mut _) as *mut c_void,
                (&mut pks as *mut _) as *mut c_void,
                (&mut pvs as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut cap as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut skb as *mut _) as *mut c_void,
                (&mut ssf as *mut _) as *mut c_void,
            ];
            let f = if pks != 0 {
                self.fns.gqa_attn_split_i8_ms
            } else {
                self.fns.gqa_attn_split_dec_ms
            }
            .ok_or("cubin lacks the multi-sequence split attention kernels")?;
            self.launch(stream, f, ((8 * b_len) as u32, g_u32), 256, &mut ms_args)?;
            let f_comb = self
                .fns
                .gqa_attn_combine_q8_dyn_ms
                .ok_or("cubin lacks ink2_gqa_attn_combine_q8_dyn_ms")?;
            let mut gi = g_split as i32;
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 9] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            return self.launch(stream, f_comb, (24, b_len as u32), 128, &mut comb_args);
        }
        if b_len <= MAX_SPEC_TOKENS && self.split_fused_attn {
            let eff_pos_for_g = if is_global != 0 {
                if let Some(ref bkv) = self.basin_kv {
                    bkv.borrow().global_eff_pos[self.cur_seq]
                } else {
                    self.host_pos
                }
            } else {
                self.host_pos
            };
            let fused_g = if b_len > 1 {
                let max_n = eff_pos_for_g + b_len;
                let max_total = if is_global != 0 {
                    max_n
                } else {
                    max_n.min(EXTENT)
                };
                g_u32.min(max_total.div_ceil(64).max(1) as u32)
            } else {
                g_u32
            };
            let max_n_verify = eff_pos_for_g + b_len;
            let kv_elem_bytes = if pks != 0 { 1usize } else { 2usize };
            let global_kv_bytes = max_n_verify * N_KV * (2 * HD) * kv_elem_bytes;
            let l2_thresh = if b_len > 8 {
                self.ctx.l2_cache_bytes / 4
            } else {
                2 * self.ctx.l2_cache_bytes
            };
            let l2_over_threshold = match std::env::var("LEANSONIC_SINGLE_SWEEP_MIN_CTX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
            {
                Some(min_ctx) => max_n_verify > min_ctx,
                None => global_kv_bytes > l2_thresh,
            };
            if b_len > 1 && is_global != 0 && self.single_sweep_verify_gqa && l2_over_threshold {
                if b_len > 4
                    && pks == 0
                    && !std::env::var("LEANSONIC_NO_VERIFY_TC16").is_ok_and(|v| v == "1")
                {
                    let tc16_fn = if use_q8_16_2t {
                        self.fns.gqa_attn_split_fused_q8_16_2t_verify_tc16
                    } else {
                        self.fns.gqa_attn_split_fused_q8_verify_tc16
                    };
                    if let Some(f_tc16) = tc16_fn {
                        let mut blen_i32 = b_len as i32;
                        let mut pdone = self.d_sync_counters.ptr;
                        let mut pq8 = out_q8_ptr;
                        let mut psc = out_sc64_ptr;
                        let mut tc16_args: [*mut c_void; 13] = [
                            (&mut pqrgs as *mut _) as *mut c_void,
                            (&mut qstride as *mut _) as *mut c_void,
                            (&mut prp as *mut _) as *mut c_void,
                            (&mut pkc as *mut _) as *mut c_void,
                            (&mut pvc as *mut _) as *mut c_void,
                            (&mut ppos as *mut _) as *mut c_void,
                            (&mut cap as *mut _) as *mut c_void,
                            (&mut blen_i32 as *mut _) as *mut c_void,
                            (&mut pml as *mut _) as *mut c_void,
                            (&mut po as *mut _) as *mut c_void,
                            (&mut pdone as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                        ];
                        return self.launch_pdl(stream, f_tc16, (8, fused_g), 192, &mut tc16_args);
                    }
                }
                let verify_fn = if use_q8_16_2t {
                    self.fns.gqa_attn_split_fused_q8_16_2t_verify
                } else if pks != 0 {
                    self.fns.gqa_attn_split_fused_q8_verify_i8
                } else {
                    self.fns.gqa_attn_split_fused_q8_verify
                };
                if let Some(f_verify) = verify_fn {
                    let mut blen_i32 = b_len as i32;
                    let mut pdone = self.d_sync_counters.ptr;
                    let mut pq8 = out_q8_ptr;
                    let mut psc = out_sc64_ptr;
                    let mut verify_args: [*mut c_void; 16] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut blen_i32 as *mut _) as *mut c_void,
                        (&mut pml as *mut _) as *mut c_void,
                        (&mut po as *mut _) as *mut c_void,
                        (&mut pdone as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    let b_groups = b_len.div_ceil(4) as u32;
                    return self.launch_pdl(
                        stream,
                        f_verify,
                        (8 * b_groups, fused_g),
                        256,
                        &mut verify_args,
                    );
                }
            }
            let fused_fn = if use_q8_16_2t {
                self.fns.gqa_attn_split_fused_q8_16_2t_dec
            } else if pks != 0 {
                self.fns.gqa_attn_split_fused_q8_dec_i8
            } else {
                self.fns.gqa_attn_split_fused_q8_dec
            };
            if let Some(f_fused) = fused_fn {
                let mut pdone = self.d_sync_counters.ptr;
                let mut pq8 = out_q8_ptr;
                let mut psc = out_sc64_ptr;
                let mut fused_args: [*mut c_void; 15] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pml as *mut _) as *mut c_void,
                    (&mut po as *mut _) as *mut c_void,
                    (&mut pdone as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                return self.launch_pdl(
                    stream,
                    f_fused,
                    ((8 * b_len) as u32, fused_g),
                    256,
                    &mut fused_args,
                );
            }
        }
        if b_len == 1 {
            self.launch_pdl(stream, split_fn, (8, g_u32), 256, &mut split_args)?;
        } else {
            self.launch(
                stream,
                split_fn,
                ((8 * b_len) as u32, g_u32),
                256,
                &mut split_args,
            )?;
        }
        let mut gi = g_split as i32;
        if use_q8_16_2t || memt_read_active {
            let mut pout = attn_out_ptr;
            let mut comb_args: [*mut c_void; 6] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                self.fns.gqa_attn_combine.unwrap(),
                (24, b_len as u32),
                128,
                &mut comb_args,
            )?;
            if memt_read_active {
                self.memt
                    .as_ref()
                    .unwrap()
                    .add_readout_to_attn_out(stream, attn_out_ptr, b_len)?;
            }
            if use_q8_16_2t {
                return self.enqueue_quant_q8_16_2t_b(
                    stream,
                    attn_out_ptr,
                    out_q8_ptr,
                    out_sc64_ptr,
                    3072,
                    b_len,
                );
            } else if b_len == 1 {
                return self.enqueue_quant_q8_64(stream, attn_out_ptr, 3072);
            } else {
                return self.enqueue_quant_q8_64_b(stream, attn_out_ptr, 3072, b_len);
            }
        }
        if let Some(f_comb_dyn) = self.fns.gqa_attn_combine_q8_dyn {
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 9] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            if b_len == 1 {
                self.launch_pdl(stream, f_comb_dyn, (24, 1), 128, &mut comb_args)
            } else {
                self.launch(stream, f_comb_dyn, (24, b_len as u32), 128, &mut comb_args)
            }
        } else if let Some(f_comb_q8) = self.fns.gqa_attn_combine_q8 {
            let mut pq8 = out_q8_ptr;
            let mut psc = out_sc64_ptr;
            let mut comb_args: [*mut c_void; 7] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            if b_len == 1 {
                self.launch_pdl(stream, f_comb_q8, (24, 1), 128, &mut comb_args)
            } else {
                self.launch(stream, f_comb_q8, (24, b_len as u32), 128, &mut comb_args)
            }
        } else {
            let mut pout = attn_out_ptr;
            let mut comb_args: [*mut c_void; 6] = [
                (&mut pml as *mut _) as *mut c_void,
                (&mut po as *mut _) as *mut c_void,
                (&mut pqrgs as *mut _) as *mut c_void,
                (&mut qstride as *mut _) as *mut c_void,
                (&mut gi as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                self.fns.gqa_attn_combine.unwrap(),
                (24, b_len as u32),
                128,
                &mut comb_args,
            )?;
            if b_len == 1 {
                self.enqueue_quant_q8_64(stream, attn_out_ptr, 3072)
            } else {
                self.enqueue_quant_q8_64_b(stream, attn_out_ptr, 3072, b_len)
            }
        }
    }

    fn enqueue_nvfp4_up(
        &self,
        stream: CUstream,
        w13: &TierBuf,
        s13: &ExpertScalePlane,
        a13: &DeviceBuf,
        use_staging: bool,
    ) -> Result<bool, String> {
        let ternary = self.ternary_up_scratch.is_some() && matches!(w13, TierBuf::Vram(_));
        let fused = if ternary {
            s13.kernels.ternary_up
        } else {
            s13.kernels.nvfp4_dp4a_up_half_q8
        };
        let mut pw13 = if ternary && fused.is_none() {
            self.raw_nvfp4_up(stream, w13)?
        } else {
            w13.ptr()
        };
        let mut ps13 = s13.buffer.ptr;
        let mut pa13 = a13.ptr;
        let mut pxq = self.d_act_q8_16.ptr;
        let mut pxs = self.d_act_sc_16.ptr;
        let mut pids = self.d_sel_ids.ptr;
        if let (TierBuf::Vram(_), Some(f_q8)) = (w13, fused) {
            let mut poq = self.d_moe_q8_16.ptr;
            let mut pos = self.d_moe_sc_16.ptr;
            let mut q8_args: [*mut c_void; 8] = [
                (&mut pw13 as *mut _) as *mut c_void,
                (&mut ps13 as *mut _) as *mut c_void,
                (&mut pa13 as *mut _) as *mut c_void,
                (&mut pxq as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut poq as *mut _) as *mut c_void,
                (&mut pos as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_q8, (72, 8), 512, &mut q8_args)?;
            return Ok(true);
        }
        let mut pact = self.d_moe_act.ptr;
        let mut up_args: [*mut c_void; 7] = [
            (&mut pw13 as *mut _) as *mut c_void,
            (&mut ps13 as *mut _) as *mut c_void,
            (&mut pa13 as *mut _) as *mut c_void,
            (&mut pxq as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut pids as *mut _) as *mut c_void,
            (&mut pact as *mut _) as *mut c_void,
        ];
        const TILE: usize = 192;
        const { assert!(FF.is_multiple_of(TILE)) };
        let scratch = &self.prefill.layer_workspace.pair_output;
        let staged_up = s13
            .kernels
            .nvfp4_staged_up
            .filter(|_| use_staging && scratch.byte_len >= TOP_K * TILE * D);
        if let (TierBuf::HostPinned(_), Some((gather, up))) = (w13, staged_up) {
            // The singleton visit uses dedicated activation buffers. Its prefill
            // workspace is free, and both kernels run on the same compute stream.
            let mut staged = scratch.ptr;
            for channel in (0..FF).step_by(TILE) {
                let mut start = channel as i32;
                let mut copy_args = [
                    (&mut pw13 as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut staged as *mut _) as *mut c_void,
                    (&mut start as *mut _) as *mut c_void,
                ];
                self.launch(stream, gather, (32, TOP_K as u32), 256, &mut copy_args)?;
                let mut tile_args = [
                    (&mut staged as *mut _) as *mut c_void,
                    up_args[1],
                    up_args[2],
                    up_args[3],
                    up_args[4],
                    up_args[5],
                    up_args[6],
                    (&mut start as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    up,
                    ((TILE / 4) as u32, TOP_K as u32),
                    128,
                    &mut tile_args,
                )?;
            }
        } else if let (TierBuf::Vram(_), Some(f_half)) = (w13, s13.kernels.nvfp4_dp4a_up_half) {
            // Reading mapped host weights with half warps regresses PCIe decode.
            self.launch_pdl(stream, f_half, (288, 8), 128, &mut up_args)?;
        } else {
            self.launch(
                stream,
                s13.kernels
                    .nvfp4_dp4a_up_situ
                    .ok_or("row-major NVFP4 gate reader unavailable for these weights")?,
                (288, 8),
                256,
                &mut up_args,
            )?;
        }
        Ok(false)
    }

    /// Host-mapped loads depend on the PCIe link as well as the GPU. Time both
    /// paths on an actual spilled matrix before capturing the decode graph.
    fn select_host_up_staging(&self) -> Result<bool, String> {
        let target =
            self.layers
                .iter()
                .zip(&self.expert_weights)
                .find_map(
                    |(layer, weights)| match (&weights[0], &layer.expert_scales) {
                        (w @ TierBuf::HostPinned(_), ExpertScales::Nvfp4 { s13, a13, .. })
                            if self.use_moe_dp4a
                                && s13.kernels.nvfp4_staged_up.is_some()
                                && self.prefill.layer_workspace.pair_output.byte_len
                                    >= TOP_K * 192 * D =>
                        {
                            Some((w, s13, a13))
                        }
                        _ => None,
                    },
                );
        let Some((w, scales, alpha)) = target else {
            return Ok(false);
        };
        match std::env::var("LEANSONIC_STAGE_HOST_UP").as_deref() {
            Ok("0") => return Ok(false),
            Ok("1") => return Ok(true),
            _ => {}
        }
        let stream = self.ctx.compute_stream;
        let mut times = [std::time::Duration::ZERO; 2];
        // Select distinct experts on both passes. Swapping the order balances warm-up bias.
        for (pass, order) in [[false, true], [true, false]].into_iter().enumerate() {
            let ids: Vec<u8> = (0..TOP_K)
                .flat_map(|k| ((pass * 7 + k * 13) as i32).to_le_bytes())
                .collect();
            self.d_sel_ids.copy_from_host_at(0, &ids)?;
            for mode in order {
                let _ = self.enqueue_nvfp4_up(stream, w, scales, alpha, mode)?;
                self.ctx.sync_compute()?;
                let start = Instant::now();
                for _ in 0..2 {
                    let _ = self.enqueue_nvfp4_up(stream, w, scales, alpha, mode)?;
                }
                self.ctx.sync_compute()?;
                times[mode as usize] += start.elapsed();
            }
        }
        // The first real router overwrites the probe IDs before any expert reads them.
        Ok(times[1].as_secs_f64() < 0.97 * times[0].as_secs_f64())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_visit(
        &self,
        stream: CUstream,
        il: usize,
        slot_idx: usize,
        n_blocks: &mut usize,
        msg_base_ptr: CUdeviceptr,
        msg_inv_base_ptr: CUdeviceptr,
        force_short_attn: bool,
    ) -> Result<(), String> {
        let l = &self.layers[il];
        let st = &self.slots[slot_idx];
        let d_bytes = (D * 4) as u64;
        let has_msgs = msg_base_ptr != 0;
        let distinct_k_v = l.global || has_msgs;
        let norm_count: u32 = if distinct_k_v { 3 } else { 1 };

        // 1–3. Attention inputs `[xq, xk, xv]` + optional Loop Controller + `RMSNorm + Q8_64 / Q8_16_2T Quant`!
        let memt_active_visit =
            l.global && self.memt.as_ref().is_some_and(|m| m.mode != MemTMode::Off);
        let use_attn_q8_16 = self.attn_q8_16 && l.wo_q8.q16.is_some();
        if !has_msgs {
            if let Some(ref aq) = l.attn_query {
                let n_q: u32 = if l.global { 3 } else { 1 };
                let fused_dm_fn = if memt_active_visit {
                    None
                } else if use_attn_q8_16 {
                    self.fns.depth_mix_rmsnorm_quant_q8_16_2t_b
                } else {
                    self.fns.depth_mix_rmsnorm_quant_q8_64_b
                };
                if let Some(f_fused) = fused_dm_fn {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = 1i32;
                    let mut bo = 0i32;
                    let mut bout = 1i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pg = l.norms_packed.ptr;
                    let mut pq8 = self.d_act_q8_64.ptr;
                    let mut psc = self.d_act_sc_64.ptr;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_fused, (n_q, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pout = self.d_inputs.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (n_q, 1), 256, &mut args)?;
                    if use_attn_q8_16 {
                        self.enqueue_rmsnorm_quant_q8_16_2t_b(
                            stream,
                            self.d_inputs.ptr,
                            l.norms_packed.ptr,
                            self.d_act_q8_64.ptr,
                            self.d_act_sc_64.ptr,
                            norm_count,
                            1,
                            true,
                        )?;
                    } else {
                        self.enqueue_rmsnorm_quant_q8_64(
                            stream,
                            self.d_inputs.ptr,
                            l.norms_packed.ptr,
                            norm_count,
                        )?;
                    }
                }
            } else {
                // Layer 0 (`il == 0`): `!l.global && !has_msgs`, quantize `d_cur` directly (`0` `copy_d` launches!)
                debug_assert!(!distinct_k_v);
                if use_attn_q8_16 {
                    self.enqueue_rmsnorm_quant_q8_16_2t_b(
                        stream,
                        self.d_cur.ptr,
                        l.norms_packed.ptr,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        1,
                        1,
                        true,
                    )?;
                } else {
                    self.enqueue_rmsnorm_quant_q8_64(
                        stream,
                        self.d_cur.ptr,
                        l.norms_packed.ptr,
                        1,
                    )?;
                }
            }
        } else {
            let aq = l.attn_query.as_ref().unwrap();
            let n_q: u32 = if l.global { 3 } else { 1 };
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = aq.ptr;
            let mut pout = self.d_inputs.ptr;
            let mut b3 = i32::from(!l.global);
            let inv_cur_ptr = if let Some(f_dmi) = self.fns.depth_mix_inv {
                let mut pinv = self.d_ctrl_inv_cur.ptr;
                let mut args: [*mut c_void; 8] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut pinv as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_dmi, (n_q, 1), 256, &mut args)?;
                self.d_ctrl_inv_cur.ptr
            } else {
                let mut args: [*mut c_void; 7] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.depth_mix, (n_q, 1), 256, &mut args)?;
                0
            };
            self.enqueue_ctrl_n(
                stream,
                self.d_inputs.ptr,
                msg_base_ptr,
                inv_cur_ptr,
                msg_inv_base_ptr,
                l.ctrl3.as_ref().unwrap(),
                3,
            )?;
            if use_attn_q8_16 {
                self.enqueue_rmsnorm_quant_q8_16_2t_b(
                    stream,
                    self.d_inputs.ptr,
                    l.norms_packed.ptr,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    norm_count,
                    1,
                    true,
                )?;
            } else {
                self.enqueue_rmsnorm_quant_q8_64(
                    stream,
                    self.d_inputs.ptr,
                    l.norms_packed.ptr,
                    norm_count,
                )?;
            }
        }

        // Optional MemT Persistent Memory pre-attention hook (8 Global Attention visits only;
        // 0-ULP no-op when `self.memt` is `None` or `MemTMode::Off`).
        let memt_read_active = if l.global {
            if let (Some(memt), Some(m_idx)) =
                (self.memt.as_ref(), memt_slot_for_engine_slot(slot_idx))
            {
                if memt.mode != MemTMode::Off {
                    memt.run_pre_attention(
                        stream,
                        m_idx,
                        self.d_inputs.ptr,
                        l.norms_packed.ptr,
                        1,
                    )?;
                }
                memt.reads_active()
            } else {
                false
            }
        } else {
            false
        };

        let k_raw_ptr: CUdeviceptr;
        let v_raw_ptr: CUdeviceptr;

        if use_attn_q8_16 {
            if !distinct_k_v {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    SWA_ALL_ROWS as i32,
                    0,
                    1,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_qrgs.ptr,
                    SWA_ALL_ROWS as i32,
                    true,
                )?;
                k_raw_ptr = self.d_qrgs.ptr + (SWA_K_OFFSET as u64) * 4;
                v_raw_ptr = self.d_qrgs.ptr + (SWA_V_OFFSET as u64) * 4;
            } else {
                self.enqueue_q8_16_2t_qkv3(
                    stream,
                    l,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_qrgs.ptr,
                    self.d_k_raw.ptr,
                    self.d_v_raw.ptr,
                    1,
                    true,
                )?;
                k_raw_ptr = self.d_k_raw.ptr;
                v_raw_ptr = self.d_v_raw.ptr;
            }
        } else if !distinct_k_v {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                SWA_ALL_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_qrgs.ptr + (SWA_K_OFFSET as u64) * 4;
            v_raw_ptr = self.d_qrgs.ptr + (SWA_V_OFFSET as u64) * 4;
        } else if let Some(f_qkv3) = self.fns.q8_dp4a_qkv3_gemv {
            let (wk_codes, wk_sc, rk, wv_codes, wv_sc, rv) = if l.global {
                let wk = l.wk_glob_q8.as_ref().unwrap();
                let wv = l.wv_glob_q8.as_ref().unwrap();
                (
                    wk.codes.ptr,
                    wk.scales64.ptr,
                    1056i32,
                    wv.codes.ptr,
                    wv.scales64.ptr,
                    1056i32,
                )
            } else {
                (
                    l.wq_all_q8.codes.ptr + (SWA_K_OFFSET * D) as u64,
                    l.wq_all_q8.scales64.ptr + (SWA_K_OFFSET * (D / 64) * 4) as u64,
                    1024i32,
                    l.wq_all_q8.codes.ptr + (SWA_V_OFFSET * D) as u64,
                    l.wq_all_q8.scales64.ptr + (SWA_V_OFFSET * (D / 64) * 4) as u64,
                    1024i32,
                )
            };
            let mut pwq = l.wq_all_q8.codes.ptr;
            let mut pwqs = l.wq_all_q8.scales64.ptr;
            let mut rq = QRGS_ROWS as i32;
            let mut pyq = self.d_qrgs.ptr;
            let mut pwk = wk_codes;
            let mut pwks = wk_sc;
            let mut rk_mut = rk;
            let mut pyk = self.d_k_raw.ptr;
            let mut pwv = wv_codes;
            let mut pwvs = wv_sc;
            let mut rv_mut = rv;
            let mut pyv = self.d_v_raw.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut args: [*mut c_void; 14] = [
                (&mut pwq as *mut _) as *mut c_void,
                (&mut pwqs as *mut _) as *mut c_void,
                (&mut rq as *mut _) as *mut c_void,
                (&mut pyq as *mut _) as *mut c_void,
                (&mut pwk as *mut _) as *mut c_void,
                (&mut pwks as *mut _) as *mut c_void,
                (&mut rk_mut as *mut _) as *mut c_void,
                (&mut pyk as *mut _) as *mut c_void,
                (&mut pwv as *mut _) as *mut c_void,
                (&mut pwvs as *mut _) as *mut c_void,
                (&mut rv_mut as *mut _) as *mut c_void,
                (&mut pyv as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
            ];
            let (f_use, rows_per_cta) = match (self.c3072_r1, self.fns.q8_dp4a_qkv3_gemv_r1) {
                (true, Some(f_r1)) => (f_r1, 8u32),
                _ => (f_qkv3, 16u32),
            };
            let grid_x = (QRGS_ROWS as u32).div_ceil(rows_per_cta)
                + (rk as u32).div_ceil(rows_per_cta)
                + (rv as u32).div_ceil(rows_per_cta);
            self.launch_pdl(stream, f_use, (grid_x, 1), 256, &mut args)?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        } else if l.global {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                QRGS_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                l.wk_glob_q8.as_ref().unwrap(),
                0,
                1056,
                1,
                self.d_k_raw.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                l.wv_glob_q8.as_ref().unwrap(),
                0,
                1056,
                2,
                self.d_v_raw.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        } else {
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                QRGS_ROWS as i32,
                0,
                self.d_qrgs.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                SWA_K_OFFSET,
                1024,
                1,
                self.d_k_raw.ptr,
                0.0,
            )?;
            self.enqueue_q8_gemv_slice_at(
                stream,
                &l.wq_all_q8,
                SWA_V_OFFSET,
                1024,
                2,
                self.d_v_raw.ptr,
                0.0,
            )?;
            k_raw_ptr = self.d_k_raw.ptr;
            v_raw_ptr = self.d_v_raw.ptr;
        }

        // 5 + 6. K/V Short-Conv4 + Q/R/K Clip + V Head-RMSNorm + Log-Scaling + KV Cache Write
        let q_ptr = self.d_qrgs.ptr;
        let r_ptr = q_ptr + 3072 * 4;
        let gate_ptr = r_ptr + 384 * 4;
        let sink_ptr = gate_ptr + 3072 * 4;
        if let (true, Some(f_kv_prep)) = (self.kv_conv_prep, self.fns.kv_conv4_prep_cache) {
            let mut pq = q_ptr;
            let mut pr = r_ptr;
            let mut pkr = k_raw_ptr;
            let mut pwk = l.k_conv4.ptr;
            let mut phk = st.hist_k_at(self.cur_seq);
            let mut pvr = v_raw_ptr;
            let mut pwv = l.v_conv4.ptr;
            let mut phv = st.hist_v_at(self.cur_seq);
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            let mut args: [*mut c_void; 17] = [
                (&mut pq as *mut _) as *mut c_void,
                (&mut pr as *mut _) as *mut c_void,
                (&mut pkr as *mut _) as *mut c_void,
                (&mut pwk as *mut _) as *mut c_void,
                (&mut phk as *mut _) as *mut c_void,
                (&mut pvr as *mut _) as *mut c_void,
                (&mut pwv as *mut _) as *mut c_void,
                (&mut phv as *mut _) as *mut c_void,
                (&mut pqc as *mut _) as *mut c_void,
                (&mut prc as *mut _) as *mut c_void,
                (&mut pkc as *mut _) as *mut c_void,
                (&mut pvc as *mut _) as *mut c_void,
                (&mut pks as *mut _) as *mut c_void,
                (&mut pvs as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut cap as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_kv_prep, (5, 1), 256, &mut args)?;
        } else {
            if let Some(f_kv2) = self.fns.short_conv4_kv2 {
                let mut pk = k_raw_ptr;
                let mut pwk = l.k_conv4.ptr;
                let mut pdk = if l.global { k_raw_ptr + 1024 * 4 } else { 0 };
                let mut phk = st.hist_k_at(self.cur_seq);
                let mut pok = self.d_k_conv.ptr;
                let mut pv = v_raw_ptr;
                let mut pwv = l.v_conv4.ptr;
                let mut pdv = if l.global { v_raw_ptr + 1024 * 4 } else { 0 };
                let mut phv = st.hist_v_at(self.cur_seq);
                let mut pov = self.d_v_conv.ptr;
                let mut hd = i32::from(l.global);
                let mut args: [*mut c_void; 11] = [
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pdk as *mut _) as *mut c_void,
                    (&mut phk as *mut _) as *mut c_void,
                    (&mut pok as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pdv as *mut _) as *mut c_void,
                    (&mut phv as *mut _) as *mut c_void,
                    (&mut pov as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_kv2, (4, 2), 256, &mut args)?;
            } else {
                for (raw_ptr, conv_w, hist_ptr, dst_ptr) in [
                    (
                        k_raw_ptr,
                        l.k_conv4.ptr,
                        st.hist_k_at(self.cur_seq),
                        self.d_k_conv.ptr,
                    ),
                    (
                        v_raw_ptr,
                        l.v_conv4.ptr,
                        st.hist_v_at(self.cur_seq),
                        self.d_v_conv.ptr,
                    ),
                ] {
                    let mut p_cur = raw_ptr;
                    let mut p_w = conv_w;
                    let mut p_dyn = if l.global { raw_ptr + 1024 * 4 } else { 0 };
                    let mut p_hist = hist_ptr;
                    let mut p_out = dst_ptr;
                    let mut p_res: CUdeviceptr = 0;
                    let mut ch = 1024i32;
                    let mut hd = i32::from(l.global);
                    let mut dr = 0i32;
                    let mut args: [*mut c_void; 9] = [
                        (&mut p_cur as *mut _) as *mut c_void,
                        (&mut p_w as *mut _) as *mut c_void,
                        (&mut p_dyn as *mut _) as *mut c_void,
                        (&mut p_hist as *mut _) as *mut c_void,
                        (&mut p_out as *mut _) as *mut c_void,
                        (&mut p_res as *mut _) as *mut c_void,
                        (&mut ch as *mut _) as *mut c_void,
                        (&mut hd as *mut _) as *mut c_void,
                        (&mut dr as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.short_conv4, (4, 1), 256, &mut args)?;
                }
            }

            let mut pq = q_ptr;
            let mut pr = r_ptr;
            let mut pk = self.d_k_conv.ptr;
            let mut pv = self.d_v_conv.ptr;
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            let mut args: [*mut c_void; 13] = [
                (&mut pq as *mut _) as *mut c_void,
                (&mut pr as *mut _) as *mut c_void,
                (&mut pk as *mut _) as *mut c_void,
                (&mut pv as *mut _) as *mut c_void,
                (&mut pqc as *mut _) as *mut c_void,
                (&mut prc as *mut _) as *mut c_void,
                (&mut pkc as *mut _) as *mut c_void,
                (&mut pvc as *mut _) as *mut c_void,
                (&mut pks as *mut _) as *mut c_void,
                (&mut pvs as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut cap as *mut _) as *mut c_void,
                (&mut ig as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, self.fns.prep_qkv_and_cache, (5, 1), 256, &mut args)?;
        }

        // 7. GQA Relative-Bias + Sink Attention + In-Register `Q8_64` Epilogue!
        let g_dec = if force_short_attn {
            0
        } else if l.global {
            self.attn_split_g_decode_global
        } else {
            self.attn_split_g_decode
        };
        if g_dec == 0 {
            let q8_opt = if memt_read_active {
                None
            } else if use_attn_q8_16 {
                if self.g1_attn {
                    self.fns.gqa_attn_g1_q8_16_2t_decode.map(|f| (f, 8u32))
                } else {
                    None
                }
            } else {
                let g1_opt = self.attn_g1_q8_fn(st).map(|f| (f, 8u32));
                g1_opt.or_else(|| self.attn_q8_fn(st, true).map(|f| (f, 24u32)))
            };
            if let Some((f_attn_q8, attn_ctas)) = q8_opt {
                let mut pqrgs = self.d_qrgs.ptr;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pq8 = self.d_act_q8_64.ptr;
                let mut psc = self.d_act_sc_64.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_attn_q8, (attn_ctas, 1), 256, &mut args)?;
            } else {
                let mut pq = q_ptr;
                let mut pr = r_ptr;
                let mut pg = gate_ptr;
                let mut ps = sink_ptr;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pout = self.d_attn_out.ptr;
                let mut args: [*mut c_void; 13] = [
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pr as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut ps as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.gqa_rel_sink_attn, (24, 1), 256, &mut args)?;
                if memt_read_active {
                    self.memt.as_ref().unwrap().add_readout_to_attn_out(
                        stream,
                        self.d_attn_out.ptr,
                        1,
                    )?;
                }
                if use_attn_q8_16 {
                    self.enqueue_quant_q8_16_2t_b(
                        stream,
                        self.d_attn_out.ptr,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        3072,
                        1,
                    )?;
                } else {
                    self.enqueue_quant_q8_64(stream, self.d_attn_out.ptr, 3072)?;
                }
            }
        } else {
            self.enqueue_gqa_attn_split_impl(
                stream,
                self.d_qrgs.ptr,
                SWA_ALL_ROWS as i32,
                l.rel_proj.ptr,
                st.k_at(self.cur_seq),
                st.v_at(self.cur_seq),
                st.kv_scale_ptrs_at(self.cur_seq),
                st.kv_cap as i32,
                i32::from(l.global),
                self.d_attn_out.ptr,
                self.d_act_q8_64.ptr,
                self.d_act_sc_64.ptr,
                1,
                None,
                use_attn_q8_16,
                memt_read_active,
            )?;
        }

        // 8. `wo` Planar `Q8_64 / Q8_16_2T` `__dp4a` Projection + `attn_sconv` (+ fused block-start save!)
        let is_block_start = il.is_multiple_of(6);
        let save_blk_ptr = if is_block_start {
            let blk_dst = self.d_blocks.ptr + (*n_blocks as u64) * d_bytes;
            *n_blocks += 1;
            blk_dst
        } else {
            0
        };
        let wants_mlp_q8_16 =
            matches!(l.expert_scales, ExpertScales::Nvfp4 { .. }) && self.use_moe_dp4a;
        let can_fuse_sc_save = self.sc_save_fuse
            && ((!has_msgs && self.fns.sc_save_depth_mix_rmsnorm_d_quant_q8_16.is_some())
                || (has_msgs && self.fns.sc_save_depth_mix_inv.is_some()));
        let mut sc_save_deferred = false;
        if let (true, false, true, Some(f_wo_r1)) = (
            use_attn_q8_16,
            can_fuse_sc_save,
            self.solo_wo_conv_q16,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r1,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_wo_r1, ((D / 8) as u32, 1), 256, &mut args)?;
        } else if let (true, false, true, Some(f_wo_q16)) = (
            use_attn_q8_16,
            can_fuse_sc_save,
            self.solo_wo_conv_q16,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r8_b8,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq: CUdeviceptr = 0;
            let mut bi = 1i32;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 11] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut pseq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_wo_q16, ((D / 8) as u32, 1), 256, &mut args)?;
        } else if let (false, true, Some(f_wo_conv)) = (
            use_attn_q8_16,
            self.solo_conv_fuse,
            self.fns.wo_conv4_save_c3072,
        ) {
            let mut pw = l.wo_q8.codes.ptr;
            let mut pws = l.wo_q8.scales64.ptr;
            let mut px = self.d_act_q8_64.ptr;
            let mut pxs = self.d_act_sc_64.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 9] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_wo_conv, (144, 1), 256, &mut args)?;
        } else {
            if use_attn_q8_16 {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wo_q8,
                    0,
                    D as i32,
                    0,
                    1,
                    self.d_act_q8_64.ptr,
                    self.d_act_sc_64.ptr,
                    self.d_wo_out.ptr,
                    D as i32,
                    true,
                )?;
            } else {
                self.enqueue_q8_gemv_slice_at(
                    stream,
                    &l.wo_q8,
                    0,
                    D as i32,
                    0,
                    self.d_wo_out.ptr,
                    0.0,
                )?;
            }
            if can_fuse_sc_save {
                sc_save_deferred = true;
            } else if let Some(f_sc_save) = self.fns.short_conv4_save {
                let mut p_cur = self.d_wo_out.ptr;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.d_cur.ptr;
                let mut p_res = if is_block_start { 0 } else { self.d_cur.ptr };
                let mut p_save = save_blk_ptr;
                let mut ch = D as i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 10] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut p_save as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_sc_save, (9, 1), 256, &mut args)?;
            } else {
                if save_blk_ptr != 0 {
                    self.enqueue_copy_d(stream, self.d_cur.ptr, save_blk_ptr)?;
                }
                let mut p_cur = self.d_wo_out.ptr;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.d_cur.ptr;
                let mut p_res = if is_block_start { 0 } else { self.d_cur.ptr };
                let mut ch = D as i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 9] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.short_conv4, (9, 1), 256, &mut args)?;
            }
        }

        // 9. Fused MLP Prologue (`depth_mix + rmsnorm_d + quant_q8_16` when `!has_msgs`)
        let mut mlp_h_ready = false;
        let mut mlp_q8_16_ready = false;
        if sc_save_deferred && !has_msgs {
            let f_sc_mlp = self.fns.sc_save_depth_mix_rmsnorm_d_quant_q8_16.unwrap();
            let mut pwo = self.d_wo_out.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.d_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut dr = i32::from(!is_block_start);
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pq = l.mlp_query.ptr;
            let mut pg = l.mlp_norm.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut dq = i32::from(wants_mlp_q8_16);
            let mut pq8 = self.d_act_q8_16.ptr;
            let mut psc = self.d_act_sc_16.ptr;
            let mut args: [*mut c_void; 14] = [
                (&mut pwo as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pg as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut dq as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_sc_mlp, (1, 1), 256, &mut args)?;
            mlp_h_ready = true;
            mlp_q8_16_ready = wants_mlp_q8_16;
        } else if !has_msgs {
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.d_blocks.ptr;
                let mut nb = *n_blocks as i32;
                let mut sb = 1i32;
                let mut bo = 0i32;
                let mut pc = self.d_cur.ptr;
                let mut ac = 1i32;
                let mut pq = l.mlp_query.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.d_mlp_h.ptr;
                let mut dq = i32::from(wants_mlp_q8_16);
                let mut pq8 = self.d_act_q8_16.ptr;
                let mut psc = self.d_act_sc_16.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut dq as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_mlp_fused, (1, 1), 256, &mut args)?;
                mlp_h_ready = true;
                mlp_q8_16_ready = wants_mlp_q8_16;
            }
        }
        if !mlp_h_ready {
            let mut pb = self.d_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = l.mlp_query.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut b3 = 0i32;
            let inv_cur_ptr = if sc_save_deferred && has_msgs {
                let f_sc_dmi = self.fns.sc_save_depth_mix_inv.unwrap();
                let mut pwo = self.d_wo_out.ptr;
                let mut pwc = l.attn_conv4.ptr;
                let mut phist = st.hist_attn_at(self.cur_seq);
                let mut psave = save_blk_ptr;
                let mut dr = i32::from(!is_block_start);
                let mut pinv = self.d_ctrl_inv_cur.ptr;
                let mut args: [*mut c_void; 11] = [
                    (&mut pwo as *mut _) as *mut c_void,
                    (&mut pwc as *mut _) as *mut c_void,
                    (&mut phist as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut psave as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut pinv as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_sc_dmi, (1, 1), 256, &mut args)?;
                self.d_ctrl_inv_cur.ptr
            } else if has_msgs {
                if let Some(f_dmi) = self.fns.depth_mix_inv {
                    let mut pinv = self.d_ctrl_inv_cur.ptr;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut pinv as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_dmi, (1, 1), 256, &mut args)?;
                    self.d_ctrl_inv_cur.ptr
                } else {
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                    0
                }
            } else {
                let mut args: [*mut c_void; 7] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                0
            };
            if has_msgs {
                let mlp_inv_msg = if msg_inv_base_ptr != 0 {
                    msg_inv_base_ptr + 3 * 4
                } else {
                    0
                };
                self.enqueue_ctrl_n(
                    stream,
                    self.d_mlp_h.ptr,
                    msg_base_ptr + 3 * d_bytes,
                    inv_cur_ptr,
                    mlp_inv_msg,
                    l.ctrl_mlp.as_ref().unwrap(),
                    1,
                )?;
            }
            if wants_mlp_q8_16 {
                if let Some(f_rn_q8) = self.fns.rmsnorm_d_quant_q8_16_b {
                    let mut pin = self.d_mlp_h.ptr;
                    let mut pg = l.mlp_norm.ptr;
                    let mut pout = self.d_mlp_h.ptr;
                    let mut pq8 = self.d_act_q8_16.ptr;
                    let mut psc = self.d_act_sc_16.ptr;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_rn_q8, (1, 1), 256, &mut args)?;
                    mlp_q8_16_ready = true;
                }
            }
            if !mlp_q8_16_ready {
                let mut pin = self.d_mlp_h.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.d_mlp_h.ptr;
                let mut hg = 1i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut args)?;
            }
        }

        // 10. Exact BF16 Router + Warp-Butterfly TopK8 + Wide `uint4` Full-GPU MoE!
        if let (true, Some(f_rg)) = (self.fuse_router, self.fns.router_gemv_topk8) {
            let mut pw = l.router_w.ptr;
            let mut px = self.d_mlp_h.ptr;
            let mut pl = self.d_router_logits.ptr;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.d_sel_ids.ptr;
            let mut pwts = self.d_sel_wts.ptr;
            let mut pdone = self.d_router_done.ptr;
            let mut args: [*mut c_void; 7] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pdone as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_rg, (N_EXP as u32, 1), 32, &mut args)?;
        } else {
            self.enqueue_bf16_gemv(
                stream,
                l.router_w.ptr,
                self.d_mlp_h.ptr,
                self.d_router_logits.ptr,
                N_EXP as i32,
                D as i32,
                0.0,
            )?;
            let mut pl = self.d_router_logits.ptr;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.d_sel_ids.ptr;
            let mut pwts = self.d_sel_wts.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
            ];
            if let (true, Some(f_par)) = (self.par_topk, self.fns.router_topk8_par) {
                self.launch_pdl(stream, f_par, (1, 1), 512, &mut args)?;
            } else {
                self.launch_pdl(stream, self.fns.router_topk8, (1, 1), 32, &mut args)?;
            }
        }

        let [w13, w2] = &self.expert_weights[il];
        let mut mlp_conv_done = false;
        match &l.expert_scales {
            ExpertScales::Nvfp4 { s13, a13, s2, a2 } => {
                if self.use_moe_dp4a {
                    if !mlp_q8_16_ready {
                        self.enqueue_quant_q8_16(stream, self.d_mlp_h.ptr, 1, D)?;
                    }
                    let q8_fused =
                        self.enqueue_nvfp4_up(stream, w13, s13, a13, self.stage_host_up)?;
                    let (mut pxq, mut pxs) = if q8_fused {
                        (self.d_moe_q8_16.ptr, self.d_moe_sc_16.ptr)
                    } else {
                        self.enqueue_quant_q8_16(stream, self.d_moe_act.ptr, TOP_K, FF)?;
                        (self.d_act_q8_16.ptr, self.d_act_sc_16.ptr)
                    };
                    let mut pids = self.d_sel_ids.ptr;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut pwts = self.d_sel_wts.ptr;
                    let allow_xw = self.moe_down_xw == 2
                        || (self.moe_down_xw == 1 && matches!(w2, TierBuf::Vram(_)));
                    let ternary = self.ternary_down_layers[il];
                    let xw = if ternary {
                        s2.kernels.ternary_down
                    } else {
                        s2.kernels.nvfp4_dp4a_down_xw
                    };
                    let conv = if ternary {
                        s2.kernels.ternary_down_conv
                    } else {
                        s2.kernels.nvfp4_dp4a_down_xw_conv
                    };
                    let fuse = self.down_conv_fuse || self.solo_conv_fuse;
                    let mut pw2 = if allow_xw && (xw.is_some() || (fuse && conv.is_some())) {
                        w2.ptr()
                    } else {
                        self.raw_nvfp4_down(il, stream, w2)?
                    };
                    if let (true, true, Some(f_conv)) = (allow_xw, fuse, conv) {
                        let mut pwc = l.mlp_conv4.ptr;
                        let mut phist = st.hist_mlp_at(self.cur_seq);
                        let mut pcur = self.d_cur.ptr;
                        let mut dn_conv_args: [*mut c_void; 10] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pids as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut pwc as *mut _) as *mut c_void,
                            (&mut phist as *mut _) as *mut c_void,
                            (&mut pcur as *mut _) as *mut c_void,
                        ];
                        self.launch_pdl(
                            stream,
                            f_conv,
                            ((D / 2) as u32, 1),
                            256,
                            &mut dn_conv_args,
                        )?;
                        mlp_conv_done = true;
                    } else {
                        let mut py = self.d_moe_y.ptr;
                        let mut dn_args: [*mut c_void; 8] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pids as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut py as *mut _) as *mut c_void,
                        ];
                        if let (true, Some(f)) = (allow_xw, xw) {
                            self.launch_pdl(stream, f, ((D / 2) as u32, 1), 256, &mut dn_args)?;
                        } else {
                            self.launch(
                                stream,
                                s2.kernels.nvfp4_dp4a_down,
                                (288, 1),
                                256,
                                &mut dn_args,
                            )?;
                        }
                    }
                } else {
                    let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let mut px = self.d_mlp_h.ptr;
                    let mut pids = self.d_sel_ids.ptr;
                    let mut pact = self.d_moe_act.ptr;
                    let mut up_args: [*mut c_void; 6] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pa13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels
                            .nvfp4_up_situ
                            .ok_or("row-major NVFP4 gate reader unavailable for these weights")?,
                        (288, 8),
                        256,
                        &mut up_args,
                    )?;

                    let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut pwts = self.d_sel_wts.ptr;
                    let mut py = self.d_moe_y.ptr;
                    let mut dn_args: [*mut c_void; 7] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pa2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, s2.kernels.nvfp4_down, (288, 1), 256, &mut dn_args)?;
                }
            }
            ExpertScales::Mxfp8 { s13, s2 } => {
                let (mut pw13, up_kernel) = if self.direct_device_up {
                    (
                        w13.ptr(),
                        s13.kernels
                            .mxfp8_up_situ_u4
                            .ok_or("missing ink2_moe_mxfp8_up_situ_u4")?,
                    )
                } else {
                    (
                        self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, true)?,
                        s13.kernels.mxfp8_up_situ,
                    )
                };
                let mut ps13 = s13.buffer.ptr;
                let mut px = self.d_mlp_h.ptr;
                let mut pids = self.d_sel_ids.ptr;
                let mut pact = self.d_moe_act.ptr;
                let mut up_args: [*mut c_void; 5] = [
                    (&mut pw13 as *mut _) as *mut c_void,
                    (&mut ps13 as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pids as *mut _) as *mut c_void,
                    (&mut pact as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, up_kernel, (288, 8), 256, &mut up_args)?;

                let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, true)?;
                let mut ps2 = s2.buffer.ptr;
                let mut pwts = self.d_sel_wts.ptr;
                let allow_xw = self.moe_down_xw == 2
                    || (self.moe_down_xw == 1 && matches!(w2, TierBuf::Vram(_)));
                if let (true, true, Some(f_conv)) = (
                    allow_xw,
                    self.down_conv_fuse || self.solo_conv_fuse,
                    s2.kernels.mxfp8_down_xw_conv,
                ) {
                    let mut pwc = l.mlp_conv4.ptr;
                    let mut phist = st.hist_mlp_at(self.cur_seq);
                    let mut pcur = self.d_cur.ptr;
                    let mut dn_conv_args: [*mut c_void; 8] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut pwc as *mut _) as *mut c_void,
                        (&mut phist as *mut _) as *mut c_void,
                        (&mut pcur as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_conv, ((D / 2) as u32, 1), 256, &mut dn_conv_args)?;
                    mlp_conv_done = true;
                } else {
                    let mut py = self.d_moe_y.ptr;
                    let mut dn_args: [*mut c_void; 6] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pids as *mut _) as *mut c_void,
                        (&mut pwts as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                    ];
                    if let (true, Some(f)) = (allow_xw, s2.kernels.mxfp8_down_xw) {
                        self.launch_pdl(stream, f, ((D / 2) as u32, 1), 256, &mut dn_args)?;
                    } else {
                        self.launch(stream, s2.kernels.mxfp8_down, (288, 1), 256, &mut dn_args)?;
                    }
                }
            }
            ExpertScales::Flist { w13, w2 } => {
                let rt = self
                    .flist_rt
                    .as_ref()
                    .ok_or("FLIST layer loaded without FlistRuntime")?;
                rt.enqueue_moe_layer(
                    &self.ctx,
                    stream,
                    w13,
                    w2,
                    self.d_mlp_h.ptr,
                    self.d_sel_ids.ptr,
                    self.d_sel_wts.ptr,
                    1,
                    self.d_moe_y.ptr,
                )?;
            }
        }

        // 11. `mlp_sconv` + Residual Add in-place into `d_cur`!
        if !mlp_conv_done {
            let mut p_cur = self.d_moe_y.ptr;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_dyn: CUdeviceptr = 0;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_out = self.d_cur.ptr;
            let mut p_res = self.d_cur.ptr;
            let mut ch = D as i32;
            let mut hd = 0i32;
            let mut dr = 1i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, self.fns.short_conv4, (9, 1), 256, &mut args)?;
        }

        if let Some(taps) = &self.prefill.d_taps {
            if let Some(tap_idx) = TAP_SLOTS.iter().position(|&s| s == slot_idx) {
                let dst = taps.ptr + (tap_idx * self.prefill.capacity * D * 4) as u64;
                self.enqueue_copy_d(stream, self.d_cur.ptr, dst)?;
            }
        }

        Ok(())
    }

    fn enqueue_step_impl(
        &self,
        stream: CUstream,
        prefill_only: bool,
        force_short_attn: bool,
    ) -> Result<(), String> {
        let d_bytes = (D * 4) as u64;

        // 0. Embed + `embed_norm` (`prefill_only` indexes `d_prefill_tokens[*d_pos]` on GPU!)
        {
            let mut pe = self.embed.ptr();
            let mut pn = self.embed_norm.ptr;
            let mut pt = if prefill_only {
                self.d_prefill_tokens.ptr
            } else {
                self.d_token_in.ptr
            };
            let mut pp = self.d_pos.ptr;
            let mut up = i32::from(prefill_only);
            let mut px = self.d_cur.ptr;
            let mut args: [*mut c_void; 6] = [
                (&mut pe as *mut _) as *mut c_void,
                (&mut pn as *mut _) as *mut c_void,
                (&mut pt as *mut _) as *mut c_void,
                (&mut pp as *mut _) as *mut c_void,
                (&mut up as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.embed_rmsnorm, (1, 1), 256, &mut args)?;
        }

        let mut n_blocks = 0usize;
        for il in 0..6 {
            self.enqueue_visit(stream, il, il, &mut n_blocks, 0, 0, force_short_attn)?;
        }
        debug_assert_eq!(n_blocks, 1);
        if let Some(f_setup) = self.fns.loop_pass_setup_b {
            let mut p_cur = self.d_cur.ptr;
            let mut p_blk = self.d_blocks.ptr;
            let mut p_px = self.d_prelude_x.ptr;
            let mut p_pb0 = self.d_prelude_block0.ptr;
            let mut p_bank = self.d_bank.ptr;
            let mut bi = 1i32;
            let mut mode = 0i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_blk as *mut _) as *mut c_void,
                (&mut p_px as *mut _) as *mut c_void,
                (&mut p_pb0 as *mut _) as *mut c_void,
                (&mut p_bank as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut mode as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_setup, (9, 1), 256, &mut args)?;
        } else {
            self.enqueue_copy_d(stream, self.d_cur.ptr, self.d_prelude_x.ptr)?;
            self.enqueue_copy_d(stream, self.d_blocks.ptr, self.d_prelude_block0.ptr)?;
        }

        for pass in 0..3 {
            let mut have_msg_invs = false;
            if pass > 0 {
                if let Some(f_setup) = self.fns.loop_pass_setup_b {
                    let mut p_cur = self.d_cur.ptr;
                    let mut p_blk = self.d_blocks.ptr;
                    let mut p_px = self.d_prelude_x.ptr;
                    let mut p_pb0 = self.d_prelude_block0.ptr;
                    let mut p_bank = self.d_bank.ptr;
                    let mut bi = 1i32;
                    let mut mode = 1i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut p_cur as *mut _) as *mut c_void,
                        (&mut p_blk as *mut _) as *mut c_void,
                        (&mut p_px as *mut _) as *mut c_void,
                        (&mut p_pb0 as *mut _) as *mut c_void,
                        (&mut p_bank as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut mode as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_setup, (9, 1), 256, &mut args)?;
                } else {
                    self.enqueue_copy_d(stream, self.d_blocks.ptr + 2 * d_bytes, self.d_bank.ptr)?;
                    self.enqueue_copy_d(stream, self.d_cur.ptr, self.d_bank.ptr + d_bytes)?;
                    self.enqueue_copy_d(stream, self.d_prelude_x.ptr, self.d_cur.ptr)?;
                    self.enqueue_copy_d(stream, self.d_prelude_block0.ptr, self.d_blocks.ptr)?;
                }
                n_blocks = 1;
                // Precompute ALL `12 * 4 = 48` cross-pass messages (+ RMS inverses!) in ONE `48`-CTA launch!
                let mut pb = self.d_bank.ptr;
                let mut nb = 2i32;
                let mut pc: CUdeviceptr = 0;
                let mut ac = 0i32;
                let mut pq = self.d_all_msg_queries.ptr;
                let mut pout = self.d_msgs.ptr;
                let mut b3 = 0i32;
                if let Some(f_dmi) = self.fns.depth_mix_inv {
                    let mut pinv = self.d_ctrl_inv_msgs.ptr;
                    let mut args: [*mut c_void; 8] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut pinv as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_dmi, (48, 1), 256, &mut args)?;
                    have_msg_invs = true;
                } else {
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (48, 1), 256, &mut args)?;
                }
            }
            for ip in 6..18 {
                let slot = if pass == 0 {
                    ip
                } else {
                    N_LAYER + (pass - 1) * 12 + (ip - 6)
                };
                let (msg_ptr, msg_inv_ptr) = if pass > 0 {
                    let m_off = (ip - 6) * 4;
                    (
                        self.d_msgs.ptr + (m_off as u64) * d_bytes,
                        if have_msg_invs {
                            self.d_ctrl_inv_msgs.ptr + (m_off as u64) * 4
                        } else {
                            0
                        },
                    )
                } else {
                    (0, 0)
                };
                self.enqueue_visit(
                    stream,
                    ip,
                    slot,
                    &mut n_blocks,
                    msg_ptr,
                    msg_inv_ptr,
                    force_short_attn,
                )?;
            }
        }

        for il in 18..24 {
            self.enqueue_visit(stream, il, il, &mut n_blocks, 0, 0, force_short_attn)?;
        }
        debug_assert_eq!(n_blocks, 4);

        if prefill_only {
            if let Some(taps) = &self.prefill.d_taps {
                if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = 1i32;
                    let mut bo = 0i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                    let mut dq = 0i32;
                    let mut z_q8: CUdeviceptr = 0;
                    let mut z_sc: CUdeviceptr = 0;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut p_tap3 as *mut _) as *mut c_void,
                        (&mut dq as *mut _) as *mut c_void,
                        (&mut z_q8 as *mut _) as *mut c_void,
                        (&mut z_sc as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, f_mlp_fused, (1, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.d_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut pc = self.d_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.d_mlp_h.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
                    let mut pin = self.d_mlp_h.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                    let mut hg = 1i32;
                    let mut rn_args: [*mut c_void; 4] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut p_tap3 as *mut _) as *mut c_void,
                        (&mut hg as *mut _) as *mut c_void,
                    ];
                    self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut rn_args)?;
                }
            }
            let mut pp = self.d_pos.ptr;
            let mut args: [*mut c_void; 1] = [(&mut pp as *mut _) as *mut c_void];
            self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut args)?;
            if self.basin_kv.is_some() {
                let mut pg = self.d_global_pos.ptr;
                let mut g_args: [*mut c_void; 1] = [(&mut pg as *mut _) as *mut c_void];
                self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut g_args)?;
            }
            return Ok(());
        }

        // Output Depth Mix + Fused `final_norm + Q8_64` + Planar `Q8_64` `unembed` (`softcap = 30.0`) + ArgMax
        if let (true, Some(f_fused)) = (
            !self.has_neural_drafter(),
            self.fns.depth_mix_rmsnorm_quant_q8_64_b,
        ) {
            let mut pb = self.d_blocks.ptr;
            let mut nb = n_blocks as i32;
            let mut sb = 1i32;
            let mut bo = 0i32;
            let mut bout = 1i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = self.output_query.ptr;
            let mut pg = self.final_norm.ptr;
            let mut pq8 = self.d_act_q8_64.ptr;
            let mut psc = self.d_act_sc_64.ptr;
            let mut args: [*mut c_void; 11] = [
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut sb as *mut _) as *mut c_void,
                (&mut bo as *mut _) as *mut c_void,
                (&mut bout as *mut _) as *mut c_void,
                (&mut pc as *mut _) as *mut c_void,
                (&mut ac as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pg as *mut _) as *mut c_void,
                (&mut pq8 as *mut _) as *mut c_void,
                (&mut psc as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, f_fused, (1, 1), 256, &mut args)?;
        } else {
            let mut pb = self.d_blocks.ptr;
            let mut nb = n_blocks as i32;
            let mut pc = self.d_cur.ptr;
            let mut ac = 1i32;
            let mut pq = self.output_query.ptr;
            let mut pout = self.d_mlp_h.ptr;
            let mut b3 = 0i32;
            let mut args: [*mut c_void; 7] = [
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut pc as *mut _) as *mut c_void,
                (&mut ac as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut b3 as *mut _) as *mut c_void,
            ];
            self.launch_pdl(stream, self.fns.depth_mix, (1, 1), 256, &mut args)?;
            if let Some(taps) = &self.prefill.d_taps {
                let mut pin = self.d_mlp_h.ptr;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                let mut hg = 1i32;
                let mut rn_args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.rmsnorm_d, (1, 1), 256, &mut rn_args)?;
            }
            self.enqueue_rmsnorm_quant_q8_64(stream, self.d_mlp_h.ptr, self.final_norm.ptr, 1)?;
        }
        if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
            ch.enqueue_greedy(
                &self.ctx,
                stream,
                self.pdl_all,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                0,
                self.d_act_q8_64.ptr,
                self.d_act_sc_64.ptr,
                1,
                self.d_token_in.ptr,
                self.d_pos.ptr,
                1,
            )?;
            self.logits_dirty.set(true);
        } else {
            self.enqueue_q8_gemv_ptrs(
                stream,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                self.unembed_q8.cols(),
                0,
                VOCAB as i32,
                0,
                self.d_logits.ptr,
                30.0,
            )?;
            self.logits_dirty.set(false);
            if let (true, Some(f_par_am)) = (self.par_argmax, self.fns.argmax_par_and_inc_pos) {
                let mut pl = self.d_logits.ptr;
                let mut pval = self.d_sync_counters.ptr + 2304;
                let mut pidx = self.d_sync_counters.ptr + 2560;
                let mut pdone = self.d_sync_counters.ptr + 2048;
                let mut pt = self.d_token_in.ptr;
                let mut pp = self.d_pos.ptr;
                let mut args: [*mut c_void; 6] = [
                    (&mut pl as *mut _) as *mut c_void,
                    (&mut pval as *mut _) as *mut c_void,
                    (&mut pidx as *mut _) as *mut c_void,
                    (&mut pdone as *mut _) as *mut c_void,
                    (&mut pt as *mut _) as *mut c_void,
                    (&mut pp as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, f_par_am, (32, 1), 256, &mut args)?;
            } else {
                let mut pl = self.d_logits.ptr;
                let mut pt = self.d_token_in.ptr;
                let mut pp = self.d_pos.ptr;
                let mut args: [*mut c_void; 3] = [
                    (&mut pl as *mut _) as *mut c_void,
                    (&mut pt as *mut _) as *mut c_void,
                    (&mut pp as *mut _) as *mut c_void,
                ];
                self.launch_pdl(stream, self.fns.argmax_and_inc_pos, (1, 1), 256, &mut args)?;
            }
        }
        if self.basin_kv.is_some() {
            let mut pg = self.d_global_pos.ptr;
            let mut g_args: [*mut c_void; 1] = [(&mut pg as *mut _) as *mut c_void];
            self.launch_pdl(stream, self.fns.inc_pos, (1, 1), 32, &mut g_args)?;
        }

        Ok(())
    }

    fn enqueue_drafter_context(&mut self, rows: usize) -> Result<(), String> {
        self.enqueue_drafter_context_tail(rows, crate::inkling2_dflash2::DF2_WINDOW)
    }

    fn enqueue_drafter_context_tail(
        &mut self,
        rows: usize,
        df2_keep_tail: usize,
    ) -> Result<(), String> {
        if let Some(df2) = &mut self.dflash2 {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing drafter tap storage")?;
            df2.enqueue_add_ctx_tail(
                self.ctx.compute_stream,
                taps.ptr,
                self.prefill.capacity,
                rows,
                df2_keep_tail,
            )?;
        }
        if let Some(drafter) = &mut self.drafter {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing DSpark tap storage")?;
            drafter.enqueue_add_ctx(
                self.ctx.compute_stream,
                taps.ptr,
                self.prefill.capacity,
                rows,
            )?;
        }
        Ok(())
    }

    pub fn forward_greedy_token(&mut self, token: u32) -> Result<u32, String> {
        if self.host_pos >= self.max_ctx {
            return Err(format!("sequence exceeded max_ctx ({})", self.max_ctx));
        }
        unsafe {
            let ring = self.h_token_ring.host_ptr.cast::<i32>();
            core::ptr::write_volatile(ring, token as i32);
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_token_in.ptr,
                    ring.cast(),
                    4,
                    self.ctx.compute_stream,
                ),
                "HtoD(token_in)",
            )?;
        }
        let use_short = self.has_short_decode_regime() && self.host_pos < SHORT_UNSPLIT_CTX;
        if use_short {
            if let Some(ref sgraph) = self.decode_graph_short {
                sgraph.replay()?;
            } else if let Some(ref graph) = self.decode_graph {
                graph.replay()?;
            } else {
                self.enqueue_step_impl(self.ctx.compute_stream, false, true)?;
            }
        } else if let Some(ref graph) = self.decode_graph {
            graph.replay()?;
        } else {
            self.enqueue_step_impl(self.ctx.compute_stream, false, false)?;
        }
        self.logits_dirty.set(
            self.cert_head
                .as_ref()
                .is_some_and(|ch| ch.should_dispatch(1)),
        );
        self.enqueue_drafter_context(1)?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                    self.h_token_ring.dev_ptr + 4,
                    self.d_token_in.ptr,
                    4,
                    self.ctx.compute_stream,
                ),
                "DtoHAsync(token_out)",
            )?;
        }
        self.ctx.sync_compute()?;
        let out_tok =
            unsafe { core::ptr::read_volatile(self.h_token_ring.host_ptr.cast::<i32>().add(1)) };
        self.host_pos += 1;
        if let Some(ref bkv) = self.basin_kv {
            bkv.borrow_mut().global_eff_pos[self.cur_seq] += 1;
        }
        Ok(out_tok as u32)
    }

    pub fn read_last_logits(&self) -> Result<Vec<f32>, String> {
        if self.logits_dirty.replace(false) {
            self.enqueue_q8_gemv_ptrs(
                self.ctx.compute_stream,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                self.unembed_q8.cols(),
                0,
                VOCAB as i32,
                0,
                self.d_logits.ptr,
                30.0,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut host = vec![0.0f32; VOCAB];
        self.d_logits.copy_to_host_f32(&mut host)?;
        Ok(host)
    }

    pub fn cert_head_active(&self) -> bool {
        self.cert_head.is_some()
    }

    pub fn unembed_is_vram(&self) -> bool {
        self.unembed_q8.is_vram()
    }

    /// Used by `eval-kld` (which materializes full `200,058`-vocab FP32 logits on 100% of tokens):
    /// drops `CertHead` and promotes `unembed_q8` back to GDDR7 so full-logit evaluation runs at
    /// native GDDR7 bandwidth with zero redundant greedy proxy work.
    pub fn disable_cert_head_for_dense_logits(&mut self) -> Result<(), String> {
        self.cert_head = None;
        if !self.unembed_q8.is_vram() {
            if let Ok((free_vram, _)) = self.ctx.mem_info() {
                if free_vram < 500 << 20 && self.prefill.capacity > 512 {
                    let _ = self.resize_prefill(512);
                }
            }
            if let Ok((free_vram, _)) = self.ctx.mem_info() {
                if free_vram >= 472 << 20 {
                    let _ = self.unembed_q8.promote_to_vram(&self.ctx);
                }
            }
        }
        if self.enable_cuda_graph {
            self.recapture_cuda_graphs()?;
        }
        Ok(())
    }

    pub fn set_cert_head_policy(
        &mut self,
        policy: crate::certified_head::CertHeadPolicy,
    ) -> Result<(), String> {
        // Keep same-session `ABBA` honest (`#329`): if `unembed_q8` was demoted to `HostPinned`,
        // promote it back to GDDR7 when benchmarking `Off` so Baseline A never incurs an artificial
        // PCIe penalty. On tight `16GB + DFlash 2` configs where `unembed_q8` (467 MiB) and
        // `CertHead` (257 MiB) cannot both fit simultaneously, drop `cert_head` first before
        // promoting `unembed_q8`, and recreate `cert_head` after demoting back to `Tiered`.
        if policy == crate::certified_head::CertHeadPolicy::Off && !self.unembed_q8.is_vram() {
            let mut free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            if free_vram < 472 << 20 && self.prefill.capacity > 512 {
                let _ = self.resize_prefill(512);
                free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            }
            if free_vram < 472 << 20 && self.cert_head.is_some() {
                self.cert_head = None;
                free_vram = self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
            }
            if free_vram >= 472 << 20 {
                self.unembed_q8.promote_to_vram(&self.ctx)?;
            }
        } else if policy == crate::certified_head::CertHeadPolicy::Tiered {
            if self.unembed_q8.is_vram() {
                self.unembed_q8.demote_to_host_pinned(&self.ctx)?;
            }
            if self.cert_head.is_none() {
                self.init_cert_head(0)?;
            }
        }
        if let Some(ref mut ch) = self.cert_head {
            ch.set_policy(policy);
        }
        if self.enable_cuda_graph {
            self.recapture_cuda_graphs()?;
        }
        Ok(())
    }

    fn init_cert_head(&mut self, extra_vram_reserve_bytes: usize) -> Result<(), String> {
        let cert_max_m = (MAX_SPEC_TOKENS + 1).min(crate::certified_head::CERT_HEAD_MAX_M);
        self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
            &self.ctx,
            self.fns._module,
            crate::certified_head::CertHeadMode::Ink2PlanarQ8,
            self.unembed_q8.codes_ptr(),
            self.unembed_q8.scales64_ptr(),
            0,
            Some(&self.final_norm_hint),
            VOCAB,
            D,
            cert_max_m,
            30.0,
            self.spilled_expert_layers,
            extra_vram_reserve_bytes.saturating_add(32 << 20),
        )?;
        // Fallback (`#329`): if free VRAM was too tight to hold BOTH `unembed_q8` (`467 MiB`) and
        // `CertHead` (`257 MiB`) simultaneously (e.g. `32GB` GPU at `128K` context), demoting
        // `unembed_q8` to `DEVICEMAP` first frees `+467 MiB` so `CertHead` fits with `-210 MiB` net!
        let pol = crate::certified_head::CertHeadPolicy::from_env();
        if self.cert_head.is_none()
            && pol != crate::certified_head::CertHeadPolicy::Off
            && self.spilled_expert_layers == 0
            && self.n_seqs == 1
            && self.drafter.is_none()
            && self.unembed_q8.is_vram()
        {
            self.unembed_q8.demote_to_host_pinned(&self.ctx)?;
            self.cert_head = crate::certified_head::CertifiedHeadGpu::try_new(
                &self.ctx,
                self.fns._module,
                crate::certified_head::CertHeadMode::Ink2PlanarQ8,
                self.unembed_q8.codes_ptr(),
                self.unembed_q8.scales64_ptr(),
                0,
                Some(&self.final_norm_hint),
                VOCAB,
                D,
                cert_max_m,
                30.0,
                0,
                extra_vram_reserve_bytes.saturating_add(32 << 20),
            )?;
            if self.cert_head.is_none() {
                self.unembed_q8.promote_to_vram(&self.ctx)?;
            }
        }
        Ok(())
    }

    pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<(u32, f64), String> {
        assert!(!tokens.is_empty());
        if self.host_pos + tokens.len() > self.max_ctx {
            return Err(format!("prefill exceeded max_ctx ({})", self.max_ctx));
        }
        let t0 = Instant::now();

        if std::env::var("LEANSONIC_SERIAL_PREFILL")
            .map(|v| v == "1")
            .unwrap_or(false)
        {
            let n_prefix = tokens.len() - 1;
            if n_prefix > 0 {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64,
                            tokens.as_ptr().cast(),
                            n_prefix * 4,
                            self.ctx.compute_stream,
                        ),
                        "HtoD(prefill_tokens)",
                    )?;
                }
                for _ in 0..n_prefix {
                    if let Some(ref p_graph) = self.prefill_graph {
                        p_graph.replay()?;
                    } else {
                        self.enqueue_step_impl(self.ctx.compute_stream, true, false)?;
                    }
                    self.enqueue_drafter_context(1)?;
                }
                self.host_pos += n_prefix;
            }
            let next_tok = self.forward_greedy_token(tokens[n_prefix])?;
            return Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0));
        }

        // Fast Single-Token Shortcut when `tokens.len() == 1`
        if tokens.len() == 1 {
            let next_tok = self.forward_greedy_token(tokens[0])?;
            return Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0));
        }

        self.ensure_prefill_capacity(tokens.len())?;
        if let Some(memt) = self.memt.as_mut() {
            memt.ensure_scratch(self.prefill.capacity)?;
        }

        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64,
                    tokens.as_ptr().cast(),
                    tokens.len() * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(prefill_tokens_batch)",
            )?;
        }

        let mut offset = 0usize;
        let mut next_tok = 0u32;
        let eff_cap = self.prefill.capacity.min(self.max_prefill_chunk);
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            let chunk_len = if rem > 1 && rem <= eff_cap && rem % EXPERT_PAGE == 1 {
                rem - 1
            } else {
                rem.min(eff_cap)
            };
            let is_last = offset + chunk_len == tokens.len();

            if is_last && chunk_len == 1 {
                next_tok = self.forward_greedy_token(tokens[offset])?;
                break;
            }

            let tok_ptr = self.d_prefill_tokens.ptr + ((self.host_pos) * 4) as u64;
            let head_mode = if is_last {
                BatchHeadMode::LastOnly
            } else {
                BatchHeadMode::None
            };
            if let Some(ref bkv) = self.basin_kv {
                let eff_pos = {
                    let mut b = bkv.borrow_mut();
                    let ep = self.host_pos.min(b.cfg.working_set);
                    b.global_eff_pos[self.cur_seq] = ep;
                    ep
                };
                self.set_global_pos_gpu(self.ctx.compute_stream, eff_pos)?;
            }
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                tok_ptr,
                chunk_len,
                head_mode,
                false,
            )?;
            let rem_after = tokens.len() - (offset + chunk_len);
            let df2_keep = crate::inkling2_dflash2::DF2_WINDOW
                .saturating_sub(rem_after)
                .min(chunk_len);
            self.enqueue_drafter_context_tail(chunk_len, df2_keep)?;
            self.host_pos += chunk_len;
            offset += chunk_len;

            if is_last {
                self.ctx.sync_compute()?;
                let mut out_tok = 0i32;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            (&mut out_tok as *mut i32).cast(),
                            self.d_token_out.ptr,
                            4,
                        ),
                        "DtoH(batch_token_out)",
                    )?;
                }
                next_tok = out_tok as u32;
                if self.basin_kv.is_some() {
                    self.basin_kv_compact_for_decode()?;
                }
            }
        }

        Ok((next_tok, t0.elapsed().as_secs_f64() * 1000.0))
    }

    /// Unified Multi-Token Verification Step (`1 <= tokens.len() <= MAX_SPEC_TOKENS`):
    /// Computes greedy argmax predictions for ALL `B` input tokens in one forward pass!
    pub fn forward_verify_batch_tokens(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        assert!(!tokens.is_empty() && tokens.len() <= MAX_SPEC_TOKENS);
        if self.host_pos + tokens.len() > self.max_ctx {
            return Err(format!("verify batch exceeded max_ctx ({})", self.max_ctx));
        }
        let b_len = tokens.len();
        let tok_ptr = self.d_prefill_tokens.ptr + (self.host_pos * 4) as u64;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    tok_ptr,
                    tokens.as_ptr().cast(),
                    b_len * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(verify_tokens)",
            )?;
        }
        self.enqueue_batch_step_impl(
            self.ctx.compute_stream,
            tok_ptr,
            b_len,
            BatchHeadMode::AllHeads,
            self.spec_k > 0,
        )?;
        self.ctx.sync_compute()?;
        self.host_pos += b_len;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(spec_tokens_out)",
            )?;
        }
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    /// Tensor Core batch paths (>= 32 rows) are off in multi-sequence rounds, whose rows must
    /// match B = 1 decode arithmetic for any batch size.
    fn tc_rows(&self, b_len: usize) -> bool {
        b_len >= 32 && self.ms_rows.get() == 0
    }
    /// Decode / verify-style rows: `<= MAX_SPEC_TOKENS`, or any multi-sequence round.
    fn small_rows(&self, b_len: usize) -> bool {
        b_len <= MAX_SPEC_TOKENS || self.ms_rows.get() != 0
    }

    /// One decode step for up to `MAX_SPEC_TOKENS` independent sequences in a single batched
    /// pass (#107): row `i` feeds `tokens[i]` to sequence `seqs[i]` at that sequence's position
    /// and returns its greedy next token. Each row uses the same arithmetic as a B = 1 decode
    /// step of that sequence, so the tokens equal `select_seq(s)` + `forward_greedy_token`.
    pub fn decode_round(&mut self, seqs: &[usize], tokens: &[u32]) -> Result<Vec<u32>, String> {
        let b_len = seqs.len();
        let max_rows = if self.n_seqs > 1 {
            MAX_MS_ROWS.min(self.prefill.capacity)
        } else {
            MAX_SPEC_TOKENS
        };
        if b_len == 0 || b_len > max_rows || tokens.len() != b_len {
            return Err(format!(
                "decode_round: 1..={max_rows} rows with one token each"
            ));
        }
        if self.attn_split_g == 0 || self.drafter.is_some() {
            return Err("decode_round needs split-KV attention and --spec 0".into());
        }
        let mut rows = Vec::with_capacity(b_len * 2);
        let mut global_rows = if self.basin_kv.is_some() {
            Vec::with_capacity(b_len * 2)
        } else {
            Vec::new()
        };
        for (i, &s) in seqs.iter().enumerate() {
            if s >= self.n_seqs || seqs[..i].contains(&s) {
                return Err(format!("decode_round: bad or repeated sequence {s}"));
            }
            let pos = if s == self.cur_seq {
                self.host_pos
            } else {
                self.seq_pos[s]
            };
            if pos + 1 > self.max_ctx {
                return Err(format!("decode_round: sequence {s} reached max_ctx"));
            }
            rows.push(pos as i32);
            rows.push(s as i32);
            if let Some(ref bkv) = self.basin_kv {
                global_rows.push(bkv.borrow().global_eff_pos[s] as i32);
                global_rows.push(s as i32);
            }
        }
        self.ctx.bind_current()?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_rows.ptr,
                    rows.as_ptr().cast(),
                    b_len * 8,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_rows)",
            )?;
            if !global_rows.is_empty() {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_ms_global_rows.ptr,
                        global_rows.as_ptr().cast(),
                        b_len * 8,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(ms_global_rows)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_tokens.ptr,
                    tokens.as_ptr().cast(),
                    b_len * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_tokens)",
            )?;
        }
        self.ms_rows.set(self.d_ms_rows.ptr);
        // Rows, positions and tokens live in device tables, so a round of `b_len` rows replays
        // the same launch sequence every step: capture it once the row count repeats.
        let hits = {
            let h = self.ms_round_hits.entry(b_len).or_insert(0);
            *h += 1;
            *h
        };
        let r = if !self.enable_cuda_graph || !self.ms_graph {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_len,
                BatchHeadMode::AllHeads,
                false,
            )
        } else if let Some(g) = self.ms_graphs.get(&b_len) {
            g.replay()
        } else if hits >= 2 {
            let ctx_clone = Arc::clone(&self.ctx);
            let tok_ptr = self.d_ms_tokens.ptr;
            match CapturedGraphExec::capture(&ctx_clone, |stream| {
                self.enqueue_batch_step_impl(stream, tok_ptr, b_len, BatchHeadMode::AllHeads, false)
            }) {
                Ok(g) => {
                    let r = g.replay();
                    self.ms_graphs.insert(b_len, g);
                    r
                }
                Err(e) => Err(e),
            }
        } else {
            self.enqueue_batch_step_impl(
                self.ctx.compute_stream,
                self.d_ms_tokens.ptr,
                b_len,
                BatchHeadMode::AllHeads,
                false,
            )
        };
        self.ms_rows.set(0);
        r?;
        self.ctx.sync_compute()?;
        for &s in seqs {
            if s == self.cur_seq {
                self.host_pos += 1;
            } else {
                self.seq_pos[s] += 1;
            }
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos[s] += 1;
            }
        }
        let pos = self.host_pos as i32;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(self.d_pos.ptr, (&pos as *const i32).cast(), 4),
                "HtoD(pos)",
            )?;
            if let Some(ref bkv) = self.basin_kv {
                let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        self.d_global_pos.ptr,
                        (&gpos as *const i32).cast(),
                        4,
                    ),
                    "HtoD(global_pos)",
                )?;
            }
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(ms_tokens_out)",
            )?;
        }
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    /// Speculative verify round over several sequences (#107 stage 3). `runs[r] = (seq, tokens)`
    /// feeds `tokens` (the last accepted token, then drafts) to `seq` at consecutive positions;
    /// all runs share one batched pass of at most `MAX_MS_ROWS` rows. Returns every row's greedy
    /// token, which equals what B = 1 decode steps of that sequence would produce. Positions and
    /// `short_conv4` histories do not move until `commit_verify_round` keeps each run's
    /// accepted prefix.
    pub fn verify_round(&mut self, runs: &[(usize, &[u32])]) -> Result<Vec<Vec<u32>>, String> {
        let b_len: usize = runs.iter().map(|r| r.1.len()).sum();
        let max_rows = MAX_MS_ROWS.min(self.prefill.capacity);
        if runs.is_empty() || b_len > max_rows {
            return Err(format!("verify_round: 1..={max_rows} rows"));
        }
        if self.attn_split_g == 0 {
            return Err("verify_round needs split-KV attention".into());
        }
        if self.fns.short_conv4_vms.is_none() || self.fns.conv_commit_ms.is_none() {
            return Err("cubin lacks ink2_short_conv4_vms / ink2_conv_commit_ms".into());
        }
        if self.d_ms_xrec.is_none() {
            self.d_ms_xrec = Some(DeviceBuf::alloc_zeroed(
                &self.ctx,
                N_SLOT * CONV_XREC_SLOT_FLOATS * 4,
            )?);
        }
        let mut rows = Vec::with_capacity(b_len * 2);
        let mut global_rows = if self.basin_kv.is_some() {
            Vec::with_capacity(b_len * 2)
        } else {
            Vec::new()
        };
        let mut js = Vec::with_capacity(b_len);
        let mut tokens = Vec::with_capacity(b_len);
        for (i, &(s, toks)) in runs.iter().enumerate() {
            if s >= self.n_seqs || runs[..i].iter().any(|r| r.0 == s) || toks.is_empty() {
                return Err(format!("verify_round: bad, repeated or empty sequence {s}"));
            }
            let pos = if s == self.cur_seq {
                self.host_pos
            } else {
                self.seq_pos[s]
            };
            if pos + toks.len() > self.max_ctx {
                return Err(format!("verify_round: sequence {s} would pass max_ctx"));
            }
            let gpos = self
                .basin_kv
                .as_ref()
                .map(|bkv| bkv.borrow().global_eff_pos[s]);
            for (j, &t) in toks.iter().enumerate() {
                rows.push((pos + j) as i32);
                rows.push(s as i32);
                if let Some(gp) = gpos {
                    global_rows.push((gp + j) as i32);
                    global_rows.push(s as i32);
                }
                js.push(j as i32);
                tokens.push(t);
            }
        }
        self.ctx.bind_current()?;
        unsafe {
            if !global_rows.is_empty() {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        self.d_ms_global_rows.ptr,
                        global_rows.as_ptr().cast(),
                        b_len * 8,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(ms_global_rows)",
                )?;
            }
            for (dst, src, bytes, what) in [
                (
                    self.d_ms_rows.ptr,
                    rows.as_ptr().cast::<c_void>(),
                    b_len * 8,
                    "HtoD(ms_rows)",
                ),
                (self.d_ms_j.ptr, js.as_ptr().cast(), b_len * 4, "HtoD(ms_j)"),
                (
                    self.d_ms_tokens.ptr,
                    tokens.as_ptr().cast(),
                    b_len * 4,
                    "HtoD(ms_tokens)",
                ),
            ] {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst, src, bytes, self.ctx.compute_stream),
                    what,
                )?;
            }
        }
        self.ms_rows.set(self.d_ms_rows.ptr);
        self.ms_xrec
            .set(self.d_ms_xrec.as_ref().map_or(0, |b| b.ptr));
        let r = self.enqueue_batch_step_impl(
            self.ctx.compute_stream,
            self.d_ms_tokens.ptr,
            b_len,
            BatchHeadMode::AllHeads,
            false,
        );
        self.ms_rows.set(0);
        self.ms_xrec.set(0);
        r?;
        self.ctx.sync_compute()?;
        let mut out_i32 = vec![0i32; b_len];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    out_i32.as_mut_ptr().cast(),
                    self.d_spec_tokens_out.ptr,
                    b_len * 4,
                ),
                "DtoH(ms_tokens_out)",
            )?;
        }
        self.ms_verify_runs = runs.iter().map(|r| (r.0, r.1.len())).collect();
        let mut out = Vec::with_capacity(runs.len());
        let mut b = 0;
        for &(_, toks) in runs {
            out.push(
                out_i32[b..b + toks.len()]
                    .iter()
                    .map(|&v| v as u32)
                    .collect(),
            );
            b += toks.len();
        }
        Ok(out)
    }

    /// Keeps the first `keep[r]` rows (`1..=len`) of each run of the last `verify_round`:
    /// advances those sequences' positions and sets their `short_conv4` histories to what
    /// `keep[r]` B = 1 decode steps would have left. Later rows' KV entries are overwritten
    /// by the next rounds, as in single-sequence speculative decoding.
    pub fn commit_verify_round(&mut self, keep: &[usize]) -> Result<(), String> {
        let runs = std::mem::take(&mut self.ms_verify_runs);
        if keep.len() != runs.len() {
            return Err("commit_verify_round: one keep count per run".into());
        }
        let mut table = Vec::with_capacity(runs.len() * 4);
        let mut first = 0usize;
        for (&(s, len), &k) in runs.iter().zip(keep) {
            if k == 0 || k > len {
                return Err(format!("commit_verify_round: keep {k} outside 1..={len}"));
            }
            table.extend_from_slice(&[first as i32, k as i32, s as i32, 0]);
            first += len;
        }
        let f = self
            .fns
            .conv_commit_ms
            .ok_or("cubin lacks ink2_conv_commit_ms")?;
        let xrec = self
            .d_ms_xrec
            .as_ref()
            .ok_or("commit_verify_round without a round")?;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_ms_runs.ptr,
                    table.as_ptr().cast(),
                    table.len() * 4,
                    self.ctx.compute_stream,
                ),
                "HtoD(ms_runs)",
            )?;
        }
        let mut p_x = xrec.ptr;
        let mut p_h = self.d_conv_hist_ptrs.ptr;
        let mut p_r = self.d_ms_runs.ptr;
        let mut stride = MAX_MS_ROWS as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_x as *mut _) as *mut c_void,
            (&mut p_h as *mut _) as *mut c_void,
            (&mut p_r as *mut _) as *mut c_void,
            (&mut stride as *mut _) as *mut c_void,
        ];
        self.launch_smem_3d(
            self.ctx.compute_stream,
            f,
            (9, (N_SLOT * 4) as u32, runs.len() as u32),
            256,
            0,
            &mut args,
        )?;
        self.ctx.sync_compute()?;
        for (&(s, _), &k) in runs.iter().zip(keep) {
            if s == self.cur_seq {
                self.host_pos += k;
            } else {
                self.seq_pos[s] += k;
            }
            if let Some(ref bkv) = self.basin_kv {
                bkv.borrow_mut().global_eff_pos[s] += k;
            }
        }
        for (&(s, len), &k) in runs.iter().zip(keep) {
            if let Some((d, drafted)) = self.draft_sel[s].pending.take() {
                self.draft_sel[s].record(d, drafted.min(len - 1), k - 1);
            }
        }
        // DSpark: each sequence's drafter context takes its kept rows' taps.
        if let Some(d) = &mut self.drafter {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing DSpark tap storage")?;
            let mut first = 0usize;
            for (&(s, len), &k) in runs.iter().zip(keep) {
                d.select_seq(s)?;
                d.enqueue_add_ctx(
                    self.ctx.compute_stream,
                    taps.ptr + (first * D * 4) as u64,
                    self.prefill.capacity,
                    k,
                )?;
                first += len;
            }
            d.select_seq(self.cur_seq)?;
        }
        // DFlash 2: likewise, into each sequence's rings.
        if let Some(d) = &mut self.dflash2 {
            let taps = self
                .prefill
                .d_taps
                .as_ref()
                .ok_or("missing drafter tap storage")?;
            let mut first = 0usize;
            for (&(s, len), &k) in runs.iter().zip(keep) {
                d.select_seq(s)?;
                d.enqueue_add_ctx(
                    self.ctx.compute_stream,
                    taps.ptr + (first * D * 4) as u64,
                    self.prefill.capacity,
                    k,
                )?;
                first += len;
            }
            d.select_seq(self.cur_seq)?;
        }
        let pos = self.host_pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(self.d_pos.ptr, (&pos as *const i32).cast(), 4),
                "HtoD(pos)",
            )?;
        }
        if let Some(ref bkv) = self.basin_kv {
            let gpos = bkv.borrow().global_eff_pos[self.cur_seq] as i32;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoD_v2)(
                        self.d_global_pos.ptr,
                        (&gpos as *const i32).cast(),
                        4,
                    ),
                    "HtoD(global_pos)",
                )?;
            }
        }
        Ok(())
    }

    /// DSpark drafts for several sequences at once: `reqs[i] = (seq, next_tok, max_k)`. Each
    /// sequence drafts from its own context and scratch on its own stream, so the drafts run
    /// concurrently; the tokens equal `draft_for_seq` one sequence at a time.
    pub fn draft_for_seqs(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        match (self.dflash2.is_some(), self.drafter.is_some()) {
            (true, false) => return self.draft_for_seqs_dflash2(reqs),
            (false, false) => return Ok(vec![Vec::new(); reqs.len()]),
            (false, true) => return self.draft_for_seqs_dspark(reqs),
            (true, true) => {}
        }
        // Both loaded: each sequence drafts with its currently better drafter.
        let picks: Vec<usize> = reqs
            .iter()
            .map(|&(seq, _, _)| self.draft_sel[seq].pick())
            .collect();
        let df2: Vec<(usize, u32, usize)> = reqs
            .iter()
            .zip(&picks)
            .filter(|(_, &d)| d == 0)
            .map(|(r, _)| *r)
            .collect();
        let dsp: Vec<(usize, u32, usize)> = reqs
            .iter()
            .zip(&picks)
            .filter(|(_, &d)| d == 1)
            .map(|(r, _)| *r)
            .collect();
        let mut df2_out = self.draft_for_seqs_dflash2(&df2)?.into_iter();
        let mut dsp_out = if dsp.is_empty() {
            Vec::new()
        } else {
            self.draft_for_seqs_dspark(&dsp)?
        }
        .into_iter();
        let mut out = Vec::with_capacity(reqs.len());
        for (&(seq, _, _), &d) in reqs.iter().zip(&picks) {
            let draft = if d == 0 {
                df2_out.next()
            } else {
                dsp_out.next()
            }
            .unwrap_or_default();
            self.draft_sel[seq].pending = Some((d, draft.len()));
            out.push(draft);
        }
        Ok(out)
    }

    /// DSpark drafts for several sequences (`draft_for_seqs`).
    fn draft_for_seqs_dspark(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        while self.draft_streams.len() < reqs.len() {
            let mut st: CUstream = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamCreate)(&mut st, 1 /* CU_STREAM_NON_BLOCKING */),
                    "cuStreamCreate(draft)",
                )?;
            }
            self.draft_streams.push(st);
        }
        if self.draft_ready.is_null() {
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventCreate)(&mut self.draft_ready, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(draft_ready)",
                )?;
            }
        }
        // Drafts read the contexts the compute stream last appended to.
        unsafe {
            check_cu(
                (self.ctx.api.cuEventRecord)(self.draft_ready, self.ctx.compute_stream),
                "cuEventRecord(draft_ready)",
            )?;
        }
        let n_drafts = reqs.iter().filter(|r| r.2 > 0).count();
        if n_drafts >= 2
            && self.fns.q8_dp4a_gemm_b_ms4.is_some()
            && std::env::var("LEANSONIC_DRAFT_BATCH_UNEMBED").map_or(true, |v| v != "0")
        {
            return self.draft_for_seqs_batched(reqs);
        }
        let mut pending = Vec::with_capacity(reqs.len());
        for (i, &(seq, tok, max_k)) in reqs.iter().enumerate() {
            let pos = if seq == self.cur_seq {
                self.host_pos
            } else {
                self.seq_pos[seq]
            };
            let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
            let stream = self.draft_streams[i];
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_ready, 0),
                    "cuStreamWaitEvent(draft)",
                )?;
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            pending.push(d.enqueue_draft(
                stream,
                self.embed.ptr(),
                self.embed_norm.ptr,
                self.unembed_q8.ptrs_2(),
                tok,
                max_k,
            )?);
        }
        let mut out = Vec::with_capacity(reqs.len());
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            self.ctx.sync_stream(self.draft_streams[i])?;
            let (k, tau) = pending[i];
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            out.push(if k == 0 {
                Vec::new()
            } else {
                d.finish_draft(k, tau)?
            });
        }
        let cur = self.cur_seq;
        self.drafter.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// Multi-sequence `BatchDFlash2` (#317 Track 3): enqueues all active slots asynchronously on
    /// `compute_stream` with a SINGLE `sync_stream` barrier and confidence-adaptive `D-cut`.
    fn draft_for_seqs_dflash2(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        let clamped: Vec<(usize, u32, usize)> = reqs
            .iter()
            .map(|&(seq, tok, max_k)| {
                let pos = if seq == self.cur_seq {
                    self.host_pos
                } else {
                    self.seq_pos[seq]
                };
                (seq, tok, max_k.min(self.max_ctx.saturating_sub(pos + 1)))
            })
            .collect();
        let d = self.dflash2.as_mut().unwrap();
        let out = d.draft_tokens_batch(
            self.ctx.compute_stream,
            self.embed.ptr(),
            self.embed_norm.ptr,
            self.unembed_q8.ptrs_3(),
            &clamped,
        )?;
        let cur = self.cur_seq;
        self.dflash2.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// `draft_for_seqs` with one unembed GEMM for every sequence's 7 hidden rows (#107 stage 3e):
    /// each sequence's drafter layers run on its own stream, the shared `[VOCAB, D]` unembed is
    /// read once for all of them on draft stream 0, and then each Markov head reads its slice.
    /// Drafts only steer speculation: the verified tokens are unchanged.
    fn draft_for_seqs_batched(
        &mut self,
        reqs: &[(usize, u32, usize)],
    ) -> Result<Vec<Vec<u32>>, String> {
        let n = reqs.len();
        let make_ev = |ctx: &CudaContextHandle| -> Result<CUevent, String> {
            let mut ev: CUevent = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuEventCreate)(&mut ev, CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(draft batch)",
                )?;
            }
            Ok(ev)
        };
        while self.draft_front_done.len() < n {
            let ev = make_ev(&self.ctx)?;
            self.draft_front_done.push(ev);
        }
        if self.draft_base_ready.is_null() {
            self.draft_base_ready = make_ev(&self.ctx)?;
        }
        if self.draft_batch_bufs.as_ref().is_none_or(|b| b.0 < n) {
            let rows = 7 * n;
            self.draft_batch_bufs = Some((
                n,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * D)?,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * (D / 64) * 4)?,
                DeviceBuf::alloc_zeroed(&self.ctx, rows * VOCAB * 4)?,
            ));
        }
        let (x_q8, x_sc, base) = {
            let b = self.draft_batch_bufs.as_ref().unwrap();
            (b.1.ptr, b.2.ptr, b.3.ptr)
        };
        // Phase A: drafter layers per sequence; hidden rows 1..7 of draft `slot` -> rows 7 slot ..
        let mut pending = vec![(0usize, 0.0f32, usize::MAX); n];
        let mut slot = 0usize;
        for (i, &(seq, tok, max_k)) in reqs.iter().enumerate() {
            let pos = if seq == self.cur_seq {
                self.host_pos
            } else {
                self.seq_pos[seq]
            };
            let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
            let stream = self.draft_streams[i];
            unsafe {
                check_cu(
                    (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_ready, 0),
                    "cuStreamWaitEvent(draft)",
                )?;
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            let dst = (
                x_q8 + (slot * 7 * D) as u64,
                x_sc + (slot * 7 * (D / 64) * 4) as u64,
            );
            let (k, tau) = d.enqueue_draft_front(
                stream,
                self.embed.ptr(),
                self.embed_norm.ptr,
                None,
                tok,
                max_k,
                Some(dst),
            )?;
            if k > 0 {
                pending[i] = (k, tau, slot);
                slot += 1;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.draft_front_done[i], stream),
                        "cuEventRecord(draft front)",
                    )?;
                }
            }
        }
        // Phase B: one unembed GEMM over all `7 slot` rows on draft stream 0.
        if slot > 0 {
            let s0 = self.draft_streams[0];
            for (i, p) in pending.iter().enumerate() {
                if p.2 != usize::MAX && i != 0 {
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(s0, self.draft_front_done[i], 0),
                            "cuStreamWaitEvent(draft front)",
                        )?;
                    }
                }
            }
            let rows = 7 * slot;
            let mut pw = self.unembed_q8.codes_ptr();
            let mut pws = self.unembed_q8.scales64_ptr();
            let mut px = x_q8;
            let mut pxs = x_sc;
            let mut py = base;
            let mut r = VOCAB as i32;
            let mut c = D as i32;
            let mut bi = rows as i32;
            let mut ys = VOCAB as i32;
            let mut sc = 0.0f32;
            let mut args: [*mut c_void; 10] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut r as *mut _) as *mut c_void,
                (&mut c as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut ys as *mut _) as *mut c_void,
                (&mut sc as *mut _) as *mut c_void,
            ];
            let f = self.fns.q8_dp4a_gemm_b_ms4.unwrap();
            let grid = ((VOCAB as u32).div_ceil(16), (rows as u32).div_ceil(32));
            self.launch(s0, f, grid, 256, &mut args)?;
            unsafe {
                check_cu(
                    (self.ctx.api.cuEventRecord)(self.draft_base_ready, s0),
                    "cuEventRecord(draft base)",
                )?;
            }
        }
        // Phase C: Markov heads on each sequence's stream.
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            let (k, tau, sl) = pending[i];
            if sl == usize::MAX {
                continue;
            }
            let stream = self.draft_streams[i];
            if i != 0 {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(stream, self.draft_base_ready, 0),
                        "cuStreamWaitEvent(draft base)",
                    )?;
                }
            }
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            d.enqueue_markov(stream, k, tau, base + (sl * 7 * VOCAB * 4) as u64)?;
        }
        let mut out = Vec::with_capacity(n);
        for (i, &(seq, _, _)) in reqs.iter().enumerate() {
            self.ctx.sync_stream(self.draft_streams[i])?;
            let (k, tau, sl) = pending[i];
            let d = self.drafter.as_mut().unwrap();
            d.select_seq(seq)?;
            out.push(if sl == usize::MAX {
                Vec::new()
            } else {
                d.finish_draft(k, tau)?
            });
        }
        let cur = self.cur_seq;
        self.drafter.as_mut().unwrap().select_seq(cur)?;
        Ok(out)
    }

    /// DSpark drafts (up to `max_k`) for sequence `seq` after its pending token `next_tok`,
    /// from that sequence's own drafter context. Empty without a drafter (`--spec 0`).
    pub fn draft_for_seq(
        &mut self,
        seq: usize,
        next_tok: u32,
        max_k: usize,
    ) -> Result<Vec<u32>, String> {
        if self.dflash2.is_some() {
            return Ok(self
                .draft_for_seqs(&[(seq, next_tok, max_k)])?
                .pop()
                .unwrap_or_default());
        }
        let Some(d) = self.drafter.as_mut() else {
            return Ok(Vec::new());
        };
        let pos = if seq == self.cur_seq {
            self.host_pos
        } else {
            self.seq_pos[seq]
        };
        let max_k = max_k.min(self.max_ctx.saturating_sub(pos + 1));
        d.select_seq(seq)?;
        let r = d.draft_tokens(
            self.ctx.compute_stream,
            self.embed.ptr(),
            self.embed_norm.ptr,
            self.unembed_q8.ptrs_2(),
            next_tok,
            max_k,
        );
        d.select_seq(self.cur_seq)?;
        r
    }

    /// Benchmark-only: move the decode position to `pos` without prefilling the rows in between.
    /// Those KV rows hold whatever the cache contains (zeros after load), so the logits are not
    /// meaningful, but each decode step reads exactly as many KV rows as a real `pos`-token
    /// context does. Used by `bench` (`LEANSONIC_BENCH_DECODE_AT`) to time long-context decode
    /// without a multi-minute prefill.
    pub fn bench_jump_position(&mut self, pos: usize) -> Result<(), String> {
        if pos < self.host_pos || pos >= self.max_ctx {
            return Err(format!(
                "bench_jump_position: {pos} must be in [{}, {})",
                self.host_pos, self.max_ctx
            ));
        }
        self.ctx.bind_current()?;
        self.ctx.sync_compute()?;
        let p = pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoD_v2)(self.d_pos.ptr, (&p as *const i32).cast(), 4),
                "HtoD(bench pos)",
            )?;
        }
        self.host_pos = pos;
        Ok(())
    }

    /// `O(1)` Rewind of all 48 slots' `short_conv4` histories + `*d_pos` / `host_pos` (`keep < b_len`).
    pub fn rewind_speculative(&mut self, keep: usize, b_len: usize) -> Result<(), String> {
        if keep < b_len {
            let mut pseq = self.d_conv_seq.ptr;
            let mut phist = self.d_conv_hist_ptrs.ptr + (self.cur_seq * N_SLOT * 4 * 8) as u64;
            let mut ppos = self.d_pos.ptr;
            let mut kp = keep as i32;
            let mut bi = b_len as i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pseq as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut ppos as *mut _) as *mut c_void,
                (&mut kp as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(
                self.ctx.compute_stream,
                self.fns.conv_rewind,
                (9, (N_SLOT * 4) as u32),
                256,
                &mut args,
            )?;
            let rewind_n = b_len - keep;
            self.host_pos -= rewind_n;
            if let Some(ref bkv) = self.basin_kv {
                let mut b = bkv.borrow_mut();
                let gp = &mut b.global_eff_pos[self.cur_seq];
                *gp = gp.saturating_sub(rewind_n);
                let mut pg = self.d_global_pos.ptr;
                let mut delta = -(rewind_n as i32);
                let mut g_args: [*mut c_void; 2] = [
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut delta as *mut _) as *mut c_void,
                ];
                self.launch(
                    self.ctx.compute_stream,
                    self.fns.inc_pos_by,
                    (1, 1),
                    32,
                    &mut g_args,
                )?;
            }
        }
        Ok(())
    }

    /// Unified Greedy Generation Loop (`spec_k == 0` -> CUDA Graph Solo; `spec_k > 0` -> DSpark/Suffix + Batch Verify).
    /// Guarantees `0-ULP` lossless greedy token identity (`spec_k == 0` == `spec_k > 0`)!
    pub fn generate_greedy_tokens(
        &mut self,
        first_next: u32,
        n_gen: usize,
        stop_tok: Option<u32>,
        prompt_tokens: &[u32],
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, u32), String> {
        if n_gen == 0 {
            return Ok((Vec::new(), first_next));
        }

        let mut out_ids = Vec::with_capacity(n_gen);
        let mut cur_tok = first_next;

        if self.spec_k == 0 {
            for step in 0..n_gen {
                if Some(cur_tok) == stop_tok {
                    break;
                }
                out_ids.push(cur_tok);
                on_token(cur_tok);
                if stop_tok.is_some() && out_ids.len() >= n_gen {
                    break;
                }
                if step + 1 < n_gen || stop_tok.is_none() {
                    cur_tok = self.forward_greedy_token(cur_tok)?;
                }
            }
            return Ok((out_ids, cur_tok));
        }

        // Speculative Decoding (`DSpark` `mtp.safetensors` GPU Drafter or `SuffixDrafter` fallback)
        // Context copy (#177): with the neural drafter loaded, a round whose last
        // `spec_copy_match()` tokens already occurred in the prompt or output proposes the
        // tokens that followed them instead of running the drafter. Verification keeps the
        // output greedy-exact.
        let spilled = self.spilled_expert_layers > 0;
        let has_neural = self.has_neural_drafter();
        let copy_match = if has_neural {
            spec_copy_match()
        } else if spilled {
            std::env::var("LEANSONIC_SPEC_SPILLED_MATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8)
        } else {
            0
        };
        let mut copy_index = ContextCopyIndex::new(copy_match);
        let track_hist = !has_neural || copy_match > 0;
        let mut full_hist: Vec<u32> = if track_hist {
            let mut h = Vec::with_capacity(prompt_tokens.len() + n_gen + 8);
            h.extend_from_slice(prompt_tokens);
            h
        } else {
            Vec::new()
        };

        let mut steps_done = 0usize;
        // Draft pause: after `pause_after` steps in a row without an accepted draft, decode
        // the next `pause_len` tokens without drafting (8, doubling to 64 while drafts keep
        // failing). Drafting a context that rejects everything costs a full drafter pass per
        // token (e.g. 128K: drafter attention over the whole context). The emitted tokens are
        // the greedy tokens either way. `LEANSONIC_SPEC_PAUSE=0` disables the pause.
        let pause_after: usize = if spilled { 2 } else { 4 };
        let spilled_k_cap: usize = if !spilled {
            usize::MAX
        } else {
            std::env::var("LEANSONIC_SPEC_SPILLED_K")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&k| k >= 1)
                .unwrap_or(if has_neural {
                    if self.spilled_expert_layers >= 3 || !self.stage_host_up {
                        2
                    } else {
                        3
                    }
                } else if self.spilled_expert_layers >= 3 || !self.stage_host_up {
                    4
                } else {
                    5
                })
        };
        let pause_enabled = std::env::var("LEANSONIC_SPEC_PAUSE").map_or(true, |v| v != "0");
        let (mut zero_streak, mut pause_left, mut pause_len) = (0usize, 0usize, 8usize);
        let mut solo_ns_ema: f64 = 0.0;
        let mut spec_ns_ema: f64 = 0.0;
        let mut last_verify_row = None;
        while steps_done < n_gen {
            if Some(cur_tok) == stop_tok {
                break;
            }
            let rem_steps = n_gen - steps_done;
            let short_cap = if self.has_short_decode_regime() && self.host_pos < SHORT_UNSPLIT_CTX {
                SHORT_UNSPLIT_CTX - 1 - self.host_pos
            } else {
                usize::MAX
            };
            let max_draft = self
                .spec_k
                .min(spilled_k_cap)
                .min(rem_steps.saturating_sub(1))
                .min(self.max_ctx.saturating_sub(self.host_pos + 1))
                .min(short_cap);

            let paused = pause_left > 0;
            pause_left = pause_left.saturating_sub(1);
            // Cost pause: time the rounds where a verify can lose to solo decode, i.e. a neural
            // drafter on spilled layers, or the n-gram Suffix drafter on resident layers (no
            // neural drafter: auto released it, or none is loaded). Measured on the 16 GB pack at
            // 24/24, untimed Suffix rounds ran at 1.4–1.9 tok/step on prose / chat, 11% under solo.
            // (Spilled runs without a neural drafter only copy >= 8-token repeats: unchanged.)
            let step_t0 = (pause_enabled && (has_neural == spilled)).then(Instant::now);
            let copy_max_draft = if !spilled && self.spec_k > 0 {
                std::env::var("LEANSONIC_SPEC_COPY_MAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(MAX_SPEC_TOKENS - 1)
                    .min(MAX_SPEC_TOKENS - 1)
                    .min(rem_steps.saturating_sub(1))
                    .min(self.max_ctx.saturating_sub(self.host_pos + 1))
                    .min(short_cap)
            } else {
                max_draft
            };
            let copied = if copy_max_draft == 0 || paused {
                Vec::new()
            } else {
                copy_index.run(&full_hist, cur_tok, copy_max_draft)
            };
            let drafts = if max_draft == 0 || paused {
                Vec::new()
            } else if !copied.is_empty() {
                if has_neural {
                    self.spec_copy_rounds += 1;
                }
                copied
            } else if let Some(ref mut d) = self.dflash2 {
                d.draft_tokens(
                    self.ctx.compute_stream,
                    self.embed.ptr(),
                    self.embed_norm.ptr,
                    self.unembed_q8.ptrs_3(),
                    cur_tok,
                    max_draft,
                )?
            } else if let Some(ref mut d) = self.drafter {
                d.draft_tokens(
                    self.ctx.compute_stream,
                    self.embed.ptr(),
                    self.embed_norm.ptr,
                    self.unembed_q8.ptrs_2(),
                    cur_tok,
                    max_draft,
                )?
            } else if spilled {
                // On PCIe-spilled 16 GB GPUs without a neural drafter, `copy_index` (`>= 8`-token
                // rolling hash) already handled high-confidence repeats in O(1); avoid low-order
                // 2/3-gram guesses whose rejected verify batches cost 2.5x PCIe bandwidth.
                Vec::new()
            } else {
                SuffixDrafter::draft_from_history(&full_hist, cur_tok, max_draft)
            };

            if drafts.is_empty() {
                if pause_enabled && has_neural && !paused && max_draft > 0 {
                    zero_streak += 1;
                    if zero_streak >= pause_after {
                        pause_left = pause_len;
                        pause_len = (pause_len * 2).min(64);
                        zero_streak = 0;
                    }
                }
                out_ids.push(cur_tok);
                on_token(cur_tok);
                if track_hist {
                    full_hist.push(cur_tok);
                }
                steps_done += 1;
                if stop_tok.is_some() && out_ids.len() >= n_gen {
                    break;
                }
                let solo_t0 = step_t0.map(|_| Instant::now());
                cur_tok = self.forward_greedy_token(cur_tok)?;
                if let Some(t0) = solo_t0 {
                    let ns = t0.elapsed().as_nanos() as f64;
                    solo_ns_ema = if solo_ns_ema == 0.0 {
                        ns
                    } else {
                        0.75 * solo_ns_ema + 0.25 * ns
                    };
                }
                last_verify_row = None;
                continue;
            }

            let k_len = drafts.len();
            let b_len = k_len + 1;
            let mut verify_in = Vec::with_capacity(b_len);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafts);

            let preds = self.forward_verify_batch_tokens(&verify_in)?;
            self.spec_verify_steps += 1;
            self.spec_drafted_total += k_len;

            let mut accepted = 0usize;
            while accepted < k_len {
                if stop_tok.is_some() && Some(verify_in[accepted]) == stop_tok {
                    break;
                }
                if preds[accepted] == drafts[accepted] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            self.spec_accepted_total += accepted;
            let mut slower_than_solo = false;
            if let Some(t0) = step_t0 {
                let ns_per_tok = (t0.elapsed().as_nanos() as f64) / ((accepted + 1) as f64);
                spec_ns_ema = if spec_ns_ema == 0.0 {
                    ns_per_tok
                } else {
                    0.7 * spec_ns_ema + 0.3 * ns_per_tok
                };
                if solo_ns_ema > 0.0 && spec_ns_ema > solo_ns_ema * 1.03 {
                    pause_left = pause_left.max(pause_len);
                    pause_len = (pause_len * 2).min(64);
                    slower_than_solo = true;
                }
            }
            if accepted > 0 {
                zero_streak = 0;
                // An accepted draft resets the pause only when drafting is not losing to solo.
                if !slower_than_solo {
                    pause_len = 8;
                }
            } else if pause_enabled {
                zero_streak += 1;
                if zero_streak >= pause_after {
                    pause_left = pause_len;
                    pause_len = (pause_len * 2).min(64);
                    zero_streak = 0;
                }
            }
            // With a stop policy the scalar path leaves its terminal token
            // unconsumed, both for EOS and for the output-length limit.
            let verified = accepted + 1;
            let hit_stop = Some(verify_in[accepted]) == stop_tok;
            let terminal = stop_tok.is_some() && (hit_stop || verified == rem_steps);
            let keep = verified - usize::from(terminal);
            // A verify round starts with a non-stop token and rem_steps >= 2.
            debug_assert!(keep > 0);
            if keep < b_len {
                self.rewind_speculative(keep, b_len)?;
            }
            self.enqueue_drafter_context(keep)?;

            let emitted = verified - usize::from(hit_stop);
            for &token in &verify_in[..emitted] {
                out_ids.push(token);
                on_token(token);
                if track_hist {
                    full_hist.push(token);
                }
            }
            last_verify_row = Some(keep - 1);
            steps_done += emitted;
            if terminal {
                cur_tok = verify_in[accepted];
                break;
            }
            cur_tok = preds[accepted];
        }

        // A verify batch writes all rows into d_spec_logits. Preserve the
        // last committed row once so read_last_logits() observes it even
        // after a rejected draft or an EOS exit. Scalar steps write d_logits.
        if let Some(row) = last_verify_row {
            if self
                .cert_head
                .as_ref()
                .is_some_and(|ch| ch.should_dispatch(1))
            {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_act_q8_64.ptr,
                            self.prefill.d_b_act_codes.ptr + (row * D) as u64,
                            D,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative act_q8",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_act_sc_64.ptr,
                            self.prefill.d_b_act_scales.ptr + (row * (D / 64) * 4) as u64,
                            (D / 64) * 4,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative act_sc",
                    )?;
                }
                self.logits_dirty.set(true);
            } else {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoDAsync_v2)(
                            self.d_logits.ptr,
                            self.d_spec_logits.ptr + (row * VOCAB * 4) as u64,
                            VOCAB * 4,
                            self.ctx.compute_stream,
                        ),
                        "copy committed speculative logits",
                    )?;
                }
                self.logits_dirty.set(false);
            }
        }

        Ok((out_ids, cur_tok))
    }

    fn enqueue_copy_n(
        &self,
        stream: CUstream,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        n_floats: usize,
    ) -> Result<(), String> {
        let mut p_src = src;
        let mut p_dst = dst;
        let mut n = n_floats as i32;
        let mut args: [*mut c_void; 3] = [
            (&mut p_src as *mut _) as *mut c_void,
            (&mut p_dst as *mut _) as *mut c_void,
            (&mut n as *mut _) as *mut c_void,
        ];
        let grid_x = (n_floats as u32).div_ceil(256);
        self.launch(stream, self.fns.copy_d, (grid_x, 1), 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_ctrl_n_b_inner(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        msg_ptr: CUdeviceptr,
        ctrl: &CtrlGpu,
        n_ctrls: u32,
        b_len: usize,
        norm_bf16_ready: bool,
    ) -> Result<(), String> {
        let b_u32 = b_len as u32;
        let mut b_i32 = b_len as i32;
        let mut p_cur = cur_ptr;
        let mut p_msg = msg_ptr;
        let mut p_down = ctrl.down.ptr;
        let mut p_g = self.prefill.d_b_ctrl_g.ptr;
        if let (true, Some(f_norm), Some(f_tc)) = (
            self.tc_bf16 && self.tc_rows(b_len),
            self.fns.ctrl_norm_bf16_b,
            self.fns.bf16_tc_gemm_b,
        ) {
            // Offset past `mlp_hidden` + `router_logits` (`capacity * (D + N_EXP) * 4`) inside `pair_output`
            // so `ctrl_norm_bf16_b` is 100% disjoint even when `cur_ptr == layer_workspace.mlp_hidden`!
            let mut p_bf16 = self.prefill.layer_workspace.pair_output.ptr
                + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
            if !norm_bf16_ready {
                let mut norm_args: [*mut c_void; 3] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_msg as *mut _) as *mut c_void,
                    (&mut p_bf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_norm, (n_ctrls * b_u32, 1), 256, &mut norm_args)?;
            }
            let mut rows = 64i32;
            let mut cols = (2 * D) as i32;
            let t_blocks = b_u32.div_ceil(64);
            let mut t_blocks_i32 = t_blocks as i32;
            let mut gemm_args: [*mut c_void; 7] = [
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_bf16 as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut rows as *mut _) as *mut c_void,
                (&mut cols as *mut _) as *mut c_void,
                (&mut b_i32 as *mut _) as *mut c_void,
                (&mut t_blocks_i32 as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_tc, (1, t_blocks * n_ctrls), 256, &mut gemm_args)?;
        } else {
            let mut args1: [*mut c_void; 5] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_msg as *mut _) as *mut c_void,
                (&mut p_down as *mut _) as *mut c_void,
                (&mut p_g as *mut _) as *mut c_void,
                (&mut b_i32 as *mut _) as *mut c_void,
            ];
            // A short batch has too few blocks to amortize an eight-wide tile.
            // Optional symbols also support previously built external cubins.
            let (down, grid) = match (
                self.fns.ctrl_down_r8_t2_b,
                self.fns.ctrl_down_r4_b,
                self.fns.ctrl_down_r8_b,
            ) {
                (Some(f), _, _) if b_len >= 64 && self.ms_rows.get() == 0 => {
                    (f, (8, n_ctrls * b_u32.div_ceil(2)))
                }
                (_, Some(f), _) if (2..=12).contains(&(n_ctrls * b_u32)) => {
                    (f, (16, n_ctrls * b_u32))
                }
                (_, _, Some(f)) if n_ctrls * b_u32 >= 2 => (f, (8, n_ctrls * b_u32)),
                _ => (self.fns.ctrl_down_b, (64, n_ctrls * b_u32)),
            };
            self.launch(stream, down, grid, 256, &mut args1)?;
        }

        let mut p_gain = ctrl.gain.ptr;
        let mut p_forget = ctrl.forget.ptr;
        if self.tc_bf16 && self.tc_rows(b_len) {
            if let Some(f_apply_tc) = self.fns.ctrl_apply_tc_b {
                let t_blocks = b_u32.div_ceil(64);
                let mut tb = t_blocks as i32;
                let mut args_tc: [*mut c_void; 7] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut p_msg as *mut _) as *mut c_void,
                    (&mut p_g as *mut _) as *mut c_void,
                    (&mut p_gain as *mut _) as *mut c_void,
                    (&mut p_forget as *mut _) as *mut c_void,
                    (&mut b_i32 as *mut _) as *mut c_void,
                    (&mut tb as *mut _) as *mut c_void,
                ];
                return self.launch(
                    stream,
                    f_apply_tc,
                    (72, t_blocks * n_ctrls),
                    256,
                    &mut args_tc,
                );
            }
        }
        let mut args2: [*mut c_void; 6] = [
            (&mut p_cur as *mut _) as *mut c_void,
            (&mut p_msg as *mut _) as *mut c_void,
            (&mut p_g as *mut _) as *mut c_void,
            (&mut p_gain as *mut _) as *mut c_void,
            (&mut p_forget as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        if b_len >= 16 && self.ms_rows.get() == 0 {
            if let Some(f_t8) = self.fns.ctrl_apply_t8_b {
                return self.launch(
                    stream,
                    f_t8,
                    (9, n_ctrls * b_u32.div_ceil(8)),
                    256,
                    &mut args2,
                );
            }
        }
        if let Some(f_coal) = self.fns.ctrl_apply_coalesced_b {
            self.launch(stream, f_coal, (36, n_ctrls * b_u32), 64, &mut args2)
        } else {
            self.launch(
                stream,
                self.fns.ctrl_apply_b,
                (9, n_ctrls * b_u32),
                256,
                &mut args2,
            )
        }
    }

    fn enqueue_rmsnorm_quant_q8_64_b(
        &self,
        stream: CUstream,
        inp_ptr: CUdeviceptr,
        gamma_ptr: CUdeviceptr,
        count: u32,
        b_len: usize,
    ) -> Result<(), String> {
        let mut pin = inp_ptr;
        let mut pg = gamma_ptr;
        let mut pq = self.prefill.d_b_act_codes.ptr;
        let mut ps = self.prefill.d_b_act_scales.ptr;
        let mut b_i32 = b_len as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut pin as *mut _) as *mut c_void,
            (&mut pg as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.rmsnorm_quant_q8_64_b,
            (b_len as u32, count),
            256,
            &mut args,
        )
    }

    fn enqueue_quant_q8_64_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        cols: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let mut px = x_ptr;
        let mut pq = self.prefill.d_b_act_codes.ptr;
        let mut ps = self.prefill.d_b_act_scales.ptr;
        let mut c = cols as i32;
        let mut args: [*mut c_void; 4] = [
            (&mut px as *mut _) as *mut c_void,
            (&mut pq as *mut _) as *mut c_void,
            (&mut ps as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
        ];
        self.launch(
            stream,
            self.fns.quant_q8_64_b,
            ((cols / 64) as u32, b_len as u32),
            64,
            &mut args,
        )
    }

    fn enqueue_quant_q8_16_b(
        &self,
        stream: CUstream,
        x_ptr: CUdeviceptr,
        n_vecs: usize,
        cols: usize,
    ) -> Result<(), String> {
        self.enqueue_quant_q8_groups(
            stream,
            x_ptr,
            self.prefill.d_b_act_codes.ptr,
            self.prefill.d_b_act_scales.ptr,
            n_vecs,
            cols,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_gemm_slice_at(
        &self,
        stream: CUstream,
        w: &PlanarQ8Gpu,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        softcap: f32,
    ) -> Result<(), String> {
        self.enqueue_q8_gemm_ptrs(
            stream,
            w.codes.ptr,
            w.scales64.ptr,
            w.cols,
            row_offset,
            rows,
            act_slot,
            b_len,
            y_ptr,
            y_stride,
            softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_q8_gemm_ptrs(
        &self,
        stream: CUstream,
        w_codes_ptr: CUdeviceptr,
        w_scales_ptr: CUdeviceptr,
        w_cols: i32,
        row_offset: usize,
        rows: i32,
        act_slot: usize,
        b_len: usize,
        y_ptr: CUdeviceptr,
        y_stride: i32,
        softcap: f32,
    ) -> Result<(), String> {
        let cols = w_cols as usize;
        assert!(
            cols > 0 && cols.is_multiple_of(64),
            "ink2_q8_dp4a_gemm_b requires positive cols divisible by 64, got {cols}"
        );
        let mut pw = w_codes_ptr + (row_offset * cols) as u64;
        let mut pws = w_scales_ptr + (row_offset * (cols / 64) * 4) as u64;
        let mut px = self.prefill.d_b_act_codes.ptr + (act_slot * b_len * cols) as u64;
        let mut pxs = self.prefill.d_b_act_scales.ptr + (act_slot * b_len * (cols / 64) * 4) as u64;
        let mut py = y_ptr;
        let mut r = rows;
        let mut c = w_cols;
        let mut b_i32 = b_len as i32;
        let mut ys = y_stride;
        let mut sc = softcap;
        let mut args: [*mut c_void; 10] = [
            (&mut pw as *mut _) as *mut c_void,
            (&mut pws as *mut _) as *mut c_void,
            (&mut px as *mut _) as *mut c_void,
            (&mut pxs as *mut _) as *mut c_void,
            (&mut py as *mut _) as *mut c_void,
            (&mut r as *mut _) as *mut c_void,
            (&mut c as *mut _) as *mut c_void,
            (&mut b_i32 as *mut _) as *mut c_void,
            (&mut ys as *mut _) as *mut c_void,
            (&mut sc as *mut _) as *mut c_void,
        ];
        if self.tc_q8 && self.tc_rows(b_len) {
            if let Some(f_tc) = self.fns.q8_tc_gemm_b {
                let grid_x = (rows as u32).div_ceil(128);
                let grid_y = (b_len as u32).div_ceil(128);
                return self.launch_smem(stream, f_tc, (grid_x, grid_y), 512, 64_512, &mut args);
            }
        }
        let grid_x = (rows as u32).div_ceil(16);
        if b_len <= MAX_SPEC_TOKENS
            && cols <= 3072
            && std::env::var("LEANSONIC_Q8_R8_B8").map_or(true, |v| v != "0")
        {
            if cols == 2304 {
                if let Some(f_c2304) = self.fns.q8_gemm_c2304_r8_b8 {
                    let tiles = (rows as u32).div_ceil(8);
                    let gx = if rows > 16_384 { tiles.min(990) } else { tiles };
                    let mut r8_args: [*mut c_void; 9] = [
                        (&mut pw as *mut _) as *mut c_void,
                        (&mut pws as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                        (&mut r as *mut _) as *mut c_void,
                        (&mut b_i32 as *mut _) as *mut c_void,
                        (&mut ys as *mut _) as *mut c_void,
                        (&mut sc as *mut _) as *mut c_void,
                    ];
                    return self.launch(stream, f_c2304, (gx, 1), 256, &mut r8_args);
                }
            } else if cols == 3072 && softcap == 0.0 {
                if let Some(f_c3072) = self.fns.q8_gemm_c3072_r8_b8 {
                    let gx = (rows as u32).div_ceil(8);
                    let mut r8_args: [*mut c_void; 8] = [
                        (&mut pw as *mut _) as *mut c_void,
                        (&mut pws as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut py as *mut _) as *mut c_void,
                        (&mut r as *mut _) as *mut c_void,
                        (&mut b_i32 as *mut _) as *mut c_void,
                        (&mut ys as *mut _) as *mut c_void,
                    ];
                    return self.launch(stream, f_c3072, (gx, 1), 256, &mut r8_args);
                }
            }
        }
        if b_len <= 8 && cols <= 3072 {
            if let Some(f_b8) = self.fns.q8_dp4a_gemm_b8_fast {
                return self.launch(stream, f_b8, (grid_x, 1), 256, &mut args);
            }
        }
        let grid_y = (b_len as u32).div_ceil(8);
        // #107 / #420: multi-sequence and `9..=16` verify rounds use `ink2_q8_dp4a_gemm_b`
        // arithmetic with 4 or 8 token tiles per block, loading each weight fragment once.
        if (self.ms_rows.get() != 0 || b_len <= MAX_SPEC_TOKENS) && self.ms_gemm_tiles {
            let wide = grid_y > 4;
            let f = if wide {
                self.fns.q8_dp4a_gemm_b_ms8
            } else {
                self.fns.q8_dp4a_gemm_b_ms4
            };
            if let Some(f) = f {
                let gy = grid_y.div_ceil(if wide { 8 } else { 4 });
                return self.launch(stream, f, (grid_x, gy), 256, &mut args);
            }
        }
        self.launch(
            stream,
            self.fns.q8_dp4a_gemm_b,
            (grid_x, grid_y),
            256,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_short_conv4_par_b(
        &self,
        stream: CUstream,
        cur_ptr: CUdeviceptr,
        in_stride: i32,
        w_ptr: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        dyn_f4_stride: i32,
        hist_ptr: CUdeviceptr,
        out_ptr: CUdeviceptr,
        out_stride: i32,
        res_ptr: CUdeviceptr,
        res_stride: i32,
        save_blk_ptr: CUdeviceptr,
        channels: i32,
        b_len: usize,
        has_dyn: i32,
        do_res_add: i32,
    ) -> Result<bool, String> {
        // Multi-sequence rounds keep per-row histories (`ink2_short_conv4_ms`).
        if !self.par_conv || b_len < 32 || self.ms_rows.get() != 0 {
            return Ok(false);
        }
        let (Some(f_par), Some(f_commit)) = (
            self.fns.short_conv4_save_par_b,
            self.fns.short_conv4_commit_hist_b,
        ) else {
            return Ok(false);
        };
        let mut p_cur = cur_ptr;
        let mut ins = in_stride;
        let mut p_w = w_ptr;
        let mut p_dyn = dyn_ptr;
        let mut df4 = dyn_f4_stride;
        let mut p_hist = hist_ptr;
        let mut p_out = out_ptr;
        let mut outs = out_stride;
        let mut p_res = res_ptr;
        let mut ress = res_stride;
        let mut p_save = save_blk_ptr;
        let mut ch = channels;
        let mut bi = b_len as i32;
        let mut hd = has_dyn;
        let mut dr = do_res_add;
        let mut args: [*mut c_void; 15] = [
            (&mut p_cur as *mut _) as *mut c_void,
            (&mut ins as *mut _) as *mut c_void,
            (&mut p_w as *mut _) as *mut c_void,
            (&mut p_dyn as *mut _) as *mut c_void,
            (&mut df4 as *mut _) as *mut c_void,
            (&mut p_hist as *mut _) as *mut c_void,
            (&mut p_out as *mut _) as *mut c_void,
            (&mut outs as *mut _) as *mut c_void,
            (&mut p_res as *mut _) as *mut c_void,
            (&mut ress as *mut _) as *mut c_void,
            (&mut p_save as *mut _) as *mut c_void,
            (&mut ch as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
            (&mut hd as *mut _) as *mut c_void,
            (&mut dr as *mut _) as *mut c_void,
        ];
        let gx = (channels as u32).div_ceil(256);
        let gy = (b_len as u32).div_ceil(32);
        let vec4_ok = ((channels | in_stride | out_stride | res_stride) & 3) == 0
            && ((cur_ptr | out_ptr | res_ptr | save_blk_ptr) & 15) == 0
            && cur_ptr != out_ptr;
        if let Some(f_vec4) = self.fns.short_conv4_save_par_vec4_b.filter(|_| vec4_ok) {
            let gx4 = ((channels as u32) / 4).div_ceil(128);
            self.launch(stream, f_vec4, (gx4, gy), 128, &mut args)?;
        } else {
            self.launch(stream, f_par, (gx, gy), 256, &mut args)?;
        }

        let mut c_args: [*mut c_void; 5] = [
            (&mut p_cur as *mut _) as *mut c_void,
            (&mut ins as *mut _) as *mut c_void,
            (&mut p_hist as *mut _) as *mut c_void,
            (&mut ch as *mut _) as *mut c_void,
            (&mut bi as *mut _) as *mut c_void,
        ];
        self.launch(stream, f_commit, (gx, 1), 256, &mut c_args)?;
        Ok(true)
    }

    /// Row-independent short convolution of a multi-sequence round (#107): row `b` steps the
    /// history of sequence `ms_rows[b].y` (`hist_seq0` + `seq * hist_seq_bytes`).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_short_conv4_ms(
        &self,
        stream: CUstream,
        cur: CUdeviceptr,
        in_stride: i32,
        w: CUdeviceptr,
        dyn_ptr: CUdeviceptr,
        dyn_f4_stride: i32,
        hist_seq0: CUdeviceptr,
        hist_seq_bytes: u64,
        out: CUdeviceptr,
        out_stride: i32,
        res: CUdeviceptr,
        res_stride: i32,
        save_prev: CUdeviceptr,
        channels: i32,
        b_len: usize,
        has_dyn: i32,
        do_res_add: i32,
        slot_idx: usize,
        kind_off: usize,
    ) -> Result<(), String> {
        let (mut p_cur, mut ins, mut p_w, mut p_dyn, mut df4, mut p_hist) =
            (cur, in_stride, w, dyn_ptr, dyn_f4_stride, hist_seq0);
        let (mut p_out, mut outs, mut p_res, mut ress, mut p_save) =
            (out, out_stride, res, res_stride, save_prev);
        let mut p_rows = self.ms_rows.get();
        let (mut ch, mut hd, mut dr) = (channels, has_dyn, do_res_add);
        let mut hsf = (hist_seq_bytes / 4) as i32;
        let grid = ((channels as u32).div_ceil(256), b_len as u32);
        let xrec_base = self.ms_xrec.get();
        if xrec_base != 0 {
            // Verify round: rows read earlier rows of their sequence; histories are committed
            // afterwards (`commit_verify_round`).
            let mut p_j = self.d_ms_j.ptr;
            let mut p_x = xrec_base
                + ((slot_idx * CONV_XREC_SLOT_FLOATS + kind_off * MAX_MS_ROWS) * 4) as u64;
            if save_prev != 0 {
                let f = self
                    .fns
                    .short_conv4_save_vms
                    .ok_or("cubin lacks ink2_short_conv4_save_vms")?;
                let mut args: [*mut c_void; 18] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut ins as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut df4 as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut outs as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ress as *mut _) as *mut c_void,
                    (&mut p_save as *mut _) as *mut c_void,
                    (&mut p_rows as *mut _) as *mut c_void,
                    (&mut p_j as *mut _) as *mut c_void,
                    (&mut p_x as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                    (&mut hsf as *mut _) as *mut c_void,
                ];
                return self.launch(stream, f, grid, 256, &mut args);
            }
            let f = self
                .fns
                .short_conv4_vms
                .ok_or("cubin lacks ink2_short_conv4_vms")?;
            let mut args: [*mut c_void; 17] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut p_j as *mut _) as *mut c_void,
                (&mut p_x as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            return self.launch(stream, f, grid, 256, &mut args);
        }
        if save_prev != 0 {
            let f = self
                .fns
                .short_conv4_save_ms
                .ok_or("cubin lacks ink2_short_conv4_save_ms")?;
            let mut args: [*mut c_void; 16] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_save as *mut _) as *mut c_void,
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            self.launch(stream, f, grid, 256, &mut args)
        } else {
            let f = self
                .fns
                .short_conv4_ms
                .ok_or("cubin lacks ink2_short_conv4_ms")?;
            let mut args: [*mut c_void; 15] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_rows as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
                (&mut hsf as *mut _) as *mut c_void,
            ];
            self.launch(stream, f, grid, 256, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_batch_visit(
        &self,
        stream: CUstream,
        il: usize,
        slot_idx: usize,
        b_len: usize,
        n_blocks: &mut usize,
        msg_base_ptr: CUdeviceptr,
        record_seq: bool,
        spilled_schedule: &[usize],
        spilled_cursor: &mut usize,
    ) -> Result<(), String> {
        let l = &self.layers[il];
        let st = &self.slots[slot_idx];
        let b_u32 = b_len as u32;
        let (conv, conv_save, channels_per_block) =
            match self.fns.short_conv4_tiled.filter(|_| b_len >= 64) {
                Some((plain, save)) => (plain, Some(save), 32),
                None => (self.fns.short_conv4_b, self.fns.short_conv4_save_b, 256),
            };
        let kv_conv_grid = (1024 / channels_per_block, 1);
        let hidden_conv_grid = (D as u32 / channels_per_block, 1);
        let b_i32 = b_len as i32;
        let bd_floats = b_len * D;
        let bd_bytes = (bd_floats * 4) as u64;
        let has_msgs = msg_base_ptr != 0;
        let distinct_k_v = l.global || has_msgs;
        let norm_count: u32 = if distinct_k_v { 3 } else { 1 };
        let slot_seq_base = if record_seq {
            self.d_conv_seq.ptr + (slot_idx * CONV_SEQ_SLOT_FLOATS * 4) as u64
        } else {
            0
        };

        // 1–3. Batched Attention inputs `[xq, xk, xv]` + optional Loop Controller + `RMSNorm + Q8_64 / Q8_16_2T`!
        let memt_active_visit =
            l.global && self.memt.as_ref().is_some_and(|m| m.mode != MemTMode::Off);
        let use_attn_q8_16 = self.attn_q8_16
            && l.wo_q8.q16.is_some()
            && self.ms_rows.get() == 0
            && b_len <= MAX_SPEC_TOKENS;
        if !has_msgs {
            if let Some(ref aq) = l.attn_query {
                let n_q: u32 = if l.global { 3 } else { 1 };
                let fused_dm_fn = if memt_active_visit {
                    None
                } else if use_attn_q8_16 {
                    self.fns.depth_mix_rmsnorm_quant_q8_16_2t_b
                } else {
                    self.fns.depth_mix_rmsnorm_quant_q8_64_b
                };
                if let Some(f_fused) = fused_dm_fn {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pg = l.norms_packed.ptr;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_fused, (n_q, b_u32), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = *n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = aq.ptr;
                    let mut pout = self.prefill.layer_workspace.attn_x_in;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    if n_q > 1 {
                        if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                            let mut nqi = n_q as i32;
                            let mut m_args: [*mut c_void; 11] = [
                                (&mut pb as *mut _) as *mut c_void,
                                (&mut nb as *mut _) as *mut c_void,
                                (&mut sb as *mut _) as *mut c_void,
                                (&mut bo as *mut _) as *mut c_void,
                                (&mut bout as *mut _) as *mut c_void,
                                (&mut pc as *mut _) as *mut c_void,
                                (&mut ac as *mut _) as *mut c_void,
                                (&mut pq as *mut _) as *mut c_void,
                                (&mut pout as *mut _) as *mut c_void,
                                (&mut b3 as *mut _) as *mut c_void,
                                (&mut nqi as *mut _) as *mut c_void,
                            ];
                            self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
                        } else {
                            self.launch(
                                stream,
                                self.fns.depth_mix_b,
                                (n_q, b_u32),
                                256,
                                &mut args,
                            )?;
                        }
                    } else {
                        self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
                    }
                    if use_attn_q8_16 {
                        self.enqueue_rmsnorm_quant_q8_16_2t_b(
                            stream,
                            self.prefill.layer_workspace.attn_x_in,
                            l.norms_packed.ptr,
                            self.prefill.d_b_act_codes.ptr,
                            self.prefill.d_b_act_scales.ptr,
                            norm_count,
                            b_len,
                            false,
                        )?;
                    } else {
                        self.enqueue_rmsnorm_quant_q8_64_b(
                            stream,
                            self.prefill.layer_workspace.attn_x_in,
                            l.norms_packed.ptr,
                            norm_count,
                            b_len,
                        )?;
                    }
                }
            } else {
                // Layer 0 (`il == 0`): `!l.global && !has_msgs`, quantize `d_b_cur` directly (`0` `copy_d` launches!)
                debug_assert!(!distinct_k_v);
                if use_attn_q8_16 {
                    self.enqueue_rmsnorm_quant_q8_16_2t_b(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        l.norms_packed.ptr,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        1,
                        b_len,
                        false,
                    )?;
                } else {
                    self.enqueue_rmsnorm_quant_q8_64_b(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        l.norms_packed.ptr,
                        1,
                        b_len,
                    )?;
                }
            }
        } else {
            let aq = l.attn_query.as_ref().unwrap();
            let n_q: u32 = if l.global { 3 } else { 1 };
            let mut pb = self.prefill.d_b_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut sb = b_i32;
            let mut bo = 0i32;
            let mut bout = b_i32;
            let mut pc = self.prefill.d_b_cur.ptr;
            let mut ac = 1i32;
            let mut pq = aq.ptr;
            let mut pout = self.prefill.layer_workspace.attn_x_in;
            let mut b3 = i32::from(!l.global);
            let mut args: [*mut c_void; 10] = [
                (&mut pb as *mut _) as *mut c_void,
                (&mut nb as *mut _) as *mut c_void,
                (&mut sb as *mut _) as *mut c_void,
                (&mut bo as *mut _) as *mut c_void,
                (&mut bout as *mut _) as *mut c_void,
                (&mut pc as *mut _) as *mut c_void,
                (&mut ac as *mut _) as *mut c_void,
                (&mut pq as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut b3 as *mut _) as *mut c_void,
            ];
            let mut norm_bf16_ready = false;
            if let (true, Some(f_fused)) = (
                !record_seq
                    && self.tc_bf16
                    && self.tc_rows(b_len)
                    && self.fns.bf16_tc_gemm_b.is_some(),
                self.fns.depth_mix_multi_ctrl_norm_bf16_b,
            ) {
                let mut nqi = n_q as i32;
                let mut pmsg = msg_base_ptr;
                let mut pbf16 = self.prefill.layer_workspace.pair_output.ptr
                    + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
                let mut f_args: [*mut c_void; 13] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                    (&mut pmsg as *mut _) as *mut c_void,
                    (&mut pbf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_fused, (1, b_u32), 256, &mut f_args)?;
                norm_bf16_ready = true;
            } else if n_q > 1 || !record_seq {
                if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                    let mut nqi = n_q as i32;
                    let mut m_args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                        (&mut nqi as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
                } else {
                    self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
                }
            } else {
                self.launch(stream, self.fns.depth_mix_b, (n_q, b_u32), 256, &mut args)?;
            }
            self.enqueue_ctrl_n_b_inner(
                stream,
                self.prefill.layer_workspace.attn_x_in,
                msg_base_ptr,
                l.ctrl3.as_ref().unwrap(),
                3,
                b_len,
                norm_bf16_ready,
            )?;
            if use_attn_q8_16 {
                self.enqueue_rmsnorm_quant_q8_16_2t_b(
                    stream,
                    self.prefill.layer_workspace.attn_x_in,
                    l.norms_packed.ptr,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    norm_count,
                    b_len,
                    false,
                )?;
            } else {
                self.enqueue_rmsnorm_quant_q8_64_b(
                    stream,
                    self.prefill.layer_workspace.attn_x_in,
                    l.norms_packed.ptr,
                    norm_count,
                    b_len,
                )?;
            }
        }

        // Optional MemT Persistent Memory pre-attention hook (8 Global Attention visits only;
        // 0-ULP no-op when `self.memt` is `None` or `MemTMode::Off`).
        let memt_read_active = if l.global {
            if let (Some(memt), Some(m_idx)) =
                (self.memt.as_ref(), memt_slot_for_engine_slot(slot_idx))
            {
                if memt.mode != MemTMode::Off {
                    memt.run_pre_attention(
                        stream,
                        m_idx,
                        self.prefill.layer_workspace.attn_x_in,
                        l.norms_packed.ptr,
                        b_len,
                    )?;
                }
                memt.reads_active()
            } else {
                false
            }
        } else {
            false
        };

        let k_raw_ptr: CUdeviceptr;
        let k_in_stride: i32;
        let v_raw_ptr: CUdeviceptr;
        let v_in_stride: i32;

        if use_attn_q8_16 {
            if !distinct_k_v {
                self.enqueue_q8_16_2t_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    SWA_ALL_ROWS as i32,
                    0,
                    b_len,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    self.prefill.layer_workspace.qrgs,
                    SWA_ALL_ROWS as i32,
                    false,
                )?;
                k_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_K_OFFSET as u64) * 4;
                k_in_stride = SWA_ALL_ROWS as i32;
                v_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_V_OFFSET as u64) * 4;
                v_in_stride = SWA_ALL_ROWS as i32;
            } else {
                let kv_rows = if l.global { 1056i32 } else { 1024i32 };
                self.enqueue_q8_16_2t_qkv3(
                    stream,
                    l,
                    self.prefill.d_b_act_codes.ptr,
                    self.prefill.d_b_act_scales.ptr,
                    self.prefill.layer_workspace.qrgs,
                    self.prefill.layer_workspace.k_raw,
                    self.prefill.layer_workspace.v_raw,
                    b_len,
                    false,
                )?;
                k_raw_ptr = self.prefill.layer_workspace.k_raw;
                k_in_stride = kv_rows;
                v_raw_ptr = self.prefill.layer_workspace.v_raw;
                v_in_stride = kv_rows;
            }
        } else if !distinct_k_v {
            self.enqueue_q8_gemm_slice_at(
                stream,
                &l.wq_all_q8,
                0,
                SWA_ALL_ROWS as i32,
                0,
                b_len,
                self.prefill.layer_workspace.qrgs,
                SWA_ALL_ROWS as i32,
                0.0,
            )?;
            k_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_K_OFFSET as u64) * 4;
            k_in_stride = SWA_ALL_ROWS as i32;
            v_raw_ptr = self.prefill.layer_workspace.qrgs + (SWA_V_OFFSET as u64) * 4;
            v_in_stride = SWA_ALL_ROWS as i32;
        } else {
            let (wk_ref, wk_off, wv_ref, wv_off, kv_rows) = if l.global {
                (
                    l.wk_glob_q8.as_ref().unwrap(),
                    0usize,
                    l.wv_glob_q8.as_ref().unwrap(),
                    0usize,
                    1056i32,
                )
            } else {
                (
                    &l.wq_all_q8,
                    SWA_K_OFFSET,
                    &l.wq_all_q8,
                    SWA_V_OFFSET,
                    1024i32,
                )
            };
            if let (true, Some(f_qkv3_tc)) = (
                self.tc_q8 && self.tc_rows(b_len),
                self.fns.q8_tc_qkv3_gemm_b,
            ) {
                let mut pwq = l.wq_all_q8.codes.ptr;
                let mut pwqs = l.wq_all_q8.scales64.ptr;
                let mut pwk = wk_ref.codes.ptr + (wk_off * D) as u64;
                let mut pwks = wk_ref.scales64.ptr + (wk_off * (D / 64) * 4) as u64;
                let mut pwv = wv_ref.codes.ptr + (wv_off * D) as u64;
                let mut pwvs = wv_ref.scales64.ptr + (wv_off * (D / 64) * 4) as u64;
                let mut px = self.prefill.d_b_act_codes.ptr;
                let mut pxs = self.prefill.d_b_act_scales.ptr;
                let mut pyq = self.prefill.layer_workspace.qrgs;
                let mut pyk = self.prefill.layer_workspace.k_raw;
                let mut pyv = self.prefill.layer_workspace.v_raw;
                let mut rq = QRGS_ROWS as i32;
                let mut rkv = kv_rows;
                let mut bi = b_i32;
                let mut args: [*mut c_void; 14] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                ];
                let nb_q = (QRGS_ROWS as u32).div_ceil(128);
                let nb_kv = (kv_rows as u32).div_ceil(128);
                self.launch_smem(
                    stream,
                    f_qkv3_tc,
                    (nb_q + 2 * nb_kv, b_u32.div_ceil(128)),
                    512,
                    64_512,
                    &mut args,
                )?;
            } else if let (true, Some(f_qkv3_b8)) = (
                b_len <= MAX_SPEC_TOKENS
                    && self.ms_rows.get() == 0
                    && std::env::var("LEANSONIC_Q8_R8_B8").map_or(true, |v| v != "0"),
                self.fns.q8_qkv3_r8_b8,
            ) {
                let mut pwq = l.wq_all_q8.codes.ptr;
                let mut pwqs = l.wq_all_q8.scales64.ptr;
                let mut pwk = wk_ref.codes.ptr + (wk_off * D) as u64;
                let mut pwks = wk_ref.scales64.ptr + (wk_off * (D / 64) * 4) as u64;
                let mut pwv = wv_ref.codes.ptr + (wv_off * D) as u64;
                let mut pwvs = wv_ref.scales64.ptr + (wv_off * (D / 64) * 4) as u64;
                let mut px = self.prefill.d_b_act_codes.ptr;
                let mut pxs = self.prefill.d_b_act_scales.ptr;
                let mut pyq = self.prefill.layer_workspace.qrgs;
                let mut pyk = self.prefill.layer_workspace.k_raw;
                let mut pyv = self.prefill.layer_workspace.v_raw;
                let mut rq = QRGS_ROWS as i32;
                let mut rkv = kv_rows;
                let mut yqs = SWA_ALL_ROWS as i32;
                let mut bi = b_i32;
                let mut args: [*mut c_void; 15] = [
                    (&mut pwq as *mut _) as *mut c_void,
                    (&mut pwqs as *mut _) as *mut c_void,
                    (&mut pwk as *mut _) as *mut c_void,
                    (&mut pwks as *mut _) as *mut c_void,
                    (&mut pwv as *mut _) as *mut c_void,
                    (&mut pwvs as *mut _) as *mut c_void,
                    (&mut px as *mut _) as *mut c_void,
                    (&mut pxs as *mut _) as *mut c_void,
                    (&mut pyq as *mut _) as *mut c_void,
                    (&mut pyk as *mut _) as *mut c_void,
                    (&mut pyv as *mut _) as *mut c_void,
                    (&mut rq as *mut _) as *mut c_void,
                    (&mut rkv as *mut _) as *mut c_void,
                    (&mut yqs as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                ];
                let nb_q = (QRGS_ROWS as u32).div_ceil(8);
                let nb_kv = (kv_rows as u32).div_ceil(8);
                self.launch(stream, f_qkv3_b8, (nb_q + 2 * nb_kv, 1), 256, &mut args)?;
            } else {
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    &l.wq_all_q8,
                    0,
                    QRGS_ROWS as i32,
                    0,
                    b_len,
                    self.prefill.layer_workspace.qrgs,
                    SWA_ALL_ROWS as i32,
                    0.0,
                )?;
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    wk_ref,
                    wk_off,
                    kv_rows,
                    1,
                    b_len,
                    self.prefill.layer_workspace.k_raw,
                    kv_rows,
                    0.0,
                )?;
                self.enqueue_q8_gemm_slice_at(
                    stream,
                    wv_ref,
                    wv_off,
                    kv_rows,
                    2,
                    b_len,
                    self.prefill.layer_workspace.v_raw,
                    kv_rows,
                    0.0,
                )?;
            }
            k_raw_ptr = self.prefill.layer_workspace.k_raw;
            k_in_stride = kv_rows;
            v_raw_ptr = self.prefill.layer_workspace.v_raw;
            v_in_stride = kv_rows;
        }

        // 4. Register-Persistent / Token-Parallel Causal `short_conv4` for K & V
        let mut kv_pair: Vec<Conv4BArgs> = Vec::with_capacity(2);
        for (raw_ptr, raw_stride, conv_w, hist_ptr, dst_ptr, seq_off_floats) in [
            (
                k_raw_ptr,
                k_in_stride,
                l.k_conv4.ptr,
                st.hist_k_at(self.cur_seq),
                self.prefill.layer_workspace.k_conv,
                0usize,
            ),
            (
                v_raw_ptr,
                v_in_stride,
                l.v_conv4.ptr,
                st.hist_v_at(self.cur_seq),
                self.prefill.layer_workspace.v_conv,
                1024 * CONV_SEQ_STEPS,
            ),
        ] {
            let dyn_ptr = if l.global { raw_ptr + 1024 * 4 } else { 0 };
            if self.ms_rows.get() != 0 {
                let hist0 = hist_ptr - self.cur_seq as u64 * st.seq_hist_bytes;
                self.enqueue_short_conv4_ms(
                    stream,
                    raw_ptr,
                    raw_stride,
                    conv_w,
                    dyn_ptr,
                    264,
                    hist0,
                    st.seq_hist_bytes,
                    dst_ptr,
                    1024,
                    0,
                    0,
                    0,
                    1024,
                    b_len,
                    i32::from(l.global),
                    0,
                    slot_idx,
                    seq_off_floats / CONV_SEQ_STEPS,
                )?;
                continue;
            }
            if !record_seq
                && self.enqueue_short_conv4_par_b(
                    stream,
                    raw_ptr,
                    raw_stride,
                    conv_w,
                    dyn_ptr,
                    264,
                    hist_ptr,
                    dst_ptr,
                    1024,
                    0,
                    0,
                    0,
                    1024,
                    b_len,
                    i32::from(l.global),
                    0,
                )?
            {
                continue;
            }
            let mut p_cur = raw_ptr;
            let mut ins = raw_stride;
            let mut p_w = conv_w;
            let mut p_dyn = dyn_ptr;
            let mut df4 = 264i32; // 1056 / 4
            let mut p_hist = hist_ptr;
            let mut p_out = dst_ptr;
            let mut outs = 1024i32;
            let mut p_res: CUdeviceptr = 0;
            let mut ress = 0i32;
            let mut p_seq = if record_seq {
                slot_seq_base + (seq_off_floats * 4) as u64
            } else {
                0
            };
            let mut ch = 1024i32;
            let mut bi = b_i32;
            let mut hd = i32::from(l.global);
            let mut dr = 0i32;
            if self.fns.short_conv4_pair_b.is_some()
                && conv == self.fns.short_conv4_b
                && std::env::var("LEANSONIC_CONV_PAIR").map_or(true, |v| v != "0")
            {
                // K and V go out as one `ink2_short_conv4_pair_b` launch below.
                kv_pair.push(Conv4BArgs {
                    cur_base: p_cur,
                    w_conv4: p_w,
                    dyn_base: p_dyn,
                    hist3: p_hist,
                    out_base: p_out,
                    res_base: p_res,
                    seq_out: p_seq,
                    in_stride: ins,
                    dyn_f4_stride: df4,
                    out_stride: outs,
                    res_stride: ress,
                    channels: ch,
                    b: bi,
                    has_dyn: hd,
                    do_res_add: dr,
                });
                continue;
            }
            let mut args: [*mut c_void; 15] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, conv, kv_conv_grid, 256, &mut args)?;
        }
        match (kv_pair.as_mut_slice(), self.fns.short_conv4_pair_b) {
            ([k_args, v_args], Some(f_pair)) => {
                let mut args: [*mut c_void; 2] = [
                    (k_args as *mut Conv4BArgs).cast(),
                    (v_args as *mut Conv4BArgs).cast(),
                ];
                if b_len <= MAX_SPEC_TOKENS {
                    self.launch(stream, f_pair, ((1024 / 32) as u32, 2), 32, &mut args)?;
                } else {
                    self.launch(stream, f_pair, (kv_conv_grid.0, 2), 256, &mut args)?;
                }
            }
            ([], _) => {}
            _ => return Err("short_conv4 K/V pair: expected two launches".into()),
        }

        // 5. Batched Q/R/K Clip + V RMSNorm + KV Cache Write (Ring-Hazard-Free via `1088 >= 1024 + 64`!)
        if !record_seq && self.ms_rows.get() == 0 && l.global && self.basin_kv.is_some() {
            self.basin_kv_prefill_prepare_slot(stream, slot_idx, st, b_len)?;
        }
        {
            let mut pqrgs = self.prefill.layer_workspace.qrgs;
            let mut qstride = SWA_ALL_ROWS as i32;
            let mut pk = self.prefill.layer_workspace.k_conv;
            let mut pv = self.prefill.layer_workspace.v_conv;
            let mut pqc = l.q_clip.ptr;
            let mut prc = l.rel_clip.ptr;
            let mut pkc = st.k_at(self.cur_seq);
            let mut pvc = st.v_at(self.cur_seq);
            let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
            let mut ppos = self.pos_ptr_for_slot(l.global);
            let mut cap = st.kv_cap as i32;
            let mut ig = i32::from(l.global);
            if self.ms_rows.get() != 0 {
                // Multi-sequence round: sequence 0's buffers + per-row `{pos, seq}`.
                pkc = st.k_at(0);
                pvc = st.v_at(0);
                (pks, pvs) = st.kv_scale_ptrs_at(0);
                ppos = if l.global && self.basin_kv.is_some() {
                    self.d_ms_global_rows.ptr
                } else {
                    self.ms_rows.get()
                };
                let mut skb = st.seq_kv_bytes as i64;
                let mut ssf = (st.seq_scale_bytes / 4) as i32;
                let mut args: [*mut c_void; 15] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pqc as *mut _) as *mut c_void,
                    (&mut prc as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut skb as *mut _) as *mut c_void,
                    (&mut ssf as *mut _) as *mut c_void,
                ];
                let f = self
                    .fns
                    .prep_qkv_and_cache_ms
                    .ok_or("cubin lacks ink2_prep_qkv_and_cache_ms")?;
                self.launch(stream, f, (5, b_u32), 256, &mut args)?;
            } else {
                let mut args: [*mut c_void; 13] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut pk as *mut _) as *mut c_void,
                    (&mut pv as *mut _) as *mut c_void,
                    (&mut pqc as *mut _) as *mut c_void,
                    (&mut prc as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    self.fns.prep_qkv_and_cache_b,
                    (5, b_u32),
                    256,
                    &mut args,
                )?;
            }
        }

        // 6. Batched GQA Relative-Bias + Sink Attention + In-Register `Q8_64` Epilogue!
        if !record_seq && self.ms_rows.get() == 0 && l.global && self.basin_kv.is_some() {
            self.basin_kv_prefill_append_slot(stream, slot_idx, st, b_len)?;
        }
        let mut attn_done = false;
        if !memt_read_active && !record_seq && self.tc_attn && self.tc_rows(b_len) {
            let total_kv = if l.global {
                if let Some(ref bkv) = self.basin_kv {
                    bkv.borrow().global_eff_pos[self.cur_seq] + b_len
                } else {
                    self.host_pos + b_len
                }
            } else {
                self.host_pos + b_len
            };
            let use_long_split = l.global
                && total_kv >= 8192
                && self.fns.flash_attn_split_combine_q8_b.is_some()
                && if st.k_scale.is_some() {
                    self.fns.flash_attn_tc_split_b_i8.is_some()
                } else {
                    self.fns.flash_attn_tc_split_b.is_some()
                };
            if use_long_split {
                // `n_splits = 6` (`1,536` CTAs = `99.7%` wave eff on 110-SM PRO 5000) or `5` (`1,280` CTAs = `100%` on 80-SM PRO 4500),
                // reusing dead `k_raw .. pair_output_end` (`<= 9,504 * b_len <= 9,832 * capacity` dwords, `0` extra VRAM)!
                let long_splits: u32 = std::env::var("LEANSONIC_LONG_SPLITS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(if b_len >= 16384 && self.host_pos == 0 {
                        1
                    } else if b_len >= 4096 && self.host_pos < 24_576 {
                        3
                    } else if b_len >= 4096 || self.ctx.device_name.contains("4500") {
                        5
                    } else {
                        6
                    });
                let mut part_o_ptr = self.prefill.layer_workspace.k_raw;
                let mut part_ml_ptr =
                    part_o_ptr + (long_splits as usize * b_len * N_HEAD * 64 * 4) as u64;
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let mut ppos = self.d_pos.ptr;
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut bi = b_i32;
                if st.k_scale.is_some() {
                    let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                    let f_sp_i8 = self.fns.flash_attn_tc_split_b_i8.unwrap();
                    let mut s_args: [*mut c_void; 13] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp_i8,
                        (8, b_u32.div_ceil(64), long_splits),
                        384,
                        63_984,
                        &mut s_args,
                    )?;
                } else if let (true, Some(f_sp80)) =
                    (self.flash_split96, self.fns.flash_attn_tc_split80_b)
                {
                    let mut s80_args: [*mut c_void; 9] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp80,
                        (b_u32.div_ceil(80), 8, long_splits),
                        480,
                        99_920,
                        &mut s80_args,
                    )?;
                } else {
                    let f_sp = self.fns.flash_attn_tc_split_b.unwrap();
                    let mut s_args: [*mut c_void; 11] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut part_o_ptr as *mut _) as *mut c_void,
                        (&mut part_ml_ptr as *mut _) as *mut c_void,
                    ];
                    self.launch_smem_3d(
                        stream,
                        f_sp,
                        (8, b_u32.div_ceil(64), long_splits),
                        384,
                        64_496,
                        &mut s_args,
                    )?;
                }
                let f_comb = self.fns.flash_attn_split_combine_q8_b.unwrap();
                let mut n_sp = long_splits as i32;
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut c_args: [*mut c_void; 8] = [
                    (&mut part_o_ptr as *mut _) as *mut c_void,
                    (&mut part_ml_ptr as *mut _) as *mut c_void,
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut n_sp as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_comb, (N_HEAD as u32, b_u32), 64, &mut c_args)?;
                attn_done = true;
            } else if st.k_scale.is_some() {
                if let Some(f_flash_i8) = self.fns.flash_attn_tc_q8_b_i8 {
                    let mut pqrgs = self.prefill.layer_workspace.qrgs;
                    let mut qstride = SWA_ALL_ROWS as i32;
                    let mut prp = l.rel_proj.ptr;
                    let mut pkc = st.k_at(self.cur_seq);
                    let mut pvc = st.v_at(self.cur_seq);
                    let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                    let mut ppos = self.d_pos.ptr;
                    let mut cap = st.kv_cap as i32;
                    let mut ig = i32::from(l.global);
                    let mut bi = b_i32;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 13] = [
                        (&mut pqrgs as *mut _) as *mut c_void,
                        (&mut qstride as *mut _) as *mut c_void,
                        (&mut prp as *mut _) as *mut c_void,
                        (&mut pkc as *mut _) as *mut c_void,
                        (&mut pvc as *mut _) as *mut c_void,
                        (&mut pks as *mut _) as *mut c_void,
                        (&mut pvs as *mut _) as *mut c_void,
                        (&mut ppos as *mut _) as *mut c_void,
                        (&mut cap as *mut _) as *mut c_void,
                        (&mut ig as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch_smem(
                        stream,
                        f_flash_i8,
                        (8, b_u32.div_ceil(64)),
                        384,
                        63_984,
                        &mut args,
                    )?;
                    attn_done = true;
                }
            } else if let Some(f_flash_tc) = self.fns.flash_attn_tc_q8_b {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut bi = b_i32;
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 11] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch_smem(
                    stream,
                    f_flash_tc,
                    (8, b_u32.div_ceil(64)),
                    384,
                    64_496,
                    &mut args,
                )?;
                attn_done = true;
            }
        }
        let g_batch = if memt_read_active {
            0
        } else if self.ms_rows.get() == 0 && b_len <= MAX_SPEC_TOKENS {
            if record_seq
                && self.has_short_decode_regime()
                && self.host_pos + b_len <= SHORT_UNSPLIT_CTX
            {
                0
            } else if l.global {
                self.attn_split_g_decode_global
            } else {
                self.attn_split_g_decode
            }
        } else {
            self.attn_split_g
        };
        if !attn_done && g_batch == 0 {
            // Small speculative verification batches match the active decode attention path (`spec 0 == spec K`).
            let q8_opt = if memt_read_active {
                None
            } else if use_attn_q8_16 {
                if self.g1_attn {
                    self.fns.gqa_attn_g1_q8_16_2t_decode.map(|f| (f, 8u32))
                } else {
                    None
                }
            } else {
                let g1_opt = if record_seq && b_len <= MAX_SPEC_TOKENS {
                    self.attn_g1_q8_fn(st).map(|f| (f, 8u32))
                } else {
                    None
                };
                g1_opt.or_else(|| {
                    self.attn_q8_fn(st, record_seq && b_len <= MAX_SPEC_TOKENS)
                        .map(|f| (f, 24u32))
                })
            };
            if let Some((f_attn_q8, attn_ctas)) = q8_opt {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_attn_q8, (attn_ctas, b_u32), 256, &mut args)?;
            } else {
                let mut pqrgs = self.prefill.layer_workspace.qrgs;
                let mut qstride = SWA_ALL_ROWS as i32;
                let mut prp = l.rel_proj.ptr;
                let mut pkc = st.k_at(self.cur_seq);
                let mut pvc = st.v_at(self.cur_seq);
                let (mut pks, mut pvs) = st.kv_scale_ptrs_at(self.cur_seq);
                let mut ppos = self.pos_ptr_for_slot(l.global);
                let mut cap = st.kv_cap as i32;
                let mut ig = i32::from(l.global);
                let mut pout = self.prefill.layer_workspace.attn_out;
                let mut args: [*mut c_void; 11] = [
                    (&mut pqrgs as *mut _) as *mut c_void,
                    (&mut qstride as *mut _) as *mut c_void,
                    (&mut prp as *mut _) as *mut c_void,
                    (&mut pkc as *mut _) as *mut c_void,
                    (&mut pvc as *mut _) as *mut c_void,
                    (&mut pks as *mut _) as *mut c_void,
                    (&mut pvs as *mut _) as *mut c_void,
                    (&mut ppos as *mut _) as *mut c_void,
                    (&mut cap as *mut _) as *mut c_void,
                    (&mut ig as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                ];
                self.launch(
                    stream,
                    self.fns.gqa_rel_sink_attn_b,
                    (24, b_u32),
                    256,
                    &mut args,
                )?;
                if memt_read_active {
                    self.memt.as_ref().unwrap().add_readout_to_attn_out(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        b_len,
                    )?;
                }
                if use_attn_q8_16 {
                    self.enqueue_quant_q8_16_2t_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        3072,
                        b_len,
                    )?;
                } else {
                    self.enqueue_quant_q8_64_b(
                        stream,
                        self.prefill.layer_workspace.attn_out,
                        3072,
                        b_len,
                    )?;
                }
            }
        } else if !attn_done {
            // A multi-sequence round passes sequence 0's caches (+ per-row sequence offsets).
            let kv_seq = if self.ms_rows.get() != 0 {
                0
            } else {
                self.cur_seq
            };
            self.enqueue_gqa_attn_split_impl(
                stream,
                self.prefill.layer_workspace.qrgs,
                SWA_ALL_ROWS as i32,
                l.rel_proj.ptr,
                st.k_at(kv_seq),
                st.v_at(kv_seq),
                st.kv_scale_ptrs_at(kv_seq),
                st.kv_cap as i32,
                i32::from(l.global),
                self.prefill.layer_workspace.attn_out,
                self.prefill.d_b_act_codes.ptr,
                self.prefill.d_b_act_scales.ptr,
                b_len,
                (self.ms_rows.get() != 0).then_some((st.seq_kv_bytes, st.seq_scale_bytes)),
                use_attn_q8_16,
                memt_read_active,
            )?;
        }

        // 7. `wo` Batched `Q8_64 / Q8_16_2T` GEMM + `attn_sconv` (+ fused block-start save!)
        let is_block_start = il.is_multiple_of(6);
        let save_blk_ptr = if is_block_start {
            let blk_dst = self.prefill.d_b_blocks.ptr + (*n_blocks as u64) * bd_bytes;
            *n_blocks += 1;
            blk_dst
        } else {
            0
        };
        let attn_res_ptr = if is_block_start {
            0
        } else {
            self.prefill.d_b_cur.ptr
        };
        let allow_wo_conv_b8 = self.ms_rows.get() == 0
            && b_len <= MAX_SPEC_TOKENS
            && l.wo_q8.cols == 3072
            && std::env::var("LEANSONIC_WO_CONV_B8").map_or(true, |v| v != "0");
        let wo_conv_fused_done = if let (true, true, Some(f_wo_q16)) = (
            use_attn_q8_16,
            allow_wo_conv_b8,
            self.fns.wo_conv4_save_q8_16_2t_c3072_r8_b8,
        ) {
            let (ref wo_c16, ref wo_s16) = *l.wo_q8.q16.as_ref().unwrap();
            let mut pw = wo_c16.ptr;
            let mut pws = wo_s16.ptr;
            let mut px = self.prefill.d_b_act_codes.ptr;
            let mut pxs = self.prefill.d_b_act_scales.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.prefill.d_b_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq = if record_seq {
                slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 11] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut pseq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_wo_q16, ((D / 8) as u32, 1), 256, &mut args)?;
            true
        } else if let (false, true, Some(f_wo_sc)) = (
            use_attn_q8_16,
            allow_wo_conv_b8,
            self.fns.wo_conv4_save_c3072_r8_b8,
        ) {
            let mut pw = l.wo_q8.codes.ptr;
            let mut pws = l.wo_q8.scales64.ptr;
            let mut px = self.prefill.d_b_act_codes.ptr;
            let mut pxs = self.prefill.d_b_act_scales.ptr;
            let mut pwc = l.attn_conv4.ptr;
            let mut phist = st.hist_attn_at(self.cur_seq);
            let mut pcur = self.prefill.d_b_cur.ptr;
            let mut psave = save_blk_ptr;
            let mut pseq = if record_seq {
                slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut dr = i32::from(!is_block_start);
            let mut args: [*mut c_void; 11] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pws as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut pxs as *mut _) as *mut c_void,
                (&mut pwc as *mut _) as *mut c_void,
                (&mut phist as *mut _) as *mut c_void,
                (&mut pcur as *mut _) as *mut c_void,
                (&mut psave as *mut _) as *mut c_void,
                (&mut pseq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_wo_sc, ((D / 8) as u32, 1), 256, &mut args)?;
            true
        } else if use_attn_q8_16 {
            self.enqueue_q8_16_2t_gemm_slice_at(
                stream,
                &l.wo_q8,
                0,
                D as i32,
                0,
                b_len,
                self.prefill.d_b_act_codes.ptr,
                self.prefill.d_b_act_scales.ptr,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                false,
            )?;
            false
        } else {
            self.enqueue_q8_gemm_slice_at(
                stream,
                &l.wo_q8,
                0,
                D as i32,
                0,
                b_len,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                0.0,
            )?;
            false
        };
        let attn_conv_done = if wo_conv_fused_done {
            true
        } else if self.ms_rows.get() != 0 {
            self.enqueue_short_conv4_ms(
                stream,
                self.prefill.layer_workspace.wo_out,
                D as i32,
                l.attn_conv4.ptr,
                0,
                0,
                st.hist_attn_at(0),
                st.seq_hist_bytes,
                self.prefill.d_b_cur.ptr,
                D as i32,
                attn_res_ptr,
                D as i32,
                save_blk_ptr,
                D as i32,
                b_len,
                0,
                i32::from(!is_block_start),
                slot_idx,
                2048,
            )?;
            true
        } else {
            false
        };
        let attn_conv_done = attn_conv_done
            || !record_seq
                && self.enqueue_short_conv4_par_b(
                    stream,
                    self.prefill.layer_workspace.wo_out,
                    D as i32,
                    l.attn_conv4.ptr,
                    0,
                    0,
                    st.hist_attn_at(self.cur_seq),
                    self.prefill.d_b_cur.ptr,
                    D as i32,
                    attn_res_ptr,
                    D as i32,
                    save_blk_ptr,
                    D as i32,
                    b_len,
                    0,
                    i32::from(!is_block_start),
                )?;
        if !attn_conv_done {
            if let Some(f_sc_save_b) = conv_save {
                let mut p_cur = self.prefill.layer_workspace.wo_out;
                let mut ins = D as i32;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut df4 = 0i32;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.prefill.d_b_cur.ptr;
                let mut outs = D as i32;
                let mut p_res = attn_res_ptr;
                let mut ress = D as i32;
                let mut p_save = save_blk_ptr;
                let mut p_seq = if record_seq {
                    slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
                } else {
                    0
                };
                let mut ch = D as i32;
                let mut bi = b_i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 16] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut ins as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut df4 as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut outs as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ress as *mut _) as *mut c_void,
                    (&mut p_save as *mut _) as *mut c_void,
                    (&mut p_seq as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_sc_save_b, hidden_conv_grid, 256, &mut args)?;
            } else {
                if save_blk_ptr != 0 {
                    self.enqueue_copy_n(stream, self.prefill.d_b_cur.ptr, save_blk_ptr, bd_floats)?;
                }
                let mut p_cur = self.prefill.layer_workspace.wo_out;
                let mut ins = D as i32;
                let mut p_w = l.attn_conv4.ptr;
                let mut p_dyn: CUdeviceptr = 0;
                let mut df4 = 0i32;
                let mut p_hist = st.hist_attn_at(self.cur_seq);
                let mut p_out = self.prefill.d_b_cur.ptr;
                let mut outs = D as i32;
                let mut p_res = attn_res_ptr;
                let mut ress = D as i32;
                let mut p_seq = if record_seq {
                    slot_seq_base + (2048 * CONV_SEQ_STEPS * 4) as u64
                } else {
                    0
                };
                let mut ch = D as i32;
                let mut bi = b_i32;
                let mut hd = 0i32;
                let mut dr = i32::from(!is_block_start);
                let mut args: [*mut c_void; 15] = [
                    (&mut p_cur as *mut _) as *mut c_void,
                    (&mut ins as *mut _) as *mut c_void,
                    (&mut p_w as *mut _) as *mut c_void,
                    (&mut p_dyn as *mut _) as *mut c_void,
                    (&mut df4 as *mut _) as *mut c_void,
                    (&mut p_hist as *mut _) as *mut c_void,
                    (&mut p_out as *mut _) as *mut c_void,
                    (&mut outs as *mut _) as *mut c_void,
                    (&mut p_res as *mut _) as *mut c_void,
                    (&mut ress as *mut _) as *mut c_void,
                    (&mut p_seq as *mut _) as *mut c_void,
                    (&mut ch as *mut _) as *mut c_void,
                    (&mut bi as *mut _) as *mut c_void,
                    (&mut hd as *mut _) as *mut c_void,
                    (&mut dr as *mut _) as *mut c_void,
                ];
                self.launch(stream, conv, hidden_conv_grid, 256, &mut args)?;
            }
        }

        // 8. Fused Batched MLP Prologue (`depth_mix + rmsnorm_d + quant_q8_16` when `!has_msgs`)
        let has_nvfp4_tc = self.tc_nvfp4
            && self.tc_rows(b_len)
            && self.fns.quant_nvfp4_2term_b.is_some()
            && self.fns.gather_nvfp4_sorted_b.is_some()
            && match &l.expert_scales {
                ExpertScales::Nvfp4 { s13, s2, .. } => {
                    s13.kernels.nvfp4_tc_up_situ.is_some() && s2.kernels.nvfp4_tc_down.is_some()
                }
                ExpertScales::Mxfp8 { .. } | ExpertScales::Flist { .. } => false,
            };
        let [w13, w2] = &self.expert_weights[il];
        const EXP_W13_BYTES: usize = 2 * FF * (D / 2);
        const EXP_W2_BYTES: usize = D * (FF / 2);
        let pair_rows = b_len * TOP_K;
        let pair_end = self.prefill.layer_workspace.pair_output.ptr
            + self.prefill.layer_workspace.pair_output.byte_len as u64;
        let stage_reserved =
            (pair_rows * (D + D / 8 + 4)).max(self.prefill.capacity * ((D + N_EXP) * 4 + D * 2));
        let stage_ptr =
            (self.prefill.layer_workspace.pair_output.ptr + stage_reserved as u64 + 4095) & !4095;
        let avail_stage = pair_end.saturating_sub(stage_ptr) as usize;
        let half_stage_bytes = (avail_stage / 2) & !4095;
        let pingpong_exps = (half_stage_bytes / EXP_W13_BYTES).min(N_EXP);
        let use_async_w13_pingpong = has_nvfp4_tc
            && !record_seq
            && stream == self.ctx.compute_stream
            && pingpong_exps >= 3
            && matches!(l.expert_scales, ExpertScales::Nvfp4 { .. })
            && matches!(w13, TierBuf::HostPinned(_));
        let pf_opt = if use_async_w13_pingpong && !spilled_schedule.is_empty() {
            self.d_w13_prefetch.as_ref()
        } else {
            None
        };
        let pf_n = pf_opt.map(|pf| pf.pf_exps.min(N_EXP)).unwrap_or(0);
        let next_spilled_il = if pf_opt.is_some() {
            let idx = *spilled_cursor;
            *spilled_cursor += 1;
            spilled_schedule.get(idx + 1).copied()
        } else {
            None
        };
        if use_async_w13_pingpong && pf_n < N_EXP {
            // Attention finished reading `wo_out` in `pair_output` tail: start Copy-Engine HtoD prefetch
            // of Batch 0 & Batch 1 (`[pf_n .. )`) on `h2d_stream` NOW so MLP Prologue + Router + Quant + Gather overlap PCIe!
            if let TierBuf::HostPinned(hp) = w13 {
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(self.stage_events.comp_done[0], stream),
                        "cuEventRecord(attn_tail_done)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(
                            self.ctx.h2d_stream,
                            self.stage_events.comp_done[0],
                            0,
                        ),
                        "cuStreamWaitEvent(h2d_wait_attn_tail)",
                    )?;
                    let b0_end = (pf_n + pingpong_exps).min(N_EXP);
                    check_cu(
                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                            stage_ptr,
                            hp.host_ptr.add(pf_n * EXP_W13_BYTES).cast(),
                            (b0_end - pf_n) * EXP_W13_BYTES,
                            self.ctx.h2d_stream,
                        ),
                        "HtoD(w13_pingpong_b0)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuEventRecord)(
                            self.stage_events.h2d_ready[0],
                            self.ctx.h2d_stream,
                        ),
                        "cuEventRecord(w13_b0_ready)",
                    )?;
                    if b0_end < N_EXP {
                        let b1_end = (b0_end + pingpong_exps).min(N_EXP);
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                stage_ptr + half_stage_bytes as u64,
                                hp.host_ptr.add(b0_end * EXP_W13_BYTES).cast(),
                                (b1_end - b0_end) * EXP_W13_BYTES,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(w13_pingpong_b1)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(
                                self.stage_events.h2d_ready[1],
                                self.ctx.h2d_stream,
                            ),
                            "cuEventRecord(w13_b1_ready)",
                        )?;
                    }
                }
            }
        }

        let wants_mlp_q8_16 =
            matches!(l.expert_scales, ExpertScales::Nvfp4 { .. }) && !has_nvfp4_tc;
        let mut mlp_h_ready = false;
        let mut mlp_q8_16_ready = false;
        if !has_msgs {
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = *n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = l.mlp_query.ptr;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
                let mut dq = i32::from(wants_mlp_q8_16);
                let mut pq8 = self.prefill.d_b_act_codes.ptr;
                let mut psc = self.prefill.d_b_act_scales.ptr;
                let mut args: [*mut c_void; 12] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut dq as *mut _) as *mut c_void,
                    (&mut pq8 as *mut _) as *mut c_void,
                    (&mut psc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_mlp_fused, (1, b_u32), 256, &mut args)?;
                mlp_h_ready = true;
                mlp_q8_16_ready = wants_mlp_q8_16;
            }
        }
        if !mlp_h_ready {
            let mut pb = self.prefill.d_b_blocks.ptr;
            let mut nb = *n_blocks as i32;
            let mut sb = b_i32;
            let mut bo = 0i32;
            let mut bout = b_i32;
            let mut pc = self.prefill.d_b_cur.ptr;
            let mut ac = 1i32;
            let mut pq = l.mlp_query.ptr;
            let mut pout = self.prefill.layer_workspace.mlp_hidden;
            let mut b3 = 0i32;
            let mut mlp_norm_bf16_ready = false;
            if let (true, Some(f_fused)) = (
                has_msgs
                    && !record_seq
                    && self.tc_bf16
                    && self.tc_rows(b_len)
                    && self.fns.bf16_tc_gemm_b.is_some(),
                self.fns.depth_mix_multi_ctrl_norm_bf16_b,
            ) {
                let mut nqi = 1i32;
                let mut pmsg = msg_base_ptr + 3 * bd_bytes;
                let mut pbf16 = self.prefill.layer_workspace.pair_output.ptr
                    + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
                let mut f_args: [*mut c_void; 13] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                    (&mut pmsg as *mut _) as *mut c_void,
                    (&mut pbf16 as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_fused, (1, b_u32), 256, &mut f_args)?;
                mlp_norm_bf16_ready = true;
            } else if let (false, Some(f_dm_m)) = (record_seq, self.fns.depth_mix_multi_b) {
                let mut nqi = 1i32;
                let mut m_args: [*mut c_void; 11] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                    (&mut nqi as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
            } else {
                let mut args: [*mut c_void; 10] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
            }
            if has_msgs {
                self.enqueue_ctrl_n_b_inner(
                    stream,
                    self.prefill.layer_workspace.mlp_hidden,
                    msg_base_ptr + 3 * bd_bytes,
                    l.ctrl_mlp.as_ref().unwrap(),
                    1,
                    b_len,
                    mlp_norm_bf16_ready,
                )?;
            }
            if wants_mlp_q8_16 {
                if let Some(f_rn_q8) = self.fns.rmsnorm_d_quant_q8_16_b {
                    let mut pin = self.prefill.layer_workspace.mlp_hidden;
                    let mut pg = l.mlp_norm.ptr;
                    let mut pout = self.prefill.layer_workspace.mlp_hidden;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 5] = [
                        (&mut pin as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_rn_q8, (1, b_u32), 256, &mut args)?;
                    mlp_q8_16_ready = true;
                }
            }
            if !mlp_q8_16_ready {
                let mut pin = self.prefill.layer_workspace.mlp_hidden;
                let mut pg = l.mlp_norm.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
                let mut hg = 1i32;
                let mut args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.rmsnorm_d_b, (b_u32, 1), 256, &mut args)?;
            }
        }

        // 9. Batched BF16 Router + TopK8 + Zero-Atomic Grouped-Expert MoE + Combine!
        if let (true, Some(f_pack), Some(f_tc)) = (
            self.tc_bf16 && self.tc_rows(b_len),
            self.fns.f32_to_bf16_b,
            self.fns.bf16_tc_gemm_b,
        ) {
            let mut px = self.prefill.layer_workspace.mlp_hidden;
            // Disjoint from `mlp_hidden` and `router_logits` inside `pair_output`!
            let mut pbf = self.prefill.layer_workspace.pair_output.ptr
                + (self.prefill.capacity * (D + N_EXP) * 4) as u64;
            let n_vec8 = ((b_len * D) / 8) as i32;
            let mut nv = n_vec8;
            let mut pack_args: [*mut c_void; 3] = [
                (&mut px as *mut _) as *mut c_void,
                (&mut pbf as *mut _) as *mut c_void,
                (&mut nv as *mut _) as *mut c_void,
            ];
            self.launch(
                stream,
                f_pack,
                ((n_vec8 as u32).div_ceil(256), 1),
                256,
                &mut pack_args,
            )?;

            let mut pw = l.router_w.ptr;
            let mut py = self.prefill.layer_workspace.router_logits;
            let mut rows = N_EXP as i32;
            let mut cols = D as i32;
            let mut bi = b_i32;
            let t_blocks = b_u32.div_ceil(64);
            let mut tb = t_blocks as i32;
            let mut gemm_args: [*mut c_void; 7] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut pbf as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut rows as *mut _) as *mut c_void,
                (&mut cols as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut tb as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_tc, (2, t_blocks), 256, &mut gemm_args)?;
        } else {
            let mut pw = l.router_w.ptr;
            let mut px = self.prefill.layer_workspace.mlp_hidden;
            let mut py = self.prefill.layer_workspace.router_logits;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 4] = [
                (&mut pw as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
                (&mut py as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            match (self.fns.bf16_gemv_router_b8, self.fns.bf16_gemv_router_b) {
                (Some(f8), _)
                    if b_len <= MAX_SPEC_TOKENS
                        && std::env::var("LEANSONIC_ROUTER_GEMV").map_or(true, |v| v != "0")
                        && std::env::var("LEANSONIC_ROUTER_B8").map_or(true, |v| v != "0") =>
                {
                    self.launch(stream, f8, (N_EXP as u32, 1), 32, &mut args)?
                }
                (_, Some(f))
                    if b_len < 16
                        && std::env::var("LEANSONIC_ROUTER_GEMV").map_or(true, |v| v != "0") =>
                {
                    self.launch(stream, f, (N_EXP as u32, b_u32.div_ceil(4)), 32, &mut args)?
                }
                _ if b_len >= 16
                    && self.fns.bf16_router_regx_b.is_some()
                    && std::env::var("LEANSONIC_ROUTER_REGX").map_or(true, |v| v != "0") =>
                {
                    self.launch(
                        stream,
                        self.fns.bf16_router_regx_b.unwrap(),
                        (2, b_u32),
                        256,
                        &mut args,
                    )?
                }
                _ => self.launch(
                    stream,
                    self.fns.bf16_gemm_router_b,
                    (16, b_u32.div_ceil(4)),
                    256,
                    &mut args,
                )?,
            }
        }
        // Speculative verify: top-8 and the active-expert groups in one CTA.
        let fused_groups = if self.verify_moe
            && b_len <= MAX_SPEC_TOKENS
            && self.fns.build_expert_groups_active_b.is_some()
            && std::env::var("LEANSONIC_TOPK_GROUPS").map_or(true, |v| v != "0")
        {
            if let (true, Some(f_par)) = (
                self.par_topk
                    && std::env::var("LEANSONIC_TOPK_GROUPS_PAR").map_or(true, |v| v != "0"),
                self.fns.router_topk8_groups_par_b,
            ) {
                Some((f_par, 1024u32))
            } else if b_len <= 8 {
                self.fns.router_topk8_groups_b.map(|f| (f, 256u32))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((f_fused, fused_block)) = fused_groups {
            let mut pl = self.prefill.layer_workspace.router_logits;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut pact_exps = self.d_b_active_exps.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut pact_exps as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_fused, (1, 1), fused_block, &mut args)?;
        } else {
            let mut pl = self.prefill.layer_workspace.router_logits;
            let mut pb = l.router_bias.ptr;
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pl as *mut _) as *mut c_void,
                (&mut pb as *mut _) as *mut c_void,
                (&mut pids as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
            ];
            if let (true, Some(f_par_b)) = (self.par_topk, self.fns.router_topk8_par_b) {
                self.launch(stream, f_par_b, (b_u32, 1), 512, &mut args)?;
            } else {
                self.launch(stream, self.fns.router_topk8_b, (b_u32, 1), 32, &mut args)?;
            }
        }
        // Opt-in Per-Expert Hessian-LDLQ-H calibration capture (#436; `None` during normal inference).
        if let Some(calib) = self.moe_calib_capture.borrow_mut().as_mut() {
            self.ctx.sync_compute()?;
            let mut h_x = vec![0.0f32; b_len * D];
            let mut h_ids = vec![0i32; b_len * TOP_K];
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_x.as_mut_ptr().cast(),
                        self.prefill.layer_workspace.mlp_hidden,
                        b_len * D * 4,
                    ),
                    "DtoH(calib mlp_hidden)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        h_ids.as_mut_ptr().cast(),
                        self.prefill.d_b_sel_ids.ptr,
                        b_len * TOP_K * 4,
                    ),
                    "DtoH(calib d_b_sel_ids)",
                )?;
            }
            if let Some(layer_buf) = calib.layers.get_mut(il) {
                layer_buf.n_tokens += b_len;
                layer_buf.x_bf16.reserve(b_len * D);
                for &v in &h_x {
                    layer_buf.x_bf16.push(f32_to_bf16_rn(v));
                }
                layer_buf.topk_ids.reserve(b_len * TOP_K);
                for &id in &h_ids {
                    layer_buf
                        .topk_ids
                        .push(id.clamp(0, (N_EXP - 1) as i32) as u16);
                }
            }
        }
        let mut active_groups_ready = fused_groups.is_some();
        if active_groups_ready {
            // Groups were built by `ink2_router_topk8_groups_b`.
        } else if let (true, Some(f_act)) = (
            self.verify_moe && b_len <= MAX_SPEC_TOKENS,
            self.fns.build_expert_groups_active_b,
        ) {
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut pact_exps = self.d_b_active_exps.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pids as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut pact_exps as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_act, (1, 1), 128, &mut args)?;
            active_groups_ready = true;
        } else {
            let mut pids = self.prefill.d_b_sel_ids.ptr;
            let mut pcnt = self.d_b_exp_counts.ptr;
            let mut ptok = self.prefill.d_b_exp_toks.ptr;
            let mut ppair = self.prefill.d_b_exp_pairs.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 5] = [
                (&mut pids as *mut _) as *mut c_void,
                (&mut pcnt as *mut _) as *mut c_void,
                (&mut ptok as *mut _) as *mut c_void,
                (&mut ppair as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            // One CTA per expert (`_par_b`) beyond speculative-verify sizes: the single CTA scans
            // all `8 B` selections per expert serially (C=64: 14 us of a 41 ms round). For
            // `b_len <= 64` its `expert_map_offset` layout equals the single-CTA `ex * 64 + rank`,
            // and both list each expert's pairs in input order, so the groups are identical.
            let (kernel, grid_x, block_x) = if b_len > MAX_SPEC_TOKENS {
                if let Some(f_par) = self.fns.build_expert_groups_par_b {
                    (f_par, N_EXP as u32, 256)
                } else {
                    (
                        self.fns
                            .build_expert_groups_wide_b
                            .ok_or("wide expert grouping unavailable")?,
                        N_EXP as u32 / 4,
                        128,
                    )
                }
            } else {
                (self.fns.build_expert_groups_b, 1, 128)
            };
            self.launch(stream, kernel, (grid_x, 1), block_x, &mut args)?;
        }

        let mut moe_wrote_f16 = false;
        let mut moe_fused_conv_done = false;
        let allow_verify_down_conv = self.ms_rows.get() == 0
            && b_len <= 8
            && std::env::var("LEANSONIC_VERIFY_DOWN_CONV").map_or(b_len == 1, |v| v != "0");
        let mlp_seq_ptr = if record_seq {
            slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
        } else {
            0
        };
        let mut moe_flist_combined = false;
        match &l.expert_scales {
            ExpertScales::Nvfp4 { s13, a13, s2, a2 } => {
                let (opt_up, opt_dn, nvfp4_grid_x, nvfp4_block, nvfp4_tile_toks, nvfp4_smem) =
                    if b_len >= self.nvfp4_t160_min
                        && self
                            .gate_stage_cache
                            .get(il)
                            .and_then(Option::as_ref)
                            .is_none()
                        && s13.kernels.nvfp4_tc_up_situ_t160.is_some()
                        && s2.kernels.nvfp4_tc_down_t160.is_some()
                    {
                        (
                            s13.kernels.nvfp4_tc_up_situ_t160,
                            s2.kernels.nvfp4_tc_down_t160,
                            12u32,
                            384u32,
                            160usize,
                            57_616u32,
                        )
                    } else {
                        (
                            s13.kernels.nvfp4_tc_up_situ,
                            s2.kernels.nvfp4_tc_down,
                            9u32,
                            512u32,
                            128usize,
                            62_480u32,
                        )
                    };
                if let (true, Some(f_q2), Some(f_gather), Some(f_up), Some(f_dn)) = (
                    has_nvfp4_tc,
                    self.fns.quant_nvfp4_2term_b,
                    self.fns.gather_nvfp4_sorted_b,
                    opt_up,
                    opt_dn,
                ) {
                    let nvfp4_1term = b_len >= 512
                        && nvfp4_tile_toks == 128
                        && self.fns.quant_nvfp4_2term_1p_b.is_some()
                        && std::env::var("LEANSONIC_NVFP4_PREFILL_1TERM")
                            .map_or(true, |v| v != "0");
                    // Quantize `mlp_hidden` (`[b_len, D]`) into `(codes, ue4m3_scales, gs)` inside `(d_b_act_codes, d_b_act_scales)`
                    let gs_up_ptr = self.prefill.d_b_act_scales.ptr + (b_len * (D / 8)) as u64;
                    {
                        let mut px = self.prefill.layer_workspace.mlp_hidden;
                        let mut pcodes = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut pgs = gs_up_ptr;
                        let mut nr = b_i32;
                        let mut cols = if nvfp4_1term { -(D as i32) } else { D as i32 };
                        let mut q_args: [*mut c_void; 6] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pcodes as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut pgs as *mut _) as *mut c_void,
                            (&mut nr as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        if let Some(f_q2_1p) = self.fns.quant_nvfp4_2term_1p_b {
                            self.launch(stream, f_q2_1p, (b_u32, 1), 160, &mut q_args)?;
                        } else {
                            self.launch(stream, f_q2, (b_u32.div_ceil(4), 1), 128, &mut q_args)?;
                        }
                    }

                    // Pre-gather `[b_len, D]` 2-term NVFP4 activations ONCE into contiguous `sorted_base` order inside `pair_output`!
                    let gather_tiles = (pair_rows.div_ceil(128) + N_EXP) as u32;
                    let nvfp4_tiles = (pair_rows.div_ceil(nvfp4_tile_toks) + N_EXP) as u32;
                    let sorted_codes_ptr = self.prefill.layer_workspace.pair_output.ptr;
                    let sorted_sc_ptr = sorted_codes_ptr + (pair_rows * D) as u64;
                    let sorted_gs_ptr = sorted_sc_ptr + (pair_rows * (D / 8)) as u64;
                    {
                        let mut psrc_c = self.prefill.d_b_act_codes.ptr | u64::from(nvfp4_1term);
                        let mut psrc_s = self.prefill.d_b_act_scales.ptr;
                        let mut psrc_g = gs_up_ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut pdst_c = sorted_codes_ptr;
                        let mut pdst_s = sorted_sc_ptr;
                        let mut pdst_g = sorted_gs_ptr;
                        let mut g_args: [*mut c_void; 8] = [
                            (&mut psrc_c as *mut _) as *mut c_void,
                            (&mut psrc_s as *mut _) as *mut c_void,
                            (&mut psrc_g as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut pdst_c as *mut _) as *mut c_void,
                            (&mut pdst_s as *mut _) as *mut c_void,
                            (&mut pdst_g as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_gather, (1, gather_tiles), 256, &mut g_args)?;
                    }

                    let mut psorted_c = sorted_codes_ptr;
                    let mut psorted_s = sorted_sc_ptr;
                    let mut psorted_g = sorted_gs_ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let stage_exps = (avail_stage / EXP_W13_BYTES).min(N_EXP);
                    let f_up_spilled = if nvfp4_1term {
                        self.fns
                            .packed_experts
                            .as_ref()
                            .filter(|pk| pk.nvfp4_tc_up_situ == Some(f_up))
                            .and(self.fns.nvfp4_tc_up_situ_1term_k128)
                            .unwrap_or(f_up)
                    } else {
                        f_up
                    };
                    if let (TierBuf::HostPinned(hp), true) = (w13, use_async_w13_pingpong) {
                        if let Some(pf) = pf_opt {
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(stream, pf.ready_ev, 0),
                                    "cuStreamWaitEvent(comp_wait_w13_pf)",
                                )?;
                            }
                            let mut pw13 = pf.buf.ptr;
                            let mut eb = 0i32;
                            let mut ee = encode_nvfp4_exp_end(pf_n, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuEventRecord)(pf.consumed_ev, stream),
                                    "cuEventRecord(w13_pf_consumed)",
                                )?;
                            }
                        }
                        // Double-buffered `h2d_stream` + `compute_stream` ping-pong overlap for `[pf_n .. N_EXP)`!
                        let mut batch_idx = 0usize;
                        let mut exp_begin = pf_n;
                        while exp_begin < N_EXP {
                            let slot = batch_idx & 1;
                            let exp_end = (exp_begin + pingpong_exps).min(N_EXP);
                            let cur_stage_ptr = stage_ptr + (slot * half_stage_bytes) as u64;
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuStreamWaitEvent)(
                                        stream,
                                        self.stage_events.h2d_ready[slot],
                                        0,
                                    ),
                                    "cuStreamWaitEvent(comp_wait_w13_h2d)",
                                )?;
                            }
                            let mut pw13 = cur_stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            let next2_begin = exp_begin + 2 * pingpong_exps;
                            if next2_begin < N_EXP {
                                let next2_end = (next2_begin + pingpong_exps).min(N_EXP);
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            self.stage_events.comp_done[slot],
                                            stream,
                                        ),
                                        "cuEventRecord(w13_comp_done)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuStreamWaitEvent)(
                                            self.ctx.h2d_stream,
                                            self.stage_events.comp_done[slot],
                                            0,
                                        ),
                                        "cuStreamWaitEvent(h2d_wait_comp_done)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            cur_stage_ptr,
                                            hp.host_ptr.add(next2_begin * EXP_W13_BYTES).cast(),
                                            (next2_end - next2_begin) * EXP_W13_BYTES,
                                            self.ctx.h2d_stream,
                                        ),
                                        "HtoD(w13_pingpong_next)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            self.stage_events.h2d_ready[slot],
                                            self.ctx.h2d_stream,
                                        ),
                                        "cuEventRecord(w13_next_ready)",
                                    )?;
                                }
                            }
                            exp_begin = exp_end;
                            batch_idx += 1;
                        }
                        if let (Some(pf), Some(next_il)) = (pf_opt, next_spilled_il) {
                            if let TierBuf::HostPinned(hp_next) = &self.expert_weights[next_il][0] {
                                unsafe {
                                    check_cu(
                                        (self.ctx.api.cuStreamWaitEvent)(
                                            self.ctx.h2d_stream,
                                            pf.consumed_ev,
                                            0,
                                        ),
                                        "cuStreamWaitEvent(h2d_wait_pf_consumed)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                            pf.buf.ptr,
                                            hp_next.host_ptr.cast(),
                                            pf_n * EXP_W13_BYTES,
                                            self.ctx.h2d_stream,
                                        ),
                                        "HtoD(w13_prefetch_next)",
                                    )?;
                                    check_cu(
                                        (self.ctx.api.cuEventRecord)(
                                            pf.ready_ev,
                                            self.ctx.h2d_stream,
                                        ),
                                        "cuEventRecord(w13_pf_ready_next)",
                                    )?;
                                }
                            }
                        }
                    } else if let (TierBuf::HostPinned(hp), true) = (w13, stage_exps >= 4) {
                        let mut exp_begin = 0usize;
                        while exp_begin < N_EXP {
                            let exp_end = (exp_begin + stage_exps).min(N_EXP);
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        stage_ptr,
                                        hp.host_ptr.add(exp_begin * EXP_W13_BYTES).cast(),
                                        (exp_end - exp_begin) * EXP_W13_BYTES,
                                        stream,
                                    ),
                                    "HtoD(spilled_w13_stage)",
                                )?;
                            }
                            let mut pw13 = stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut up_args: [*mut c_void; 12] = [
                                (&mut pw13 as *mut _) as *mut c_void,
                                (&mut ps13 as *mut _) as *mut c_void,
                                (&mut pa13 as *mut _) as *mut c_void,
                                (&mut psorted_c as *mut _) as *mut c_void,
                                (&mut psorted_s as *mut _) as *mut c_void,
                                (&mut psorted_g as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ptok as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut pact as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_up_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut up_args,
                            )?;
                            exp_begin = exp_end;
                        }
                    } else {
                        let direct = if self.ternary_up_scratch.is_none()
                            || !matches!(w13, TierBuf::Vram(_))
                        {
                            None
                        } else if nvfp4_tile_toks == 160 {
                            s13.kernels.ternary_tc_up_t160
                        } else {
                            s13.kernels.ternary_tc_up
                        };
                        let cached = self
                            .gate_stage_cache
                            .get(il)
                            .and_then(Option::as_ref)
                            .filter(|_| nvfp4_tile_toks == 128)
                            .zip(s13.kernels.nvfp4_tc_up_stage);
                        let (mut f_up, mut pw13) = if let Some((buf, kernel)) = cached {
                            (kernel, buf.ptr)
                        } else if let Some(kernel) = direct {
                            (kernel, w13.ptr())
                        } else {
                            (f_up, self.raw_nvfp4_up(stream, w13)?)
                        };
                        if nvfp4_1term {
                            if let Some(ref pk) = self.fns.packed_experts {
                                if pk.nvfp4_tc_up_stage == Some(f_up) {
                                    if let Some(k128) = self.fns.nvfp4_tc_up_stage_1term_k128 {
                                        f_up = k128;
                                    }
                                } else if pk.nvfp4_tc_up_situ == Some(f_up) {
                                    if let Some(k128) = self.fns.nvfp4_tc_up_situ_1term_k128 {
                                        f_up = k128;
                                    }
                                }
                            }
                        }
                        let mut eb = 0i32;
                        let mut ee = encode_nvfp4_exp_end(N_EXP, nvfp4_1term);
                        let mut up_args: [*mut c_void; 12] = [
                            (&mut pw13 as *mut _) as *mut c_void,
                            (&mut ps13 as *mut _) as *mut c_void,
                            (&mut pa13 as *mut _) as *mut c_void,
                            (&mut psorted_c as *mut _) as *mut c_void,
                            (&mut psorted_s as *mut _) as *mut c_void,
                            (&mut psorted_g as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut eb as *mut _) as *mut c_void,
                            (&mut ee as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                        ];
                        self.launch_smem(
                            stream,
                            f_up,
                            (nvfp4_grid_x, nvfp4_tiles),
                            nvfp4_block,
                            nvfp4_smem,
                            &mut up_args,
                        )?;
                    }

                    // Quantize `d_b_activations` (`[b_len * TOP_K, FF]`) into 2-term `(codes, ue4m3_scales, gs)`
                    let gs_dn_ptr = self.prefill.d_b_act_scales.ptr + (pair_rows * (FF / 8)) as u64;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    {
                        let mut px = self.prefill.d_b_activations.ptr | u64::from(nvfp4_1term);
                        let mut pcodes = pxq;
                        let mut psc = pxs;
                        let mut pgs = gs_dn_ptr;
                        let mut nr = pair_rows as i32;
                        let mut cols = if nvfp4_1term { -(FF as i32) } else { FF as i32 };
                        let mut q_args: [*mut c_void; 6] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pcodes as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut pgs as *mut _) as *mut c_void,
                            (&mut nr as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        if let Some(f_q2_1p) = self.fns.quant_nvfp4_2term_1p_b {
                            self.launch(stream, f_q2_1p, (pair_rows as u32, 1), 96, &mut q_args)?;
                        } else {
                            self.launch(
                                stream,
                                f_q2,
                                ((pair_rows as u32).div_ceil(4), 1),
                                128,
                                &mut q_args,
                            )?;
                        }
                    }
                    let mut pxgs_dn = gs_dn_ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let w2_stage_ptr = (ppy + (pair_rows * D * 2) as u64 + 4095) & !4095;
                    let w2_stage_exps =
                        (pair_end.saturating_sub(w2_stage_ptr) as usize / EXP_W2_BYTES).min(N_EXP);
                    if let (TierBuf::HostPinned(hp2), true) =
                        (w2, !self.ternary_down_layers[il] && w2_stage_exps >= 4)
                    {
                        let f_dn_spilled = if nvfp4_1term {
                            self.fns
                                .packed_experts
                                .as_ref()
                                .filter(|pk| pk.nvfp4_tc_down == Some(f_dn))
                                .and(self.fns.nvfp4_tc_down_1term_k128)
                                .unwrap_or(f_dn)
                        } else {
                            f_dn
                        };
                        let mut exp_begin = 0usize;
                        while exp_begin < N_EXP {
                            let exp_end = (exp_begin + w2_stage_exps).min(N_EXP);
                            unsafe {
                                check_cu(
                                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                        w2_stage_ptr,
                                        hp2.host_ptr.add(exp_begin * EXP_W2_BYTES).cast(),
                                        (exp_end - exp_begin) * EXP_W2_BYTES,
                                        stream,
                                    ),
                                    "HtoD(spilled_w2_stage)",
                                )?;
                            }
                            let mut pw2 = w2_stage_ptr;
                            let mut eb = exp_begin as i32;
                            let mut ee = encode_nvfp4_exp_end(exp_end, nvfp4_1term);
                            let mut dn_args: [*mut c_void; 11] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pxq as *mut _) as *mut c_void,
                                (&mut pxs as *mut _) as *mut c_void,
                                (&mut pxgs_dn as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut eb as *mut _) as *mut c_void,
                                (&mut ee as *mut _) as *mut c_void,
                                (&mut ppy as *mut _) as *mut c_void,
                            ];
                            self.launch_smem(
                                stream,
                                f_dn_spilled,
                                (nvfp4_grid_x, nvfp4_tiles),
                                nvfp4_block,
                                nvfp4_smem,
                                &mut dn_args,
                            )?;
                            exp_begin = exp_end;
                        }
                    } else {
                        let direct = if !self.ternary_down_layers[il] {
                            None
                        } else if nvfp4_tile_toks == 160 {
                            s2.kernels.ternary_tc_down_t160
                        } else {
                            s2.kernels.ternary_tc_down
                        };
                        let (mut f_dn, mut pw2) = if let Some(kernel) = direct {
                            (kernel, w2.ptr())
                        } else {
                            (f_dn, self.raw_nvfp4_down(il, stream, w2)?)
                        };
                        if nvfp4_1term {
                            if let Some(ref pk) = self.fns.packed_experts {
                                if pk.nvfp4_tc_down == Some(f_dn) {
                                    if let Some(k128) = self.fns.nvfp4_tc_down_1term_k128 {
                                        f_dn = k128;
                                    }
                                }
                            }
                        }
                        let mut eb = 0i32;
                        let mut ee = encode_nvfp4_exp_end(N_EXP, nvfp4_1term);
                        let mut dn_args: [*mut c_void; 11] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pxgs_dn as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut eb as *mut _) as *mut c_void,
                            (&mut ee as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch_smem(
                            stream,
                            f_dn,
                            (nvfp4_grid_x, nvfp4_tiles),
                            nvfp4_block,
                            nvfp4_smem,
                            &mut dn_args,
                        )?;
                    }
                    moe_wrote_f16 = true;
                } else if active_groups_ready && b_len <= MAX_SPEC_TOKENS {
                    let ternary_up =
                        self.ternary_up_scratch.is_some() && matches!(w13, TierBuf::Vram(_));
                    let stage_cached = self
                        .gate_stage_cache
                        .get(il)
                        .and_then(Option::as_ref)
                        .filter(|_| !ternary_up)
                        .zip(self.fns.single_gate);
                    let opt_vup = if ternary_up && s13.kernels.ternary_verify_up.is_some() {
                        s13.kernels.ternary_verify_up
                    } else if let Some((_, sg)) = stage_cached {
                        Some(sg.verify)
                    } else {
                        s13.kernels.nvfp4_dp4a_verify_up_half_q8
                    };
                    let ternary_dn = self.ternary_down_layers[il];
                    let opt_vdn_conv = if !allow_verify_down_conv {
                        None
                    } else if ternary_dn {
                        s2.kernels.ternary_verify_down_conv
                    } else {
                        s2.kernels.nvfp4_dp4a_verify_down_conv
                    };
                    let opt_vdn_pair = if ternary_dn && s2.kernels.ternary_verify_down.is_some() {
                        s2.kernels.ternary_verify_down
                    } else {
                        s2.kernels.nvfp4_dp4a_verify_down
                    };
                    if let (Some(f_vup), true) =
                        (opt_vup, opt_vdn_conv.is_some() || opt_vdn_pair.is_some())
                    {
                        if !mlp_q8_16_ready {
                            self.enqueue_quant_q8_16_b(
                                stream,
                                self.prefill.layer_workspace.mlp_hidden,
                                b_len,
                                D,
                            )?;
                        }
                        let max_active = (b_len * TOP_K).min(N_EXP) as u32;
                        let mut pw13 = if ternary_up && s13.kernels.ternary_verify_up.is_some() {
                            w13.ptr()
                        } else if let Some((buf, _)) = stage_cached {
                            buf.ptr
                        } else {
                            self.raw_nvfp4_up(stream, w13)?
                        };
                        let mut ps13 = s13.buffer.ptr;
                        let mut pa13 = a13.ptr;
                        let mut pxq = self.prefill.d_b_act_codes.ptr;
                        let mut pxs = self.prefill.d_b_act_scales.ptr;
                        let mut pact_exps = self.d_b_active_exps.ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                        // Stage quantized intermediate `[B * 8, FF]` inside disjoint `d_b_activations` (`>= 2.25 MiB`)!
                        let mut pout_q8 = self.prefill.d_b_activations.ptr;
                        let mut pout_sc = pout_q8 + (MAX_SPEC_TOKENS * TOP_K * FF) as u64;
                        let mut up_args: [*mut c_void; 11] = [
                            (&mut pw13 as *mut _) as *mut c_void,
                            (&mut ps13 as *mut _) as *mut c_void,
                            (&mut pa13 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pact_exps as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut pout_q8 as *mut _) as *mut c_void,
                            (&mut pout_sc as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_vup, (72, max_active), 512, &mut up_args)?;

                        let mut ps2 = s2.buffer.ptr;
                        let mut pa2 = a2.ptr;
                        if let Some(f_vdn_c) = opt_vdn_conv {
                            let mut pw2 = w2.ptr();
                            let mut pwts = self.prefill.d_b_sel_wts.ptr;
                            let mut pwc = l.mlp_conv4.ptr;
                            let mut phist = st.hist_mlp_at(self.cur_seq);
                            let mut pcur = self.prefill.d_b_cur.ptr;
                            let mut pseq = mlp_seq_ptr;
                            let mut bi = b_i32;
                            let mut dn_conv_args: [*mut c_void; 14] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pout_q8 as *mut _) as *mut c_void,
                                (&mut pout_sc as *mut _) as *mut c_void,
                                (&mut pact_exps as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut pwts as *mut _) as *mut c_void,
                                (&mut pwc as *mut _) as *mut c_void,
                                (&mut phist as *mut _) as *mut c_void,
                                (&mut pcur as *mut _) as *mut c_void,
                                (&mut pseq as *mut _) as *mut c_void,
                                (&mut bi as *mut _) as *mut c_void,
                            ];
                            self.launch(
                                stream,
                                f_vdn_c,
                                ((D / 2) as u32, 1),
                                256,
                                &mut dn_conv_args,
                            )?;
                            moe_fused_conv_done = true;
                        } else {
                            let f_vdn = opt_vdn_pair.unwrap();
                            let mut pw2 = if ternary_dn && s2.kernels.ternary_verify_down.is_some()
                            {
                                w2.ptr()
                            } else {
                                self.raw_nvfp4_down(il, stream, w2)?
                            };
                            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                            let mut dn_args: [*mut c_void; 9] = [
                                (&mut pw2 as *mut _) as *mut c_void,
                                (&mut ps2 as *mut _) as *mut c_void,
                                (&mut pa2 as *mut _) as *mut c_void,
                                (&mut pout_q8 as *mut _) as *mut c_void,
                                (&mut pout_sc as *mut _) as *mut c_void,
                                (&mut pact_exps as *mut _) as *mut c_void,
                                (&mut pcnt as *mut _) as *mut c_void,
                                (&mut ppair as *mut _) as *mut c_void,
                                (&mut ppy as *mut _) as *mut c_void,
                            ];
                            self.launch(stream, f_vdn, (288, max_active), 256, &mut dn_args)?;
                        }
                    } else {
                        if !mlp_q8_16_ready {
                            self.enqueue_quant_q8_16_b(
                                stream,
                                self.prefill.layer_workspace.mlp_hidden,
                                b_len,
                                D,
                            )?;
                        }
                        let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                        let mut ps13 = s13.buffer.ptr;
                        let mut pa13 = a13.ptr;
                        let mut pxq = self.prefill.d_b_act_codes.ptr;
                        let mut pxs = self.prefill.d_b_act_scales.ptr;
                        let mut pcnt = self.d_b_exp_counts.ptr;
                        let mut ptok = self.prefill.d_b_exp_toks.ptr;
                        let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                        let mut pact = self.prefill.d_b_activations.ptr;
                        let mut up_args: [*mut c_void; 9] = [
                            (&mut pw13 as *mut _) as *mut c_void,
                            (&mut ps13 as *mut _) as *mut c_void,
                            (&mut pa13 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ptok as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            s13.kernels.nvfp4_dp4a_grouped_up_situ,
                            (72, 128),
                            256,
                            &mut up_args,
                        )?;

                        self.enqueue_quant_q8_16_b(
                            stream,
                            self.prefill.d_b_activations.ptr,
                            b_len * TOP_K,
                            FF,
                        )?;
                        let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                        let mut ps2 = s2.buffer.ptr;
                        let mut pa2 = a2.ptr;
                        let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                        let mut dn_args: [*mut c_void; 8] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pa2 as *mut _) as *mut c_void,
                            (&mut pxq as *mut _) as *mut c_void,
                            (&mut pxs as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            s2.kernels.nvfp4_dp4a_grouped_down,
                            (72, 128),
                            256,
                            &mut dn_args,
                        )?;
                    }
                } else {
                    if !mlp_q8_16_ready {
                        self.enqueue_quant_q8_16_b(
                            stream,
                            self.prefill.layer_workspace.mlp_hidden,
                            b_len,
                            D,
                        )?;
                    }
                    let mut pw13 = self.raw_nvfp4_up(stream, w13)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut pa13 = a13.ptr;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 9] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pa13 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels.nvfp4_dp4a_grouped_up_situ,
                        (72, 128),
                        256,
                        &mut up_args,
                    )?;

                    self.enqueue_quant_q8_16_b(
                        stream,
                        self.prefill.d_b_activations.ptr,
                        b_len * TOP_K,
                        FF,
                    )?;
                    let mut pw2 = self.raw_nvfp4_down(il, stream, w2)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut pa2 = a2.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 8] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pa2 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s2.kernels.nvfp4_dp4a_grouped_down,
                        (72, 128),
                        256,
                        &mut dn_args,
                    )?;
                }
            }
            ExpertScales::Mxfp8 { s13, s2 } => {
                let (opt_mup, opt_mdn, mxfp8_block, mxfp8_tile_toks, mxfp8_smem) = if b_len >= 1792
                    && s13.kernels.mxfp8_tc_up_situ_t160.is_some()
                    && s2.kernels.mxfp8_tc_down_t160.is_some()
                {
                    (
                        s13.kernels.mxfp8_tc_up_situ_t160,
                        s2.kernels.mxfp8_tc_down_t160,
                        256u32,
                        160usize,
                        87_568u32,
                    )
                } else {
                    (
                        s13.kernels.mxfp8_tc_up_situ,
                        s2.kernels.mxfp8_tc_down,
                        512u32,
                        128usize,
                        77_840u32,
                    )
                };
                if let (true, Some(f_qm), Some(f_up), Some(f_dn)) = (
                    self.tc_mxfp8 && self.tc_rows(b_len),
                    self.fns.quant_mxfp8_b,
                    opt_mup,
                    opt_mdn,
                ) {
                    // Quantize `mlp_hidden` (`[b_len, D]`) -> `(d_b_act_codes, d_b_act_scales)` as block-32 MXFP8
                    {
                        let mut px = self.prefill.layer_workspace.mlp_hidden;
                        let mut pq8 = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut cols = D as i32;
                        let mut q_args: [*mut c_void; 4] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_qm, (b_u32, (D / 128) as u32), 32, &mut q_args)?;
                    }
                    let mut pw13 = if self.direct_device_tc {
                        w13.ptr()
                    } else {
                        self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?
                    };
                    let mut ps13 = s13.buffer.ptr;
                    let mut pxq = self.prefill.d_b_act_codes.ptr;
                    let mut pxs = self.prefill.d_b_act_scales.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 8] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    let mxfp8_tiles = ((b_len * TOP_K).div_ceil(mxfp8_tile_toks) + N_EXP) as u32;
                    self.launch_smem(
                        stream,
                        f_up,
                        (18, mxfp8_tiles),
                        mxfp8_block,
                        mxfp8_smem,
                        &mut up_args,
                    )?;

                    // Quantize `d_b_activations` (`[b_len * TOP_K, FF]`) -> `(d_b_act_codes, d_b_act_scales)` as block-32 MXFP8
                    {
                        let mut px = self.prefill.d_b_activations.ptr;
                        let mut pq8 = self.prefill.d_b_act_codes.ptr;
                        let mut psc = self.prefill.d_b_act_scales.ptr;
                        let mut cols = FF as i32;
                        let mut q_args: [*mut c_void; 4] = [
                            (&mut px as *mut _) as *mut c_void,
                            (&mut pq8 as *mut _) as *mut c_void,
                            (&mut psc as *mut _) as *mut c_void,
                            (&mut cols as *mut _) as *mut c_void,
                        ];
                        self.launch(
                            stream,
                            f_qm,
                            ((b_len * TOP_K) as u32, (FF / 128) as u32),
                            32,
                            &mut q_args,
                        )?;
                    }
                    let mut pw2 = if self.direct_device_tc {
                        w2.ptr()
                    } else {
                        self.mxfp8_weight_ptr(stream, w2, FF * D, false)?
                    };
                    let mut ps2 = s2.buffer.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 7] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pxq as *mut _) as *mut c_void,
                        (&mut pxs as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch_smem(
                        stream,
                        f_dn,
                        (18, mxfp8_tiles),
                        mxfp8_block,
                        mxfp8_smem,
                        &mut dn_args,
                    )?;
                    moe_wrote_f16 = true;
                } else if let (true, Some(f_vup), Some(f_vdn)) = (
                    active_groups_ready && b_len <= MAX_SPEC_TOKENS,
                    s13.kernels.mxfp8_verify_up_situ,
                    s2.kernels.mxfp8_verify_down,
                ) {
                    let max_active = (b_len * TOP_K).min(N_EXP) as u32;
                    let mut pw13 = self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut px = self.prefill.layer_workspace.mlp_hidden;
                    let mut pact_exps = self.d_b_active_exps.ptr;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 8] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pact_exps as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_vup, (288, max_active), 256, &mut up_args)?;

                    let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, false)?;
                    let mut ps2 = s2.buffer.ptr;
                    if let (true, Some(f_vdn_c)) =
                        (allow_verify_down_conv, s2.kernels.mxfp8_verify_down_conv)
                    {
                        let mut pwts = self.prefill.d_b_sel_wts.ptr;
                        let mut pwc = l.mlp_conv4.ptr;
                        let mut phist = st.hist_mlp_at(self.cur_seq);
                        let mut pcur = self.prefill.d_b_cur.ptr;
                        let mut pseq = mlp_seq_ptr;
                        let mut bi = b_i32;
                        let mut dn_conv_args: [*mut c_void; 12] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                            (&mut pact_exps as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut pwts as *mut _) as *mut c_void,
                            (&mut pwc as *mut _) as *mut c_void,
                            (&mut phist as *mut _) as *mut c_void,
                            (&mut pcur as *mut _) as *mut c_void,
                            (&mut pseq as *mut _) as *mut c_void,
                            (&mut bi as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_vdn_c, ((D / 2) as u32, 1), 256, &mut dn_conv_args)?;
                        moe_fused_conv_done = true;
                    } else {
                        let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                        let mut dn_args: [*mut c_void; 7] = [
                            (&mut pw2 as *mut _) as *mut c_void,
                            (&mut ps2 as *mut _) as *mut c_void,
                            (&mut pact as *mut _) as *mut c_void,
                            (&mut pact_exps as *mut _) as *mut c_void,
                            (&mut pcnt as *mut _) as *mut c_void,
                            (&mut ppair as *mut _) as *mut c_void,
                            (&mut ppy as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_vdn, (288, max_active), 256, &mut dn_args)?;
                    }
                } else {
                    let mut pw13 = self.mxfp8_weight_ptr(stream, w13, 2 * FF * D, false)?;
                    let mut ps13 = s13.buffer.ptr;
                    let mut px = self.prefill.layer_workspace.mlp_hidden;
                    let mut pcnt = self.d_b_exp_counts.ptr;
                    let mut ptok = self.prefill.d_b_exp_toks.ptr;
                    let mut ppair = self.prefill.d_b_exp_pairs.ptr;
                    let mut pact = self.prefill.d_b_activations.ptr;
                    let mut up_args: [*mut c_void; 7] = [
                        (&mut pw13 as *mut _) as *mut c_void,
                        (&mut ps13 as *mut _) as *mut c_void,
                        (&mut px as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ptok as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s13.kernels.mxfp8_grouped_up_situ,
                        (72, 128),
                        256,
                        &mut up_args,
                    )?;

                    let mut pw2 = self.mxfp8_weight_ptr(stream, w2, FF * D, false)?;
                    let mut ps2 = s2.buffer.ptr;
                    let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
                    let mut dn_args: [*mut c_void; 6] = [
                        (&mut pw2 as *mut _) as *mut c_void,
                        (&mut ps2 as *mut _) as *mut c_void,
                        (&mut pact as *mut _) as *mut c_void,
                        (&mut pcnt as *mut _) as *mut c_void,
                        (&mut ppair as *mut _) as *mut c_void,
                        (&mut ppy as *mut _) as *mut c_void,
                    ];
                    self.launch(
                        stream,
                        s2.kernels.mxfp8_grouped_down,
                        (72, 128),
                        256,
                        &mut dn_args,
                    )?;
                }
            }
            ExpertScales::Flist { w13, w2 } => {
                let rt = self
                    .flist_rt
                    .as_ref()
                    .ok_or("FLIST layer loaded without FlistRuntime")?;
                rt.enqueue_moe_layer_grouped(
                    &self.ctx,
                    stream,
                    w13,
                    w2,
                    self.prefill.layer_workspace.mlp_hidden,
                    self.prefill.d_b_sel_ids.ptr,
                    self.prefill.d_b_sel_wts.ptr,
                    self.d_b_exp_counts.ptr,
                    self.prefill.d_b_exp_pairs.ptr,
                    b_len,
                    self.prefill.d_b_activations.ptr,
                )?;
                moe_flist_combined = true;
            }
        }

        // Speculative verify: top-8 combine + MLP conv in one launch (unless already fused inside `verify_down_conv`).
        let combine_conv = if moe_fused_conv_done || moe_flist_combined {
            None
        } else {
            match self.fns.moe_combine_conv4_b {
                Some(f)
                    if !moe_wrote_f16
                        && self.ms_rows.get() == 0
                        && b_len <= MAX_SPEC_TOKENS
                        && std::env::var("LEANSONIC_COMBINE_CONV").map_or(true, |v| v != "0") =>
                {
                    Some(f)
                }
                _ => None,
            }
        };
        if moe_fused_conv_done || moe_flist_combined {
            // Zero-`pair_y` `verify_down_conv` already completed `W2 + Top-8 + mlp_sconv + residual`.
        } else if let Some(f_cc) = combine_conv {
            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pout: CUdeviceptr = 0;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_cur = self.prefill.d_b_cur.ptr;
            let mut p_seq = if record_seq {
                slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut bi = b_i32;
            let mut args: [*mut c_void; 8] = [
                (&mut ppy as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_cc, (D as u32 / 32, 1), 32, &mut args)?;
        } else {
            let mut ppy = self.prefill.layer_workspace.pair_output.ptr;
            let mut pwts = self.prefill.d_b_sel_wts.ptr;
            let mut pout = self.prefill.d_b_activations.ptr;
            let mut bi = b_i32;
            let mut args: [*mut c_void; 4] = [
                (&mut ppy as *mut _) as *mut c_void,
                (&mut pwts as *mut _) as *mut c_void,
                (&mut pout as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
            ];
            if moe_wrote_f16 {
                let f_f16 = self
                    .fns
                    .moe_combine_top8_f16_b
                    .ok_or("missing ink2_moe_combine_top8_f16_b")?;
                self.launch(stream, f_f16, (1, b_u32), 288, &mut args)?;
            } else if let Some(f_vec4) = self.fns.moe_combine_top8_vec4_b {
                self.launch(stream, f_vec4, (3, b_u32), 192, &mut args)?;
            } else {
                self.launch(
                    stream,
                    self.fns.moe_combine_top8_b,
                    (9, b_u32),
                    256,
                    &mut args,
                )?;
            }
        }

        // 10. `mlp_sconv` + Residual Add into `d_b_cur`
        if moe_fused_conv_done || combine_conv.is_some() {
            // Done by `verify_down_conv` or `ink2_moe_combine_conv4_b` above.
        } else if self.ms_rows.get() != 0 {
            self.enqueue_short_conv4_ms(
                stream,
                self.prefill.d_b_activations.ptr,
                D as i32,
                l.mlp_conv4.ptr,
                0,
                0,
                st.hist_mlp_at(0),
                st.seq_hist_bytes,
                self.prefill.d_b_cur.ptr,
                D as i32,
                self.prefill.d_b_cur.ptr,
                D as i32,
                0,
                D as i32,
                b_len,
                0,
                1,
                slot_idx,
                4352,
            )?;
        } else if record_seq
            || !self.enqueue_short_conv4_par_b(
                stream,
                self.prefill.d_b_activations.ptr,
                D as i32,
                l.mlp_conv4.ptr,
                0,
                0,
                st.hist_mlp_at(self.cur_seq),
                self.prefill.d_b_cur.ptr,
                D as i32,
                self.prefill.d_b_cur.ptr,
                D as i32,
                0,
                D as i32,
                b_len,
                0,
                1,
            )?
        {
            let mut p_cur = self.prefill.d_b_activations.ptr;
            let mut ins = D as i32;
            let mut p_w = l.mlp_conv4.ptr;
            let mut p_dyn: CUdeviceptr = 0;
            let mut df4 = 0i32;
            let mut p_hist = st.hist_mlp_at(self.cur_seq);
            let mut p_out = self.prefill.d_b_cur.ptr;
            let mut outs = D as i32;
            let mut p_res = self.prefill.d_b_cur.ptr;
            let mut ress = D as i32;
            let mut p_seq = if record_seq {
                slot_seq_base + (4352 * CONV_SEQ_STEPS * 4) as u64
            } else {
                0
            };
            let mut ch = D as i32;
            let mut bi = b_i32;
            let mut hd = 0i32;
            let mut dr = 1i32;
            let mut args: [*mut c_void; 15] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut ins as *mut _) as *mut c_void,
                (&mut p_w as *mut _) as *mut c_void,
                (&mut p_dyn as *mut _) as *mut c_void,
                (&mut df4 as *mut _) as *mut c_void,
                (&mut p_hist as *mut _) as *mut c_void,
                (&mut p_out as *mut _) as *mut c_void,
                (&mut outs as *mut _) as *mut c_void,
                (&mut p_res as *mut _) as *mut c_void,
                (&mut ress as *mut _) as *mut c_void,
                (&mut p_seq as *mut _) as *mut c_void,
                (&mut ch as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut hd as *mut _) as *mut c_void,
                (&mut dr as *mut _) as *mut c_void,
            ];
            self.launch(stream, conv, hidden_conv_grid, 256, &mut args)?;
        }

        if let Some(taps) = &self.prefill.d_taps {
            if let Some(tap_idx) = TAP_SLOTS.iter().position(|&s| s == slot_idx) {
                let dst = taps.ptr + (tap_idx * self.prefill.capacity * D * 4) as u64;
                self.enqueue_copy_n(stream, self.prefill.d_b_cur.ptr, dst, bd_floats)?;
            }
        }

        Ok(())
    }

    fn enqueue_batch_step_impl(
        &self,
        stream: CUstream,
        tokens_dev_ptr: CUdeviceptr,
        b_len: usize,
        head_mode: BatchHeadMode,
        record_seq: bool,
    ) -> Result<(), String> {
        let b_u32 = b_len as u32;
        let b_i32 = b_len as i32;
        let bd_floats = b_len * D;
        let bd_bytes = (bd_floats * 4) as u64;

        // 0. Batched Embed + `embed_norm`
        {
            let mut pe = self.embed.ptr();
            let mut pn = self.embed_norm.ptr;
            let mut pt = tokens_dev_ptr;
            let mut px = self.prefill.d_b_cur.ptr;
            let mut args: [*mut c_void; 4] = [
                (&mut pe as *mut _) as *mut c_void,
                (&mut pn as *mut _) as *mut c_void,
                (&mut pt as *mut _) as *mut c_void,
                (&mut px as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.embed_rmsnorm_b, (b_u32, 1), 256, &mut args)?;
        }

        let mut spilled_schedule = Vec::new();
        if self.tc_rows(b_len)
            && !record_seq
            && stream == self.ctx.compute_stream
            && self.tc_nvfp4
            && self.fns.quant_nvfp4_2term_b.is_some()
            && self.fns.gather_nvfp4_sorted_b.is_some()
            && self.fns.experts.nvfp4_tc_up_situ.is_some()
            && self.fns.experts.nvfp4_tc_down.is_some()
            && self.d_w13_prefetch.is_some()
        {
            for il in (0..6).chain((0..3).flat_map(|_| 6..18)).chain(18..24) {
                if matches!(self.layers[il].expert_scales, ExpertScales::Nvfp4 { .. })
                    && matches!(self.expert_weights[il][0], TierBuf::HostPinned(_))
                {
                    spilled_schedule.push(il);
                }
            }
            if let (Some(&first_il), Some(pf)) = (spilled_schedule.first(), &self.d_w13_prefetch) {
                if let TierBuf::HostPinned(hp0) = &self.expert_weights[first_il][0] {
                    const EXP_W13_BYTES: usize = 2 * FF * (D / 2);
                    let pf_n = pf.pf_exps.min(N_EXP);
                    unsafe {
                        check_cu(
                            (self.ctx.api.cuStreamWaitEvent)(
                                self.ctx.h2d_stream,
                                pf.consumed_ev,
                                0,
                            ),
                            "cuStreamWaitEvent(h2d_wait_pf_consumed_init)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                                pf.buf.ptr,
                                hp0.host_ptr.cast(),
                                pf_n * EXP_W13_BYTES,
                                self.ctx.h2d_stream,
                            ),
                            "HtoD(w13_prefetch_first)",
                        )?;
                        check_cu(
                            (self.ctx.api.cuEventRecord)(pf.ready_ev, self.ctx.h2d_stream),
                            "cuEventRecord(w13_pf_ready_first)",
                        )?;
                    }
                }
            }
        }
        let mut spilled_cursor = 0usize;

        let mut n_blocks = 0usize;
        for il in 0..6 {
            self.enqueue_batch_visit(
                stream,
                il,
                il,
                b_len,
                &mut n_blocks,
                0,
                record_seq,
                &spilled_schedule,
                &mut spilled_cursor,
            )?;
        }
        debug_assert_eq!(n_blocks, 1);
        if let Some(f_setup) = self.fns.loop_pass_setup_b {
            let mut p_cur = self.prefill.d_b_cur.ptr;
            let mut p_blk = self.prefill.d_b_blocks.ptr;
            let mut p_px = self.prefill.d_b_prelude_x.ptr;
            let mut p_pb0 = self.prefill.d_b_prelude_block0.ptr;
            let mut p_bank = self.prefill.d_b_bank.ptr;
            let mut bi = b_i32;
            let mut mode = 0i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p_cur as *mut _) as *mut c_void,
                (&mut p_blk as *mut _) as *mut c_void,
                (&mut p_px as *mut _) as *mut c_void,
                (&mut p_pb0 as *mut _) as *mut c_void,
                (&mut p_bank as *mut _) as *mut c_void,
                (&mut bi as *mut _) as *mut c_void,
                (&mut mode as *mut _) as *mut c_void,
            ];
            self.launch(stream, f_setup, (9, b_u32), 256, &mut args)?;
        } else {
            self.enqueue_copy_n(
                stream,
                self.prefill.d_b_cur.ptr,
                self.prefill.d_b_prelude_x.ptr,
                bd_floats,
            )?;
            self.enqueue_copy_n(
                stream,
                self.prefill.d_b_blocks.ptr,
                self.prefill.d_b_prelude_block0.ptr,
                bd_floats,
            )?;
        }

        let precompute_all_msgs = self.small_rows(b_len);
        for pass in 0..3 {
            if pass > 0 {
                if let Some(f_setup) = self.fns.loop_pass_setup_b {
                    let mut p_cur = self.prefill.d_b_cur.ptr;
                    let mut p_blk = self.prefill.d_b_blocks.ptr;
                    let mut p_px = self.prefill.d_b_prelude_x.ptr;
                    let mut p_pb0 = self.prefill.d_b_prelude_block0.ptr;
                    let mut p_bank = self.prefill.d_b_bank.ptr;
                    let mut bi = b_i32;
                    let mut mode = 1i32;
                    let mut args: [*mut c_void; 7] = [
                        (&mut p_cur as *mut _) as *mut c_void,
                        (&mut p_blk as *mut _) as *mut c_void,
                        (&mut p_px as *mut _) as *mut c_void,
                        (&mut p_pb0 as *mut _) as *mut c_void,
                        (&mut p_bank as *mut _) as *mut c_void,
                        (&mut bi as *mut _) as *mut c_void,
                        (&mut mode as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_setup, (9, b_u32), 256, &mut args)?;
                } else {
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_blocks.ptr + 2 * bd_bytes,
                        self.prefill.d_b_bank.ptr,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_cur.ptr,
                        self.prefill.d_b_bank.ptr + bd_bytes,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_prelude_x.ptr,
                        self.prefill.d_b_cur.ptr,
                        bd_floats,
                    )?;
                    self.enqueue_copy_n(
                        stream,
                        self.prefill.d_b_prelude_block0.ptr,
                        self.prefill.d_b_blocks.ptr,
                        bd_floats,
                    )?;
                }
                n_blocks = 1;
                if precompute_all_msgs {
                    let mut pb = self.prefill.d_b_bank.ptr;
                    let mut nb = 2i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc: CUdeviceptr = 0;
                    let mut ac = 0i32;
                    let mut pq = self.d_all_msg_queries.ptr;
                    let mut pout = self.prefill.d_b_msgs.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, self.fns.depth_mix_b, (48, b_u32), 256, &mut args)?;
                }
            }
            for ip in 6..18 {
                let slot = if pass == 0 {
                    ip
                } else {
                    N_LAYER + (pass - 1) * 12 + (ip - 6)
                };
                let msg_ptr = if pass == 0 {
                    0
                } else if precompute_all_msgs {
                    self.prefill.d_b_msgs.ptr + ((ip - 6) * 4) as u64 * bd_bytes
                } else {
                    let mq = self.layers[ip].msg_query.as_ref().unwrap();
                    let mut pb = self.prefill.d_b_bank.ptr;
                    let mut nb = 2i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc: CUdeviceptr = 0;
                    let mut ac = 0i32;
                    let mut pq = mq.ptr;
                    let mut pout = self.prefill.d_b_msgs_wide.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    if let Some(f_dm_m) = self.fns.depth_mix_multi_b {
                        let mut nqi = 4i32;
                        let mut m_args: [*mut c_void; 11] = [
                            (&mut pb as *mut _) as *mut c_void,
                            (&mut nb as *mut _) as *mut c_void,
                            (&mut sb as *mut _) as *mut c_void,
                            (&mut bo as *mut _) as *mut c_void,
                            (&mut bout as *mut _) as *mut c_void,
                            (&mut pc as *mut _) as *mut c_void,
                            (&mut ac as *mut _) as *mut c_void,
                            (&mut pq as *mut _) as *mut c_void,
                            (&mut pout as *mut _) as *mut c_void,
                            (&mut b3 as *mut _) as *mut c_void,
                            (&mut nqi as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_dm_m, (1, b_u32), 256, &mut m_args)?;
                    } else {
                        self.launch(stream, self.fns.depth_mix_b, (4, b_u32), 256, &mut args)?;
                    }
                    self.prefill.d_b_msgs_wide.ptr
                };
                self.enqueue_batch_visit(
                    stream,
                    ip,
                    slot,
                    b_len,
                    &mut n_blocks,
                    msg_ptr,
                    record_seq,
                    &spilled_schedule,
                    &mut spilled_cursor,
                )?;
            }
        }

        for il in 18..24 {
            self.enqueue_batch_visit(
                stream,
                il,
                il,
                b_len,
                &mut n_blocks,
                0,
                record_seq,
                &spilled_schedule,
                &mut spilled_cursor,
            )?;
        }
        debug_assert_eq!(n_blocks, 4);

        let fuse_tap3_into_all_heads = matches!(head_mode, BatchHeadMode::AllHeads)
            && self.prefill.d_taps.is_some()
            && self.fns.depth_mix_rmsnorm_f32_quant_q8_64_b.is_some();

        if let (false, Some(taps)) = (fuse_tap3_into_all_heads, &self.prefill.d_taps) {
            // Compute `tap 3` (`final_norm(output_query_mix)`) across all `b_len` tokens!
            let p_tap3_dst = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
            if let Some(f_mlp_fused) = self.fns.depth_mix_rmsnorm_d_quant_q8_16_b {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = self.output_query.ptr;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = p_tap3_dst;
                let mut dq = 0i32;
                let mut z_q8: CUdeviceptr = 0;
                let mut z_sc: CUdeviceptr = 0;
                let mut args: [*mut c_void; 12] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut dq as *mut _) as *mut c_void,
                    (&mut z_q8 as *mut _) as *mut c_void,
                    (&mut z_sc as *mut _) as *mut c_void,
                ];
                self.launch(stream, f_mlp_fused, (1, b_u32), 256, &mut args)?;
            } else {
                let mut pb = self.prefill.d_b_blocks.ptr;
                let mut nb = n_blocks as i32;
                let mut sb = b_i32;
                let mut bo = 0i32;
                let mut bout = b_i32;
                let mut pc = self.prefill.d_b_cur.ptr;
                let mut ac = 1i32;
                let mut pq = self.output_query.ptr;
                let mut pout = self.prefill.layer_workspace.mlp_hidden;
                let mut b3 = 0i32;
                let mut args: [*mut c_void; 10] = [
                    (&mut pb as *mut _) as *mut c_void,
                    (&mut nb as *mut _) as *mut c_void,
                    (&mut sb as *mut _) as *mut c_void,
                    (&mut bo as *mut _) as *mut c_void,
                    (&mut bout as *mut _) as *mut c_void,
                    (&mut pc as *mut _) as *mut c_void,
                    (&mut ac as *mut _) as *mut c_void,
                    (&mut pq as *mut _) as *mut c_void,
                    (&mut pout as *mut _) as *mut c_void,
                    (&mut b3 as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
                let mut pin = self.prefill.layer_workspace.mlp_hidden;
                let mut pg = self.final_norm.ptr;
                let mut p_tap3 = p_tap3_dst;
                let mut hg = 1i32;
                let mut rn_args: [*mut c_void; 4] = [
                    (&mut pin as *mut _) as *mut c_void,
                    (&mut pg as *mut _) as *mut c_void,
                    (&mut p_tap3 as *mut _) as *mut c_void,
                    (&mut hg as *mut _) as *mut c_void,
                ];
                self.launch(stream, self.fns.rmsnorm_d_b, (b_u32, 1), 256, &mut rn_args)?;
            }
        }

        match head_mode {
            BatchHeadMode::None => {}
            BatchHeadMode::LastOnly => {
                if let Some(f_fused) = self.fns.depth_mix_rmsnorm_quant_q8_64_b {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = (b_len - 1) as i32;
                    let mut bout = 1i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut pq8 = self.d_act_q8_64.ptr;
                    let mut psc = self.d_act_sc_64.ptr;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_fused, (1, 1), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = (b_len - 1) as i32;
                    let mut bout = 1i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.d_mlp_h.ptr;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, self.fns.depth_mix_b, (1, 1), 256, &mut args)?;
                    self.enqueue_rmsnorm_quant_q8_64(
                        stream,
                        self.d_mlp_h.ptr,
                        self.final_norm.ptr,
                        1,
                    )?;
                }
                if let Some(ch) = self.cert_head.as_ref().filter(|ch| ch.should_dispatch(1)) {
                    ch.enqueue_greedy(
                        &self.ctx,
                        stream,
                        self.pdl_all,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        0,
                        self.d_act_q8_64.ptr,
                        self.d_act_sc_64.ptr,
                        1,
                        self.d_token_out.ptr,
                        0,
                        0,
                    )?;
                    self.logits_dirty.set(true);
                } else {
                    self.enqueue_q8_gemv_ptrs(
                        stream,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        self.unembed_q8.cols(),
                        0,
                        VOCAB as i32,
                        0,
                        self.d_logits.ptr,
                        30.0,
                    )?;
                    self.logits_dirty.set(false);
                    let mut pl = self.d_logits.ptr;
                    let mut pt = self.d_token_out.ptr;
                    let mut am_args: [*mut c_void; 2] = [
                        (&mut pl as *mut _) as *mut c_void,
                        (&mut pt as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, self.fns.argmax_b, (1, 1), 256, &mut am_args)?;
                }
            }
            BatchHeadMode::AllHeads => {
                if let (true, Some(taps), Some(f_f32_q8)) = (
                    fuse_tap3_into_all_heads,
                    &self.prefill.d_taps,
                    self.fns.depth_mix_rmsnorm_f32_quant_q8_64_b,
                ) {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut p_tap3 = taps.ptr + (3 * self.prefill.capacity * D * 4) as u64;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 12] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut p_tap3 as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_f32_q8, (1, b_u32), 256, &mut args)?;
                } else if let Some(f_fused) = self.fns.depth_mix_rmsnorm_quant_q8_64_b {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pg = self.final_norm.ptr;
                    let mut pq8 = self.prefill.d_b_act_codes.ptr;
                    let mut psc = self.prefill.d_b_act_scales.ptr;
                    let mut args: [*mut c_void; 11] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pg as *mut _) as *mut c_void,
                        (&mut pq8 as *mut _) as *mut c_void,
                        (&mut psc as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, f_fused, (1, b_u32), 256, &mut args)?;
                } else {
                    let mut pb = self.prefill.d_b_blocks.ptr;
                    let mut nb = n_blocks as i32;
                    let mut sb = b_i32;
                    let mut bo = 0i32;
                    let mut bout = b_i32;
                    let mut pc = self.prefill.d_b_cur.ptr;
                    let mut ac = 1i32;
                    let mut pq = self.output_query.ptr;
                    let mut pout = self.prefill.layer_workspace.mlp_hidden;
                    let mut b3 = 0i32;
                    let mut args: [*mut c_void; 10] = [
                        (&mut pb as *mut _) as *mut c_void,
                        (&mut nb as *mut _) as *mut c_void,
                        (&mut sb as *mut _) as *mut c_void,
                        (&mut bo as *mut _) as *mut c_void,
                        (&mut bout as *mut _) as *mut c_void,
                        (&mut pc as *mut _) as *mut c_void,
                        (&mut ac as *mut _) as *mut c_void,
                        (&mut pq as *mut _) as *mut c_void,
                        (&mut pout as *mut _) as *mut c_void,
                        (&mut b3 as *mut _) as *mut c_void,
                    ];
                    self.launch(stream, self.fns.depth_mix_b, (1, b_u32), 256, &mut args)?;
                    self.enqueue_rmsnorm_quant_q8_64_b(
                        stream,
                        self.prefill.layer_workspace.mlp_hidden,
                        self.final_norm.ptr,
                        1,
                        b_len,
                    )?;
                }
                if let Some(ch) = self
                    .cert_head
                    .as_ref()
                    .filter(|ch| ch.should_dispatch(b_len))
                {
                    ch.enqueue_greedy(
                        &self.ctx,
                        stream,
                        self.pdl_all,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        0,
                        self.prefill.d_b_act_codes.ptr,
                        self.prefill.d_b_act_scales.ptr,
                        b_len,
                        self.d_spec_tokens_out.ptr,
                        0,
                        0,
                    )?;
                } else {
                    self.enqueue_q8_gemm_ptrs(
                        stream,
                        self.unembed_q8.codes_ptr(),
                        self.unembed_q8.scales64_ptr(),
                        self.unembed_q8.cols(),
                        0,
                        VOCAB as i32,
                        0,
                        b_len,
                        self.d_spec_logits.ptr,
                        VOCAB as i32,
                        30.0,
                    )?;
                    if let (true, Some(f_par_am_b)) =
                        (self.par_argmax && b_len <= 64, self.fns.argmax_par_b)
                    {
                        let mut pl = self.d_spec_logits.ptr;
                        let mut pval = self.d_sync_counters.ptr + 4352;
                        let mut pidx = self.d_sync_counters.ptr + 12544;
                        let mut pdone = self.d_sync_counters.ptr + 4096;
                        let mut pt = self.d_spec_tokens_out.ptr;
                        let mut am_args: [*mut c_void; 5] = [
                            (&mut pl as *mut _) as *mut c_void,
                            (&mut pval as *mut _) as *mut c_void,
                            (&mut pidx as *mut _) as *mut c_void,
                            (&mut pdone as *mut _) as *mut c_void,
                            (&mut pt as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, f_par_am_b, (32, b_u32), 256, &mut am_args)?;
                    } else {
                        let mut pl = self.d_spec_logits.ptr;
                        let mut pt = self.d_spec_tokens_out.ptr;
                        let mut am_args: [*mut c_void; 2] = [
                            (&mut pl as *mut _) as *mut c_void,
                            (&mut pt as *mut _) as *mut c_void,
                        ];
                        self.launch(stream, self.fns.argmax_b, (b_u32, 1), 256, &mut am_args)?;
                    }
                }
            }
        }

        if self.ms_rows.get() != 0 {
            // Multi-sequence round: the host advances each sequence's own position.
            return Ok(());
        }
        let mut pp = self.d_pos.ptr;
        let mut delta = b_i32;
        let mut pos_args: [*mut c_void; 2] = [
            (&mut pp as *mut _) as *mut c_void,
            (&mut delta as *mut _) as *mut c_void,
        ];
        self.launch(stream, self.fns.inc_pos_by, (1, 1), 32, &mut pos_args)?;
        if let Some(ref bkv) = self.basin_kv {
            let mut pg = self.d_global_pos.ptr;
            let mut g_args: [*mut c_void; 2] = [
                (&mut pg as *mut _) as *mut c_void,
                (&mut delta as *mut _) as *mut c_void,
            ];
            self.launch(stream, self.fns.inc_pos_by, (1, 1), 32, &mut g_args)?;
            bkv.borrow_mut().global_eff_pos[self.cur_seq] += b_len;
        }
        Ok(())
    }

    #[inline]
    fn pos_ptr_for_slot(&self, is_global: bool) -> CUdeviceptr {
        if is_global && self.basin_kv.is_some() {
            self.d_global_pos.ptr
        } else {
            self.d_pos.ptr
        }
    }

    fn set_global_pos_gpu(&self, stream: CUstream, pos: usize) -> Result<(), String> {
        let p_i32 = pos as i32;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    self.d_global_pos.ptr,
                    (&p_i32 as *const i32).cast(),
                    4,
                    stream,
                ),
                "HtoD(global_pos)",
            )
        }
    }

    /// Before `prep_qkv_and_cache_b` on a Global slot during prefill:
    /// captures the chunk's trailing query `Q` (`12 KiB` DtoH) and, once `host_pos > W`,
    /// selects `Top-K` sparse blocks via `SphereIndex` (`alpha = 0.25`) + `b + 1` 1-Hop
    /// and materializes `[0 .. W)` (`Sinks + Sparse + Local`) into `st.k_cache` / `st.v_cache`.
    fn basin_kv_prefill_prepare_slot(
        &self,
        stream: CUstream,
        s_idx: usize,
        st: &SlotStateGpu,
        b_len: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(b_idx) = b.slot_to_basin[s_idx] else {
            return Ok(());
        };
        let store_idx = self.cur_seq * b.n_global + b_idx;
        let need_materialize = self.host_pos > b.cfg.working_set;
        // Read trailing `min(b_len, 32)` queries from `qrgs` so the question tokens (not just
        // the trailing delimiter token) drive `SphereIndex` sparse block selection.
        self.ctx.sync_compute()?;
        let q_rows = b_len.min(32);
        let q_start_row = b_len - q_rows;
        let gqa = N_HEAD / N_KV;
        let inv_norm = 1.0f32 / ((q_rows * gqa) as f32);
        let b_ref = &mut *b;
        for q_head in b_ref.last_q_per_kv_head[store_idx].iter_mut().take(N_KV) {
            q_head.fill(0.0);
        }
        for r in 0..q_rows {
            let q_dev = self.prefill.layer_workspace.qrgs
                + ((q_start_row + r) * SWA_ALL_ROWS * size_of::<f32>()) as u64;
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyDtoH_v2)(
                        b_ref.q_stage.as_mut_ptr().cast(),
                        q_dev,
                        N_HEAD * HD * size_of::<f32>(),
                    ),
                    "DtoH(basin_kv_q)",
                )?;
            }
            for h in 0..N_KV {
                for g in 0..gqa {
                    let src = &b_ref.q_stage[(h * gqa + g) * HD..(h * gqa + g + 1) * HD];
                    for (dst, &v) in b_ref.last_q_per_kv_head[store_idx][h]
                        .iter_mut()
                        .zip(src.iter())
                    {
                        *dst += v * inv_norm;
                    }
                }
            }
        }
        if !need_materialize {
            return Ok(());
        }
        let total_toks = b_ref.stores[store_idx].total_tokens;
        b_ref.stores[store_idx].select_top_k_blocks(
            &b_ref.last_q_per_kv_head[store_idx],
            total_toks,
            &mut b_ref.sel_blocks,
        );
        let eff_len = b_ref.stores[store_idx].materialize_working_set_f16(
            &b_ref.sel_blocks,
            total_toks,
            &mut b_ref.stage_k,
            &mut b_ref.stage_v,
        );
        let bytes = eff_len * N_KV * HD * size_of::<u16>();
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    st.k_at(self.cur_seq),
                    b_ref.stage_k.as_ptr().cast(),
                    bytes,
                    stream,
                ),
                "HtoD(basin_kv_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                    st.v_at(self.cur_seq),
                    b_ref.stage_v.as_ptr().cast(),
                    bytes,
                    stream,
                ),
                "HtoD(basin_kv_v)",
            )?;
        }
        Ok(())
    }

    /// After `prep_qkv_and_cache_b` on a Global slot during prefill:
    /// copies the newly written chunk `[eff_pos .. eff_pos + b_len)` from GPU to Host RAM
    /// (`INT8` or `WHT-INT4`) and incrementally builds `SphereIndex` blocks.
    fn basin_kv_prefill_append_slot(
        &self,
        _stream: CUstream,
        s_idx: usize,
        st: &SlotStateGpu,
        b_len: usize,
    ) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        let Some(b_idx) = b.slot_to_basin[s_idx] else {
            return Ok(());
        };
        let store_idx = self.cur_seq * b.n_global + b_idx;
        self.ctx.sync_compute()?;
        let row_bytes = N_KV * HD * size_of::<u16>();
        let off_bytes = (b.global_eff_pos[self.cur_seq] * row_bytes) as u64;
        let copy_bytes = b_len * row_bytes;
        let n_elems = b_len * N_KV * HD;
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b.stage_k.as_mut_ptr().cast(),
                    st.k_at(self.cur_seq) + off_bytes,
                    copy_bytes,
                ),
                "DtoH(basin_kv_append_k)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    b.stage_v.as_mut_ptr().cast(),
                    st.v_at(self.cur_seq) + off_bytes,
                    copy_bytes,
                ),
                "DtoH(basin_kv_append_v)",
            )?;
        }
        let b_ref = &mut *b;
        b_ref.stores[store_idx].append_f16_rows(
            &b_ref.stage_k[..n_elems],
            &b_ref.stage_v[..n_elems],
            b_len,
        )
    }

    /// After prefill completes (when `host_pos > W`), compacts all Global slots back into
    /// `[0 .. W)` using the trailing prompt query so `2,048` free decode slots `[W .. W+2048)`
    /// are available for full-speed GPU decode & speculative verification.
    fn basin_kv_compact_for_decode(&self) -> Result<(), String> {
        let Some(ref bkv) = self.basin_kv else {
            return Ok(());
        };
        let mut b = bkv.borrow_mut();
        if self.host_pos <= b.cfg.working_set {
            return Ok(());
        }
        let b_ref = &mut *b;
        let seq_base = self.cur_seq * b_ref.n_global;
        let mut final_eff = b_ref.cfg.working_set;
        for (s_idx, st) in self.slots.iter().enumerate() {
            let Some(b_idx) = b_ref.slot_to_basin[s_idx] else {
                continue;
            };
            let store_idx = seq_base + b_idx;
            let total_toks = b_ref.stores[store_idx].total_tokens;
            b_ref.stores[store_idx].select_top_k_blocks(
                &b_ref.last_q_per_kv_head[store_idx],
                total_toks,
                &mut b_ref.sel_blocks,
            );
            let eff_len = b_ref.stores[store_idx].materialize_working_set_f16(
                &b_ref.sel_blocks,
                total_toks,
                &mut b_ref.stage_k,
                &mut b_ref.stage_v,
            );
            final_eff = eff_len;
            let bytes = eff_len * N_KV * HD * size_of::<u16>();
            unsafe {
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        st.k_at(self.cur_seq),
                        b_ref.stage_k.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(basin_kv_compact_k)",
                )?;
                check_cu(
                    (self.ctx.api.cuMemcpyHtoDAsync_v2)(
                        st.v_at(self.cur_seq),
                        b_ref.stage_v.as_ptr().cast(),
                        bytes,
                        self.ctx.compute_stream,
                    ),
                    "HtoD(basin_kv_compact_v)",
                )?;
            }
        }
        b_ref.global_eff_pos[self.cur_seq] = final_eff;
        drop(b);
        self.set_global_pos_gpu(self.ctx.compute_stream, final_eff)?;
        self.ctx.sync_compute()
    }
}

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
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires official and packed Inkling-2-Mini target shards"]
    fn packed_attention_restores_all_publisher_projections() {
        let model = |key| {
            let path = std::env::var(key).expect("expected a model directory");
            MappedSafeTensors::open(
                std::path::Path::new(&path).join("model-00001-of-00001.safetensors"),
            )
            .unwrap()
        };
        let source = model("INKLING_OFFICIAL_MODEL");
        let packed = model("INKLING_PACKED_MODEL");
        let mut tensors = 0;
        for layer in 0..N_LAYER {
            for suffix in [
                "wq_du.weight",
                "wr_du.weight",
                "gate_attn.weight",
                "attn_sink_proj.weight",
                "wk_dv.weight",
                "wv_dv.weight",
                "wo_ud.weight",
                "k_sconv.weight_proj",
                "v_sconv.weight_proj",
            ] {
                let name = format!("model.llm.layers.{layer}.attn.{suffix}");
                let Some(raw) = source.get(&name) else {
                    continue;
                };
                assert_eq!(raw.dtype, "BF16");
                let restored = read_bf16_weight(&packed, &name, raw.shape).unwrap();
                assert!(
                    restored.as_ref() == raw.data,
                    "BF16 payload mismatch: {name}"
                );
                tensors += 1;
            }
        }
        assert_eq!(tensors, 176);
    }

    #[test]
    #[ignore = "requires an idle Blackwell GPU, official Inkling weights and a 6480 MiB gate cache"]
    fn gate_cache_yields_to_real_prefill_allocation_pressure() -> Result<(), String> {
        let model = std::env::var("INKLING_TEST_MODEL").map_err(|e| e.to_string())?;
        let fixture = include_str!(
            "../../../docs/benchmarks/inkling-gate-stage-cache/inkling-readme1024.ids"
        );
        let tokens: Vec<u32> = fixture
            .trim()
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        let run = |pressured: bool| -> Result<Vec<(u32, Vec<f32>)>, String> {
            let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(&model, 2048, true, 0)?;
            assert_eq!(engine.prefill.capacity, EXPERT_PAGE);
            assert!(engine.gate_stage_cache.iter().all(Option::is_some));
            let hold = if pressured {
                let (free, _) = engine.ctx.mem_info()?;
                Some(DeviceBuf::alloc_uninit(
                    &engine.ctx,
                    free.checked_sub(128 << 20)
                        .ok_or("not enough free VRAM to run the pressure test")?,
                )?)
            } else {
                None
            };
            let (mut next, _) = engine.prefill_tokens(&tokens)?;
            assert_eq!(engine.prefill.capacity, tokens.len());
            let cached = engine
                .gate_stage_cache
                .iter()
                .filter(|p| p.is_some())
                .count();
            assert_eq!(cached < NVFP4_LAYERS, pressured);
            assert!(Inkling2GpuEngine::gate_cache_priority()
                .take(cached)
                .all(|il| engine.gate_stage_cache[il].is_some()));
            eprintln!(
                "pressure={pressured} width={} cache_planes={cached}",
                engine.prefill.capacity
            );
            let mut output = vec![(next, engine.read_last_logits()?)];
            for _ in 0..4 {
                next = engine.forward_greedy_token(next)?;
                output.push((next, engine.read_last_logits()?));
            }
            drop(hold);
            Ok(output)
        };
        let reference = run(false)?;
        let under_pressure = run(true)?;
        for ((a, x), (b, y)) in reference.iter().zip(&under_pressure) {
            assert_eq!(a, b);
            assert_eq!(x.len(), VOCAB);
            assert_eq!(x.len(), y.len());
            assert!(x
                .iter()
                .zip(y)
                .all(|(u, v)| u.is_finite() && u.to_bits() == v.to_bits()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a resident official model, matching cubin and LEANSONIC_GATE_SINGLE_LAYOUT=1"]
    fn reordered_gate_rejects_row_major_decode_fallbacks() -> Result<(), String> {
        let model = std::env::var("INKLING_TEST_MODEL").map_err(|e| e.to_string())?;
        for dp4a in [true, false] {
            // Disable graph capture so the test actually exercises host dispatch.
            let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(&model, 512, false, 0)?;
            let ExpertScales::Nvfp4 { s13, .. } = &mut engine.layers[0].expert_scales else {
                return Err("test requires NVFP4 layer 0".into());
            };
            assert!(s13.kernels.nvfp4_dp4a_up_half_q8.is_some());
            assert!(s13.kernels.nvfp4_up_situ.is_none());
            assert!(s13.kernels.nvfp4_dp4a_up_situ.is_none());
            assert!(s13.kernels.nvfp4_dp4a_up_half.is_none());
            assert!(s13.kernels.nvfp4_staged_up.is_none());
            s13.kernels.nvfp4_dp4a_up_half_q8 = None;
            engine.use_moe_dp4a = dp4a;
            let error = engine.forward_greedy_token(2).unwrap_err();
            assert_eq!(
                error,
                "row-major NVFP4 gate reader unavailable for these weights"
            );
            engine.ctx.sync_compute()?;
        }
        Ok(())
    }

    #[test]
    fn conv4_pair_args_match_the_kernel_struct() {
        // `struct Conv4BArgs` in `kernels/inkling2_sm120.cu`: 7 pointers then 8 `int32_t`.
        assert_eq!(core::mem::size_of::<Conv4BArgs>(), 88);
        assert_eq!(core::mem::align_of::<Conv4BArgs>(), 8);
        assert_eq!(core::mem::offset_of!(Conv4BArgs, in_stride), 56);
        assert_eq!(core::mem::offset_of!(Conv4BArgs, do_res_add), 84);
    }

    /// Kernels, macro entries and indexed wrappers that `pdl_audit` checked.
    #[derive(Debug)]
    struct PdlCounts {
        kernels: usize,
        macro_entries: usize,
        indexed: usize,
    }

    /// The PDL contract of a CUDA source: every kernel reaches `pdl_wait()` before it touches
    /// memory a preceding kernel may write. Returns the first violation.
    fn pdl_audit(src: &str) -> Result<PdlCounts, String> {
        let mut missing = Vec::new();
        let mut kernels = 0;
        let mut macro_entries = 0;
        for (at, _) in src.match_indices("extern \"C\" __global__") {
            let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
            let prev_line_end = line_start.saturating_sub(1);
            let prev_line_start = src[..prev_line_end].rfind('\n').map_or(0, |i| i + 1);
            if src[prev_line_start..prev_line_end]
                .trim_end()
                .ends_with('\\')
            {
                let entry = src[at..].lines().next().unwrap_or_default();
                let (_, body) = entry
                    .split_once('{')
                    .ok_or_else(|| format!("kernel macro entry without body: {entry}"))?;
                let forwards_to_indexed = src[..at]
                    .rfind("#define ")
                    .is_some_and(|start| src[start..].starts_with("#define INK2_INDEXED_KERNEL("))
                    && body.trim_start().starts_with("name##_impl<");
                if !body.trim_start().starts_with("pdl_wait();") && !forwards_to_indexed {
                    return Err(format!(
                        "kernel macro reads before waiting on its predecessor: {entry}"
                    ));
                }
                macro_entries += 1;
                continue;
            }
            let open = at + src[at..].find('{').ok_or("kernel without body")?;
            let mut depth = 0usize;
            let mut close = open;
            for (i, c) in src[open..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = open + i;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            kernels += 1;
            if !src[open..close].contains("pdl_wait()") {
                // `void [__launch_bounds__(..)] name(`: the identifier before the parameters.
                let sig = &src[at..open];
                let after_void = sig.split_once(" void ").map_or(sig, |(_, rest)| rest);
                let after_bounds = after_void
                    .strip_prefix("__launch_bounds__(")
                    .and_then(|rest| rest.split_once(") "))
                    .map_or(after_void, |(_, rest)| rest);
                missing.push(
                    after_bounds
                        .split('(')
                        .next()
                        .unwrap_or_default()
                        .trim()
                        .to_string(),
                );
            }
        }
        if !missing.is_empty() {
            return Err(format!("kernels without pdl_wait(): {missing:?}"));
        }
        let check_pre_wait = |name: &str, body: &str, inputs: &[&str]| -> Result<(), String> {
            let (prefetch, _) = body
                .split_once("\n    pdl_wait();")
                .ok_or_else(|| format!("{name} never waits"))?;
            if let Some(input) = inputs.iter().find(|input| prefetch.contains(*input)) {
                return Err(format!("{name} reads {input} before waiting"));
            }
            for (branch, _) in prefetch.match_indices("return;") {
                if !prefetch[..branch]
                    .trim_end()
                    .ends_with("pdl_wait();\n        pdl_trigger();")
                {
                    return Err(format!("{name} returns before waiting"));
                }
            }
            Ok(())
        };
        // These wrappers forward directly to an inlined template. Down kernels may prefetch
        // router-committed IDs and immutable weights before waiting for predecessor activations.
        let mut indexed = 0;
        for definition in src.split("\nINK2_INDEXED_KERNEL(").skip(1) {
            let (signature, rest) = definition
                .split_once(")) {")
                .ok_or("indexed kernel without body")?;
            let (_, rest) = rest.split_once('\n').unwrap_or_default();
            let body = rest.split_once("\n}").map_or(rest, |b| b.0);
            let name = signature.split(',').next().unwrap_or_default();
            let inputs: &[&str] = match name {
                "ink2_moe_mxfp8_down_xw" => &["act4", "sel_wts"],
                "ink2_moe_mxfp8_down_xw_conv" => &["act4", "sel_wts", "hist3", "cur_inout"],
                "ink2_moe_mxfp8_verify_down" => &["act4_base", "exp_pairs"],
                "ink2_moe_mxfp8_verify_down_conv" => &[
                    "act4_base",
                    "exp_pairs",
                    "sel_wts",
                    "hist3",
                    "cur_inout",
                    "seq_out",
                ],
                _ => &[],
            };
            if inputs.is_empty() {
                if !body.trim_start().starts_with("pdl_wait();") {
                    return Err(format!("{name} does not start with pdl_wait()"));
                }
            } else {
                check_pre_wait(name, body, inputs)?;
            }
            indexed += 1;
        }
        // Also audit standalone `_impl` templates that prefetch immutable weights before `pdl_wait()`.
        for (impl_name, inputs) in [
            (
                "ink2_moe_nvfp4_dp4a_down_xw_impl",
                &["act_q8_u128", "act_sc16", "sel_wts"][..],
            ),
            (
                "ink2_moe_nvfp4_dp4a_down_xw_conv_impl",
                &["act_q8_u128", "act_sc16", "sel_wts", "hist3", "cur_inout"][..],
            ),
            (
                "ink2_moe_nvfp4_dp4a_verify_down_impl",
                &["act_q8_u128", "act_sc16", "exp_pairs"][..],
            ),
            (
                "ink2_moe_nvfp4_dp4a_verify_down_conv_impl",
                &[
                    "act_q8_u128",
                    "act_sc16",
                    "exp_pairs",
                    "sel_wts",
                    "hist3",
                    "cur_inout",
                    "seq_out",
                ][..],
            ),
        ] {
            let marker = format!("void {impl_name}(");
            for (pos, _) in src.match_indices(&marker) {
                let Some(semi_or_brace) = src[pos..].find([';', '{']) else {
                    continue;
                };
                if src.as_bytes()[pos + semi_or_brace] == b';' {
                    continue; // forward declaration
                }
                let open = pos + semi_or_brace;
                let rest = &src[open + 1..];
                let body = rest.split_once("\n}").map_or(rest, |b| b.0);
                check_pre_wait(impl_name, body, inputs)?;
            }
        }
        Ok(PdlCounts {
            kernels,
            macro_entries,
            indexed,
        })
    }

    /// Every kernel may be launched with PDL (`pdl_all`), so each one must reach `pdl_wait()`
    /// before it touches memory a preceding kernel may write (#152 P0-B).
    #[test]
    fn every_kernel_waits_on_its_pdl_predecessor() {
        let full_src = crate::certified_head::inline_cuda(CUDA_KERNEL_SRC);
        let counts = pdl_audit(&full_src).unwrap();
        assert!(counts.kernels > 100, "{counts:?}");
        assert!(counts.macro_entries >= 4, "{counts:?}");
        assert!(counts.indexed >= 7, "{counts:?}");
        assert!(full_src.contains("void ink2_pdl_all_marker()"));
    }

    /// `DraftSel` warms up DFlash 2 then DSpark, settles on the drafter with more accepted
    /// tokens per round, keeps retrying the other one, and follows a change of regime.
    #[test]
    fn draft_sel_follows_the_better_drafter() {
        let mut sel = DraftSel::default();
        let run = |sel: &mut DraftSel, rounds: usize, acc: [usize; 2]| -> [usize; 2] {
            let mut used = [0usize; 2];
            for _ in 0..rounds {
                let d = sel.pick();
                used[d] += 1;
                sel.record(d, 7, acc[d]);
            }
            used
        };
        let warm = run(&mut sel, 8, [2, 5]);
        assert_eq!(warm, [4, 4]);
        // DSpark accepts 5 of 7, DFlash 2 accepts 2: DSpark drafts most rounds.
        let used = run(&mut sel, 100, [2, 5]);
        assert!(used[1] >= 85 && used[0] >= 5, "{used:?}");
        // The content changes and DFlash 2 becomes better: the choice follows.
        let used = run(&mut sel, 300, [6, 1]);
        assert!(used[0] >= 220, "{used:?}");
    }

    /// The DFlash 2 module (#103) honours the same PDL contract, and exports exactly the entry
    /// points the host loads.
    #[test]
    fn dflash2_kernels_honour_pdl_contract() {
        use crate::inkling2_dflash2::{DF2_KERNEL_NAMES, DF2_KERNEL_SRC};
        let counts = pdl_audit(DF2_KERNEL_SRC).unwrap();
        assert_eq!(counts.kernels, DF2_KERNEL_NAMES.len(), "{counts:?}");
        for name in DF2_KERNEL_NAMES {
            assert!(DF2_KERNEL_SRC.contains(&format!(" {name}(")), "{name}");
            assert!(
                !CUDA_KERNEL_SRC.contains(&format!("void {name}(")),
                "{name}"
            );
        }
    }

    #[test]
    fn resolve_pack_weights_dir_selects_16g_and_32g_tiers() {
        let root = std::env::temp_dir().join(format!("leansonic_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let d16 = root.join("bundle/16g");
        let d32 = root.join("bundle/32g");
        let single = root.join("single");
        let single_16 = root.join("single_16g");
        for d in [&d16, &d32, &single, &single_16] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("model-00001-of-00001.safetensors"), b"").unwrap();
        }
        let bundle = root.join("bundle");
        // Auto mode routes bundle roots by total VRAM (< 24 GiB vs >= 24 GiB), leaving direct
        // single-pack directories untouched unless an explicit tier is requested.
        assert_eq!(
            resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "auto").unwrap(),
            d16
        );
        assert_eq!(
            resolve_pack_weights_dir_with_mode(&bundle, 32usize << 30, "auto").unwrap(),
            d32
        );
        assert_eq!(
            resolve_pack_weights_dir_with_mode(&single, 16usize << 30, "auto").unwrap(),
            single
        );
        assert_eq!(
            resolve_pack_weights_dir_with_mode(&single, 32usize << 30, "16g").unwrap(),
            single_16
        );
        assert_eq!(
            resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "exact").unwrap(),
            bundle
        );
        assert!(resolve_pack_weights_dir_with_mode(&bundle, 16usize << 30, "bad").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_mxfp8_u4_detects_rans_and_mxscale_codebooks() {
        let codes16: Vec<u8> = (0..1024).map(|i| (i % 16) as u8).collect();
        let scales: Vec<u8> = (0..1024 / 32).map(|b| (b % 5) as u8).collect();
        let mut rans = Vec::new();
        crate::inkling_mxfp8::pack(&codes16, &mut rans).unwrap();
        let mut mx = Vec::new();
        crate::inkling_mxfp8::pack_mxscale_codes(&codes16, &scales, &mut mx).unwrap();
        assert!(mxfp8_rans_fits_u4_codebook(&rans));
        assert!(mxfp8_mxscale_fits_u4_codebook(&mx));

        let codes17: Vec<u8> = (0..1024).map(|i| (i % 17) as u8).collect();
        let mut rans17 = Vec::new();
        crate::inkling_mxfp8::pack(&codes17, &mut rans17).unwrap();
        let mut mx17 = Vec::new();
        crate::inkling_mxfp8::pack_mxscale_codes(&codes17, &scales, &mut mx17).unwrap();
        assert!(!mxfp8_rans_fits_u4_codebook(&rans17));
        assert!(!mxfp8_mxscale_fits_u4_codebook(&mx17));
        assert!(!mxfp8_mxscale_fits_u4_codebook(&[8; 64]));
    }

    /// Planted-fault controls for `pdl_audit` (#179): each minimal violation of the PDL
    /// contract must fail the audit, so a regression in the checker cannot pass silently.
    #[test]
    fn pdl_audit_rejects_each_planted_violation() {
        let good = concat!(
            "extern \"C\" __global__ void ok_a(float* x) {\n    pdl_wait();\n    if (x) { x[0] = 1.f; }\n}\n",
            "#define ENTRY(name) \\\n",
            "extern \"C\" __global__ void name(float* x) { pdl_wait(); body(x); }\n",
            "\nINK2_INDEXED_KERNEL(ink2_moe_mxfp8_down_xw, (const float* act4, const float* sel_wts)) {\n",
            "    const float w = weights[0];\n    pdl_wait();\n    use(act4, sel_wts, w);\n}\n",
        );
        let counts = pdl_audit(good).unwrap();
        assert_eq!(
            (counts.kernels, counts.macro_entries, counts.indexed),
            (1, 1, 1)
        );

        // 1. A kernel that never waits (nested braces must not end its body early).
        let no_wait = good.replace("    pdl_wait();\n    if (x)", "    if (x)");
        let err = pdl_audit(&no_wait).unwrap_err();
        assert!(err.contains("\"ok_a\""), "{err}");
        let bounded = no_wait.replace("void ok_a(", "void __launch_bounds__(256, 4) ok_a(");
        let err = pdl_audit(&bounded).unwrap_err();
        assert!(err.contains("\"ok_a\""), "{err}");
        // 2. A macro entry that reads its input before waiting.
        let macro_reads = good.replace("{ pdl_wait(); body(x); }", "{ body(x); pdl_wait(); }");
        assert!(pdl_audit(&macro_reads).unwrap_err().contains("macro"));
        // 3. A weight-prefetching wrapper that also touches a predecessor's activation.
        let early_input = good.replace("const float w = weights[0];", "const float w = act4[0];");
        assert!(pdl_audit(&early_input).unwrap_err().contains("reads act4"));
        // 4. A prefetching wrapper that returns before it waits.
        let early_return = good.replace(
            "const float w = weights[0];",
            "if (!weights) return;\n    const float w = weights[0];",
        );
        assert!(pdl_audit(&early_return).unwrap_err().contains("returns"));
        // 5. A standalone `_impl` down kernel touching predecessor `act_q8_u128` before `pdl_wait()`.
        let bad_impl = format!(
            "{good}\ntemplate<bool P> __device__ void ink2_moe_nvfp4_dp4a_verify_down_conv_impl(const uint4* act_q8_u128) {{\n    uint4 x = act_q8_u128[0];\n    pdl_wait();\n    use(x);\n}}\n"
        );
        assert!(pdl_audit(&bad_impl)
            .unwrap_err()
            .contains("reads act_q8_u128"));
    }

    #[test]
    fn device_codebook_roundtrips_every_nibble_across_rans_tiles() {
        let values = [
            0, 128, 1, 129, 10, 138, 17, 145, 30, 158, 63, 191, 100, 228, 126, 254,
        ];
        let raw: Vec<u8> = (0..crate::inkling_mxfp8::TILE + 32)
            .map(|i| values[(i * 7 + i / 16) % values.len()])
            .collect();
        let encode = |raw: &[u8]| {
            let mut frame = Vec::new();
            crate::inkling_mxfp8::pack(raw, &mut frame).unwrap();
            ExpertMatrix::Packed {
                bytes: &frame,
                count: raw.len(),
                coding: ExpertCoding::Byte,
            }
            .device_codebook()
        };
        let packed = encode(&raw).unwrap();
        assert_eq!(packed.len(), 16 + raw.len() / 2);
        let decoded: Vec<u8> = packed[16..]
            .iter()
            .flat_map(|&v| [packed[(v & 15) as usize], packed[(v >> 4) as usize]])
            .collect();
        assert_eq!(decoded, raw);
        let scales: Vec<_> = (0..raw.len() / 32).map(|block| (block % 5) as u8).collect();
        let mut frame = Vec::new();
        crate::inkling_mxfp8::pack_mxscale_codes(&raw, &scales, &mut frame).unwrap();
        let mut scale_frame = Vec::new();
        crate::inkling_mxfp8::pack(&scales, &mut scale_frame).unwrap();
        for source in [
            ExpertScaleSource::Raw(&scales),
            ExpertScaleSource::RansV1(&scale_frame),
        ] {
            let expert = ExpertMatrix::MxScale {
                bytes: &frame,
                scales: source,
                count: raw.len(),
            };
            assert_eq!(expert.device_codebook().unwrap(), packed);
        }
        let mut excessive = raw;
        excessive[0] = 2;
        assert!(encode(&excessive).is_err());
    }

    #[test]
    fn known_prompt_rounds_up_to_a_supported_workspace() {
        for (tokens, width) in [
            (0, 64),
            (1, 64),
            (64, 64),
            (65, 128),
            (255, 256),
            (257, 512),
            (513, 1024),
            (1024, 1024),
            (1025, 2048),
            (2049, 4096),
            (4097, 8192),
            (8193, 16384),
            (usize::MAX, 16384),
        ] {
            assert_eq!(known_prompt_limit(tokens), width);
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn packed_expert_restores_bytes_to_both_memory_tiers() -> Result<(), String> {
        // Cross both the 16 MiB upload boundary and a partial final codec tile.
        let raw: Vec<u8> = (0..(16 << 20) + 37)
            .map(|i| {
                if i % 5 == 0 {
                    (i ^ (i >> 11) ^ (i >> 20)) as u8
                } else {
                    0x38
                }
            })
            .collect();
        let mut packed = Vec::new();
        crate::inkling_mxfp8::pack(&raw, &mut packed).map_err(|e| e.to_string())?;
        let matrix = ExpertMatrix::Packed {
            bytes: &packed,
            count: raw.len(),
            coding: ExpertCoding::Byte,
        };
        let ctx = CudaContextHandle::init(0)?;
        for on_device in [false, true] {
            let placed = matrix.place(&ctx, on_device)?;
            assert_eq!(matches!(placed, TierBuf::Vram(_)), on_device);
            let mut actual = vec![0u8; raw.len()];
            // Both tier pointers are visible to CUDA; the allocation outlives this readback.
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(
                        actual.as_mut_ptr().cast(),
                        placed.ptr(),
                        actual.len(),
                    ),
                    "cuMemcpyDtoH_v2",
                )?;
            }
            assert!(
                actual == raw,
                "packed expert byte mismatch on_device={on_device}"
            );
        }
        Ok(())
    }

    #[test]
    fn planar_q8_packs_unaligned_bf16_rows_in_order() {
        let cols = 128;
        let mut bytes = vec![0; 1 + 3 * cols * 2];
        let mut expected_codes = Vec::new();
        let mut expected_scales = Vec::new();
        for (block, target) in bytes[1..].as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let peak = [0.0_f32, 1.0, 2.0, 0.5, 4.0, 8.0][block];
            expected_scales.extend_from_slice(&(peak * (1.0 / 127.0)).to_le_bytes());
            for (i, word) in target.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let value = peak * sign;
                word.copy_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
                let code = if peak == 0.0 { 0 } else { (127.0 * sign) as i8 };
                expected_codes.push(code as u8);
            }
        }
        let mut codes = vec![0; 3 * cols];
        let mut scales = vec![0; 24];
        pack_q8_rows(&bytes[1..], cols, &mut codes, &mut scales);
        assert_eq!(codes, expected_codes);
        assert_eq!(scales, expected_scales);
    }

    #[test]
    fn loop_layers_take_priority_and_a_remaining_matrix_can_fit() {
        let up = [0u8; 2];
        let down = [0u8; 1];
        let tensors = [[ExpertMatrix::Raw(&up), ExpertMatrix::Raw(&down)]; N_LAYER];
        let placement = plan_expert_placement(&tensors, 12 * 3 + 1);
        let packed = [[
            ExpertMatrix::Packed {
                bytes: &[],
                count: up.len(),
                coding: ExpertCoding::Byte,
            },
            ExpertMatrix::Packed {
                bytes: &[],
                count: down.len(),
                coding: ExpertCoding::Byte,
            },
        ]; N_LAYER];
        assert_eq!(plan_expert_placement(&packed, 12 * 3 + 1), placement);
        assert!(placement[6..18].iter().all(|pair| *pair == [true, true]));
        assert_eq!(placement[NVFP4_LAYERS], [false, true]);
        assert!(placement[..6]
            .iter()
            .chain(&placement[18..NVFP4_LAYERS])
            .chain(&placement[NVFP4_LAYERS + 1..])
            .all(|pair| *pair == [false, false]));
        // Starting over with one more byte would replace this down matrix
        // with the preceding up matrix. Retain it when extending the mask.
        let extended = extend_expert_placement(&tensors, 1, placement);
        assert_eq!(extended[NVFP4_LAYERS], [false, true]);
        assert_eq!(extended[NVFP4_LAYERS + 1], [false, true]);
        assert_eq!(
            plan_expert_placement(&tensors, 12 * 3 + 2)[NVFP4_LAYERS],
            [true, false]
        );
        let after_loop_and_mxfp8 = (12 + N_LAYER - NVFP4_LAYERS) * 3;
        let placement = plan_expert_placement(&tensors, after_loop_and_mxfp8 + 8);
        assert!(placement[..6]
            .iter()
            .chain(&placement[18..NVFP4_LAYERS])
            .all(|pair| *pair == [false, true]));
        assert_eq!(plan_expert_placement(&tensors, 0), [[false; 2]; N_LAYER]);
        assert_eq!(
            plan_expert_placement(&tensors, N_LAYER * 3),
            [[true; 2]; N_LAYER]
        );
    }

    /// Exact-size boundary harness (#179): every planar Q8_64 reader and the DFlash 2 kernels
    /// run on buffers allocated to exactly their logical size (no tail padding, odd row counts
    /// and token counts), and their outputs are checked against a CPU reference. Run it under
    /// `compute-sanitizer --tool memcheck` to turn any tail over-read into a hard error:
    ///
    /// `compute-sanitizer --tool memcheck <leansonic_core test binary> --ignored exact_size`
    ///
    /// `exact_size_red_control_overread` is the planted fault: the same GEMV told it has 16
    /// more rows than its buffers hold, which memcheck must report; likewise
    /// `exact_size_moe_red_control_overread` routes to an expert past the MoE planes.
    mod exact_size {
        use super::*;
        use crate::inkling2_dflash2::load_dflash2_kernels;

        struct Lcg(u64);
        impl Lcg {
            fn next(&mut self) -> u32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 33) as u32
            }
            fn code(&mut self) -> i8 {
                ((self.next() % 255) as i32 - 127) as i8
            }
            fn unit(&mut self) -> f32 {
                (self.next() % 10_000) as f32 / 10_000.0
            }
        }

        struct Q8 {
            codes: Vec<i8>,
            scales: Vec<f32>,
            cols: usize,
        }

        impl Q8 {
            fn random(rng: &mut Lcg, rows: usize, cols: usize) -> Self {
                Self {
                    codes: (0..rows * cols).map(|_| rng.code()).collect(),
                    scales: (0..rows * cols / 64)
                        .map(|_| 0.001 + 0.01 * rng.unit())
                        .collect(),
                    cols,
                }
            }
            fn upload(
                &self,
                ctx: &Arc<CudaContextHandle>,
            ) -> Result<(DeviceBuf, DeviceBuf), String> {
                let codes: Vec<u8> = self.codes.iter().map(|&c| c as u8).collect();
                let scales: Vec<u8> = self.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
                Ok((
                    DeviceBuf::from_host_bytes(ctx, &codes)?,
                    DeviceBuf::from_host_bytes(ctx, &scales)?,
                ))
            }
            /// `w[r] . x[t]` with per-64-column scales.
            fn dot(&self, r: usize, x: &Q8, t: usize) -> f32 {
                let g = self.cols / 64;
                let mut acc = 0f64;
                for c64 in 0..g {
                    let mut d = 0i64;
                    for j in 0..64 {
                        let c = c64 * 64 + j;
                        d += self.codes[r * self.cols + c] as i64 * x.codes[t * x.cols + c] as i64;
                    }
                    acc +=
                        d as f64 * self.scales[r * g + c64] as f64 * x.scales[t * g + c64] as f64;
                }
                acc as f32
            }
        }

        fn module(ctx: &Arc<CudaContextHandle>) -> Result<CUmodule, String> {
            let image = match std::env::var("LEANSONIC_CUBIN_PATH") {
                Ok(p) => std::fs::read(&p).map_err(|e| format!("read {p}: {e}"))?,
                Err(_) => compile_cuda_to_ptx_nvrtc(
                    &crate::certified_head::inline_cuda(CUDA_KERNEL_SRC),
                    "compute_120",
                )?,
            };
            let mut m: CUmodule = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleLoadData)(&mut m, image.as_ptr().cast()),
                    "load",
                )?
            };
            Ok(m)
        }

        fn func(
            ctx: &Arc<CudaContextHandle>,
            m: CUmodule,
            name: &str,
        ) -> Result<CUfunction, String> {
            let c = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe { check_cu((ctx.api.cuModuleGetFunction)(&mut f, m, c.as_ptr()), name)? };
            Ok(f)
        }

        fn run(
            ctx: &Arc<CudaContextHandle>,
            f: CUfunction,
            grid: (u32, u32),
            block: u32,
            args: &mut [*mut c_void],
        ) -> Result<(), String> {
            unsafe {
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid.0,
                        grid.1,
                        1,
                        block,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch",
                )?;
            }
            ctx.sync_compute()
        }

        fn check(name: &str, got: &[f32], want: &[f32]) -> Result<(), String> {
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                if (g - w).abs() > 1e-3 * (1.0 + w.abs()) {
                    return Err(format!("{name}: element {i}: got {g}, want {w}"));
                }
            }
            Ok(())
        }

        macro_rules! args {
            ($($v:ident),* $(,)?) => { [$((&mut $v as *mut _) as *mut c_void),*] };
        }

        /// One planar GEMV / GEMM launch on exact-size buffers, checked against the CPU.
        #[allow(clippy::too_many_arguments)]
        fn gemm_case(
            ctx: &Arc<CudaContextHandle>,
            f: CUfunction,
            name: &str,
            rows: usize,
            cols: usize,
            b: usize,
            batched: Option<bool>, // None = GEMV args; Some(softcap_arg) = GEMM args
            grid: (u32, u32),
            block: u32,
            rows_claimed: usize,
        ) -> Result<(), String> {
            let mut rng = Lcg((rows * 131 + cols * 7 + b) as u64);
            let w = Q8::random(&mut rng, rows, cols);
            let x = Q8::random(&mut rng, b, cols);
            let (wc, ws) = w.upload(ctx)?;
            let (xc, xs) = x.upload(ctx)?;
            let y = DeviceBuf::alloc_zeroed(ctx, b * rows * 4)?;
            let (mut pw, mut pws, mut px, mut pxs, mut py) =
                (wc.ptr, ws.ptr, xc.ptr, xs.ptr, y.ptr);
            let (mut r, mut c, mut sc) = (rows_claimed as i32, cols as i32, 0.0f32);
            let (mut bb, mut ys) = (b as i32, rows as i32);
            match batched {
                None => run(
                    ctx,
                    f,
                    grid,
                    block,
                    &mut args![pw, pws, px, pxs, py, r, c, sc],
                )?,
                Some(true) => run(
                    ctx,
                    f,
                    grid,
                    block,
                    &mut args![pw, pws, px, pxs, py, r, c, bb, ys, sc],
                )?,
                Some(false) => run(
                    ctx,
                    f,
                    grid,
                    block,
                    &mut args![pw, pws, px, pxs, py, r, c, bb, ys],
                )?,
            }
            let mut got = vec![0f32; b * rows];
            y.copy_to_host_f32(&mut got)?;
            let want: Vec<f32> = (0..b)
                .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
                .map(|(t, rr)| w.dot(rr, &x, t))
                .collect();
            check(
                &format!("{name} rows={rows} cols={cols} B={b}"),
                &got,
                &want,
            )
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_q8_readers_match_cpu() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let m = module(&ctx)?;
            let g16 = |rows: usize| (rows as u32).div_ceil(16);
            for rows in [17usize, 33] {
                // GEMV twins (B = 1).
                for (name, cols, grid, block) in [
                    ("ink2_q8_dp4a_gemv", 256, g16(rows), 256),
                    ("ink2_q8_dp4a_gemv", 2304, g16(rows), 256),
                    ("ink2_q8_dp4a_gemv", 3072, g16(rows), 256),
                    ("ink2_q8_dp4a_gemv_c2304", 2304, g16(rows), 256),
                    (
                        "ink2_q8_dp4a_gemv_c2304_r1",
                        2304,
                        (rows as u32).div_ceil(8),
                        256,
                    ),
                    ("ink2_q8_dp4a_gemv_c3072", 3072, g16(rows), 256),
                    (
                        "ink2_q8_dp4a_gemv_c3072_r1",
                        3072,
                        (rows as u32).div_ceil(8),
                        256,
                    ),
                    ("ink2_q8_dp4a_gemv_4r", 2304, (rows as u32).div_ceil(4), 64),
                ] {
                    let f = func(&ctx, m, name)?;
                    gemm_case(&ctx, f, name, rows, cols, 1, None, (grid, 1), block, rows)?;
                }
                // Batched GEMMs, odd token counts.
                for b in [1usize, 3, 8] {
                    for cols in [256usize, 2304, 3072] {
                        let f = func(&ctx, m, "ink2_q8_dp4a_gemm_b8_fast")?;
                        gemm_case(
                            &ctx,
                            f,
                            "b8_fast",
                            rows,
                            cols,
                            b,
                            Some(true),
                            (g16(rows), 1),
                            256,
                            rows,
                        )?;
                    }
                    // Cycle 12 Verify R8 GEMMs (`c2304` grid-stride + `c3072` single-wave) on odd rows & B.
                    for (kname, cols, gx) in [
                        ("ink2_q8_gemm_c2304_r8_b8", 2304usize, 2u32),
                        ("ink2_q8_gemm_c2304_r8_b8", 2304, (rows as u32).div_ceil(8)),
                        ("ink2_q8_gemm_c3072_r8_b8", 3072, (rows as u32).div_ceil(8)),
                    ] {
                        let mut rng = Lcg((rows * 173 + cols * 11 + b) as u64);
                        let w = Q8::random(&mut rng, rows, cols);
                        let x = Q8::random(&mut rng, b, cols);
                        let (wc, ws) = w.upload(&ctx)?;
                        let (xc, xs) = x.upload(&ctx)?;
                        let y = DeviceBuf::alloc_zeroed(&ctx, b * rows * 4)?;
                        let (mut pw, mut pws, mut px, mut pxs, mut py) =
                            (wc.ptr, ws.ptr, xc.ptr, xs.ptr, y.ptr);
                        let (mut r, mut bb, mut ys, mut sc) =
                            (rows as i32, b as i32, rows as i32, 0.0f32);
                        run(
                            &ctx,
                            func(&ctx, m, kname)?,
                            (gx, 1),
                            256,
                            &mut args![pw, pws, px, pxs, py, r, bb, ys, sc],
                        )?;
                        let mut got = vec![0f32; b * rows];
                        y.copy_to_host_f32(&mut got)?;
                        let want: Vec<f32> = (0..b)
                            .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
                            .map(|(t, rr)| w.dot(rr, &x, t))
                            .collect();
                        check(&format!("{kname} rows={rows} gx={gx} B={b}"), &got, &want)?;
                    }
                    for cols in [256usize, 2304, 4608, 9216] {
                        let f = func(&ctx, m, "ink2_q8_dp4a_gemm_ktiled")?;
                        gemm_case(
                            &ctx,
                            f,
                            "ktiled",
                            rows,
                            cols,
                            b,
                            Some(false),
                            (g16(rows), 1),
                            256,
                            rows,
                        )?;
                    }
                }
                for b in [1usize, 9, 19] {
                    let f = func(&ctx, m, "ink2_q8_dp4a_gemm_b")?;
                    let grid = (g16(rows), (b as u32).div_ceil(8));
                    gemm_case(
                        &ctx,
                        f,
                        "gemm_b",
                        rows,
                        2304,
                        b,
                        Some(true),
                        grid,
                        256,
                        rows,
                    )?;
                }
            }
            // Q8_64 activation quantizer: B = 3 rows of 2304 exactly.
            let (b, cols) = (3usize, 2304usize);
            let mut rng = Lcg(7);
            let xs: Vec<f32> = (0..b * cols).map(|_| rng.unit() * 2.0 - 1.0).collect();
            let xb = DeviceBuf::from_host_bytes(
                &ctx,
                &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            )?;
            let q = DeviceBuf::alloc_zeroed(&ctx, b * cols)?;
            let s = DeviceBuf::alloc_zeroed(&ctx, b * cols / 64 * 4)?;
            let (mut px, mut pq, mut ps, mut c) = (xb.ptr, q.ptr, s.ptr, cols as i32);
            run(
                &ctx,
                func(&ctx, m, "ink2_quant_q8_64_b")?,
                ((cols / 64) as u32, b as u32),
                64,
                &mut args![px, pq, ps, c],
            )?;
            let mut sc = vec![0f32; b * cols / 64];
            s.copy_to_host_f32(&mut sc)?;
            for (g, &got) in sc.iter().enumerate() {
                let amax = xs[g * 64..g * 64 + 64]
                    .iter()
                    .fold(0f32, |a, v| a.max(v.abs()));
                check("ink2_quant_q8_64_b scale", &[got], &[amax / 127.0])?;
            }
            // `ink2_argmax_par_b` on exact `b = 3 * VOCAB` (`200,058` floats/row, odd row starts):
            let am_b = 3usize;
            let mut logits = vec![-5.0f32; am_b * VOCAB];
            let expected = [0usize, VOCAB / 2 + 17, VOCAB - 1];
            for (r, &idx) in expected.iter().enumerate() {
                logits[r * VOCAB + idx] = 42.0 + r as f32;
            }
            let d_log = DeviceBuf::from_host_bytes(
                &ctx,
                &logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let d_pval = DeviceBuf::alloc_zeroed(&ctx, am_b * 32 * 4)?;
            let d_pidx = DeviceBuf::alloc_zeroed(&ctx, am_b * 32 * 4)?;
            let d_done = DeviceBuf::alloc_zeroed(&ctx, am_b * 4)?;
            let d_out = DeviceBuf::alloc_zeroed(&ctx, am_b * 4)?;
            let (mut pl, mut pv, mut pi, mut pd, mut po) =
                (d_log.ptr, d_pval.ptr, d_pidx.ptr, d_done.ptr, d_out.ptr);
            run(
                &ctx,
                func(&ctx, m, "ink2_argmax_par_b")?,
                (32, am_b as u32),
                256,
                &mut args![pl, pv, pi, pd, po],
            )?;
            let mut got_i32 = [0i32; 3];
            unsafe {
                check_cu(
                    (ctx.api.cuMemcpyDtoH_v2)(got_i32.as_mut_ptr().cast(), d_out.ptr, am_b * 4),
                    "DtoH(argmax_par_b)",
                )?;
            }
            for (r, (&got, &want)) in got_i32.iter().zip(&expected).enumerate() {
                if got as usize != want {
                    return Err(format!("ink2_argmax_par_b row {r}: got {got}, want {want}"));
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_dflash2_kernels_match_cpu() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let k = load_dflash2_kernels(&ctx)?;
            // Split-K GEMM: 8 block rows, every slice count the drafter uses, plus the commit's
            // row-segment mapping ending exactly at the last weight row.
            for (rows, cols, slices, seg) in [
                (32usize, 6912usize, 4usize, None),
                (48, 2304, 2, None),
                (16, 9216, 6, None),
                (160, 2304, 2, Some((32usize, 96usize, 64usize))),
            ] {
                let phys_rows = seg.map_or(rows, |(s, st, _)| (rows / s) * st);
                let mut rng = Lcg((rows + cols) as u64);
                let w = Q8::random(&mut rng, phys_rows, cols);
                let x = Q8::random(&mut rng, 8, cols);
                let (wc, ws) = w.upload(&ctx)?;
                let (xc, xs) = x.upload(&ctx)?;
                let out = DeviceBuf::alloc_zeroed(&ctx, slices * 8 * rows * 4)?;
                let (s, st, so) = seg.unwrap_or((rows, 0, 0));
                let (mut pw, mut pws, mut px, mut pxs, mut po) =
                    (wc.ptr, ws.ptr, xc.ptr, xs.ptr, out.ptr);
                let (mut r, mut c, mut sl) =
                    (rows as i32, cols as i32, (cols / 16 / slices) as i32);
                let (mut sg, mut sst, mut sso) = (s as i32, st as i32, so as i32);
                run(
                    &ctx,
                    k.gemm_sk,
                    ((rows / 16) as u32, slices as u32),
                    256,
                    &mut args![pw, pws, px, pxs, po, r, c, sl, sg, sst, sso],
                )?;
                let mut part = vec![0f32; slices * 8 * rows];
                out.copy_to_host_f32(&mut part)?;
                let got: Vec<f32> = (0..8 * rows)
                    .map(|i| (0..slices).map(|q| part[q * 8 * rows + i]).sum())
                    .collect();
                let want: Vec<f32> = (0..8)
                    .flat_map(|t| (0..rows).map(move |rr| (t, rr)))
                    .map(|(t, rr)| {
                        let phys = if st > 0 {
                            (rr / s) * st + so + rr % s
                        } else {
                            rr
                        };
                        w.dot(phys, &x, t)
                    })
                    .collect();
                check(
                    &format!("df2_gemm_sk rows={rows} cols={cols} S={slices}"),
                    &got,
                    &want,
                )?;
            }
            // Q4 head: requantize 37 rows (allocation padded to 48 like the engine) and score
            // B = 3 rows; the Q4 result must stay within the 4-bit quantization error.
            let (rows, rows16, b) = (37usize, 48usize, 3usize);
            let mut rng = Lcg(99);
            let w = Q8::random(&mut rng, rows, D);
            let x = Q8::random(&mut rng, b, D);
            let (wc, ws) = w.upload(&ctx)?;
            let (xc, xs) = x.upload(&ctx)?;
            let q4c = DeviceBuf::alloc_zeroed(&ctx, rows16 * D / 2)?;
            let q4s = DeviceBuf::alloc_zeroed(&ctx, rows16 * (D / 64) * 4)?;
            let (mut pw, mut pws, mut pc, mut pcs, mut cc) =
                (wc.ptr, ws.ptr, q4c.ptr, q4s.ptr, D as i32);
            run(
                &ctx,
                k.q8_to_q4,
                (rows as u32, (D / 64) as u32),
                32,
                &mut args![pw, pws, pc, pcs, cc],
            )?;
            let y = DeviceBuf::alloc_zeroed(&ctx, b * rows * 4)?;
            let (mut qc, mut qs, mut px, mut pxs, mut py) =
                (q4c.ptr, q4s.ptr, xc.ptr, xs.ptr, y.ptr);
            let (mut r, mut bb, mut ys) = (rows as i32, b as i32, rows as i32);
            run(
                &ctx,
                k.q4_head,
                ((rows16 / 16) as u32, 1),
                256,
                &mut args![qc, qs, px, pxs, py, r, bb, ys],
            )?;
            let mut got = vec![0f32; b * rows];
            y.copy_to_host_f32(&mut got)?;
            for t in 0..b {
                for rr in 0..rows {
                    let want = w.dot(rr, &x, t);
                    // |q4 - q8| per weight <= amax / 14: bound the dot by that times sum |x|.
                    let mut bound = 0f64;
                    for c64 in 0..D / 64 {
                        let amax = (0..64)
                            .map(|j| (w.codes[rr * D + c64 * 64 + j] as i32).abs())
                            .max()
                            .unwrap() as f64;
                        let xsum: f64 = (0..64)
                            .map(|j| (x.codes[t * D + c64 * 64 + j] as f64).abs())
                            .sum();
                        bound += amax / 14.0
                            * xsum
                            * w.scales[rr * (D / 64) + c64] as f64
                            * x.scales[t * (D / 64) + c64] as f64;
                    }
                    let g = got[t * rows + rr];
                    if ((g - want) as f64).abs() > bound + 1e-3 {
                        return Err(format!(
                            "df2_q4_head t={t} row={rr}: got {g}, want {want} +- {bound}"
                        ));
                    }
                }
            }

            // Split-K `df2_gemm_sk_q4` on exact-size 8-row x_q8 and 32-row Q4 MLP plane (`cols = 6912`, `S = 4`).
            {
                let (m_rows, m_cols, m_slices) = (32usize, 6912usize, 4usize);
                let wm = Q8::random(&mut rng, m_rows, m_cols);
                let xm = Q8::random(&mut rng, 8, m_cols);
                let (wmc, wms) = wm.upload(&ctx)?;
                let (xmc, xms) = xm.upload(&ctx)?;
                let mq4c = DeviceBuf::alloc_zeroed(&ctx, m_rows * m_cols / 2)?;
                let mq4s = DeviceBuf::alloc_zeroed(&ctx, m_rows * (m_cols / 64) * 4)?;
                let (mut pw, mut pws, mut pc, mut pcs, mut cc) =
                    (wmc.ptr, wms.ptr, mq4c.ptr, mq4s.ptr, m_cols as i32);
                run(
                    &ctx,
                    k.q8_to_q4,
                    (m_rows as u32, (m_cols / 64) as u32),
                    32,
                    &mut args![pw, pws, pc, pcs, cc],
                )?;
                let mpart = DeviceBuf::alloc_zeroed(&ctx, m_slices * 8 * m_rows * 4)?;
                let (mut qc, mut qs, mut px, mut pxs, mut pp) =
                    (mq4c.ptr, mq4s.ptr, xmc.ptr, xms.ptr, mpart.ptr);
                let (mut r, mut c, mut sl) = (
                    m_rows as i32,
                    m_cols as i32,
                    (m_cols / 32 / m_slices) as i32,
                );
                run(
                    &ctx,
                    k.gemm_sk_q4,
                    ((m_rows / 16) as u32, m_slices as u32),
                    256,
                    &mut args![qc, qs, px, pxs, pp, r, c, sl],
                )?;
                let mut h_part = vec![0f32; m_slices * 8 * m_rows];
                mpart.copy_to_host_f32(&mut h_part)?;
                for t in 0..8 {
                    for rr in 0..m_rows {
                        let got: f32 = (0..m_slices)
                            .map(|q| h_part[q * 8 * m_rows + t * m_rows + rr])
                            .sum();
                        let want = wm.dot(rr, &xm, t);
                        let mut bound = 0f64;
                        for c64 in 0..m_cols / 64 {
                            let amax = (0..64)
                                .map(|j| (wm.codes[rr * m_cols + c64 * 64 + j] as i32).abs())
                                .max()
                                .unwrap() as f64;
                            let xsum: f64 = (0..64)
                                .map(|j| (xm.codes[t * m_cols + c64 * 64 + j] as f64).abs())
                                .sum();
                            bound += amax / 14.0
                                * xsum
                                * wm.scales[rr * (m_cols / 64) + c64] as f64
                                * xm.scales[t * (m_cols / 64) + c64] as f64;
                        }
                        if ((got - want) as f64).abs() > bound + 1e-2 {
                            return Err(format!(
                                "df2_gemm_sk_q4 t={t} rr={rr}: got {got}, want {want} +- {bound}"
                            ));
                        }
                    }
                }
            }

            // Register Top-16 (`df2_top16_part` + `df2_top16_merge`): exact-size allocations and
            // bit-exact Top-16 candidate ID & logit parity against CPU sort (`df2_before`).
            let top_rows = 3usize;
            let mut h_logits = Vec::with_capacity(top_rows * VOCAB);
            for _ in 0..top_rows * VOCAB {
                h_logits.push(((rng.next() as i32 % 4096) as f32) * 0.015625);
            }
            let d_logits = f32s(&ctx, &h_logits)?;
            let d_part = DeviceBuf::alloc_zeroed(&ctx, top_rows * 40 * 34 * 4)?;
            let d_cand = DeviceBuf::alloc_zeroed(&ctx, top_rows * 32 * 4)?;
            let d_tail = DeviceBuf::alloc_zeroed(&ctx, top_rows * 2 * 4)?;
            {
                let (mut pl, mut vv, mut cap, mut pp) =
                    (d_logits.ptr, VOCAB as i32, 30.0f32, d_part.ptr);
                run(
                    &ctx,
                    k.top16_part,
                    (top_rows as u32, 40),
                    256,
                    &mut args![pl, vv, cap, pp],
                )?;
                let (mut pp, mut pc, mut pt) = (d_part.ptr, d_cand.ptr, d_tail.ptr);
                run(
                    &ctx,
                    k.top16_merge,
                    (top_rows as u32, 1),
                    32,
                    &mut args![pp, pc, pt],
                )?;
            }
            let mut h_cand_f = vec![0f32; top_rows * 32];
            d_cand.copy_to_host_f32(&mut h_cand_f)?;
            for r in 0..top_rows {
                let mut pairs: Vec<(f32, usize)> = h_logits[r * VOCAB..(r + 1) * VOCAB]
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(i, v)| (v, i))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for idx in 0..16 {
                    let got_id = h_cand_f[r * 32 + idx].to_bits() as usize;
                    let got_bits = h_cand_f[r * 32 + 16 + idx].to_bits();
                    let (want_v, want_id) = pairs[idx];
                    if got_id != want_id || got_bits != want_v.to_bits() {
                        return Err(format!(
                            "df2_top16 row={r} k={idx}: got ({got_id}, {got_bits:#x}) != want ({want_id}, {:#x})",
                            want_v.to_bits()
                        ));
                    }
                }
            }

            // Issue #317 Tracks 1 & 2: exact-size verification of
            // `df2_lm_head_shortlist_reject_q8` + `df2_shortlist_leviathan_verify` (greedy 0-ULP
            // argmax parity & temperature > 0 finite emission with 0 B `[M, V]` logit buffer).
            {
                let sl_m = 2usize;
                let sl_v = 1024usize;
                let sl_chunks = 8usize;
                let sl_ksup = 16usize;
                let w_codes_host: Vec<u8> =
                    (0..sl_v * D).map(|_| (rng.next() & 0x7f) as u8).collect();
                let w_scales_host: Vec<f32> = (0..sl_v * (D / 64))
                    .map(|_| ((rng.next() % 16) as f32 + 1.0) * 0.001)
                    .collect();
                let x_codes_host: Vec<u8> =
                    (0..sl_m * D).map(|_| (rng.next() & 0x7f) as u8).collect();
                let x_scales_host: Vec<f32> = (0..sl_m * (D / 64))
                    .map(|_| ((rng.next() % 16) as f32 + 1.0) * 0.001)
                    .collect();
                let mut sup_ids = vec![-1i32; sl_m * 16];
                let mut sup_q = vec![0.0f32; sl_m * 16];
                for r in 0..sl_m {
                    for j in 0..sl_ksup {
                        sup_ids[r * 16 + j] = (r * 37 + j * 13) as i32;
                        sup_q[r * 16 + j] = 1.0 / (sl_ksup as f32);
                    }
                }
                let d_wc = DeviceBuf::from_host_bytes(&ctx, &w_codes_host)?;
                let d_ws = f32s(&ctx, &w_scales_host)?;
                let d_xc = DeviceBuf::from_host_bytes(&ctx, &x_codes_host)?;
                let d_xs = f32s(&ctx, &x_scales_host)?;
                let d_sid = i32s(&ctx, &sup_ids)?;
                let d_sq = f32s(&ctx, &sup_q)?;
                let d_didx = i32s(&ctx, &[0i32; 2])?;
                let d_slog = DeviceBuf::alloc_zeroed(&ctx, sl_m * 16 * 4)?;
                let d_ch = DeviceBuf::alloc_zeroed(&ctx, sl_m * sl_chunks * 4 * 4)?;
                let d_uacc = f32s(&ctx, &[0.5f32, 0.5f32])?;
                let d_ures = f32s(&ctx, &[0.5f32, 0.5f32])?;
                let d_oacc = DeviceBuf::alloc_zeroed(&ctx, sl_m * 4)?;
                let d_otok = DeviceBuf::alloc_zeroed(&ctx, sl_m * 4)?;

                // Reference exact CPU logits for greedy parity check
                let mut want_argmax = vec![0u32; sl_m];
                for r in 0..sl_m {
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    for v in 0..sl_v {
                        let mut acc = 0.0f32;
                        for g in 0..(D / 64) {
                            let mut dot = 0i32;
                            for j in 0..64 {
                                let wq = w_codes_host[v * D + g * 64 + j] as i8 as i32;
                                let xq = x_codes_host[r * D + g * 64 + j] as i8 as i32;
                                dot += wq * xq;
                            }
                            acc += (dot as f32)
                                * (w_scales_host[v * (D / 64) + g]
                                    * x_scales_host[r * (D / 64) + g]);
                        }
                        if acc > best_v {
                            best_v = acc;
                            best_i = v as u32;
                        }
                    }
                    want_argmax[r] = best_i;
                }

                // 1) Greedy (`temperature = 0.0`) must match exact CPU argmax 100%
                {
                    let (mut pwc, mut pws, mut pxc, mut pxs, mut psid) =
                        (d_wc.ptr, d_ws.ptr, d_xc.ptr, d_xs.ptr, d_sid.ptr);
                    let (mut ks, mut vv, mut sc, mut temp, mut seed, mut step) =
                        (sl_ksup as i32, sl_v as i32, 0.0f32, 0.0f32, 42u64, 0u64);
                    let (mut pslog, mut pch) = (d_slog.ptr, d_ch.ptr);
                    run(
                        &ctx,
                        k.lm_head_shortlist_reject_q8,
                        (sl_chunks as u32, sl_m as u32),
                        256,
                        &mut args![
                            pwc, pws, pxc, pxs, psid, ks, vv, sc, temp, seed, step, pslog, pch
                        ],
                    )?;
                    let (mut pslog, mut psid, mut psq, mut pdidx, mut pch) =
                        (d_slog.ptr, d_sid.ptr, d_sq.ptr, d_didx.ptr, d_ch.ptr);
                    let (mut ks, mut nc, mut temp) = (sl_ksup as i32, sl_chunks as i32, 0.0f32);
                    let (mut pu1, mut pu2, mut poa, mut pot) =
                        (d_uacc.ptr, d_ures.ptr, d_oacc.ptr, d_otok.ptr);
                    run(
                        &ctx,
                        k.shortlist_leviathan_verify,
                        (sl_m as u32, 1),
                        32,
                        &mut args![pslog, psid, psq, pdidx, pch, ks, nc, temp, pu1, pu2, poa, pot],
                    )?;
                    let mut got_tok_f = vec![0f32; sl_m];
                    d_otok.copy_to_host_f32(&mut got_tok_f)?;
                    for r in 0..sl_m {
                        let got = got_tok_f[r].to_bits();
                        if got != want_argmax[r] {
                            return Err(format!(
                                "df2_shortlist_leviathan_verify greedy row={r}: got {got} != want {}",
                                want_argmax[r]
                            ));
                        }
                    }
                }

                // 2) Temperature > 0 (`0.8`) with 64-bit `clzll` Gumbel-Max: valid emission in `0..sl_v`
                {
                    let (mut pwc, mut pws, mut pxc, mut pxs, mut psid) =
                        (d_wc.ptr, d_ws.ptr, d_xc.ptr, d_xs.ptr, d_sid.ptr);
                    let (mut ks, mut vv, mut sc, mut temp, mut seed, mut step) =
                        (sl_ksup as i32, sl_v as i32, 30.0f32, 0.8f32, 99u64, 7u64);
                    let (mut pslog, mut pch) = (d_slog.ptr, d_ch.ptr);
                    run(
                        &ctx,
                        k.lm_head_shortlist_reject_q8,
                        (sl_chunks as u32, sl_m as u32),
                        256,
                        &mut args![
                            pwc, pws, pxc, pxs, psid, ks, vv, sc, temp, seed, step, pslog, pch
                        ],
                    )?;
                    let (mut pslog, mut psid, mut psq, mut pdidx, mut pch) =
                        (d_slog.ptr, d_sid.ptr, d_sq.ptr, d_didx.ptr, d_ch.ptr);
                    let (mut ks, mut nc, mut temp) = (sl_ksup as i32, sl_chunks as i32, 0.8f32);
                    let (mut pu1, mut pu2, mut poa, mut pot) =
                        (d_uacc.ptr, d_ures.ptr, d_oacc.ptr, d_otok.ptr);
                    run(
                        &ctx,
                        k.shortlist_leviathan_verify,
                        (sl_m as u32, 1),
                        32,
                        &mut args![pslog, psid, psq, pdidx, pch, ks, nc, temp, pu1, pu2, poa, pot],
                    )?;
                    let mut got_tok_f = vec![0f32; sl_m];
                    d_otok.copy_to_host_f32(&mut got_tok_f)?;
                    for (r, &f_bits) in got_tok_f.iter().enumerate().take(sl_m) {
                        let got = f_bits.to_bits();
                        if got as usize >= sl_v {
                            return Err(format!(
                                "df2_shortlist_leviathan_verify temp=0.8 row={r}: out-of-range token {got}"
                            ));
                        }
                    }
                }
            }

            // Issue #322 Track 1a: Exact-size `df2_attn_q8_gqa4x8_{split,merge}` vs `df2_attn_q8`
            // over a 128-token KV window (`lo = 12, hi = 140, cap = 2112`).
            {
                let cap = 2112usize;
                let lo = 12i32;
                let hi = 140i32;
                let h_q: Vec<f32> = (0..8 * 4096)
                    .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
                    .collect();
                let h_k: Vec<f32> = (0..cap * 1024)
                    .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
                    .collect();
                let h_v: Vec<f32> = (0..cap * 1024)
                    .map(|_| ((rng.next() as i32 % 128) as f32) * 0.015625)
                    .collect();
                let d_q = f32s(&ctx, &h_q)?;
                let d_k = f32s(&ctx, &h_k)?;
                let d_v = f32s(&ctx, &h_v)?;
                let d_split = DeviceBuf::alloc_zeroed(&ctx, 8 * 8 * 32 * 130 * 4)?;
                let d_xq_ref = DeviceBuf::alloc_zeroed(&ctx, 8 * 4096)?;
                let d_xs_ref = DeviceBuf::alloc_zeroed(&ctx, 8 * (4096 / 64) * 4)?;
                let d_xq_new = DeviceBuf::alloc_zeroed(&ctx, 8 * 4096)?;
                let d_xs_new = DeviceBuf::alloc_zeroed(&ctx, 8 * (4096 / 64) * 4)?;
                let (mut pq, mut pk, mut pv) = (d_q.ptr, d_k.ptr, d_v.ptr);
                let (mut plo, mut phi, mut pcap, mut kb) = (lo, hi, cap as i32, 0i32);
                let (mut pxq0, mut pxs0) = (d_xq_ref.ptr, d_xs_ref.ptr);
                run(
                    &ctx,
                    k.attn_q8,
                    (32, 8),
                    512,
                    &mut args![pq, pk, pv, plo, phi, pcap, pxq0, pxs0, kb],
                )?;
                let mut psp = d_split.ptr;
                run(
                    &ctx,
                    k.attn_q8_gqa4x8_split,
                    (8, 8),
                    512,
                    &mut args![pq, pk, pv, plo, phi, pcap, kb, psp],
                )?;
                let (mut pxq1, mut pxs1) = (d_xq_new.ptr, d_xs_new.ptr);
                run(
                    &ctx,
                    k.attn_q8_gqa4x8_merge,
                    (32, 8),
                    128,
                    &mut args![psp, pxq1, pxs1],
                )?;
                let mut ref_s = vec![0f32; 8 * 64];
                let mut new_s = vec![0f32; 8 * 64];
                d_xs_ref.copy_to_host_f32(&mut ref_s)?;
                d_xs_new.copy_to_host_f32(&mut new_s)?;
                for (i, (&a, &b)) in ref_s.iter().zip(&new_s).enumerate() {
                    if (a - b).abs() > 1e-4 {
                        return Err(format!("df2_attn_q8_gqa4x8 scale[{i}]: got {b} vs ref {a}"));
                    }
                }
            }

            // Issue #322 Track 1b: Single-barrier `df2_top16_part` + `df2_top16_merge` edge case
            // (`vocab = 9 < 16`, ties, and `-inf` must match CPU sort 0-ULP).
            {
                let v_small = 9usize;
                let h_small = [
                    1.5f32,
                    f32::NEG_INFINITY,
                    2.5,
                    2.5,
                    -1.0,
                    0.0,
                    2.5,
                    -3.0,
                    1.5,
                ];
                let d_l = f32s(&ctx, &h_small)?;
                let d_p = DeviceBuf::alloc_zeroed(&ctx, 40 * 34 * 4)?;
                let d_c = DeviceBuf::alloc_zeroed(&ctx, 32 * 4)?;
                let d_t = DeviceBuf::alloc_zeroed(&ctx, 2 * 4)?;
                let (mut pl, mut vv, mut cap, mut pp) = (d_l.ptr, v_small as i32, 30.0f32, d_p.ptr);
                run(
                    &ctx,
                    k.top16_part,
                    (1, 40),
                    256,
                    &mut args![pl, vv, cap, pp],
                )?;
                let (mut pp, mut pc, mut pt) = (d_p.ptr, d_c.ptr, d_t.ptr);
                run(&ctx, k.top16_merge, (1, 1), 32, &mut args![pp, pc, pt])?;
                let mut got = vec![0f32; 32];
                d_c.copy_to_host_f32(&mut got)?;
                // Expected order: (2, 2.5), (3, 2.5), (6, 2.5), (0, 1.5), (8, 1.5), (5, 0.0), (4, -1.0), (7, -3.0), (1, -inf), then 0x7fffffff
                let want_ids = [2u32, 3, 6, 0, 8, 5, 4, 7, 1, 0x7fff_ffff];
                for (idx, &wid) in want_ids.iter().enumerate() {
                    let gid = got[idx].to_bits();
                    if gid != wid {
                        return Err(format!(
                            "df2_top16 small-vocab k={idx}: got id {gid:#x} != want {wid:#x}"
                        ));
                    }
                }
            }
            Ok(())
        }

        /// Random bytes of exactly `n` bytes on the device.
        fn noise(
            ctx: &Arc<CudaContextHandle>,
            rng: &mut Lcg,
            n: usize,
        ) -> Result<DeviceBuf, String> {
            let bytes: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
            DeviceBuf::from_host_bytes(ctx, &bytes)
        }

        fn f32s(ctx: &Arc<CudaContextHandle>, v: &[f32]) -> Result<DeviceBuf, String> {
            DeviceBuf::from_host_bytes(
                ctx,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )
        }

        fn i32s(ctx: &Arc<CudaContextHandle>, v: &[i32]) -> Result<DeviceBuf, String> {
            DeviceBuf::from_host_bytes(
                ctx,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )
        }

        /// Packed expert-scale plane bytes for `count` scales (`ExpertScalePlane::upload`):
        /// `width` bytes per 8 scales plus the final zero word the second aligned load reads.
        fn packed_scale_bytes(count: usize, width: usize) -> usize {
            count / 8 * width + 4
        }

        /// Decode and verify MoE kernels (NVFP4 / MXFP8 down, MXFP8 up) on expert planes holding exactly
        /// `E = 9` experts, routed so the last expert is selected twice: an over-read past the
        /// last expert row or the last scale word lands outside its allocation. Only the
        /// sanitizer verdict matters (random weights); the launches must also succeed.
        fn moe_cases(
            ctx: &Arc<CudaContextHandle>,
            experts: usize,
            sel: [i32; 8],
        ) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(17);
            let (e, d, ff) = (experts, D, 1152usize);
            let ids = i32s(ctx, &sel)?;
            let wts = f32s(ctx, &[0.125; 8])?;
            let out = DeviceBuf::alloc_zeroed(ctx, 8 * 2 * ff * 4)?;
            // NVFP4 down: w2 [E, 2304, 36] uint4, scales [E, 2304, 18] u32 (or packed 6 bytes / 8).
            let w2 = noise(ctx, &mut rng, e * d * 36 * 16)?;
            let a2 = f32s(ctx, &vec![1.0; e])?;
            let aq = noise(ctx, &mut rng, 8 * 72 * 16)?;
            let asc = f32s(ctx, &[0.01; 8 * 72])?;
            for (name, packed, grid) in [
                ("ink2_moe_nvfp4_dp4a_down", false, 288u32),
                ("ink2_moe_nvfp4_dp4a_down_packed_scales", true, 288),
                ("ink2_moe_nvfp4_dp4a_down_xw", false, (D / 2) as u32),
                (
                    "ink2_moe_nvfp4_dp4a_down_xw_packed_scales",
                    true,
                    (D / 2) as u32,
                ),
            ] {
                let s2 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
                } else {
                    noise(ctx, &mut rng, e * d * 18 * 4)?
                };
                let (mut pw, mut ps, mut pa, mut pq, mut pqs, mut pi, mut pt, mut po) = (
                    w2.ptr, s2.ptr, a2.ptr, aq.ptr, asc.ptr, ids.ptr, wts.ptr, out.ptr,
                );
                run(
                    ctx,
                    func(ctx, m, name)?,
                    (grid, 1),
                    256,
                    &mut args![pw, ps, pa, pq, pqs, pi, pt, po],
                )
                .map_err(|e| format!("{name}: {e}"))?;
            }
            // MXFP8 down: w2 [E, 2304, 72] uint4, scales [E, 2304, 9] u32 (or packed 3 bytes / 8).
            let w2 = noise(ctx, &mut rng, e * d * 72 * 16)?;
            let act4 = f32s(ctx, &vec![0.01; 8 * ff])?;
            for (name, packed, grid) in [
                ("ink2_moe_mxfp8_down", false, 288u32),
                ("ink2_moe_mxfp8_down_packed_scales", true, 288),
                ("ink2_moe_mxfp8_down_xw", false, (D / 2) as u32),
                ("ink2_moe_mxfp8_down_xw_packed_scales", true, (D / 2) as u32),
            ] {
                let s2 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
                } else {
                    noise(ctx, &mut rng, e * d * 9 * 4)?
                };
                let (mut pw, mut ps, mut px, mut pi, mut pt, mut po) =
                    (w2.ptr, s2.ptr, act4.ptr, ids.ptr, wts.ptr, out.ptr);
                run(
                    ctx,
                    func(ctx, m, name)?,
                    (grid, 1),
                    256,
                    &mut args![pw, ps, px, pi, pt, po],
                )
                .map_err(|e| format!("{name}: {e}"))?;
            }
            // MXFP8 gate/up: w13 [E, 2304, 144] uint4, scales [E, 2304, 18] u32 (or packed).
            let w13 = noise(ctx, &mut rng, e * 2 * ff * 144 * 16)?;
            let x4 = f32s(ctx, &vec![0.01; d])?;
            for (name, packed) in [
                ("ink2_moe_mxfp8_up_situ", false),
                ("ink2_moe_mxfp8_up_situ_packed_scales", true),
            ] {
                let s13 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
                } else {
                    noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
                };
                let (mut pw, mut ps, mut px, mut pi, mut po) =
                    (w13.ptr, s13.ptr, x4.ptr, ids.ptr, out.ptr);
                run(
                    ctx,
                    func(ctx, m, name)?,
                    (288, 8),
                    256,
                    &mut args![pw, ps, px, pi, po],
                )
                .map_err(|e| format!("{name}: {e}"))?;
            }
            // Verify path (B = 3 tokens, 24 (token, slot) pairs): the routing tables have the
            // engine's sizes (`[128]` active list and counts, `[128, 64]` pair / token lists),
            // the expert planes and activations are exact.
            let b = 3usize;
            let pairs = b * 8;
            let mut active = vec![-1i32; 128];
            let mut counts = vec![0i32; 128];
            let mut toks = vec![0i32; 128 * 64];
            let mut plist = vec![0i32; 128 * 64];
            let mut order: Vec<i32> = Vec::new();
            for p in 0..pairs {
                let ex = sel[p % 8] as usize;
                if counts[ex] == 0 {
                    order.push(ex as i32);
                }
                plist[ex * 64 + counts[ex] as usize] = p as i32;
                toks[ex * 64 + counts[ex] as usize] = (p / 8) as i32;
                counts[ex] += 1;
            }
            active[..order.len()].copy_from_slice(&order);
            let (act_d, cnt_d, tok_d, pair_d) = (
                i32s(ctx, &active)?,
                i32s(ctx, &counts)?,
                i32s(ctx, &toks)?,
                i32s(ctx, &plist)?,
            );
            let grid = (288u32, pairs as u32);
            let y = DeviceBuf::alloc_zeroed(ctx, pairs * d * 4)?;
            let w2 = noise(ctx, &mut rng, e * d * 36 * 16)?;
            let aq = noise(ctx, &mut rng, pairs * 72 * 16)?;
            let asc = f32s(ctx, &vec![0.01; pairs * 72])?;
            for (name, packed) in [
                ("ink2_moe_nvfp4_dp4a_verify_down", false),
                ("ink2_moe_nvfp4_dp4a_verify_down_packed_scales", true),
            ] {
                let s2 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
                } else {
                    noise(ctx, &mut rng, e * d * 18 * 4)?
                };
                let (mut pw, mut ps, mut pa, mut pq, mut pqs) =
                    (w2.ptr, s2.ptr, a2.ptr, aq.ptr, asc.ptr);
                let (mut pac, mut pc, mut pp, mut py) = (act_d.ptr, cnt_d.ptr, pair_d.ptr, y.ptr);
                run(
                    ctx,
                    func(ctx, m, name)?,
                    grid,
                    256,
                    &mut args![pw, ps, pa, pq, pqs, pac, pc, pp, py],
                )
                .map_err(|e| format!("{name}: {e}"))?;
            }
            let w2 = noise(ctx, &mut rng, e * d * 72 * 16)?;
            let act4 = f32s(ctx, &vec![0.01; pairs * ff])?;
            let w13 = noise(ctx, &mut rng, e * 2 * ff * 144 * 16)?;
            let x4 = f32s(ctx, &vec![0.01; b * d])?;
            let act_out = DeviceBuf::alloc_zeroed(ctx, pairs * ff * 4)?;
            for packed in [false, true] {
                let sfx = if packed { "_packed_scales" } else { "" };
                let s2 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
                } else {
                    noise(ctx, &mut rng, e * d * 9 * 4)?
                };
                let name = format!("ink2_moe_mxfp8_verify_down{sfx}");
                let (mut pw, mut ps, mut px) = (w2.ptr, s2.ptr, act4.ptr);
                let (mut pac, mut pc, mut pp, mut py) = (act_d.ptr, cnt_d.ptr, pair_d.ptr, y.ptr);
                run(
                    ctx,
                    func(ctx, m, &name)?,
                    grid,
                    256,
                    &mut args![pw, ps, px, pac, pc, pp, py],
                )
                .map_err(|e| format!("{name}: {e}"))?;
                let s13 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
                } else {
                    noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
                };
                let name = format!("ink2_moe_mxfp8_verify_up_situ{sfx}");
                let (mut pw, mut ps, mut px) = (w13.ptr, s13.ptr, x4.ptr);
                let (mut pac, mut pc, mut pt, mut pp, mut po) =
                    (act_d.ptr, cnt_d.ptr, tok_d.ptr, pair_d.ptr, act_out.ptr);
                run(
                    ctx,
                    func(ctx, m, &name)?,
                    grid,
                    256,
                    &mut args![pw, ps, px, pac, pc, pt, pp, po],
                )
                .map_err(|e| format!("{name}: {e}"))?;
            }
            Ok(())
        }

        /// `LEANSONIC_EXACT_ONLY=<kernel>` launches only that kernel, so a planted-fault run
        /// shows each kernel's own report (the first fault stops later launches).
        fn only() -> Option<String> {
            std::env::var("LEANSONIC_EXACT_ONLY").ok()
        }

        /// Launches kernel `name` with dynamic shared memory on a 3-D grid.
        #[allow(clippy::too_many_arguments)]
        fn run_smem(
            ctx: &Arc<CudaContextHandle>,
            m: CUmodule,
            name: &str,
            grid: (u32, u32, u32),
            block: u32,
            smem: u32,
            attr: i32,
            args: &mut [*mut c_void],
        ) -> Result<(), String> {
            if only().is_some_and(|k| k != name) {
                return Ok(());
            }
            let f = func(ctx, m, name)?;
            unsafe {
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8, as at engine load.
                check_cu((ctx.api.cuFuncSetAttribute)(f, 8, attr), "smem attr")?;
                check_cu(
                    (ctx.api.cuLaunchKernel)(
                        f,
                        grid.0,
                        grid.1,
                        grid.2,
                        block,
                        1,
                        1,
                        smem,
                        ctx.compute_stream,
                        args.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "launch",
                )?;
            }
            ctx.sync_compute()
        }

        /// FP16 values in (-2, 2), as raw bits.
        fn halves(rng: &mut Lcg, n: usize) -> Vec<u8> {
            (0..n)
                .flat_map(|_| ((rng.next() & 0xBBFF) as u16).to_le_bytes())
                .collect()
        }

        /// The Tensor Core FlashAttention kernels (unsplit, split-KV, 80-query split, and the
        /// split combine) on exact-size buffers: `B = 70` queries (one full 64-row tile and a
        /// 6-row tail), Q rows ending at the last row's sink logit, and KV caches holding exactly
        /// the rows the batch reads — `base + B` for the full-attention layer, a wrapped
        /// `EXTENT + EXPERT_PAGE` ring for the sliding-window layer. `short` removes rows from the
        /// end of the full-attention caches (the planted fault). The split + combine outputs are
        /// also checked against the unsplit kernel.
        fn flash_cases(ctx: &Arc<CudaContextHandle>, short: usize) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(29);
            let b = 70usize;
            let qrgs: Vec<f32> = (0..(b - 1) * SWA_ALL_ROWS + QRGS_ROWS)
                .map(|_| rng.unit() * 0.5 - 0.25)
                .collect();
            let qrgs = f32s(ctx, &qrgs)?;
            let rel: Vec<u8> = (0..16 * 512)
                .flat_map(|_| (rng.next() & 0xBE7F_BE7F).to_le_bytes())
                .collect();
            let rel = DeviceBuf::from_host_bytes(ctx, &rel)?;
            let out_q8 = DeviceBuf::alloc_zeroed(ctx, b * 768 * 4)?;
            let out_sc = DeviceBuf::alloc_zeroed(ctx, b * 48 * 4)?;
            let tiles = (b as u32).div_ceil(64);
            let mut bi = b as i32;
            let mut qstride = SWA_ALL_ROWS as i32;
            let read_out = |n: usize, buf: &DeviceBuf| -> Result<Vec<f32>, String> {
                let mut v = vec![0.0f32; n];
                buf.copy_to_host_f32(&mut v)?;
                Ok(v)
            };
            for (global, base) in [(true, 200usize), (true, 1600), (false, 3000)] {
                let mut reference: Option<(Vec<f32>, Vec<f32>)> = None;
                let mut split0_far_ref: Option<(Vec<u32>, Vec<u32>)> = None;
                let cap = if global {
                    base + b
                } else {
                    EXTENT + EXPERT_PAGE
                };
                let rows = if global { cap - short } else { cap };
                let pos = i32s(ctx, &[base as i32])?;
                let kc = DeviceBuf::from_host_bytes(ctx, &halves(&mut rng, rows * 1024))?;
                let vc = DeviceBuf::from_host_bytes(ctx, &halves(&mut rng, rows * 1024))?;
                let k8 = noise(ctx, &mut rng, rows * 1024)?;
                let v8 = noise(ctx, &mut rng, rows * 1024)?;
                let ks = f32s(ctx, &vec![0.01; rows * 8])?;
                let vs = f32s(ctx, &vec![0.01; rows * 8])?;
                let (mut pq, mut pr, mut pp, mut po, mut psc) =
                    (qrgs.ptr, rel.ptr, pos.ptr, out_q8.ptr, out_sc.ptr);
                let (mut pcap, mut pig) = (cap as i32, i32::from(global));
                let (mut pk, mut pv) = (kc.ptr, vc.ptr);
                run_smem(
                    ctx,
                    m,
                    "ink2_flash_attn_tc_q8_b",
                    (8, tiles, 1),
                    384,
                    64_496,
                    64_512,
                    &mut args![pq, qstride, pr, pk, pv, pp, pcap, pig, bi, po, psc],
                )
                .map_err(|e| format!("tc_q8_b (global {global}): {e}"))?;
                if global {
                    reference = Some((read_out(b * 768, &out_q8)?, read_out(b * 48, &out_sc)?));
                }
                let (mut pk8, mut pv8, mut pks, mut pvs) = (k8.ptr, v8.ptr, ks.ptr, vs.ptr);
                run_smem(
                    ctx,
                    m,
                    "ink2_flash_attn_tc_q8_b_i8",
                    (8, tiles, 1),
                    384,
                    63_984,
                    64_512,
                    &mut args![pq, qstride, pr, pk8, pv8, pks, pvs, pp, pcap, pig, bi, po, psc],
                )
                .map_err(|e| format!("tc_q8_b_i8 (global {global}): {e}"))?;
                if !global {
                    continue;
                }
                // Split-KV paths (full-attention layers only), each followed by the combine.
                let splits = 3usize;
                let part_o = DeviceBuf::alloc_zeroed(ctx, splits * b * N_HEAD * 64 * 4)?;
                let part_ml = DeviceBuf::alloc_zeroed(ctx, splits * b * N_HEAD * 8)?;
                let (mut ppo, mut pml) = (part_o.ptr, part_ml.ptr);
                for name in [
                    "ink2_flash_attn_tc_split_b",
                    "ink2_flash_attn_tc_split80_b",
                    "ink2_flash_attn_tc_split_b_i8",
                ] {
                    match name {
                        "ink2_flash_attn_tc_split_b" => run_smem(
                            ctx,
                            m,
                            name,
                            (8, tiles, splits as u32),
                            384,
                            64_496,
                            64_512,
                            &mut args![pq, qstride, pr, pk, pv, pp, pcap, pig, bi, ppo, pml],
                        ),
                        "ink2_flash_attn_tc_split80_b" => run_smem(
                            ctx,
                            m,
                            name,
                            ((b as u32).div_ceil(80), 8, splits as u32),
                            480,
                            99_920,
                            100_352,
                            &mut args![pq, qstride, pr, pk, pv, pp, bi, ppo, pml],
                        ),
                        _ => run_smem(
                            ctx,
                            m,
                            name,
                            (8, tiles, splits as u32),
                            384,
                            63_984,
                            64_512,
                            &mut args![
                                pq, qstride, pr, pk8, pv8, pks, pvs, pp, pcap, pig, bi, ppo, pml
                            ],
                        ),
                    }
                    .map_err(|e| format!("{name}: {e}"))?;
                    if base == 1600 && short == 0 && only().is_none() && !name.ends_with("_i8") {
                        // Split `0` (`k_first = 0, k_end = 544 <= base - 1024 = 576`) runs 100% inside the
                        // 3-stage `K` + `s_lo/s_hi` far loop in both `split_b` and `split80_b` -> must match `0-ULP`!
                        let po_bits: Vec<u32> = read_out(b * N_HEAD * 64, &part_o)?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect();
                        let ml_bits: Vec<u32> = read_out(b * N_HEAD * 2, &part_ml)?
                            .into_iter()
                            .map(f32::to_bits)
                            .collect();
                        if let Some((ref want_po, ref want_ml)) = split0_far_ref {
                            if &po_bits != want_po || &ml_bits != want_ml {
                                return Err(format!("{name}: split0 0-ULP far-loop mismatch"));
                            }
                        } else {
                            split0_far_ref = Some((po_bits, ml_bits));
                        }
                    }
                    let mut n_sp = splits as i32;
                    run_smem(
                        ctx,
                        m,
                        "ink2_flash_attn_split_combine_q8_b",
                        (N_HEAD as u32, b as u32, 1),
                        64,
                        0,
                        0,
                        &mut args![ppo, pml, pq, qstride, bi, n_sp, po, psc],
                    )
                    .map_err(|e| format!("combine after {name}: {e}"))?;
                    if name.ends_with("_i8") || short > 0 || only().is_some() {
                        continue;
                    }
                    // Same FP16 cache: the combined split result matches the unsplit kernel
                    // up to the partial-sum rounding (scales within 1%, codes within 2).
                    let (want_q8, want_sc) = reference.as_ref().unwrap();
                    let got_sc = read_out(b * 48, &out_sc)?;
                    for (i, (&g, &w)) in got_sc.iter().zip(want_sc).enumerate() {
                        if (g - w).abs() > 1e-2 * w.abs() + 1e-6 {
                            return Err(format!("{name}: scale {i}: got {g}, want {w}"));
                        }
                    }
                    let got_q8 = read_out(b * 768, &out_q8)?;
                    for (i, (g, w)) in got_q8.iter().zip(want_q8).enumerate() {
                        let (g, w) = (g.to_bits().to_le_bytes(), w.to_bits().to_le_bytes());
                        for j in 0..4 {
                            let d = (g[j] as i8 as i32 - w[j] as i8 as i32).abs();
                            if d > 2 {
                                return Err(format!("{name}: code {}: diff {d}", i * 4 + j));
                            }
                        }
                    }
                }
            }
            Ok(())
        }

        /// The grouped Tensor Core prefill MoE kernels (NVFP4 / ternary with an `exp_begin ..
        /// exp_end` expert window, MXFP8 raw / 4-bit indexed, raw / packed scales, 128- and
        /// 160-token tiles) on exact-size buffers. The routing puts tails on every tile size:
        /// expert 127 (the last) gets 161 pairs (pages 0..2 of the `[page, expert, 64]` map),
        /// expert 126 gets 65, and experts 0, 5 and 120 a few each. Activations are exactly the
        /// `P = 237` sorted pairs (`B = 40` tokens for the MXFP8 gate/up input), the weight
        /// planes exactly the experts the window holds. `short` drops experts from the end of
        /// the weight planes (the planted fault). Only the sanitizer verdict matters (zero
        /// weights); the launches must succeed.
        fn tc_moe_cases(ctx: &Arc<CudaContextHandle>, short: usize) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(31);
            let (d, ff, e) = (D, FF, N_EXP);
            let counts_h: Vec<(usize, usize)> =
                vec![(0, 1), (5, 3), (120, 7), (126, 65), (127, 161)];
            let tokens = 40usize;
            let mut counts = vec![0i32; e];
            let pages = 3usize;
            let mut toks = vec![0i32; pages * e * 64];
            let mut pairs_map = vec![0i32; pages * e * 64];
            let mut sorted = 0usize;
            for &(ex, c) in &counts_h {
                counts[ex] = c as i32;
                for occ in 0..c {
                    let at = ((occ / 64) * e + ex) * 64 + occ % 64;
                    toks[at] = (sorted % tokens) as i32;
                    pairs_map[at] = sorted as i32;
                    sorted += 1;
                }
            }
            let p = sorted;
            let (cnt, tok, pair) = (
                i32s(ctx, &counts)?,
                i32s(ctx, &toks)?,
                i32s(ctx, &pairs_map)?,
            );
            let zeros = |n: usize| DeviceBuf::alloc_zeroed(ctx, n);
            let a = f32s(ctx, &vec![1.0; e])?;
            let up_out = zeros(p * ff * 4)?;
            let dn_out = zeros(p * d * 2)?;
            // NVFP4 / ternary: sorted 2-term activations, `[P, 144 | 72]` u128 codes,
            // `[P, 36 | 18]` uint2 scales, `[P]` global scales.
            let (xc, xs, xg) = (
                zeros(p * 144 * 16)?,
                zeros(p * 36 * 8)?,
                f32s(ctx, &vec![1.0; p])?,
            );
            let (ac, asc, ag) = (
                zeros(p * 72 * 16)?,
                zeros(p * 18 * 8)?,
                f32s(ctx, &vec![1.0; p])?,
            );
            for (begin, end) in [(0usize, e), (120, e)] {
                let local = end - begin - short;
                for (fam, sfx, ternary) in [
                    ("nvfp4", "", false),
                    ("nvfp4", "_packed_scales", false),
                    ("ternary", "_packed_scales", true),
                ] {
                    let packed = !sfx.is_empty();
                    let code_bytes = if ternary { 8 } else { 16 };
                    let w13 = zeros(local * 2 * ff * 72 * code_bytes)?;
                    let w2 = zeros(local * d * 36 * code_bytes)?;
                    let s13 = if packed {
                        noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 144, 6))?
                    } else {
                        noise(ctx, &mut rng, e * 2 * ff * 36 * 4)?
                    };
                    let s2 = if packed {
                        noise(ctx, &mut rng, packed_scale_bytes(e * d * 72, 6))?
                    } else {
                        noise(ctx, &mut rng, e * d * 18 * 4)?
                    };
                    for (t, gx, block, tile, smem, attr) in [
                        ("", 9u32, 512u32, 128usize, 62_480u32, 62_976i32),
                        ("_t160", 12, 384, 160, 57_616, 58_112),
                    ] {
                        let grid = (gx, (p.div_ceil(tile) + e) as u32, 1);
                        let (mut eb, mut ee) = (begin as i32, end as i32);
                        let name = format!("ink2_moe_{fam}_tc_up_situ{t}{sfx}");
                        let (mut pw, mut ps, mut pa) = (w13.ptr, s13.ptr, a.ptr);
                        let (mut px, mut pxs, mut pxg) = (xc.ptr, xs.ptr, xg.ptr);
                        let (mut pc, mut pt, mut pp, mut po) =
                            (cnt.ptr, tok.ptr, pair.ptr, up_out.ptr);
                        run_smem(
                            ctx,
                            m,
                            &name,
                            grid,
                            block,
                            smem,
                            attr,
                            &mut args![pw, ps, pa, px, pxs, pxg, pc, pt, pp, eb, ee, po],
                        )
                        .map_err(|e| format!("{name} [{begin}, {end}): {e}"))?;
                        let name = format!("ink2_moe_{fam}_tc_down{t}{sfx}");
                        let (mut pw, mut ps) = (w2.ptr, s2.ptr);
                        let (mut px, mut pxs, mut pxg) = (ac.ptr, asc.ptr, ag.ptr);
                        let mut po = dn_out.ptr;
                        run_smem(
                            ctx,
                            m,
                            &name,
                            grid,
                            block,
                            smem,
                            attr,
                            &mut args![pw, ps, pa, px, pxs, pxg, pc, pp, eb, ee, po],
                        )
                        .map_err(|e| format!("{name} [{begin}, {end}): {e}"))?;
                    }
                }
            }
            // MXFP8: all 128 experts, gate/up input `[B, 144]` u128 + `[B, 18]` u32 scales,
            // down input `[P, 72]` u128 + `[P, 9]` u32 scales.
            let local = e - short;
            let (x8, x8s) = (zeros(tokens * 144 * 16)?, zeros(tokens * 18 * 4)?);
            let (a8, a8s) = (zeros(p * 72 * 16)?, zeros(p * 9 * 4)?);
            for (u4, sfx) in [
                ("", ""),
                ("", "_packed_scales"),
                ("_u4", ""),
                ("_u4", "_packed_scales"),
            ] {
                // Indexed planes: a 16-byte table, then 8 bytes per 16 logical codes.
                let plane = |rows: usize, u128s: usize| {
                    if u4.is_empty() {
                        zeros(local * rows * u128s * 16)
                    } else {
                        zeros(16 + local * rows * u128s * 8)
                    }
                };
                let (w13, w2) = (plane(2 * ff, 144)?, plane(d, 72)?);
                let packed = !sfx.is_empty();
                let s13 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * 2 * ff * 72, 3))?
                } else {
                    noise(ctx, &mut rng, e * 2 * ff * 18 * 4)?
                };
                let s2 = if packed {
                    noise(ctx, &mut rng, packed_scale_bytes(e * d * 36, 3))?
                } else {
                    noise(ctx, &mut rng, e * d * 9 * 4)?
                };
                for (t, block, tile, smem, attr) in [
                    ("", 512u32, 128usize, 77_840u32, 78_336i32),
                    ("_t160", 256, 160, 87_568, 88_064),
                ] {
                    let grid = (18u32, (p.div_ceil(tile) + e) as u32, 1);
                    let name = format!("ink2_moe_mxfp8_tc_up_situ{t}{u4}{sfx}");
                    let (mut pw, mut ps, mut px, mut pxs) = (w13.ptr, s13.ptr, x8.ptr, x8s.ptr);
                    let (mut pc, mut pt, mut pp, mut po) = (cnt.ptr, tok.ptr, pair.ptr, up_out.ptr);
                    run_smem(
                        ctx,
                        m,
                        &name,
                        grid,
                        block,
                        smem,
                        attr,
                        &mut args![pw, ps, px, pxs, pc, pt, pp, po],
                    )
                    .map_err(|e| format!("{name}: {e}"))?;
                    let name = format!("ink2_moe_mxfp8_tc_down{t}{u4}{sfx}");
                    let (mut pw, mut ps, mut px, mut pxs) = (w2.ptr, s2.ptr, a8.ptr, a8s.ptr);
                    let mut po = dn_out.ptr;
                    run_smem(
                        ctx,
                        m,
                        &name,
                        grid,
                        block,
                        smem,
                        attr,
                        &mut args![pw, ps, px, pxs, pc, pp, po],
                    )
                    .map_err(|e| format!("{name}: {e}"))?;
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_tc_moe_prefill_kernels() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            tc_moe_cases(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
        fn exact_size_tc_moe_red_control_overread() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            // Weight planes one expert short of the window: expert 127 reads past the end.
            let _ = tc_moe_cases(&ctx, 1);
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_flash_attention_kernels() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            flash_cases(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
        fn exact_size_flash_red_control_overread() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            // Full-attention caches one row short of `base + B`.
            let _ = flash_cases(&ctx, 1);
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_moe_decode_kernels() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            moe_cases(&ctx, 9, [8, 0, 3, 8, 1, 7, 2, 5])
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
        fn exact_size_moe_red_control_overread() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            // Expert planes for 8 experts, routed to a ninth.
            let _ = moe_cases(&ctx, 8, [8, 0, 3, 8, 1, 7, 2, 5]);
            Ok(())
        }

        fn attn_q8_16_2t_cases(
            ctx: &Arc<CudaContextHandle>,
            overread_rows: usize,
        ) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(0xA77E_1627);
            let make_f32 = |rng: &mut Lcg, n: usize| -> Vec<f32> {
                (0..n).map(|_| rng.unit() * 2.0 - 1.0).collect()
            };
            let upload_f32 = |vals: &[f32]| -> Result<DeviceBuf, String> {
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                DeviceBuf::from_host_bytes(ctx, &bytes)
            };
            let make_bf16_w =
                |rng: &mut Lcg, rows: usize, cols: usize| -> (Vec<i8>, Vec<u16>, Vec<f32>) {
                    let mut bf16_bytes = vec![0u8; rows * cols * 2];
                    for chunk in bf16_bytes.as_chunks_mut::<2>().0 {
                        let b = f32_to_bf16_rn((rng.unit() * 2.0 - 1.0) * 0.25);
                        *chunk = b.to_le_bytes();
                    }
                    let mut c = vec![0u8; rows * cols];
                    let mut s = vec![0u8; rows * (cols / 16) * 2];
                    pack_q8_16_bf16_rows(&bf16_bytes, cols, &mut c, &mut s);
                    let codes: Vec<i8> = c.iter().map(|&u| u as i8).collect();
                    let sc_u16: Vec<u16> = s
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| u16::from_le_bytes(b))
                        .collect();
                    let sc_f32: Vec<f32> = sc_u16.iter().map(|&b| bf16_to_f32(b)).collect();
                    (codes, sc_u16, sc_f32)
                };
            let upload_w =
                |codes: &[i8], sc_u16: &[u16]| -> Result<(DeviceBuf, DeviceBuf), String> {
                    let cb: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
                    let sb: Vec<u8> = sc_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
                    Ok((
                        DeviceBuf::from_host_bytes(ctx, &cb)?,
                        DeviceBuf::from_host_bytes(ctx, &sb)?,
                    ))
                };
            let read_i8 = |buf: &DeviceBuf, len: usize| -> Result<Vec<i8>, String> {
                let mut raw = vec![0u8; len];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(raw.as_mut_ptr().cast(), buf.ptr, len),
                        "dtoh_i8",
                    )?;
                }
                Ok(raw.into_iter().map(|u| u as i8).collect())
            };
            let read_f32 = |buf: &DeviceBuf, len: usize| -> Result<Vec<f32>, String> {
                let mut out = vec![0.0f32; len];
                buf.copy_to_host_f32(&mut out)?;
                Ok(out)
            };
            let cpu_dot_2t = |w_c: &[i8],
                              w_s: &[f32],
                              x_c: &[i8],
                              x_s: &[f32],
                              cols: usize,
                              r: usize,
                              t: usize|
             -> f32 {
                let cols16 = cols / 16;
                let x_hi_c = &x_c[t * 2 * cols..t * 2 * cols + cols];
                let x_lo_c = &x_c[t * 2 * cols + cols..(t + 1) * 2 * cols];
                let x_hi_s = &x_s[t * 2 * cols16..t * 2 * cols16 + cols16];
                let x_lo_s = &x_s[t * 2 * cols16 + cols16..(t + 1) * 2 * cols16];
                let mut acc = 0.0f64;
                for g in 0..cols16 {
                    let mut d_hi = 0i64;
                    let mut d_lo = 0i64;
                    for j in 0..16 {
                        let wv = w_c[r * cols + g * 16 + j] as i64;
                        d_hi += wv * x_hi_c[g * 16 + j] as i64;
                        d_lo += wv * x_lo_c[g * 16 + j] as i64;
                    }
                    acc += w_s[r * cols16 + g] as f64
                        * (d_hi as f64 * x_hi_s[g] as f64 + d_lo as f64 * x_lo_s[g] as f64);
                }
                acc as f32
            };

            // 1. `ink2_quant_q8_16_2t_b` (`cols = 2304` and `3072`, `B = 5`)
            let f_quant = func(ctx, m, "ink2_quant_q8_16_2t_b")?;
            let b = 5usize;
            let x2304 = make_f32(&mut rng, b * 2304);
            let d_x2304 = upload_f32(&x2304)?;
            let d_xc2304 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 2304)?;
            let d_xs2304 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 144 * 4)?;
            {
                let (mut px, mut pq, mut ps, mut c) =
                    (d_x2304.ptr, d_xc2304.ptr, d_xs2304.ptr, 2304i32);
                run(ctx, f_quant, (36, b as u32), 32, &mut args![px, pq, ps, c])?;
            }
            let xc2304 = read_i8(&d_xc2304, b * 2 * 2304)?;
            let xs2304 = read_f32(&d_xs2304, b * 2 * 144)?;
            for t in 0..b {
                for c in 0..2304 {
                    let g = c / 16;
                    let rec = xc2304[t * 2 * 2304 + c] as f32 * xs2304[t * 2 * 144 + g]
                        + xc2304[t * 2 * 2304 + 2304 + c] as f32 * xs2304[t * 2 * 144 + 144 + g];
                    let err = (rec - x2304[t * 2304 + c]).abs();
                    if err > 2e-4 {
                        return Err(format!("quant_q8_16_2t_b recon err {err} at ({t}, {c})"));
                    }
                }
            }

            let x3072 = make_f32(&mut rng, b * 3072);
            let d_x3072 = upload_f32(&x3072)?;
            let d_xc3072 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 3072)?;
            let d_xs3072 = DeviceBuf::alloc_zeroed(ctx, b * 2 * 192 * 4)?;
            {
                let (mut px, mut pq, mut ps, mut c) =
                    (d_x3072.ptr, d_xc3072.ptr, d_xs3072.ptr, 3072i32);
                run(ctx, f_quant, (48, b as u32), 32, &mut args![px, pq, ps, c])?;
            }
            let xc3072 = read_i8(&d_xc3072, b * 2 * 3072)?;
            let xs3072 = read_f32(&d_xs3072, b * 2 * 192)?;

            // 2. `ink2_q8_16_2t_gemm_c2304_r8_b8` (ragged `rows = 19`, `B = 5` & `0-ULP` vs `B = 1`)
            let f_c2304 = func(ctx, m, "ink2_q8_16_2t_gemm_c2304_r8_b8")?;
            let rows = 19usize;
            let (wc, ws_u16, ws_f32) = make_bf16_w(&mut rng, rows, 2304);
            let (d_wc, d_ws) = upload_w(&wc, &ws_u16)?;
            let rows_claimed = rows + overread_rows;
            let d_y = DeviceBuf::alloc_zeroed(ctx, b * rows_claimed * 4)?;
            {
                let (mut pw, mut pws, mut px, mut pxs, mut py) =
                    (d_wc.ptr, d_ws.ptr, d_xc2304.ptr, d_xs2304.ptr, d_y.ptr);
                let (mut r, mut bb, mut ys) = (rows_claimed as i32, b as i32, rows_claimed as i32);
                let gx = (rows_claimed as u32).div_ceil(8);
                run(
                    ctx,
                    f_c2304,
                    (gx, 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r, bb, ys],
                )?;
            }
            if overread_rows > 0 {
                return Ok(());
            }
            let got_y = read_f32(&d_y, b * rows)?;
            let mut want_y = vec![0.0f32; b * rows];
            for t in 0..b {
                for r in 0..rows {
                    want_y[t * rows + r] = cpu_dot_2t(&wc, &ws_f32, &xc2304, &xs2304, 2304, r, t);
                }
            }
            check("ink2_q8_16_2t_gemm_c2304_r8_b8", &got_y, &want_y)?;

            // Verify `0-ULP` bit-identity between `_r1` (`B = 1`), `_r8_b8` (`B = 1`), and `_r8_b8` (`B = 5`)!
            let f_c2304_r1 = func(ctx, m, "ink2_q8_16_2t_gemv_c2304_r1")?;
            let d_y1 = DeviceBuf::alloc_zeroed(ctx, rows * 4)?;
            let d_y1_r1 = DeviceBuf::alloc_zeroed(ctx, rows * 4)?;
            for t in [0usize, 3, 4] {
                let mut pw = d_wc.ptr;
                let mut pws = d_ws.ptr;
                let mut px = d_xc2304.ptr + (t * 2 * 2304) as u64;
                let mut pxs = d_xs2304.ptr + (t * 2 * 144 * 4) as u64;
                let mut py = d_y1.ptr;
                let (mut r, mut bb, mut ys) = (rows as i32, 1i32, rows as i32);
                run(
                    ctx,
                    f_c2304,
                    ((rows as u32).div_ceil(8), 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r, bb, ys],
                )?;
                let mut py_r1 = d_y1_r1.ptr;
                run(
                    ctx,
                    f_c2304_r1,
                    ((rows as u32).div_ceil(8), 1),
                    256,
                    &mut args![pw, pws, px, pxs, py_r1, r],
                )?;
                let y1 = read_f32(&d_y1, rows)?;
                let y1_r1 = read_f32(&d_y1_r1, rows)?;
                for r_idx in 0..rows {
                    if y1[r_idx].to_bits() != got_y[t * rows + r_idx].to_bits()
                        || y1_r1[r_idx].to_bits() != got_y[t * rows + r_idx].to_bits()
                    {
                        return Err(format!(
                            "c2304 0-ULP mismatch at t={t}, r={r_idx}: r1 {} / B=1 {} vs B=5 {}",
                            y1_r1[r_idx],
                            y1[r_idx],
                            got_y[t * rows + r_idx]
                        ));
                    }
                }
            }

            // 3. `ink2_q8_16_2t_gemm_c3072_r8_b8` (ragged `rows = 19`, `B = 5` & `0-ULP` vs `B = 1`)
            let f_c3072 = func(ctx, m, "ink2_q8_16_2t_gemm_c3072_r8_b8")?;
            let (wc3, ws3_u16, ws3_f32) = make_bf16_w(&mut rng, rows, 3072);
            let (d_wc3, d_ws3) = upload_w(&wc3, &ws3_u16)?;
            let d_y3 = DeviceBuf::alloc_zeroed(ctx, b * rows * 4)?;
            {
                let (mut pw, mut pws, mut px, mut pxs, mut py) =
                    (d_wc3.ptr, d_ws3.ptr, d_xc3072.ptr, d_xs3072.ptr, d_y3.ptr);
                let (mut r, mut bb, mut ys) = (rows as i32, b as i32, rows as i32);
                run(
                    ctx,
                    f_c3072,
                    ((rows as u32).div_ceil(8), 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r, bb, ys],
                )?;
            }
            let got_y3 = read_f32(&d_y3, b * rows)?;
            let mut want_y3 = vec![0.0f32; b * rows];
            for t in 0..b {
                for r in 0..rows {
                    want_y3[t * rows + r] =
                        cpu_dot_2t(&wc3, &ws3_f32, &xc3072, &xs3072, 3072, r, t);
                }
            }
            check("ink2_q8_16_2t_gemm_c3072_r8_b8", &got_y3, &want_y3)?;
            let f_c3072_r1 = func(ctx, m, "ink2_q8_16_2t_gemv_c3072_r1")?;
            {
                let (mut pw, mut pws, mut px, mut pxs, mut py, mut r) = (
                    d_wc3.ptr,
                    d_ws3.ptr,
                    d_xc3072.ptr,
                    d_xs3072.ptr,
                    d_y1_r1.ptr,
                    rows as i32,
                );
                run(
                    ctx,
                    f_c3072_r1,
                    ((rows as u32).div_ceil(8), 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r],
                )?;
                let y3_r1 = read_f32(&d_y1_r1, rows)?;
                for r_idx in 0..rows {
                    if y3_r1[r_idx].to_bits() != got_y3[r_idx].to_bits() {
                        return Err(format!("c3072 r1 vs r8_b8 0-ULP mismatch at {r_idx}"));
                    }
                }
            }

            // 4. `ink2_rmsnorm_quant_q8_16_2t_b` (`count = 3`, `B = 5`) + `ink2_q8_16_2t_qkv3_r8_b8`
            let f_rms = func(ctx, m, "ink2_rmsnorm_quant_q8_16_2t_b")?;
            let inp3 = make_f32(&mut rng, 3 * b * 2304);
            let d_inp3 = upload_f32(&inp3)?;
            let gamma_bytes: Vec<u8> = (0..3 * 2304)
                .flat_map(|_| f32_to_bf16_rn(0.8 + 0.4 * rng.unit()).to_le_bytes())
                .collect();
            let d_gamma3 = DeviceBuf::from_host_bytes(ctx, &gamma_bytes)?;
            let d_q3 = DeviceBuf::alloc_zeroed(ctx, 3 * b * 2 * 2304)?;
            let d_s3 = DeviceBuf::alloc_zeroed(ctx, 3 * b * 2 * 144 * 4)?;
            {
                let (mut pin, mut pg, mut pq, mut ps, mut bb) =
                    (d_inp3.ptr, d_gamma3.ptr, d_q3.ptr, d_s3.ptr, b as i32);
                run(
                    ctx,
                    f_rms,
                    (b as u32, 3),
                    256,
                    &mut args![pin, pg, pq, ps, bb],
                )?;
            }
            let q3_c = read_i8(&d_q3, 3 * b * 2 * 2304)?;
            let q3_s = read_f32(&d_s3, 3 * b * 2 * 144)?;

            let f_qkv3 = func(ctx, m, "ink2_q8_16_2t_qkv3_r8_b8")?;
            let (rq, rkv) = (19usize, 11usize);
            let (wqc, wqs_u16, wqs_f32) = make_bf16_w(&mut rng, rq, 2304);
            let (wkc, wks_u16, wks_f32) = make_bf16_w(&mut rng, rkv, 2304);
            let (wvc, wvs_u16, wvs_f32) = make_bf16_w(&mut rng, rkv, 2304);
            let (d_wqc, d_wqs) = upload_w(&wqc, &wqs_u16)?;
            let (d_wkc, d_wks) = upload_w(&wkc, &wks_u16)?;
            let (d_wvc, d_wvs) = upload_w(&wvc, &wvs_u16)?;
            let d_yq = DeviceBuf::alloc_zeroed(ctx, b * rq * 4)?;
            let d_yk = DeviceBuf::alloc_zeroed(ctx, b * rkv * 4)?;
            let d_yv = DeviceBuf::alloc_zeroed(ctx, b * rkv * 4)?;
            {
                let (mut pwq, mut pwqs) = (d_wqc.ptr, d_wqs.ptr);
                let (mut pwk, mut pwks) = (d_wkc.ptr, d_wks.ptr);
                let (mut pwv, mut pwvs) = (d_wvc.ptr, d_wvs.ptr);
                let (mut px, mut pxs) = (d_q3.ptr, d_s3.ptr);
                let (mut pyq, mut pyk, mut pyv) = (d_yq.ptr, d_yk.ptr, d_yv.ptr);
                let (mut rqi, mut rkvi, mut yqs, mut bb) =
                    (rq as i32, rkv as i32, rq as i32, b as i32);
                let gx = (rq as u32).div_ceil(8) + 2 * (rkv as u32).div_ceil(8);
                run(
                    ctx,
                    f_qkv3,
                    (gx, 1),
                    256,
                    &mut args![
                        pwq, pwqs, pwk, pwks, pwv, pwvs, px, pxs, pyq, pyk, pyv, rqi, rkvi, yqs, bb
                    ],
                )?;
            }
            let got_yq = read_f32(&d_yq, b * rq)?;
            let got_yk = read_f32(&d_yk, b * rkv)?;
            let got_yv = read_f32(&d_yv, b * rkv)?;
            let mut want_yq = vec![0.0f32; b * rq];
            let mut want_yk = vec![0.0f32; b * rkv];
            let mut want_yv = vec![0.0f32; b * rkv];
            for t in 0..b {
                for r in 0..rq {
                    want_yq[t * rq + r] = cpu_dot_2t(&wqc, &wqs_f32, &q3_c, &q3_s, 2304, r, t);
                }
                for r in 0..rkv {
                    want_yk[t * rkv + r] = cpu_dot_2t(
                        &wkc,
                        &wks_f32,
                        &q3_c[b * 2 * 2304..],
                        &q3_s[b * 2 * 144..],
                        2304,
                        r,
                        t,
                    );
                    want_yv[t * rkv + r] = cpu_dot_2t(
                        &wvc,
                        &wvs_f32,
                        &q3_c[2 * b * 2 * 2304..],
                        &q3_s[2 * b * 2 * 144..],
                        2304,
                        r,
                        t,
                    );
                }
            }
            check("ink2_q8_16_2t_qkv3_r8_b8(q)", &got_yq, &want_yq)?;
            check("ink2_q8_16_2t_qkv3_r8_b8(k)", &got_yk, &want_yk)?;
            check("ink2_q8_16_2t_qkv3_r8_b8(v)", &got_yv, &want_yv)?;
            let f_qkv3_r1 = func(ctx, m, "ink2_q8_16_2t_qkv3_gemv_r1")?;
            let d_yq1 = DeviceBuf::alloc_zeroed(ctx, rq * 4)?;
            let d_yk1 = DeviceBuf::alloc_zeroed(ctx, rkv * 4)?;
            let d_yv1 = DeviceBuf::alloc_zeroed(ctx, rkv * 4)?;
            let d_q3_b1 = DeviceBuf::alloc_zeroed(ctx, 3 * 2 * 2304)?;
            let d_s3_b1 = DeviceBuf::alloc_zeroed(ctx, 3 * 2 * 144 * 4)?;
            {
                // Extract `t = 0` from `[3, B, ...]` into `[3, 1, ...]`
                for p in 0..3usize {
                    let c_src = &q3_c[p * b * 2 * 2304..p * b * 2 * 2304 + 2 * 2304];
                    let cb: Vec<u8> = c_src.iter().map(|&c| c as u8).collect();
                    d_q3_b1.copy_from_host_at(p * 2 * 2304, &cb)?;
                    let s_src = &q3_s[p * b * 2 * 144..p * b * 2 * 144 + 2 * 144];
                    let sb: Vec<u8> = s_src.iter().flat_map(|f| f.to_le_bytes()).collect();
                    d_s3_b1.copy_from_host_at(p * 2 * 144 * 4, &sb)?;
                }
                let (mut pwq, mut pwqs) = (d_wqc.ptr, d_wqs.ptr);
                let (mut pwk, mut pwks) = (d_wkc.ptr, d_wks.ptr);
                let (mut pwv, mut pwvs) = (d_wvc.ptr, d_wvs.ptr);
                let (mut px, mut pxs) = (d_q3_b1.ptr, d_s3_b1.ptr);
                let (mut pyq, mut pyk, mut pyv) = (d_yq1.ptr, d_yk1.ptr, d_yv1.ptr);
                let (mut rqi, mut rkvi) = (rq as i32, rkv as i32);
                let gx = (rq as u32).div_ceil(8) + 2 * (rkv as u32).div_ceil(8);
                run(
                    ctx,
                    f_qkv3_r1,
                    (gx, 1),
                    256,
                    &mut args![pwq, pwqs, pwk, pwks, pwv, pwvs, px, pxs, pyq, pyk, pyv, rqi, rkvi],
                )?;
                let yq1 = read_f32(&d_yq1, rq)?;
                let yk1 = read_f32(&d_yk1, rkv)?;
                let yv1 = read_f32(&d_yv1, rkv)?;
                for i in 0..rq {
                    if yq1[i].to_bits() != got_yq[i].to_bits() {
                        return Err(format!("qkv3_r1 q 0-ULP mismatch at {i}"));
                    }
                }
                for i in 0..rkv {
                    if yk1[i].to_bits() != got_yk[i].to_bits()
                        || yv1[i].to_bits() != got_yv[i].to_bits()
                    {
                        return Err(format!("qkv3_r1 kv 0-ULP mismatch at {i}"));
                    }
                }
            }

            // 5. `ink2_depth_mix_rmsnorm_quant_q8_16_2t_b` (`n_q = 3`, `B_out = 5`)
            let f_dm = func(ctx, m, "ink2_depth_mix_rmsnorm_quant_q8_16_2t_b")?;
            let d_blocks = upload_f32(&make_f32(&mut rng, 2 * b * 2304))?;
            let d_cur = upload_f32(&make_f32(&mut rng, b * 2304))?;
            let d_queries = upload_f32(&make_f32(&mut rng, 3 * 2304))?;
            {
                let (mut pb, mut nb, mut sb, mut bo, mut bout) =
                    (d_blocks.ptr, 2i32, b as i32, 0i32, b as i32);
                let (mut pc, mut ac, mut pq, mut pg, mut poq, mut pos) = (
                    d_cur.ptr,
                    1i32,
                    d_queries.ptr,
                    d_gamma3.ptr,
                    d_q3.ptr,
                    d_s3.ptr,
                );
                run(
                    ctx,
                    f_dm,
                    (3, b as u32),
                    256,
                    &mut args![pb, nb, sb, bo, bout, pc, ac, pq, pg, poq, pos],
                )?;
            }

            // 6. `ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8` (`2304` rows, `B = 5` & `0-ULP` vs unfused)
            let f_wo_sc = func(ctx, m, "ink2_wo_conv4_save_q8_16_2t_c3072_r8_b8")?;
            let (woc, wos_u16, _) = make_bf16_w(&mut rng, 2304, 3072);
            let (d_woc, d_wos) = upload_w(&woc, &wos_u16)?;
            let d_wo_unfused = DeviceBuf::alloc_zeroed(ctx, b * 2304 * 4)?;
            {
                let (mut pw, mut pws, mut px, mut pxs, mut py) = (
                    d_woc.ptr,
                    d_wos.ptr,
                    d_xc3072.ptr,
                    d_xs3072.ptr,
                    d_wo_unfused.ptr,
                );
                let (mut r, mut bb, mut ys) = (2304i32, b as i32, 2304i32);
                run(
                    ctx,
                    f_c3072,
                    (288, 1),
                    256,
                    &mut args![pw, pws, px, pxs, py, r, bb, ys],
                )?;
            }
            let wo_unfused = read_f32(&d_wo_unfused, b * 2304)?;
            let w_conv4 = make_f32(&mut rng, 2304 * 4);
            let hist_init = make_f32(&mut rng, 2304 * 3);
            let cur_init = make_f32(&mut rng, b * 2304);
            let d_w_conv4 = upload_f32(&w_conv4)?;
            let d_hist = upload_f32(&hist_init)?;
            let d_cur_io = upload_f32(&cur_init)?;
            let d_save = DeviceBuf::alloc_zeroed(ctx, b * 2304 * 4)?;
            let d_seq = DeviceBuf::alloc_zeroed(ctx, (3 + b) * 2304 * 4)?;
            {
                let (mut pw, mut pws, mut px, mut pxs) =
                    (d_woc.ptr, d_wos.ptr, d_xc3072.ptr, d_xs3072.ptr);
                let (mut pwc, mut phist, mut pcur, mut psave, mut pseq) = (
                    d_w_conv4.ptr,
                    d_hist.ptr,
                    d_cur_io.ptr,
                    d_save.ptr,
                    d_seq.ptr,
                );
                let (mut bb, mut dr) = (b as i32, 1i32);
                run(
                    ctx,
                    f_wo_sc,
                    (288, 1),
                    256,
                    &mut args![pw, pws, px, pxs, pwc, phist, pcur, psave, pseq, bb, dr],
                )?;
            }
            let save_got = read_f32(&d_save, b * 2304)?;
            let seq_got = read_f32(&d_seq, (3 + b) * 2304)?;
            let cur_after_b5 = read_f32(&d_cur_io, 2304)?;
            for i in 0..b * 2304 {
                if save_got[i].to_bits() != cur_init[i].to_bits() {
                    return Err(format!("wo_conv4_save save_prev mismatch at {i}"));
                }
                if seq_got[3 * 2304 + i].to_bits() != wo_unfused[i].to_bits() {
                    return Err(format!("wo_conv4_save 0-ULP x mismatch at {i}"));
                }
            }
            let f_wo_sc_r1 = func(ctx, m, "ink2_wo_conv4_save_q8_16_2t_c3072_r1")?;
            let d_hist_r1 = upload_f32(&hist_init)?;
            let d_cur_r1 = upload_f32(&cur_init[..2304])?;
            let d_save_r1 = DeviceBuf::alloc_zeroed(ctx, 2304 * 4)?;
            let d_xc3072_b1 = DeviceBuf::from_host_bytes(
                ctx,
                &xc3072[..2 * 3072]
                    .iter()
                    .map(|&c| c as u8)
                    .collect::<Vec<_>>(),
            )?;
            let d_xs3072_b1 = upload_f32(&xs3072[..2 * 192])?;
            {
                let (mut pw, mut pws, mut px, mut pxs) =
                    (d_woc.ptr, d_wos.ptr, d_xc3072_b1.ptr, d_xs3072_b1.ptr);
                let (mut pwc, mut phist, mut pcur, mut psave, mut dr) = (
                    d_w_conv4.ptr,
                    d_hist_r1.ptr,
                    d_cur_r1.ptr,
                    d_save_r1.ptr,
                    1i32,
                );
                run(
                    ctx,
                    f_wo_sc_r1,
                    (288, 1),
                    256,
                    &mut args![pw, pws, px, pxs, pwc, phist, pcur, psave, dr],
                )?;
                let cur_r1 = read_f32(&d_cur_r1, 2304)?;
                for i in 0..2304 {
                    if cur_r1[i].to_bits() != cur_after_b5[i].to_bits() {
                        return Err(format!("wo_conv4_save_r1 vs r8_b8 0-ULP mismatch at {i}"));
                    }
                }
            }

            // 7. `ink2_gqa_attn_g1_q8_16_2t_decode` & `ink2_gqa_attn_split_fused_q8_16_2t_dec`
            let f_g1 = func(ctx, m, "ink2_gqa_attn_g1_q8_16_2t_decode")?;
            let f_sf = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_dec")?;
            let ba = 3usize;
            let kv_cap = 160usize;
            let qrgs_stride = 6552usize;
            let d_qrgs = upload_f32(&make_f32(&mut rng, ba * qrgs_stride))?;
            let rel_bytes: Vec<u8> = (0..16 * 1024)
                .flat_map(|_| f32_to_bf16_rn((rng.unit() - 0.5) * 0.1).to_le_bytes())
                .collect();
            let d_rel = DeviceBuf::from_host_bytes(ctx, &rel_bytes)?;
            let kv_bytes: Vec<u8> = (0..kv_cap * 1024 * 2).map(|_| rng.next() as u8).collect();
            // Clamp random FP16 exponents away from Inf/NaN (`0x3800..0x3bff`)
            let safe_f16: Vec<u8> = kv_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|&b| {
                    let u = (u16::from_le_bytes(b) & 0x03FF) | 0x3800;
                    u.to_le_bytes()
                })
                .collect();
            let d_kc = DeviceBuf::from_host_bytes(ctx, &safe_f16)?;
            let d_vc = DeviceBuf::from_host_bytes(ctx, &safe_f16)?;
            let d_pos = DeviceBuf::from_host_bytes(ctx, &130i32.to_le_bytes())?;
            let d_aq = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 3072)?;
            let d_as = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 192 * 4)?;
            {
                let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
                    d_qrgs.ptr,
                    qrgs_stride as i32,
                    d_rel.ptr,
                    d_kc.ptr,
                    d_vc.ptr,
                );
                let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
                let (mut ppos, mut cap, mut ig, mut pq8, mut psc) =
                    (d_pos.ptr, kv_cap as i32, 1i32, d_aq.ptr, d_as.ptr);
                run(
                    ctx,
                    f_g1,
                    (8, ba as u32),
                    256,
                    &mut args![pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pq8, psc],
                )?;
            }
            let g1_c = read_i8(&d_aq, ba * 2 * 3072)?;
            let g1_s = read_f32(&d_as, ba * 2 * 192)?;

            let g_split = 4u32;
            let d_part_ml = DeviceBuf::alloc_zeroed(ctx, ba * 24 * (g_split as usize) * 2 * 4)?;
            let d_part_o = DeviceBuf::alloc_zeroed(ctx, ba * 24 * (g_split as usize) * 128 * 4)?;
            let d_done = DeviceBuf::alloc_zeroed(ctx, ba * 8 * 4)?;
            let d_aq2 = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 3072)?;
            let d_as2 = DeviceBuf::alloc_zeroed(ctx, ba * 2 * 192 * 4)?;
            {
                let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
                    d_qrgs.ptr,
                    qrgs_stride as i32,
                    d_rel.ptr,
                    d_kc.ptr,
                    d_vc.ptr,
                );
                let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
                let (mut ppos, mut cap, mut ig) = (d_pos.ptr, kv_cap as i32, 1i32);
                let (mut pml, mut po, mut pdone, mut pq8, mut psc) = (
                    d_part_ml.ptr,
                    d_part_o.ptr,
                    d_done.ptr,
                    d_aq2.ptr,
                    d_as2.ptr,
                );
                run(
                    ctx,
                    f_sf,
                    (8 * ba as u32, g_split),
                    256,
                    &mut args![
                        pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pml, po, pdone, pq8,
                        psc
                    ],
                )?;
            }
            let sf_c = read_i8(&d_aq2, ba * 2 * 3072)?;
            let sf_s = read_f32(&d_as2, ba * 2 * 192)?;
            for i in 0..ba * 3072 {
                let t = i / 3072;
                let c = i % 3072;
                let g = c / 16;
                let v1 = g1_c[t * 2 * 3072 + c] as f32 * g1_s[t * 2 * 192 + g]
                    + g1_c[t * 2 * 3072 + 3072 + c] as f32 * g1_s[t * 2 * 192 + 192 + g];
                let v2 = sf_c[t * 2 * 3072 + c] as f32 * sf_s[t * 2 * 192 + g]
                    + sf_c[t * 2 * 3072 + 3072 + c] as f32 * sf_s[t * 2 * 192 + 192 + g];
                if !v1.is_finite() || !v2.is_finite() || (v1 - v2).abs() > 1e-3 {
                    return Err(format!(
                        "g1 vs split_fused q8_16_2t mismatch at {i}: {v1} vs {v2}"
                    ));
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_attn_q8_16_2t_kernels_match_cpu() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            attn_q8_16_2t_cases(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
        fn exact_size_attn_q8_16_2t_red_control_overread() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let _ = attn_q8_16_2t_cases(&ctx, 16);
            Ok(())
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds read"]
        fn exact_size_red_control_overread() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let m = module(&ctx)?;
            let f = func(&ctx, m, "ink2_q8_dp4a_gemv")?;
            // Claims 33 rows over 17-row buffers: the result is garbage on purpose, only the
            // sanitizer report matters.
            let _ = gemm_case(&ctx, f, "red-control", 17, 2304, 1, None, (3, 1), 256, 33);
            Ok(())
        }

        fn prefill_arena_sanitizer_case(
            ctx: &Arc<CudaContextHandle>,
            red_shrink_bytes: usize,
        ) -> Result<(), String> {
            let m = module(ctx)?;
            let f_copy = func(ctx, m, "ink2_copy_d")?;
            let f_grp = func(ctx, m, "ink2_build_expert_groups_par_b")?;
            let cap = 64usize;
            // Use `has_flash_tc = false` (`splits = 0`) so Half 2 (`b_exp_pairs` at arena tail)
            // sits flush against the exact arena end, AND also test `has_flash_tc = true` (`splits = 16`)
            // where Half 1 (`d_attn_part_o` at arena tail) sits flush against the exact arena end!
            for &(splits, flash_tc) in &[(0usize, false), (16usize, true)] {
                let pb = PrefillBuffers::new_with_red_shrink(
                    ctx,
                    cap,
                    splits,
                    flash_tc,
                    true,
                    red_shrink_bytes,
                )?;
                let src_f32 = DeviceBuf::from_host_bytes(
                    ctx,
                    &(0..(cap * D))
                        .flat_map(|i| ((i as f32) * 0.001 + 1.0).to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
                // 1. Touch `taps[0..4]`, `d_b_prelude_block0` (`== taps[2]`), `d_b_prelude_x` (`== taps[3]`),
                //    `layer_workspace.attn_x_in`, `d_b_msgs_wide`, and `d_b_activations` via `ink2_copy_d`
                for &(dst, n_floats) in &[
                    (pb.d_b_prelude_block0.ptr, cap * D),
                    (pb.d_b_prelude_x.ptr, cap * D),
                    (pb.layer_workspace.attn_x_in, cap * D),
                    (pb.d_b_msgs_wide.ptr, cap * D),
                    (pb.d_b_activations.ptr, cap * D),
                ] {
                    let (mut ps, mut pd, mut n) = (src_f32.ptr, dst, n_floats as i32);
                    run(
                        ctx,
                        f_copy,
                        ((n_floats as u32).div_ceil(256), 1),
                        256,
                        &mut args![ps, pd, n],
                    )?;
                }
                if flash_tc {
                    // Touch exact last floats of `d_attn_part_o` at Half 1 arena tail:
                    let part_o_floats = pb.d_attn_part_o.byte_len / 4;
                    let tail_n = part_o_floats.min(cap * D);
                    let tail_dst = pb.d_attn_part_o.ptr + ((part_o_floats - tail_n) * 4) as u64;
                    let (mut ps, mut pd, mut n) = (src_f32.ptr, tail_dst, tail_n as i32);
                    run(
                        ctx,
                        f_copy,
                        ((tail_n as u32).div_ceil(256), 1),
                        256,
                        &mut args![ps, pd, n],
                    )?;
                } else {
                    // Touch exact `d_b_exp_toks` + `d_b_exp_pairs` up to Half 2 arena tail:
                    let sel_ids: Vec<u8> = (0..(cap * TOP_K))
                        .flat_map(|i| (((i * 17) % N_EXP) as i32).to_le_bytes())
                        .collect();
                    unsafe {
                        check_cu(
                            (ctx.api.cuMemcpyHtoD_v2)(
                                pb.d_b_sel_ids.ptr,
                                sel_ids.as_ptr().cast(),
                                sel_ids.len(),
                            ),
                            "HtoD(sel_ids)",
                        )?;
                    }
                    let d_cnt = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
                    let (mut pids, mut pcnt, mut ptok, mut ppair, mut bi) = (
                        pb.d_b_sel_ids.ptr,
                        d_cnt.ptr,
                        pb.d_b_exp_toks.ptr,
                        pb.d_b_exp_pairs.ptr,
                        cap as i32,
                    );
                    run(
                        ctx,
                        f_grp,
                        (N_EXP as u32, 1),
                        256,
                        &mut args![pids, pcnt, ptok, ppair, bi],
                    )?;
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn exact_size_prefill_arena_bounds() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            prefill_arena_sanitizer_case(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds write"]
        fn exact_size_prefill_arena_red_control_overrun() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let _ = prefill_arena_sanitizer_case(&ctx, 256);
            Ok(())
        }

        fn verify_moe_316_case(
            ctx: &Arc<CudaContextHandle>,
            red_shrink_cur_floats: usize,
        ) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(0x3160_2026);
            let f_grp_active = func(ctx, m, "ink2_build_expert_groups_active_b")?;
            let f_pack_stage = func(ctx, m, "ink2_pack_nvfp4_gate_stages")?;

            // Use `n_exp_alloc = 16` exact-sized expert planes (`sel_ids` strictly in `0..16`) so
            // the test allocates ~90 MiB total and runs in <0.5s under `memcheck` AND `racecheck`!
            let n_exp_alloc = 16usize;
            let w13_raw = noise(ctx, &mut rng, n_exp_alloc * D * FF)?;
            let w13_stage = DeviceBuf::alloc_zeroed(ctx, n_exp_alloc * D * FF)?;
            {
                let (mut ps, mut pd) = (w13_raw.ptr, w13_stage.ptr);
                run(
                    ctx,
                    f_pack_stage,
                    (((2 * FF / 256) * (D / 64)) as u32, n_exp_alloc as u32),
                    512,
                    &mut args![ps, pd],
                )?;
            }
            let w13_tern = noise(ctx, &mut rng, n_exp_alloc * D * FF / 2)?;
            let s13_pk = noise(
                ctx,
                &mut rng,
                packed_scale_bytes(n_exp_alloc * 2 * FF * (D / 16), 6),
            )?;
            let a13 = f32s(
                ctx,
                &(0..N_EXP)
                    .map(|i| 0.5 + (i as f32) * 0.01)
                    .collect::<Vec<_>>(),
            )?;

            let w2_nv = noise(ctx, &mut rng, n_exp_alloc * D * (FF / 2))?;
            let w2_tern = noise(ctx, &mut rng, n_exp_alloc * D * (FF / 4))?;
            let s2_nv_pk = noise(
                ctx,
                &mut rng,
                packed_scale_bytes(n_exp_alloc * D * (FF / 16), 6),
            )?;
            let a2 = f32s(
                ctx,
                &(0..N_EXP)
                    .map(|i| 0.4 + (i as f32) * 0.008)
                    .collect::<Vec<_>>(),
            )?;

            let w2_mx = noise(ctx, &mut rng, n_exp_alloc * D * FF)?;
            let w2_mx_u4 = noise(ctx, &mut rng, 16 + n_exp_alloc * D * (FF / 2))?;
            let s2_mx_pk = noise(
                ctx,
                &mut rng,
                packed_scale_bytes(n_exp_alloc * D * (FF / 32), 3),
            )?;
            let w_conv4 = f32s(
                ctx,
                &(0..D * 4)
                    .map(|_| (rng.unit() - 0.5) * 0.25)
                    .collect::<Vec<_>>(),
            )?;

            for b in if red_shrink_cur_floats > 0 {
                vec![3usize]
            } else {
                vec![1usize, 3, 8]
            } {
                let pairs = b * TOP_K;
                let max_active = pairs.min(N_EXP) as u32;
                let mut sel_ids_h = Vec::with_capacity(pairs);
                let mut sel_wts_h = Vec::with_capacity(pairs);
                for bi in 0..b {
                    for k in 0..TOP_K {
                        // Distinct top-8 experts per token in `0..n_exp_alloc`, with realistic cross-token overlap!
                        sel_ids_h.push(((bi * 3 + k * 2 + (k / 4)) % n_exp_alloc) as i32);
                        sel_wts_h.push(0.05 + 0.03 * ((bi + k) as f32));
                    }
                }
                let d_sel_ids = i32s(ctx, &sel_ids_h)?;
                let d_sel_wts = f32s(ctx, &sel_wts_h)?;
                let d_exp_counts = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
                let d_exp_toks = DeviceBuf::alloc_zeroed(ctx, N_EXP * 64 * 4)?;
                let d_exp_pairs = DeviceBuf::alloc_zeroed(ctx, N_EXP * 64 * 4)?;
                let d_active_exps = DeviceBuf::alloc_zeroed(ctx, N_EXP * 4)?;
                {
                    let (mut pids, mut pcnt, mut ptok, mut ppair, mut pact, mut bi) = (
                        d_sel_ids.ptr,
                        d_exp_counts.ptr,
                        d_exp_toks.ptr,
                        d_exp_pairs.ptr,
                        d_active_exps.ptr,
                        b as i32,
                    );
                    run(
                        ctx,
                        f_grp_active,
                        (1, 1),
                        128,
                        &mut args![pids, pcnt, ptok, ppair, pact, bi],
                    )?;
                }

                let x_q8 = noise(ctx, &mut rng, b * D)?;
                let x_sc16 = f32s(
                    ctx,
                    &(0..b * (D / 16))
                        .map(|_| 0.005 + rng.unit() * 0.02)
                        .collect::<Vec<_>>(),
                )?;

                if red_shrink_cur_floats == 0 {
                    // 1. `0-ULP` parity of `StageMajor` `verify_up_stage_q8` & direct `ternary_verify_up` vs `M = 1` Solo:
                    for (solo_name, ver_name, pw) in [
                        (
                            "ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales",
                            "ink2_moe_nvfp4_dp4a_verify_up_stage_q8_packed_scales",
                            w13_stage.ptr,
                        ),
                        (
                            "ink2_moe_ternary_dp4a_up_half_q8_packed_scales",
                            "ink2_moe_ternary_dp4a_verify_up_half_q8_packed_scales",
                            w13_tern.ptr,
                        ),
                    ] {
                        let f_solo_up = func(ctx, m, solo_name)?;
                        let f_ver_up = func(ctx, m, ver_name)?;
                        let solo_q8 = DeviceBuf::alloc_zeroed(ctx, pairs * FF)?;
                        let solo_sc = DeviceBuf::alloc_zeroed(ctx, pairs * (FF / 16) * 4)?;
                        for bi in 0..b {
                            let mut p_w = pw;
                            let mut p_s = s13_pk.ptr;
                            let mut p_a = a13.ptr;
                            let mut p_xq = x_q8.ptr + (bi * D) as u64;
                            let mut p_xs = x_sc16.ptr + (bi * (D / 16) * 4) as u64;
                            let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                            let mut p_oq = solo_q8.ptr + (bi * TOP_K * FF) as u64;
                            let mut p_os = solo_sc.ptr + (bi * TOP_K * (FF / 16) * 4) as u64;
                            run(
                                ctx,
                                f_solo_up,
                                (72, 8),
                                512,
                                &mut args![p_w, p_s, p_a, p_xq, p_xs, p_id, p_oq, p_os],
                            )?;
                        }
                        let ver_q8 = DeviceBuf::alloc_zeroed(ctx, pairs * FF)?;
                        let ver_sc = DeviceBuf::alloc_zeroed(ctx, pairs * (FF / 16) * 4)?;
                        {
                            let (mut p_w, mut p_s, mut p_a) = (pw, s13_pk.ptr, a13.ptr);
                            let (mut p_xq, mut p_xs) = (x_q8.ptr, x_sc16.ptr);
                            let (mut p_ae, mut p_cnt, mut p_tok, mut p_pair) = (
                                d_active_exps.ptr,
                                d_exp_counts.ptr,
                                d_exp_toks.ptr,
                                d_exp_pairs.ptr,
                            );
                            let (mut p_oq, mut p_os) = (ver_q8.ptr, ver_sc.ptr);
                            run(
                                ctx,
                                f_ver_up,
                                (72, max_active),
                                512,
                                &mut args![
                                    p_w, p_s, p_a, p_xq, p_xs, p_ae, p_cnt, p_tok, p_pair, p_oq,
                                    p_os
                                ],
                            )?;
                        }
                        let mut h_sq8 = vec![0u8; pairs * FF];
                        let mut h_vq8 = vec![0u8; pairs * FF];
                        unsafe {
                            check_cu(
                                (ctx.api.cuMemcpyDtoH_v2)(
                                    h_sq8.as_mut_ptr().cast(),
                                    solo_q8.ptr,
                                    h_sq8.len(),
                                ),
                                "DtoH(solo_q8)",
                            )?;
                            check_cu(
                                (ctx.api.cuMemcpyDtoH_v2)(
                                    h_vq8.as_mut_ptr().cast(),
                                    ver_q8.ptr,
                                    h_vq8.len(),
                                ),
                                "DtoH(ver_q8)",
                            )?;
                        }
                        if h_sq8 != h_vq8 {
                            return Err(format!(
                                "{ver_name} B={b}: Q8_16 codes diverged from Solo!"
                            ));
                        }
                        let mut h_ssc = vec![0f32; pairs * (FF / 16)];
                        let mut h_vsc = vec![0f32; pairs * (FF / 16)];
                        solo_sc.copy_to_host_f32(&mut h_ssc)?;
                        ver_sc.copy_to_host_f32(&mut h_vsc)?;
                        for (idx, (x, y)) in h_ssc.iter().zip(&h_vsc).enumerate() {
                            if x.to_bits() != y.to_bits() {
                                return Err(format!(
                                    "{ver_name} B={b}: Q8_16 scale 0-ULP mismatch at {idx}: {x} vs {y}"
                                ));
                            }
                        }
                    }
                }

                // 2. `0-ULP` parity + exact-size bounds of fused `verify_down_conv` (`NVFP4`, `Ternary`, `MXFP8`, `MXFP8 u4`):
                let act_q8 = noise(ctx, &mut rng, pairs * FF)?;
                let act_sc16 = f32s(
                    ctx,
                    &(0..pairs * (FF / 16))
                        .map(|_| 0.004 + rng.unit() * 0.015)
                        .collect::<Vec<_>>(),
                )?;
                let hist_init: Vec<f32> = (0..D * 3).map(|_| (rng.unit() - 0.5) * 0.3).collect();
                let cur_init: Vec<f32> = (0..b * D).map(|_| (rng.unit() - 0.5) * 0.5).collect();

                if red_shrink_cur_floats > 0 {
                    // Planted Red Control: shrink `cur_inout` by `red_shrink_cur_floats` so `b = B - 1` overruns!
                    let f_ver_dn =
                        func(ctx, m, "ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales")?;
                    let d_hist = f32s(ctx, &hist_init)?;
                    let d_cur_short = f32s(ctx, &cur_init[..b * D - red_shrink_cur_floats])?;
                    let (mut pw, mut ps, mut pa) = (w2_nv.ptr, s2_nv_pk.ptr, a2.ptr);
                    let (mut pq, mut pqs) = (act_q8.ptr, act_sc16.ptr);
                    let (mut pae, mut pcnt, mut ppair, mut pwts) = (
                        d_active_exps.ptr,
                        d_exp_counts.ptr,
                        d_exp_pairs.ptr,
                        d_sel_wts.ptr,
                    );
                    let (mut pwc, mut phist, mut pcur, mut pseq, mut bi) =
                        (w_conv4.ptr, d_hist.ptr, d_cur_short.ptr, 0u64, b as i32);
                    let _ = run(
                        ctx,
                        f_ver_dn,
                        ((D / 2) as u32, 1),
                        256,
                        &mut args![
                            pw, ps, pa, pq, pqs, pae, pcnt, ppair, pwts, pwc, phist, pcur, pseq, bi
                        ],
                    );
                    return Ok(());
                }

                for (solo_dn_name, ver_dn_name, pw) in [
                    (
                        "ink2_moe_nvfp4_dp4a_down_xw_conv_packed_scales",
                        "ink2_moe_nvfp4_dp4a_verify_down_conv_packed_scales",
                        w2_nv.ptr,
                    ),
                    (
                        "ink2_moe_ternary_dp4a_down_xw_conv_packed_scales",
                        "ink2_moe_ternary_dp4a_verify_down_conv_packed_scales",
                        w2_tern.ptr,
                    ),
                ] {
                    let f_solo = func(ctx, m, solo_dn_name)?;
                    let f_ver = func(ctx, m, ver_dn_name)?;
                    let d_hist_s = f32s(ctx, &hist_init)?;
                    let d_cur_s = f32s(ctx, &cur_init)?;
                    for bi in 0..b {
                        let (mut p_w, mut p_s, mut p_a) = (pw, s2_nv_pk.ptr, a2.ptr);
                        let mut p_aq = act_q8.ptr + (bi * TOP_K * FF) as u64;
                        let mut p_as = act_sc16.ptr + (bi * TOP_K * (FF / 16) * 4) as u64;
                        let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                        let mut p_wt = d_sel_wts.ptr + (bi * TOP_K * 4) as u64;
                        let mut p_wc = w_conv4.ptr;
                        let mut p_hi = d_hist_s.ptr;
                        let mut p_cu = d_cur_s.ptr + (bi * D * 4) as u64;
                        run(
                            ctx,
                            f_solo,
                            ((D / 2) as u32, 1),
                            256,
                            &mut args![p_w, p_s, p_a, p_aq, p_as, p_id, p_wt, p_wc, p_hi, p_cu],
                        )?;
                    }
                    let d_hist_v = f32s(ctx, &hist_init)?;
                    let d_cur_v = f32s(ctx, &cur_init)?;
                    let d_seq_v = DeviceBuf::alloc_zeroed(ctx, (3 + b) * D * 4)?;
                    {
                        let (mut p_w, mut p_s, mut p_a) = (pw, s2_nv_pk.ptr, a2.ptr);
                        let (mut p_aq, mut p_as) = (act_q8.ptr, act_sc16.ptr);
                        let (mut p_ae, mut p_cnt, mut p_pair, mut p_wt) = (
                            d_active_exps.ptr,
                            d_exp_counts.ptr,
                            d_exp_pairs.ptr,
                            d_sel_wts.ptr,
                        );
                        let (mut p_wc, mut p_hi, mut p_cu, mut p_sq, mut bi) = (
                            w_conv4.ptr,
                            d_hist_v.ptr,
                            d_cur_v.ptr,
                            d_seq_v.ptr,
                            b as i32,
                        );
                        run(
                            ctx,
                            f_ver,
                            ((D / 2) as u32, 1),
                            256,
                            &mut args![
                                p_w, p_s, p_a, p_aq, p_as, p_ae, p_cnt, p_pair, p_wt, p_wc, p_hi,
                                p_cu, p_sq, bi
                            ],
                        )?;
                    }
                    let mut hs_cur = vec![0f32; b * D];
                    let mut hv_cur = vec![0f32; b * D];
                    d_cur_s.copy_to_host_f32(&mut hs_cur)?;
                    d_cur_v.copy_to_host_f32(&mut hv_cur)?;
                    for (i, (x, y)) in hs_cur.iter().zip(&hv_cur).enumerate() {
                        if x.to_bits() != y.to_bits() {
                            return Err(format!(
                                "{ver_dn_name} B={b}: cur 0-ULP mismatch at {i}: {x} vs {y}"
                            ));
                        }
                    }
                    let mut hs_h = vec![0f32; D * 3];
                    let mut hv_h = vec![0f32; D * 3];
                    d_hist_s.copy_to_host_f32(&mut hs_h)?;
                    d_hist_v.copy_to_host_f32(&mut hv_h)?;
                    for (i, (x, y)) in hs_h.iter().zip(&hv_h).enumerate() {
                        if x.to_bits() != y.to_bits() {
                            return Err(format!(
                                "{ver_dn_name} B={b}: hist3 0-ULP mismatch at {i}: {x} vs {y}"
                            ));
                        }
                    }
                }

                // 3. `MXFP8` & `MXFP8 u4` fused `verify_down_conv` vs `M = 1` Solo `mxfp8_down_xw_conv`:
                let act4_f32 = f32s(
                    ctx,
                    &(0..pairs * FF)
                        .map(|_| (rng.unit() - 0.5) * 0.1)
                        .collect::<Vec<_>>(),
                )?;
                for (solo_mx_name, ver_mx_name, pw) in [
                    (
                        "ink2_moe_mxfp8_down_xw_conv_packed_scales",
                        "ink2_moe_mxfp8_verify_down_conv_packed_scales",
                        w2_mx.ptr,
                    ),
                    (
                        "ink2_moe_mxfp8_down_xw_conv_u4_packed_scales",
                        "ink2_moe_mxfp8_verify_down_conv_u4_packed_scales",
                        w2_mx_u4.ptr,
                    ),
                ] {
                    let f_solo = func(ctx, m, solo_mx_name)?;
                    let f_ver = func(ctx, m, ver_mx_name)?;
                    let d_hist_s = f32s(ctx, &hist_init)?;
                    let d_cur_s = f32s(ctx, &cur_init)?;
                    for bi in 0..b {
                        let (mut p_w, mut p_s) = (pw, s2_mx_pk.ptr);
                        let mut p_act = act4_f32.ptr + (bi * TOP_K * FF * 4) as u64;
                        let mut p_id = d_sel_ids.ptr + (bi * TOP_K * 4) as u64;
                        let mut p_wt = d_sel_wts.ptr + (bi * TOP_K * 4) as u64;
                        let mut p_wc = w_conv4.ptr;
                        let mut p_hi = d_hist_s.ptr;
                        let mut p_cu = d_cur_s.ptr + (bi * D * 4) as u64;
                        run(
                            ctx,
                            f_solo,
                            ((D / 2) as u32, 1),
                            256,
                            &mut args![p_w, p_s, p_act, p_id, p_wt, p_wc, p_hi, p_cu],
                        )?;
                    }
                    let d_hist_v = f32s(ctx, &hist_init)?;
                    let d_cur_v = f32s(ctx, &cur_init)?;
                    let d_seq_v = DeviceBuf::alloc_zeroed(ctx, (3 + b) * D * 4)?;
                    {
                        let (mut p_w, mut p_s, mut p_act) = (pw, s2_mx_pk.ptr, act4_f32.ptr);
                        let (mut p_ae, mut p_cnt, mut p_pair, mut p_wt) = (
                            d_active_exps.ptr,
                            d_exp_counts.ptr,
                            d_exp_pairs.ptr,
                            d_sel_wts.ptr,
                        );
                        let (mut p_wc, mut p_hi, mut p_cu, mut p_sq, mut bi) = (
                            w_conv4.ptr,
                            d_hist_v.ptr,
                            d_cur_v.ptr,
                            d_seq_v.ptr,
                            b as i32,
                        );
                        run(
                            ctx,
                            f_ver,
                            ((D / 2) as u32, 1),
                            256,
                            &mut args![
                                p_w, p_s, p_act, p_ae, p_cnt, p_pair, p_wt, p_wc, p_hi, p_cu, p_sq,
                                bi
                            ],
                        )?;
                    }
                    let mut hs_cur = vec![0f32; b * D];
                    let mut hv_cur = vec![0f32; b * D];
                    d_cur_s.copy_to_host_f32(&mut hs_cur)?;
                    d_cur_v.copy_to_host_f32(&mut hv_cur)?;
                    for (i, (x, y)) in hs_cur.iter().zip(&hv_cur).enumerate() {
                        if x.to_bits() != y.to_bits() {
                            return Err(format!(
                                "{ver_mx_name} B={b}: cur 0-ULP mismatch at {i}: {x} vs {y}"
                            ));
                        }
                    }
                    let mut hs_h = vec![0f32; D * 3];
                    let mut hv_h = vec![0f32; D * 3];
                    d_hist_s.copy_to_host_f32(&mut hs_h)?;
                    d_hist_v.copy_to_host_f32(&mut hv_h)?;
                    for (i, (x, y)) in hs_h.iter().zip(&hv_h).enumerate() {
                        if x.to_bits() != y.to_bits() {
                            return Err(format!(
                                "{ver_mx_name} B={b}: hist3 0-ULP mismatch at {i}: {x} vs {y}"
                            ));
                        }
                    }
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn verify_moe_316_0ulp_and_exact_size_bounds() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            verify_moe_316_case(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds write"]
        fn exact_size_verify_down_conv_red_control_overrun() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let _ = verify_moe_316_case(&ctx, D);
            Ok(())
        }

        fn verify_gqa_single_sweep_325_case(
            ctx: &Arc<CudaContextHandle>,
            red_shrink_kv_rows: usize,
        ) -> Result<(), String> {
            let m = module(ctx)?;
            let mut rng = Lcg(0x3250_2026);
            let f_dec_f16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_dec")?;
            let f_ver_f16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_verify")?;
            let f_dec_q16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_dec")?;
            let f_ver_q16 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_16_2t_verify")?;
            let f_dec_i8 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_dec_i8")?;
            let f_ver_i8 = func(ctx, m, "ink2_gqa_attn_split_fused_q8_verify_i8")?;

            let read_u32_vec = |buf: &DeviceBuf, count: usize| -> Result<Vec<u32>, String> {
                let mut out = vec![0u32; count];
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyDtoH_v2)(
                            out.as_mut_ptr().cast(),
                            buf.ptr,
                            count * core::mem::size_of::<u32>(),
                        ),
                        "DtoH(u32)",
                    )?;
                }
                Ok(out)
            };

            let qrgs_stride = SWA_ALL_ROWS;
            let rel_bytes: Vec<u8> = (0..16 * 1024)
                .flat_map(|_| f32_to_bf16_rn((rng.unit() - 0.5) * 0.2).to_le_bytes())
                .collect();
            let d_rel = DeviceBuf::from_host_bytes(ctx, &rel_bytes)?;

            if red_shrink_kv_rows > 0 {
                let base_pos = 63usize;
                let b_len = 8usize;
                let kv_cap = base_pos + b_len;
                let alloc_rows = kv_cap - red_shrink_kv_rows;
                let qrgs_host: Vec<u8> = (0..(b_len * qrgs_stride))
                    .flat_map(|_| ((rng.unit() - 0.5) * 0.5).to_le_bytes())
                    .collect();
                let d_qrgs = DeviceBuf::from_host_bytes(ctx, &qrgs_host)?;
                let f16_bytes: Vec<u8> = (0..(alloc_rows * 1024))
                    .flat_map(|_| (((rng.next() as u16) & 0x03FF) | 0x3800).to_le_bytes())
                    .collect();
                let d_kc = DeviceBuf::from_host_bytes(ctx, &f16_bytes)?;
                let d_vc = DeviceBuf::from_host_bytes(ctx, &f16_bytes)?;
                let d_pos = DeviceBuf::from_host_bytes(ctx, &(base_pos as i32).to_le_bytes())?;
                let g_u32 = 2u32;
                let d_pml = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (g_u32 as usize) * 2 * 4)?;
                let d_po = DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (g_u32 as usize) * 128 * 4)?;
                let d_done = DeviceBuf::alloc_zeroed(ctx, b_len * 8 * 4)?;
                let d_oq = DeviceBuf::alloc_zeroed(ctx, b_len * 768 * 4)?;
                let d_os = DeviceBuf::alloc_zeroed(ctx, b_len * 48 * 4)?;
                let (mut pqrgs, mut qst, mut prp, mut pkc, mut pvc) = (
                    d_qrgs.ptr,
                    qrgs_stride as i32,
                    d_rel.ptr,
                    d_kc.ptr,
                    d_vc.ptr,
                );
                let (mut pks, mut pvs): (CUdeviceptr, CUdeviceptr) = (0, 0);
                let (mut ppos, mut cap, mut ig, mut bl) =
                    (d_pos.ptr, kv_cap as i32, 1i32, b_len as i32);
                let (mut pml, mut po, mut pdone, mut pq8, mut psc) =
                    (d_pml.ptr, d_po.ptr, d_done.ptr, d_oq.ptr, d_os.ptr);
                run(
                    ctx,
                    f_ver_f16,
                    ((8 * b_len.div_ceil(4)) as u32, g_u32),
                    256,
                    &mut args![
                        pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, bl, pml, po, pdone,
                        pq8, psc
                    ],
                )?;
                return Ok(());
            }

            let max_cap = 4096 + 8 + 1;
            let f16_all: Vec<u8> = (0..(max_cap * 1024))
                .flat_map(|_| (((rng.next() as u16) & 0x03FF) | 0x3800).to_le_bytes())
                .collect();
            let i8_all: Vec<u8> = (0..(max_cap * 1024))
                .map(|_| ((rng.next() & 0x7F) as i8).wrapping_sub(63) as u8)
                .collect();
            let sc_all: Vec<u8> = (0..(max_cap * 8))
                .flat_map(|_| (0.01f32 + rng.unit() * 0.03).to_le_bytes())
                .collect();

            for &(base_pos, b_len, g_cfg) in &[
                (63usize, 8usize, 32u32),
                (64, 8, 32),
                (65, 5, 32),
                (1023, 8, 32),
                (1024, 2, 16),
                (4096, 8, 32),
            ] {
                let kv_cap = base_pos + b_len;
                let fused_g = g_cfg.min(kv_cap.div_ceil(64).max(1) as u32);
                let qrgs_host: Vec<u8> = (0..(b_len * qrgs_stride))
                    .flat_map(|_| ((rng.unit() - 0.5) * 0.6).to_le_bytes())
                    .collect();
                let d_qrgs = DeviceBuf::from_host_bytes(ctx, &qrgs_host)?;
                let d_kc_f16 = DeviceBuf::from_host_bytes(ctx, &f16_all[..(kv_cap * 1024 * 2)])?;
                let d_vc_f16 =
                    DeviceBuf::from_host_bytes(ctx, &f16_all[1024 * 2..((kv_cap + 1) * 1024 * 2)])?;
                let d_kc_i8 = DeviceBuf::from_host_bytes(ctx, &i8_all[..(kv_cap * 1024)])?;
                let d_vc_i8 =
                    DeviceBuf::from_host_bytes(ctx, &i8_all[1024..((kv_cap + 1) * 1024)])?;
                let d_ks = DeviceBuf::from_host_bytes(ctx, &sc_all[..(kv_cap * 8 * 4)])?;
                let d_vs = DeviceBuf::from_host_bytes(ctx, &sc_all[8 * 4..((kv_cap + 1) * 8 * 4)])?;
                let d_pos_base = DeviceBuf::from_host_bytes(ctx, &(base_pos as i32).to_le_bytes())?;

                for &(mode_name, is_i8, is_q16, f_dec, f_ver) in &[
                    ("fp16_q8_64", false, false, f_dec_f16, f_ver_f16),
                    ("fp16_q8_16_2t", false, true, f_dec_q16, f_ver_q16),
                    ("int8_q8_64", true, false, f_dec_i8, f_ver_i8),
                ] {
                    let q8_words_per_row = if is_q16 { 1536usize } else { 768usize };
                    let sc_words_per_row = if is_q16 { 384usize } else { 48usize };
                    let (pkc_base, pvc_base, pks_base, pvs_base) = if is_i8 {
                        (d_kc_i8.ptr, d_vc_i8.ptr, d_ks.ptr, d_vs.ptr)
                    } else {
                        (d_kc_f16.ptr, d_vc_f16.ptr, 0u64, 0u64)
                    };

                    // 1. Solo `b_len = 1` reference per row `b = 0..b_len - 1` with full `g_cfg`:
                    let d_oq_ref = DeviceBuf::alloc_zeroed(ctx, b_len * q8_words_per_row * 4)?;
                    let d_os_ref = DeviceBuf::alloc_zeroed(ctx, b_len * sc_words_per_row * 4)?;
                    let d_pml_ref = DeviceBuf::alloc_zeroed(ctx, 24 * (g_cfg as usize) * 2 * 4)?;
                    let d_po_ref = DeviceBuf::alloc_zeroed(ctx, 24 * (g_cfg as usize) * 128 * 4)?;
                    let d_done_ref = DeviceBuf::alloc_zeroed(ctx, 8 * 4)?;
                    for b in 0..b_len {
                        let d_pos_b = DeviceBuf::from_host_bytes(
                            ctx,
                            &((base_pos + b) as i32).to_le_bytes(),
                        )?;
                        let mut pqrgs = d_qrgs.ptr + (b * qrgs_stride * 4) as u64;
                        let mut qst = qrgs_stride as i32;
                        let mut prp = d_rel.ptr;
                        let mut pkc = pkc_base;
                        let mut pvc = pvc_base;
                        let mut pks = pks_base;
                        let mut pvs = pvs_base;
                        let mut ppos = d_pos_b.ptr;
                        let mut cap = kv_cap as i32;
                        let mut ig = 1i32;
                        let mut pml = d_pml_ref.ptr;
                        let mut po = d_po_ref.ptr;
                        let mut pdone = d_done_ref.ptr;
                        let mut pq8 = d_oq_ref.ptr + (b * q8_words_per_row * 4) as u64;
                        let mut psc = d_os_ref.ptr + (b * sc_words_per_row * 4) as u64;
                        run(
                            ctx,
                            f_dec,
                            (8, g_cfg),
                            256,
                            &mut args![
                                pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, pml, po, pdone,
                                pq8, psc
                            ],
                        )?;
                    }

                    // 2. Single-KV-Sweep Verify (`Grid: (8, fused_g)`) across all `b_len` rows at once:
                    let d_oq_ver = DeviceBuf::alloc_zeroed(ctx, b_len * q8_words_per_row * 4)?;
                    let d_os_ver = DeviceBuf::alloc_zeroed(ctx, b_len * sc_words_per_row * 4)?;
                    let d_pml_ver =
                        DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (fused_g as usize) * 2 * 4)?;
                    let d_po_ver =
                        DeviceBuf::alloc_zeroed(ctx, b_len * 24 * (fused_g as usize) * 128 * 4)?;
                    let d_done_ver = DeviceBuf::alloc_zeroed(ctx, b_len * 8 * 4)?;
                    {
                        let mut pqrgs = d_qrgs.ptr;
                        let mut qst = qrgs_stride as i32;
                        let mut prp = d_rel.ptr;
                        let mut pkc = pkc_base;
                        let mut pvc = pvc_base;
                        let mut pks = pks_base;
                        let mut pvs = pvs_base;
                        let mut ppos = d_pos_base.ptr;
                        let mut cap = kv_cap as i32;
                        let mut ig = 1i32;
                        let mut bl = b_len as i32;
                        let mut pml = d_pml_ver.ptr;
                        let mut po = d_po_ver.ptr;
                        let mut pdone = d_done_ver.ptr;
                        let mut pq8 = d_oq_ver.ptr;
                        let mut psc = d_os_ver.ptr;
                        run(
                            ctx,
                            f_ver,
                            ((8 * b_len.div_ceil(4)) as u32, fused_g),
                            256,
                            &mut args![
                                pqrgs, qst, prp, pkc, pvc, pks, pvs, ppos, cap, ig, bl, pml, po,
                                pdone, pq8, psc
                            ],
                        )?;
                    }

                    let ref_q8 = read_u32_vec(&d_oq_ref, b_len * q8_words_per_row)?;
                    let ver_q8 = read_u32_vec(&d_oq_ver, b_len * q8_words_per_row)?;
                    let ref_sc = read_u32_vec(&d_os_ref, b_len * sc_words_per_row)?;
                    let ver_sc = read_u32_vec(&d_os_ver, b_len * sc_words_per_row)?;
                    for (idx, (&rq, &vq)) in ref_q8.iter().zip(&ver_q8).enumerate() {
                        if rq != vq {
                            return Err(format!(
                                "{mode_name} pos={base_pos} B={b_len}: q8 0-ULP mismatch at word {idx}: {rq:#010x} vs {vq:#010x}"
                            ));
                        }
                    }
                    for (idx, (&rs, &vs)) in ref_sc.iter().zip(&ver_sc).enumerate() {
                        if rs != vs {
                            return Err(format!(
                                "{mode_name} pos={base_pos} B={b_len}: sc 0-ULP mismatch at word {idx}: {:e} ({rs:#010x}) vs {:e} ({vs:#010x})",
                                f32::from_bits(rs),
                                f32::from_bits(vs),
                            ));
                        }
                    }
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires a CUDA device; run under compute-sanitizer --tool memcheck --padding 65536"]
        fn verify_gqa_single_sweep_325_0ulp_and_exact_size_bounds() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            verify_gqa_single_sweep_325_case(&ctx, 0)
        }

        #[test]
        #[ignore = "planted fault: memcheck --padding 65536 must report an out-of-bounds KV read"]
        fn exact_size_verify_gqa_single_sweep_red_control_overrun() -> Result<(), String> {
            let ctx = CudaContextHandle::init(0)?;
            let _ = verify_gqa_single_sweep_325_case(&ctx, 1);
            Ok(())
        }
    }

    #[test]
    fn prefill_arena_layout_matches_lean4_spec() {
        for &(cap, has_drafter, multi_seq) in &[
            (64usize, true, false),
            (512, true, false),
            (1024, true, false),
            (2048, true, false),
            (4096, true, false),
            (1024, false, false),
            (64, true, true),
        ] {
            let p = PrefillBuffers::plan_layout(cap, 16, true, has_drafter, multi_seq, true);
            let old = PrefillBuffers::plan_layout(cap, 16, true, has_drafter, multi_seq, false);
            for &(off, len) in &[
                p.off_pb0,
                p.off_px,
                p.off_cur,
                p.off_blocks,
                p.off_bank,
                p.off_msgs_small,
                p.off_msgs_wide,
                p.off_act_codes,
                p.off_act_scales,
                p.off_layer_ws,
                p.off_ctrl_g,
                p.off_part_ml,
                p.off_part_o,
                p.off_acts,
                p.off_sel_wts,
                p.off_sel_ids,
                p.off_exp_toks,
                p.off_exp_pairs,
            ] {
                assert_eq!(off % 128, 0, "unaligned offset {off} at cap={cap}");
                assert!(
                    off + len <= p.total_bytes,
                    "slice out of bounds at cap={cap}"
                );
            }
            if let Some((toff, tlen)) = p.off_taps {
                assert_eq!(toff % 128, 0);
                assert!(toff + tlen <= p.total_bytes);
                assert_eq!(p.off_pb0.0, toff + 2 * align128_bytes(cap * D * 4));
                assert_eq!(p.off_px.0, toff + 3 * align128_bytes(cap * D * 4));
            }
            assert!(p.total_bytes < old.total_bytes);
        }
        let p1024 = PrefillBuffers::plan_layout(1024, 16, true, true, false, true);
        let o1024 = PrefillBuffers::plan_layout(1024, 16, true, true, false, false);
        assert!(p1024.total_bytes + (48 << 20) <= o1024.total_bytes);

        let p2048 = PrefillBuffers::plan_layout(2048, 16, true, true, false, true);
        let o2048 = PrefillBuffers::plan_layout(2048, 16, true, true, false, false);
        assert!(p2048.total_bytes + (104 << 20) <= o2048.total_bytes);
        assert!(p2048.total_bytes <= 563 << 20);
    }

    #[test]
    #[ignore = "real-model 16GB PrefillScratch arena ABBAx5 + chunk parity gate (set LEANSONIC_BENCH_INK2_DIR)"]
    fn e2e_prefill_arena_16gb_abba5_and_parity() {
        let ink_dir = std::env::var("LEANSONIC_BENCH_INK2_DIR").expect("LEANSONIC_BENCH_INK2_DIR");
        let dir = Path::new(&ink_dir);
        let tok = crate::tiktoken::TiktokenBpe::from_model_dir(dir).expect("load tiktoken");
        let base_text = "Explain how NVIDIA Blackwell sm_120 discrete shared-memory carveouts, 2-term NVFP4 block scaling, and LoopLM recurrent depth passes interact during long-context prefill and speculative decoding. ";
        let mut long_body = String::with_capacity(64_000);
        for idx in 0..400 {
            long_body.push_str(&format!("[Section {idx}] {base_text}"));
        }
        let full_ids = tok.format_inkling2_chat(&long_body, "none");
        assert!(
            full_ids.len() >= 8192,
            "expected >= 8192 prompt tokens, got {}",
            full_ids.len()
        );

        // 1. Check auto-selected prefill chunk width under Legacy (`LEANSONIC_PREFILL_ARENA=0`) vs
        //    Unified Arena (`LEANSONIC_PREFILL_ARENA=1`) at `max_ctx = 8192` + `DFlash 2 (spec = 7)`:
        std::env::set_var("LEANSONIC_PREFILL_ARENA", "0");
        let eng_old =
            Inkling2GpuEngine::load_from_dir_with_spec(dir, 8192, true, 7).expect("load legacy");
        assert_eq!(
            eng_old.spilled_expert_layers, 0,
            "must keep 24/24 resident layers"
        );
        // Under legacy `prefill_resize_bytes` (which double-counted all 36 SWA rings:
        // `old_arena + (width - 64) * old_bpr + 36 * 2 * (1024 + width) * 2048`), compute what
        // legacy load-time gating permitted vs new arena gating:
        let (free_at_64, _) = eng_old.ctx.mem_info().unwrap();
        let legacy_peak_1024 = eng_old.prefill.allocated_bytes
            + (1024 - EXPERT_PAGE) * eng_old.prefill.bytes_per_row
            + 36 * 2 * (EXTENT + 1024) * N_KV * HD * 2;
        let legacy_chunk_8k = if legacy_peak_1024 <= free_at_64 {
            1024usize
        } else {
            512usize
        };
        drop(eng_old);

        std::env::set_var("LEANSONIC_PREFILL_ARENA", "1");
        let mut eng =
            Inkling2GpuEngine::load_from_dir_with_spec(dir, 8192, true, 7).expect("load arena");
        assert_eq!(
            eng.spilled_expert_layers, 0,
            "must keep 24/24 resident layers"
        );
        let arena_chunk_8k = eng.max_prefill_chunk;
        eprintln!(
            "[PrefillArena 8K+DF2] legacy_chunk={legacy_chunk_8k} -> arena_chunk={arena_chunk_8k} (resident={}/24)",
            eng.resident_expert_layers
        );
        assert!(
            arena_chunk_8k >= 1024,
            "Expected arena max_prefill_chunk >= 1024 on 16GB 8K+DF2, got {arena_chunk_8k}"
        );

        // 2. Verify greedy token parity across `chunk = 64, 512, 1024` on `2048`-token prompt:
        let ids_2k = &full_ids[..2048];
        let mut ref_gen = Vec::new();
        for &ch in &[64usize, 512, 1024] {
            if ch > arena_chunk_8k {
                continue;
            }
            eng.reset().unwrap();
            eng.resize_prefill(ch).unwrap();
            eng.max_prefill_chunk = ch;
            let (first, _) = eng.prefill_tokens(ids_2k).unwrap();
            let (gen, _) = eng
                .generate_greedy_tokens(first, 32, None, ids_2k, |_| {})
                .unwrap();
            if ref_gen.is_empty() {
                ref_gen = gen;
            } else {
                assert_eq!(
                    gen, ref_gen,
                    "Greedy output diverged between chunk=64 and chunk={ch}!"
                );
            }
        }

        // 3. Interleaved `ABBA x 5` at `@2048` and `@8192` comparing `chunk = 512` (legacy 16GB cap)
        //    vs `chunk = arena_chunk_8k` (`1024`/`2048` unlocked by `PrefillScratch` arena!):
        let base_chunk = legacy_chunk_8k.min(512);
        let cand_chunk = arena_chunk_8k;
        eng.resize_prefill(cand_chunk).unwrap();
        for &(tag, n_toks) in &[("Prefill@2K", 2048usize), ("Prefill@8K", 8192usize)] {
            let p_slice = &full_ids[..n_toks];
            let mut run_prefill = |chunk_cap: usize| -> (u32, f64) {
                eng.max_prefill_chunk = chunk_cap;
                eng.reset().unwrap();
                let (tok0, ms) = eng.prefill_tokens(p_slice).unwrap();
                (tok0, (n_toks as f64) / (ms * 1.0e-3))
            };
            let (ta0, _) = run_prefill(base_chunk);
            let (tb0, _) = run_prefill(cand_chunk);
            assert_eq!(
                ta0, tb0,
                "{tag}: first greedy token mismatch ({ta0} vs {tb0})"
            );

            let mut cycles = Vec::with_capacity(5);
            let mut a_all = Vec::with_capacity(10);
            let mut b_all = Vec::with_capacity(10);
            for c in 0..5 {
                let (ga1, a1) = run_prefill(base_chunk);
                let (gb1, b1) = run_prefill(cand_chunk);
                let (gb2, b2) = run_prefill(cand_chunk);
                let (ga2, a2) = run_prefill(base_chunk);
                assert_eq!(ga1, ta0, "{tag} cycle {c} A1 mismatch");
                assert_eq!(gb1, ta0, "{tag} cycle {c} B1 mismatch");
                assert_eq!(gb2, ta0, "{tag} cycle {c} B2 mismatch");
                assert_eq!(ga2, ta0, "{tag} cycle {c} A2 mismatch");
                cycles.push(format!("{a1:.1},{b1:.1},{b2:.1},{a2:.1}"));
                a_all.extend([a1, a2]);
                b_all.extend([b1, b2]);
            }
            a_all.sort_by(|x, y| x.total_cmp(y));
            b_all.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_all[4] + a_all[5]);
            let med_b = 0.5 * (b_all[4] + b_all[5]);
            eprintln!(
                "[ABBAx5 #328] {tag} (chunk {base_chunk} -> {cand_chunk}): base={med_a:.1} tok/s | arena={med_b:.1} tok/s | gain={:+.2}% | cycles={}",
                (med_b / med_a - 1.0) * 100.0,
                cycles.join(";")
            );
        }
        eng.prefill.capacity = cand_chunk;
    }

    #[test]
    #[ignore = "real-model long-context GQA single-KV-sweep Speculative Verify ABBAx5 gate (set LEANSONIC_BENCH_INK2_DIR)"]
    fn e2e_gqa_single_sweep_325_abba5() {
        let ink_dir = std::env::var("LEANSONIC_BENCH_INK2_DIR").expect("LEANSONIC_BENCH_INK2_DIR");
        let dir = Path::new(&ink_dir);
        let long_ctx: usize = std::env::var("LEANSONIC_BENCH_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16384);
        let n_gen: usize = std::env::var("LEANSONIC_BENCH_GEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let max_ctx = long_ctx + n_gen + 64;

        let tok = crate::tiktoken::TiktokenBpe::from_model_dir(dir).expect("load tiktoken");
        let para_a = "NVIDIA Blackwell sm_120 separates unified L1 and shared memory into discrete carveouts so keeping 2 CTAs per SM under 65536 bytes preserves the full 64 KiB L1 data cache during long-context speculative decoding. ";
        let para_b = "In LoopLM architectures with 4 global attention layers executed twice per recurrent step, sharing a single asynchronous KV cache sweep across all 8 speculative verification rows eliminates 7x redundant GDDR7 reads while preserving exact 0-ULP online softmax reductions. ";
        let mut body = String::with_capacity(long_ctx * 6);
        let mut idx = 0usize;
        while body.len() < long_ctx * 6 {
            body.push_str(&format!(
                "[Doc {idx}] {} {}\n",
                if idx.is_multiple_of(2) {
                    para_a
                } else {
                    para_b
                },
                if idx.is_multiple_of(3) {
                    para_b
                } else {
                    para_a
                }
            ));
            idx += 1;
        }
        let full_ids = tok.format_inkling2_chat(&body, "none");
        assert!(
            full_ids.len() >= long_ctx,
            "expected >= {long_ctx} prompt tokens, got {}",
            full_ids.len()
        );

        let mut eng = Inkling2GpuEngine::load_from_dir_with_spec(dir, max_ctx, true, 7)
            .expect("load inkling2 with spec=7");

        for &(tag, p_len) in &[("Spec@512", 512usize), ("Spec@Long", long_ctx)] {
            let p_slice = &full_ids[..p_len];
            let cand_g = if max_ctx > 49152 { 26 } else { 32 };
            let mut run_spec = |single_sweep: bool| -> (Vec<u32>, f64, f64, f64) {
                eng.single_sweep_verify_gqa = single_sweep;
                eng.attn_split_g_decode_global = if single_sweep { cand_g } else { 32 };
                eng.reset().unwrap();
                let (tok0, _) = eng.prefill_tokens(p_slice).unwrap();
                eng.ctx.sync_compute().unwrap();
                let d0 = eng.spec_drafted_total;
                let a0 = eng.spec_accepted_total;
                let t0 = std::time::Instant::now();
                let (gen, _) = eng
                    .generate_greedy_tokens(tok0, n_gen, None, p_slice, |_| {})
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let dt_s = t0.elapsed().as_secs_f64();
                let drafted = (eng.spec_drafted_total - d0) as f64;
                let accepted = (eng.spec_accepted_total - a0) as f64;
                let n_win = (drafted / 7.0).max(1.0);
                let tok_s = (gen.len() as f64) / dt_s;
                let ms_win = (dt_s * 1000.0) / n_win;
                let acc_win = 1.0 + accepted / n_win;
                (gen, tok_s, ms_win, acc_win)
            };

            // Warmup & 0-ULP greedy token parity check:
            let (ref_gen, _, _, _) = run_spec(false);
            let (cand_gen, _, _, _) = run_spec(true);
            assert_eq!(cand_gen, ref_gen, "{tag}: single-sweep tokens != legacy!");

            let mut cycles = Vec::with_capacity(5);
            let mut a_tps = Vec::with_capacity(10);
            let mut b_tps = Vec::with_capacity(10);
            let mut a_msw = Vec::with_capacity(10);
            let mut b_msw = Vec::with_capacity(10);
            let mut acc_last = 0.0;
            for c in 0..5 {
                let (ga1, a1, ma1, _) = run_spec(false);
                let (gb1, b1, mb1, accb) = run_spec(true);
                let (gb2, b2, mb2, _) = run_spec(true);
                let (ga2, a2, ma2, _) = run_spec(false);
                assert_eq!(ga1, ref_gen, "{tag} c={c} A1 mismatch");
                assert_eq!(gb1, ref_gen, "{tag} c={c} B1 mismatch");
                assert_eq!(gb2, ref_gen, "{tag} c={c} B2 mismatch");
                assert_eq!(ga2, ref_gen, "{tag} c={c} A2 mismatch");
                cycles.push(format!("{a1:.2},{b1:.2},{b2:.2},{a2:.2}"));
                a_tps.extend([a1, a2]);
                b_tps.extend([b1, b2]);
                a_msw.extend([ma1, ma2]);
                b_msw.extend([mb1, mb2]);
                acc_last = accb;
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            a_msw.sort_by(|x, y| x.total_cmp(y));
            b_msw.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_tps[4] + a_tps[5]);
            let med_b = 0.5 * (b_tps[4] + b_tps[5]);
            let med_ma = 0.5 * (a_msw[4] + a_msw[5]);
            let med_mb = 0.5 * (b_msw[4] + b_msw[5]);
            eprintln!(
                "[ABBAx5 #325] {tag} (ctx={p_len}, gen={n_gen}): base={med_a:.2} tok/s ({med_ma:.2} ms/win) | single_sweep={med_b:.2} tok/s ({med_mb:.2} ms/win, {acc_last:.3} tok/win) | gain={:+.2}% | cycles={}",
                (med_b / med_a - 1.0) * 100.0,
                cycles.join(";")
            );
        }
    }

    #[test]
    fn test_encode_nvfp4_exp_end_1term_spilled_slices() {
        assert_eq!(encode_nvfp4_exp_end(16, false), 16);
        assert_eq!(encode_nvfp4_exp_end(16, true), -16);
        assert_eq!(encode_nvfp4_exp_end(N_EXP, false), N_EXP as i32);
        assert_eq!(encode_nvfp4_exp_end(N_EXP, true), -(N_EXP as i32));
        // Spilled slices must preserve `exp_end < 0` when `nvfp4_1term == true`
        // so both generic 3-stage and 1term_k128 kernels decode 1-term activations.
        for end in [1usize, 3, 12, 64, 128] {
            let encoded = encode_nvfp4_exp_end(end, true);
            assert!(encoded < 0);
            assert_eq!(-encoded as usize, end);
        }
    }

    #[test]
    fn test_auto_cert_head_skips_unembed_demotion_for_flist_16gb() {
        let vram_16g = 16usize << 30;
        let vram_32g = 32usize << 30;
        assert!(should_auto_demote_unembed_for_cert_head(vram_16g, false));
        assert!(!should_auto_demote_unembed_for_cert_head(vram_16g, true));
        assert!(!should_auto_demote_unembed_for_cert_head(vram_32g, false));
        assert!(!should_auto_demote_unembed_for_cert_head(vram_32g, true));
    }
}
